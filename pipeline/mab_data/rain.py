"""Rain for the flood products: every open forecast of it at once, the newest run of each, and what has already fallen.

Until 2026-12-23 the flood map took its rain from one place, the local NWS grid, in 6-hour lumps. Here:

Forecasts  people    NWS office grid (api.weather.gov), WPC national rain desk (2.5 km, 6 h)
           blend     NBM, NOAA's own statistical blend of many models (hourly runs)
           storm     HRRR (hourly runs), RRFS, REFS mean, HRRRCast mean, HRDPS: they draw single bands and tell the hour of the heaviest rain
           global    GFS, IFS, ICON, GDPS, UKMO; machine-learned AIFS, AIGFS
           ensembles GEFS (31 runs), ECMWF ENS (51), AIFS ENS (51): each member is one more way it can go
Fallen     MRMS radar and gauge rain, hour by hour, for the days behind (wet ground) and for the storm so far.

One number a source cannot give: the blend. Weights, corrections and the honest spread come from past storms (rainscore.py,
static_rain.json): forecasts of the wettest days since 2025 against MRMS. Amounts for 6 hours are laid out over those hours the way
the storm-scale models do it, so the hourly rate is not flattened.

Everything is in mm at the places AT, hour by hour (the hour that ends at t).
"""
from __future__ import annotations

import datetime as dt, gzip, io, json, math, re, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import suite as S
from .config import PATHS
from .net import get
from .pools import workers

UTC = dt.timezone.utc; H = 3600
# our shore from south to north, then the mainland that drains into the bay
AT = [("Atlantic City", 39.36, -74.43), ("Tuckerton", 39.58, -74.33), ("Long Beach Island", 39.64, -74.19), ("Barnegat Light", 39.76, -74.12), ("Seaside", 39.94, -74.08),
      ("Toms River", 39.97, -74.20), ("Mantoloking", 40.04, -74.06), ("Manasquan", 40.12, -74.05), ("Pinelands", 40.02, -74.42)]
LAT, LON = np.array([a[1] for a in AT]), np.array([a[2] for a in AT])
HRRR = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"; NBM = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"; GFS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"; GEFS = "https://noaa-gefs-pds.s3.amazonaws.com"
MRMS = "https://noaa-mrms-pds.s3.amazonaws.com"; WPC = "https://ftp.wpc.ncep.noaa.gov/2p5km_qpf"


class _P:                                                      # a "grid" whose diagonal is our list of places: suite._index then does all map projections
    lon, lat, nx, ny = LON, LAT, len(AT), len(AT)


_IX = {}


def decode(b):
    """Every rain message of a GRIB blob at our places: [dict(step=(a, b) hours, num=member, kind, v=mm)]."""
    import eccodes as ec
    out, p = [], 0
    while True:
        p = b.find(b"GRIB", p)
        if p < 0 or p + 16 > len(b): break
        n = int.from_bytes(b[p + 8:p + 16], "big"); m = b[p:p + n]; p += max(n, 4)
        if len(m) < n or m[-4:] != b"7777": continue
        h = ec.codes_new_from_message(m); g = lambda k, d=None: ec.codes_get(h, k) if ec.codes_is_defined(h, k) else d
        try:
            pdt = g("productDefinitionTemplateNumber"); a = ec.codes_get_values(h); mv = g("missingValue", 9999)
            if g("bitmapPresent"): a = np.where(a == mv, np.nan, a)
            if g("gridType") == "unstructured_grid":
                i, w = _icon(); v = (a[i] * w).sum(1)
            else:
                key = (g("gridType"), g("Ni") or g("Nx"), g("Nj") or g("Ny"), g("latitudeOfFirstGridPointInDegrees"), g("longitudeOfFirstGridPointInDegrees"))
                if key not in _IX: I, J, nx, ny, _ = S._index(ec, h, _P, key); _IX[key] = (np.diag(I), np.diag(J), nx, ny)
                I, J, nx, ny = _IX[key]; A = a.reshape(ny, nx); i0, j0 = np.floor(I), np.floor(J); fi, fj = I - i0, J - j0; c = lambda q, k: np.clip(q, 0, k - 1).astype(int); i1, j1, i0, j0 = c(i0 + 1, nx), c(j0 + 1, ny), c(i0, nx), c(j0, ny)
                q = np.stack([A[j0, i0], A[j0, i1], A[j1, i0], A[j1, i1]]); w = np.stack([(1 - fi) * (1 - fj), fi * (1 - fj), (1 - fi) * fj, fi * fj]); ok = np.isfinite(q); v = np.where(ok, q, 0); v = (v * w).sum(0) / np.maximum((w * ok).sum(0), 1e-6); v[(w * ok).sum(0) < .2] = np.nan
            if str(g("units")).strip() == "m": v = np.asarray(v, float) * 1000.0                # ECMWF writes metres of water, everyone else millimetres
            st = str(g("stepRange")).split("-"); un = str(g("stepUnits", 1)); f = {"0": 1 / 60, "m": 1 / 60, "1": 1, "h": 1}.get(un, 1); hrs = lambda x: float(re.sub(r"[^0-9.]", "", x) or 0) * (1 / 60 if x.endswith("m") else 1 if x.endswith("h") else f)
            out.append(dict(step=(hrs(st[0]) if len(st) > 1 else 0.0, hrs(st[-1])), num=g("perturbationNumber") if pdt in (1, 11) else None, pct=g("percentileValue") if pdt in (6, 10) else None, prob=pdt in (5, 9), mean=pdt in (2, 12), name=g("shortName"), ref=dt.datetime(g("year"), g("month"), g("day"), g("hour"), tzinfo=UTC), v=np.asarray(v, float)))
        finally: ec.codes_release(h)
    return out


def _icon():
    f = PATHS.root / "cache" / f"icon_rain_{len(AT)}_{int(LAT.sum() * 100)}.npz"
    if not f.exists():
        import eccodes as ec
        from scipy.spatial import cKDTree
        C = []
        for n in ("CLAT", "CLON"):
            u = f"{S.DWD}/{n}/r/"; run = sorted(re.findall(r'href="(20[0-9]{2}-[^"/]+)/"', get(u, 60).text))[-1]; h = ec.codes_new_from_message(get(f"{u}{run}/s/PT000H00M.grib2", 120).content); C.append(ec.codes_get_values(h)); ec.codes_release(h)
        la, lo = (np.deg2rad(c) if np.abs(c).max() > 3.2 else c for c in C); xyz = lambda a, b: np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1); d, i = cKDTree(xyz(la, lo)).query(xyz(np.deg2rad(LAT), np.deg2rad(LON)), 3); w = 1 / np.maximum(d, 1e-6) ** 2; np.savez(f, i=i, w=w / w.sum(1, keepdims=True))
    z = np.load(f); return z["i"], z["w"]


class Pool:
    def __init__(s, log=print): s.cpu = workers(2); s.net = ThreadPoolExecutor(20); s.log = log

    def go(s, fn, jobs):
        """fn(job) -> GRIB bytes, side by side; {job: decoded messages}."""
        F = {j: s.net.submit(fn, j) for j in jobs}; D = {}
        for j, f in F.items():
            try: b = f.result()
            except Exception as e: s.log("  rain", j, repr(e)[:90]); b = None      # noqa: BLE001
            if b: D[j] = s.cpu.submit(decode, b)
        return {j: f.result() for j, f in D.items()}

    def close(s): s.net.shutdown(); s.cpu.shutdown()


# ---- one function a source: list of (member, [(from, to, mm at our places)]) in hours after its run
def _acc(D, pick=lambda m: True):
    """Totals since the start of the run, by step -> amounts between the steps."""
    T = {}
    for L in D.values():
        for m in L:
            if m["step"][0] == 0 and not m["prob"] and m["pct"] is None and pick(m): T[m["step"][1]] = m["v"]
    out, a, last = [], 0.0, np.zeros(len(AT))
    for h in sorted(T):
        if h > 0: out.append((a, h, np.maximum(T[h] - last, 0))); a, last = h, np.maximum(T[h], last)
    return out


def _tile(L, w):
    """Amounts for w hours each, end to end, from messages of many lengths."""
    q = {m["step"]: m["v"] for m in L if not m["prob"] and m["pct"] is None and abs(m["step"][1] - m["step"][0] - w) < .01}; return [(a, b, np.maximum(v, 0)) for (a, b), v in sorted(q.items())]


def hrrr(P, now, run=None, last=48):
    f = lambda r, h: f"{HRRR}/hrrr.{r:%Y%m%d}/conus/hrrr.t{r:%H}z.wrfsfcf{h:02d}.grib2"; run = run or S.newest(lambda r: S.exists(f(r, 48 if r.hour % 6 == 0 else 18) + ".idx"), cycles=range(24), now=now); end = min(last, 48 if run.hour % 6 == 0 else 18)
    D = P.go(lambda h: S.by_idx(f(run, h), [r"APCP:surface:0-\d+ (hour|day) acc"]), range(1, end + 1)); return run, [(0, _acc(D))]


def hrrr_long(P, now):
    """The newest of the 48-hour runs (four a day), beside the newest hourly run."""
    f = lambda r, h: f"{HRRR}/hrrr.{r:%Y%m%d}/conus/hrrr.t{r:%H}z.wrfsfcf{h:02d}.grib2"; run = S.newest(lambda r: S.exists(f(r, 48) + ".idx"), now=now); return hrrr(P, now, run)


def nbm(P, now, run=None, last=192):
    f = lambda r, h: f"{NBM}/blend.{r:%Y%m%d}/{r:%H}/core/blend.t{r:%H}z.core.f{h:03d}.co.grib2"; run = run or S.newest(lambda r: S.exists(f(r, min(last, 72)) + ".idx"), cycles=range(24), now=now)
    D = P.go(lambda h: S.by_idx(f(run, h), [r"APCP:surface:%d-%d hour acc fcst:?$" % (h - 1, h)] if h <= 36 else [r"APCP:surface:%d-%d hour acc fcst:?$" % (h - 6, h)]), [*range(1, 37), *[h for h in range(37, last + 1) if (h + run.hour) % 6 == 0]])
    L = sum(D.values(), []); a = _tile(L, 1); b = []; e = a[-1][1] if a else 0
    for x, y, v in _tile(L, 6):                                 # the 6-hour amount that straddles the last hourly one: what is left of it
        if y > e: b.append((max(x, e), y, np.maximum(v - sum((q[2] for q in a if q[0] >= x), np.zeros(len(AT))), 0) if x < e else v))
    return run, [(0, a + b)]


def nbm_first(P, run, h0, h1):
    """NBM for one window (scoring): its 6-hour amounts that tile h0 to h1."""
    f = lambda h: f"{NBM}/blend.{run:%Y%m%d}/{run:%H}/core/blend.t{run:%H}z.core.f{h:03d}.co.grib2"; return sum(P.go(lambda h: S.by_idx(f(h), [r"APCP:surface:%d-%d hour acc fcst:?$" % (h - 6, h)]), range(h0 + 6, h1 + 1, 6)).values(), [])


def rrfs(P, now):
    f = lambda r, h: f"{S.NOM}/pub/data/nccf/com/rrfs/prod/rrfs.{r:%Y%m%d}/{r:%H}/rrfs.t{r:%H}z.2dfld.3km.f{h:03d}.conus.grib2"; run = S.newest(lambda r: S.exists(f(r, 84) + ".idx"), now=now)
    return run, [(0, _acc(P.go(lambda h: S.by_idx(f(run, h), [r"APCP:surface:0-"]), [*range(1, 37), *range(39, 85, 3)])))]


def hrrrcast(P, now):
    f = lambda r, h: f"https://noaa-gsl-experimental-pds.s3.amazonaws.com/HRRRCast/{r:%Y%m%d}/{r:%H}/hrrrcast.avg.t{r:%H}z.pgrb2.f{h:02d}"; run = S.newest(lambda r: S.exists(f(r, 48) + ".idx"), cycles=range(24), now=now)
    return run, [(0, _acc(P.go(lambda h: S.by_idx(f(run, h), [r"APCP:surface:0-"]), range(1, 49))))]


def hrdps(P, now):
    f = lambda r, h: f"{S.DD}/{r:%Y%m%d}/WXO-DD/model_hrdps/continental/2.5km/{r:%H}/{h:03d}/{r:%Y%m%dT%H}Z_MSC_HRDPS_APCP_Sfc_RLatLon0.0225_PT{h:03d}H.grib2"; run = S.newest(lambda r: S.exists(f(r, 48)), now=now)
    return run, [(0, _acc(P.go(lambda h: S.fetch(f(run, h)), range(1, 49))))]


def gdps(P, now):
    f = lambda r, h: f"{S.DD}/{r:%Y%m%d}/WXO-DD/model_gdps/15km/{r:%H}/{h:03d}/{r:%Y%m%dT%H}Z_MSC_GDPS_Precip-Accum_Sfc_LatLon0.15_PT{h:03d}H.grib2"; run = S.newest(lambda r: S.exists(f(r, 120)), cycles=(0, 12), now=now)
    return run, [(0, _acc(P.go(lambda h: S.fetch(f(run, h)), range(3, 121, 3))))]


def gfs(P, now, run=None, steps=None):
    f = lambda r, h: f"{GFS}/gfs.{r:%Y%m%d}/{r:%H}/atmos/gfs.t{r:%H}z.pgrb2.0p25.f{h:03d}"; run = run or S.newest(lambda r: S.exists(f(r, 120) + ".idx"), now=now)
    return run, [(0, _acc(P.go(lambda h: S.by_idx(f(run, h), [r"APCP:surface:0-\d+ (hour|day) acc"]), steps or [*range(1, 73), *range(75, 121, 3)])))]


def gefs(P, now, run=None, last=120, members=range(1, 31)):
    f = lambda r, k, h: f"{GEFS}/gefs.{r:%Y%m%d}/{r:%H}/atmos/pgrb2sp25/{'gec00' if k == 0 else f'gep{k:02d}'}.t{r:%H}z.pgrb2s.0p25.f{h:03d}"; run = run or S.newest(lambda r: S.exists(f(r, 30, last) + ".idx"), now=now)
    D = P.go(lambda j: S.by_idx(f(run, *j), [r"APCP:surface:%d-%d hour acc" % (j[1] - 6, j[1])]), [(k, h) for k in [0, *members] for h in range(6, last + 1, 6)]); return run, [(k, _tile(sum([D.get((k, h), []) for h in range(6, last + 1, 6)], []), 6)) for k in [0, *members]]


def _ec(P, now, path, stream, kind, cycles, steps, members=False, run=None):
    u = lambda r, h: f"{S.ECD}/{r:%Y%m%d}/{r:%H}z/{path}/0p25/{stream}/{r:%Y%m%d%H}0000-{h}h-{stream if stream != 'enfo' else 'enfo'}-{kind}"; run = run or S.newest(lambda r: S.exists(u(r, steps[-1]) + ".index"), cycles=cycles, now=now); T = {}
    for h, L in P.go(lambda h: S.ec_pick(u(run, h), lambda q: q["param"] == "tp"), steps).items():
        for m in L:
            k = m["num"] or 0 if members else 0; T.setdefault(k, {})[h] = m["v"]
    out = []
    for k, q in sorted(T.items()):
        a, last, R = 0, np.zeros(len(AT)), []
        for h in sorted(q):
            v = q[h]
            if h > 0: R.append((a, h, np.maximum(v - last, 0))); a, last = h, np.maximum(v, last)
        out.append((k, R))
    return run, out


def ifs(P, now, run=None, steps=None): return _ec(P, now, "ifs", "oper", "fc", (0, 12), steps or [*range(3, 121, 3)], run=run)


def ens(P, now): return _ec(P, now, "ifs", "enfo", "ef", (0, 12), [*range(6, 121, 6)], True)


def aifs(P, now, run=None, steps=None): return _ec(P, now, "aifs-single", "oper", "fc", (0, 6, 12, 18), steps or [*range(6, 121, 6)], run=run)


def aifsens(P, now): return _ec(P, now, "aifs-ens", "enfo", "pf", (0, 6, 12, 18), [*range(6, 121, 6)], True)


def aigfs(P, now):
    f = lambda r, h: f"{S.NOM}/pub/data/nccf/com/aigfs/prod/aigfs.{r:%Y%m%d}/{r:%H}/model/atmos/grib2/aigfs.t{r:%H}z.sfc.f{h:03d}.grib2"; run = S.newest(lambda r: S.exists(f(r, 120)), now=now)
    D = P.go(lambda h: S.by_idx(f(run, h), [r"APCP:surface"]), range(6, 121, 6)); return run, [(0, _tile(sum(D.values(), []), 6))]


def icon(P, now):
    iso = lambda r: f"{r:%Y-%m-%dT%H}%3A00"; f = lambda r, h: f"{S.DWD}/TOT_PREC/r/{iso(r)}/s/PT{h:03d}H00M.grib2"; run = S.newest(lambda r: S.exists(f(r, 120)), cycles=(0, 6, 12, 18), now=now)
    return run, [(0, _acc(P.go(lambda h: S.fetch(f(run, h)), [*range(1, 73), *range(75, 121, 3)])))]


def _uk(job):
    import netCDF4
    for k in range(3):
        try:
            d = netCDF4.Dataset(job + "#mode=bytes"); la, lo = d["latitude"][:].data, d["longitude"][:].data; j = np.flatnonzero((la > LAT.min() - .3) & (la < LAT.max() + .3)); i = np.flatnonzero((lo > LON.min() - .4) & (lo < LON.max() + .4))
            v = next(x for n, x in d.variables.items() if x.ndim >= 2 and n not in ("latitude_bnds", "longitude_bnds", "time_bnds", "forecast_period_bnds")); a = np.ma.filled(v[..., j[0]:j[-1] + 1, i[0]:i[-1] + 1].astype(np.float32), np.nan).reshape(len(j), len(i)); d.close()
            from scipy.ndimage import map_coordinates
            return map_coordinates(a, [(LAT - la[j[0]]) / (la[j[1]] - la[j[0]]), (LON - lo[i[0]]) / (lo[i[1]] - lo[i[0]])], order=1, mode="nearest")
        except OSError:
            if k == 2: return None
            time.sleep(2 + 2 * k)


def ukmo(P, now):
    u = lambda r, h, n: f"{S.UKM}/{r:%Y%m%dT%H%MZ}/{r + dt.timedelta(hours=h):%Y%m%dT%H%MZ}-PT{h:04d}H00M-{n}.nc"; run = S.newest(lambda r: S.exists(u(r, 120, "pressure_at_mean_sea_level")), cycles=(0, 12), now=now); J = []
    for h in range(1, 121):
        n = 1 if h <= 54 else 3
        if h % n == 0: J.append((h - n, h, u(run, h, f"precipitation_accumulation-PT{n:02d}H")))
    with ProcessPoolExecutor(10) as ex: R = list(ex.map(_uk, [q[2] for q in J]))
    k = 1000.0 if max((np.nanmax(r) for r in R if r is not None), default=0) < 1 else 1.0; return run, [(0, [(a, b, np.maximum(r, 0) * k) for (a, b, _), r in zip(J, R) if r is not None])]


def wpc(P, now):
    """The Weather Prediction Center's rain desk: people, twice a day and updated, 6-hour amounts to seven days."""
    L = re.findall(r'href="(p06m_(\d{10})f(\d{3})\.grb)"', get(WPC + "/", 60).text); R = {}
    for n, r, h in L: R.setdefault(r, {})[int(h)] = n
    r = max(k for k, v in R.items() if len(v) >= 12); run = dt.datetime.strptime(r, "%Y%m%d%H").replace(tzinfo=UTC); D = P.go(lambda h: S.fetch(f"{WPC}/{R[r][h]}"), [h for h in sorted(R[r]) if h <= 126]); out = []
    for h, M in D.items():
        for m in M[:1]: out.append((h - 6, h, np.maximum(m["v"], 0)))
    return run, [(0, sorted(out, key=lambda q: q[0]))]


def nws(P, now):
    """The local office's own grid, point by point: 6-hour amounts, counted from now."""
    from .surge import NWS_H, _iso_hours
    def one(i):
        p = get(f"https://api.weather.gov/points/{LAT[i]:.4f},{LON[i]:.4f}", 60, NWS_H).json()["properties"]; j = get(p["forecastGridData"], 60, NWS_H).json()["properties"]; q = {}
        for v in (j.get("quantitativePrecipitation") or {}).get("values", []):
            t, n = _iso_hours(v["validTime"]); q[(t.replace(tzinfo=UTC), n)] = v["value"] or 0
        return j.get("updateTime"), q
    with ThreadPoolExecutor(4) as ex: R = list(ex.map(one, range(len(AT))))
    up = max(dt.datetime.fromisoformat(r[0]) for r in R).astimezone(UTC); run = up.replace(minute=0, second=0, microsecond=0); E = sorted({t + dt.timedelta(hours=k) for _, q in R for (t, n) in q for k in range(n)}); hr = {t: np.zeros(len(AT)) for t in E}
    for i, (_, q) in enumerate(R):
        for (t, n), v in q.items():
            for k in range(n): hr[t + dt.timedelta(hours=k)][i] = v / n
    lens = {}
    for (t, n) in R[2][1]: lens[t] = n
    out = []
    for t, n in sorted(lens.items()): out.append(((t - run).total_seconds() / H, (t - run).total_seconds() / H + n, np.sum([hr.get(t + dt.timedelta(hours=k), np.zeros(len(AT))) for k in range(n)], 0)))
    return up, [(0, out)], run


SOURCES = dict(nws=("NWS office", "people", nws), wpc=("WPC rain desk", "people", wpc), nbm=("NBM", "blend", nbm), hrrr=("HRRR", "storm", hrrr), hrrr48=("HRRR, 48 h run", "storm", hrrr_long), rrfs=("RRFS", "storm", rrfs), hrrrcast=("HRRRCast", "storm", hrrrcast), hrdps=("HRDPS", "storm", hrdps),
               gfs=("GFS", "global", gfs), ifs=("ECMWF IFS", "global", ifs), icon=("ICON", "global", icon), gdps=("GDPS", "global", gdps), ukmo=("UKMO", "global", ukmo), aifs=("ECMWF AIFS", "global", aifs), aigfs=("AIGFS", "global", aigfs), gefs=("GEFS", "ensemble", gefs), ens=("ECMWF ENS", "ensemble", ens), aifsens=("AIFS ENS", "ensemble", aifsens))


def collect(log=print, now=None, only=None):
    """Every source's newest run: {id: dict(run, members=[(k, [(t0, t1, mm at our places)])])}, times in epoch seconds."""
    now = now or dt.datetime.now(UTC); P = Pool(log); out = {}
    def one(k):
        name, kind, fn = SOURCES[k]; t0 = time.time()
        try:
            r = fn(P, now); base = (r[2] if len(r) > 2 else r[0]).timestamp(); M = [(m, [(base + a * H, base + b * H, np.asarray(v, float)) for a, b, v in q]) for m, q in r[1] if q]
            if not M: raise RuntimeError("no rain in it")
            tot = np.array([sum(v for a, b, v in q if b > now.timestamp()) for _, q in M]) / 25.4
            if not np.isfinite(tot).all() or tot.max() > 40: raise ValueError(f"amounts that cannot be right: {np.nanmax(tot):.1f} in")
            log(f"rain {name}: run {r[0]:%d %H:%M}Z, {len(M)} member(s) to {dt.datetime.fromtimestamp(M[0][1][-1][1], UTC):%d %H}Z, {time.time() - t0:.0f} s"); return k, dict(run=r[0], members=M)
        except Exception as e:  # noqa: BLE001 - one source missing is what the others are for
            log(f"rain {name} not read:", repr(e)[:160]); return k, None
    with ThreadPoolExecutor(4) as ex:                             # the slow ones first
        for k, d in ex.map(one, sorted([k for k in SOURCES if not only or k in only], key=lambda k: ["rrfs", "ukmo", "hrdps", "aifsens", "gdps", "aigfs", "ens"].index(k) if k in ("rrfs", "ukmo", "hrdps", "aifsens", "gdps", "aigfs", "ens") else 9)):
            if d: out[k] = d
    P.close(); return {k: out[k] for k in SOURCES if k in out}


# ---- one clock for all: hourly amounts, the blend, its range, what has fallen
STATIC = Path(__file__).with_name("static_rain.json")
BACK, AHEAD = 36, 108                                          # the same hours as surge.json
DONORS = ("hrrr", "hrrr48", "rrfs", "hrdps", "icon", "gfs", "ukmo")
LIKE = dict(hrrr48="hrrr", rrfs="hrrr", hrrrcast="hrrr", hrdps="hrrr", wpc="nws", icon="ifs", gdps="gfs", ukmo="ifs", aigfs="gefs", ens="gefs", aifsens="aifs")     # not in the archives we could test: take the score of the tested one most like it


def hours(C, t0, n):
    """Every member on one clock: [(source, member, hourly mm (n, places), nan where it has no forecast)]. Amounts for 3 or 6 hours are
    laid out over those hours the way one of the storm-scale models does it (each member borrows from one of them), so the rate is not flattened."""
    out, late = [], []
    for s, d in C.items():
        for m, Q in d["members"]:
            a = np.full((n, len(AT)), np.nan); L = []
            for x, y, v in Q:
                i, j = int(round((x - t0) / H)), int(round((y - t0) / H))
                if j <= 0 or i >= n or j <= i: continue
                if j - i == 1: a[i] = v
                else: L.append((i, j, v))
            out.append([s, m, a]); late.append(L)
    pool = [a.copy() for k in DONORS for s, m, a in out if s == k]; mean = np.nanmean(np.stack(pool), 0) if pool else np.full((n, len(AT)), np.nan)
    for q, ((s, m, a), L) in enumerate(zip(out, late)):
        for i, j, v in L:
            i0, j1 = max(i, 0), min(j, n); w = None; near = (v / (j - i))
            for g in ([pool[(q + k) % len(pool)] for k in range(len(pool))] if pool else []):
                x = g[i0:j1]
                if np.isfinite(x).all() and (x.sum(0) >= .25 * v).all(): w = x; break
            if w is None: w = mean[i0:j1] if np.isfinite(mean[i0:j1]).all() else np.ones((j1 - i0, len(AT)))
            w = w + .04 * w.sum(0) / (j1 - i0) + 1e-6; a[i0:j1] = w / w.sum(0) * near * (j1 - i0)
    return out


def _mse(st, s, lead):
    """Squared miss (mm2 a day) a source is due at a lead of so many hours after its run, from the test."""
    m = st["mse"].get(s) or st["mse"].get(LIKE.get(s, ""), None) or [np.mean(x) for x in zip(*st["mse"].values())]; x = np.asarray(lead) / 24 - .5
    v = np.interp(x, range(len(m)), m); v = v * np.where(x > len(m) - 1, 1.12 ** np.maximum(x - (len(m) - 1), 0), 1); return v * (1.0 if s in st["mse"] else 1.15)


def blend(C, now, log=print, st=None):
    """The middle of all sources, weighted by how each did in the test at the age it has now, and every member as a scenario."""
    st = st or json.loads(STATIC.read_text()); t0 = now.timestamp() - BACK * H; n = BACK + AHEAD + 1; t = t0 + H * np.arange(n); M = hours(C, t0, n); cnt = {}
    for s, m, a in M: cnt[s] = cnt.get(s, 0) + 1
    W = {}
    for s in cnt:
        run = C[s]["run"].timestamp(); w = 1 / (_mse(st, s, (t - run) / H) + st["floor"]) ** 2; W[s] = w * (.5 if s in ("hrrr", "hrrr48") and "hrrr" in cnt and "hrrr48" in cnt else 1)
    num, den = np.zeros((n, len(AT))), np.zeros((n, len(AT))); S_ = {}
    for s in cnt:
        A = np.stack([a for q, m, a in M if q == s]); ok = np.isfinite(A).all(0); mu = np.where(ok, np.nan_to_num(A).mean(0), np.nan); S_[s] = mu; num += np.where(ok, np.nan_to_num(mu) * W[s][:, None], 0); den += np.where(ok, W[s][:, None], 0)
    B = np.where(den > 0, num / np.maximum(den, 1e-12), 0.0); c = np.concatenate([np.zeros((1, B.shape[1])), np.cumsum(B, 0)]); day = c[np.minimum(np.arange(n) + 13, n)] - c[np.maximum(np.arange(n) - 11, 0)]       # the 24 hours around each hour
    lift = st["lift"]["cold" if now.month in (11, 12, 1, 2, 3, 4) else "warm"]; up = 1 + (lift - 1) * np.clip((day.mean(1) / 25.4 - .25) / .25, 0, 1)[:, None]; up[t < now.timestamp()] = 1; raw = B; B = B * up                       # all models together have come out short of the bigger totals here (static_rain.json)
    return dict(t=t, B=B, raw=raw, src=S_, members=M, W=W, st=st, lift=lift)


def window(t, x, now):
    """The storm under way or next: from the first hour of steady rain to the last before 12 drier hours. x: hourly mm, middle of the shore. One that
    has just ended stands for six more hours, unless the next is already in sight."""
    x = np.nan_to_num(np.asarray(x, float)); c = np.concatenate([[0], np.cumsum(x)]); n = len(x); six = lambda i, k: c[min(n, i + k)] - c[i]; k0 = int(np.searchsorted(t, now.timestamp() - 1)); a = last = None
    for i in range(n):
        if six(i, 6) >= 1.5 and x[i] >= .1 and a is None: a = i
        if a is not None and x[i] >= .1 and six(i + 1, 12) < 1.5:
            if i >= k0: return a, i + 1
            last = (a, i + 1) if i >= k0 - 6 else None; a = None
    return (a, n) if a is not None else last or (k0, min(n, k0 + 48))


def fallen(now, days=10, log=print):
    """What has come down: hour by hour for the last 36 h and day by day before that. Rain gauges at the USGS tide stations where one stands
    and agrees with the radar (0.6 to 1.7 times it), radar and gauges together (MRMS) elsewhere. Returns (hourly mm (BACK, places), daily mm (days, places) back in time, notes)."""
    P = Pool(log); hr = np.full((BACK, len(AT)), np.nan); t0 = now - dt.timedelta(hours=BACK); f = lambda t, p, a: f"{MRMS}/CONUS/{p}_QPE_{a}_00.00/{t:%Y%m%d}/MRMS_{p}_QPE_{a}_00.00_{t:%Y%m%d-%H}0000.grib2.gz"
    un = lambda j: (lambda b: b and gzip.decompress(b))(S.fetch(f(*j))); T = [t0 + dt.timedelta(hours=k + 1) for k in range(BACK)]
    D = P.go(un, [(t, "MultiSensor", "01H_Pass2") for t in T]); miss = [t for t in T if not D.get((t, "MultiSensor", "01H_Pass2"))]; D2 = P.go(un, [(t, "RadarOnly", "01H") for t in miss])
    for k, t in enumerate(T):
        m = D.get((t, "MultiSensor", "01H_Pass2")) or D2.get((t, "RadarOnly", "01H"))
        if m: hr[k] = np.maximum(np.where(m[0]["v"] < 0, np.nan, m[0]["v"]), 0)
    dd = [t0 - dt.timedelta(hours=24 * k) for k in range(days)]; D = P.go(un, [(t, "MultiSensor", "24H_Pass2") for t in dd]); day = np.array([np.maximum(D[(t, "MultiSensor", "24H_Pass2")][0]["v"], 0) if D.get((t, "MultiSensor", "24H_Pass2")) else np.full(len(AT), np.nan) for t in dd]); P.close()
    g = gauges(now, log); used, off = [], []
    for nm, (la, lo, q) in g.items():
        d = np.hypot((LAT - la) * 111, (LON - lo) * 85); i = int(np.argmin(d))
        if d[i] > 9 or q.reindex(range(BACK)).notna().sum() < BACK - 6: continue
        v = q.reindex(range(BACK)).values; b = np.isfinite(v) & np.isfinite(hr[:, i]); a_, b_ = float(v[b].sum()), float(hr[b, i].sum())
        if b_ >= 6 and not .6 <= a_ / b_ <= 1.7:                                                  # a bucket that wind or dirt keeps empty: on Dec 24 2026 Seaside Heights had 0.8 in and Mantoloking 0.5, the radar with every gauge 1.8, all neighbours 2
            off.append([nm, AT[i][0], round(a_, 1), round(b_, 1)]); continue
        hr[:, i] = np.where(np.isfinite(v), v, hr[:, i]); used.append([nm, AT[i][0], round(float(np.nansum(v)), 1)])
    log(f"rain fallen in the last {BACK} h (mm):", dict(zip([a[0] for a in AT], np.nansum(hr, 0).round(1))), "gauges", used, *(["left out (bucket, radar with gauges):", off] if off else [])); return hr, day, dict(gauges=used, off=off)


GAUGES = {"393032074192901": ("Tuckerton", 39.509, -74.325), "393915074110901": ("Ship Bottom", 39.654, -74.186), "394540074062901": ("Barnegat Light", 39.761, -74.108), "395629074050201": ("Seaside Heights", 39.941, -74.084), "400226074031601": ("Mantoloking", 40.041, -74.054),
          "392239074252401": ("Atlantic City", 39.377, -74.423), "400642074024101": ("Manasquan", 40.112, -74.045)}


def gauges(now, log=print):
    """The rain buckets on the USGS tide stations of our shore: mm in each of the last BACK hours, by hour number."""
    import pandas as pd
    out = {}; t0 = now - dt.timedelta(hours=BACK)
    try:
        j = get("https://waterservices.usgs.gov/nwis/iv/?format=json&parameterCd=00045&siteStatus=all&sites=" + ",".join(GAUGES) + f"&startDT={t0:%Y-%m-%dT%H:%M}Z&endDT={dt.datetime.now(UTC):%Y-%m-%dT%H:%M}Z", 90, tries=3).json()
    except Exception as e: log("rain gauges not read:", repr(e)[:100]); return out                                              # noqa: BLE001 - the radar has them
    for s in j["value"]["timeSeries"]:
        k = s["sourceInfo"]["siteCode"][0]["value"]; q = [(dt.datetime.fromisoformat(v["dateTime"]).timestamp(), float(v["value"])) for v in s["values"][0]["value"]]
        if len(q) < 50 or k not in GAUGES: continue
        h = pd.Series([b * 25.4 for a, b in q if b >= 0], index=[int((a - 1 - t0.timestamp()) // H) for a, b in q if b >= 0]); out[GAUGES[k][0]] = (GAUGES[k][1], GAUGES[k][2], h.groupby(level=0).sum())
    return out


def scenarios(BL, hr, now, a, b, log=print):
    """Every member as a possible storm: measured rain up to now, its own forecast, the blend where it has none; the amounts spread as widely
    about the blend as the test says the blend can miss. Returns (inches (members, hours, places), weights, spread factor)."""
    t, B, M = BL["t"], BL["B"], BL["members"]; n = len(t); cnt = {}; mid = (a + b) // 2
    for s, m, x in M: cnt[s] = cnt.get(s, 0) + 1
    A = np.stack([np.where(np.isfinite(x), x, B) for s, m, x in M]); w = np.array([BL["W"][s][mid] / cnt[s] * (1 if np.isfinite(x[a:b]).all(1).mean() > .8 else .3) for s, m, x in M]); w /= w.sum()
    tot = A[:, a:b, 1:8].sum(1).mean(1); c = float((w * tot).sum()); sd = float(np.sqrt((w * (tot - c) ** 2).sum())); B0 = float(B[a:b, 1:8].sum(0).mean()); lead = np.clip((t[mid] - now.timestamp()) / H / 24, 0, 2.99); e = BL["st"]["sd"][int(lead)]; want = (e[0] + e[1] * B0 / 25.4) * 25.4
    k = float(np.clip(want / max(sd, 1e-6), 1, 2.5)) if B0 > 5 else 1.0; aim = np.maximum(B0 + k * (tot - c), .15 * B0) if B0 > 0 else tot; f = np.where(tot > 1, aim / np.maximum(tot, 1e-6), 1.0); A[:, a:b] *= f[:, None, None]
    A[:, :BACK] = np.nan_to_num(hr)[None]; log(f"members: {len(A)}, storm total {B0 / 25.4:.2f} in on our shore, their spread {sd / 25.4:.2f} in, the test asks for {want / 25.4:.2f}: stretched x {k:.2f}"); return A / 25.4, w, k


def _q(x, w, p): i = np.argsort(x); c = np.cumsum(np.asarray(w)[i]); return float(x[i][min(len(x) - 1, int(np.searchsorted(c, p * c[-1])))])


def whole(b, log=print):
    """The measured rain of a storm that ended at b, back to its first wet hour, also when that is longer ago than the 36 h a run looks at."""
    X, e = [], dt.datetime.fromtimestamp(b, UTC) + dt.timedelta(hours=1)
    for _ in range(3):
        y = np.nan_to_num(fallen(e, 0, log)[0]); X.insert(0, y); e -= dt.timedelta(hours=BACK)
        if y[:6, 1:8].mean(1).max() < .3: break                                                  # six dry hours: this is where it began
    x = np.concatenate(X); m = x[:, 1:8].mean(1); i = len(m)
    while i and m[max(i - 6, 0):i].max() >= .3: i -= 1                                            # back to where six dry hours came before
    w = np.flatnonzero(m[i:] >= .3); a0 = b + H - len(x) * H; k = i + int(w[0]); return x[k:], a0 + k * H


def after(res, hr, now, log=print, days=5):
    """Once a storm is over: what fell, and what each forecast had for it a day and half a day before it began. Every run is kept for this."""
    f = PATHS.cache / "rain_log.json"
    try: K = json.loads(f.read_text())
    except Exception: K = []                                                                    # noqa: BLE001
    t = now.timestamp(); s = res["storm"]; mine = dict(at=int(t), a=s["a"], b=s["b"], mid=s["mid"], lo=s["lo"], hi=s["hi"], src={e["id"]: e["tot"] for e in res["src"] if e["cover"] >= .97})
    if s["b"] > t and max(s["mid"]) >= .25: K = [k for k in K if k["at"] != mine["at"]] + [mine]
    K = [k for k in K if t - k["at"] < 40 * 86400]; f.write_text(json.dumps(K, separators=(",", ":"))); x = np.nan_to_num(hr); t0 = t - BACK * H; m = x[:, 1:8].mean(1); wet = np.flatnonzero(m >= .3); old = None
    try: old = json.loads((PATHS.web_data / "rain.json").read_text()).get("after")
    except Exception: pass                                                                       # noqa: BLE001
    if old and old.get("v") != 2: old = None                                                     # until Dec 25 2026 a storm that began more than 36 h ago lost its first hours here, and every forecast looked too wet
    if len(wet) and m[-6:].sum() < 1 and m.sum() >= 2:                                          # it has stopped
        a, b = t0 + wet[0] * H, t0 + (wet[-1] + 1) * H
        if old and abs(old["b"] - b) <= 3 * H: return old                                        # judged before, with all of its hours in sight
        if wet[0] < 3: x, a = whole(b, log); m = x[:, 1:8].mean(1)
        if m.sum() < 6: return old if old and t - old["b"] < days * 86400 else None              # under a quarter inch: no storm
        P = [k for k in K if k["at"] < a + 3 * H and k["a"] < b and k["b"] > a]; pick = lambda h: min(P, key=lambda k: abs((a - k["at"]) / H - h), default=None); R = []
        for h in (24, 12):
            k = pick(h)
            if k and abs((a - k["at"]) / H - h) < 9 and k not in [r["k"] for r in R]: R.append(dict(h=round((a - k["at"]) / H), k=k))
        if R: old = dict(v=2, a=int(a), b=int(b), fell=[round(float(v) / 25.4, 2) for v in x.sum(0)], runs=[dict(h=r["h"], mid=r["k"]["mid"], lo=r["k"]["lo"], hi=r["k"]["hi"], src=r["k"]["src"]) for r in R]); e = lambda v: round(float(np.mean([abs(p - q) for p, q in zip(v[1:8], old["fell"][1:8])])), 2); log(f"rain after the storm: fell {old['fell']} in;", [(r["h"], "ours", e(r["mid"]), {i: e(v) for i, v in r["src"].items()}) for r in old["runs"]])
    return old if old and t - old["b"] < days * 86400 else None


def build(log=print, now=None, C=None, F=None):
    """Read, blend, write web/data/rain.json. Returns what the water-level and street steps need."""
    now = (now or dt.datetime.now(UTC)).replace(minute=0, second=0, microsecond=0); st = json.loads(STATIC.read_text()); C = C if C is not None else collect(log, now); keep = PATHS.cache / "rain_runs.pkl"
    import pickle
    try: old = pickle.loads(keep.read_bytes())
    except Exception: old = {}                                                                 # noqa: BLE001
    late = [k for k in SOURCES if k not in C and k in old and now - old[k]["run"] < dt.timedelta(hours=30)]
    for k in late: C[k] = old[k]
    if len(C) < 3: raise RuntimeError("fewer than three rain forecasts could be read")
    keep.write_bytes(pickle.dumps(C)); hr, day, notes = F if F is not None else fallen(now, log=log); BL = blend(C, now, log, st); t, B = BL["t"], BL["B"].copy(); B[:BACK] = np.nan_to_num(hr); BL["B"] = B; a, b = window(t, B[:, 1:8].mean(1), now); A, w, k = scenarios(BL, hr, now, a, b, log)
    inch = lambda v: round(float(v) / 25.4, 2); shore = slice(1, 8); T = A[:, a:b].sum(1); lo, hi = ([round(_q(T[:, i], w, p), 2) for i in range(len(AT))] for p in (.1, .9)); done = B[a:max(a, min(b, BACK))].sum(0) / 25.4 if a < BACK else np.zeros(len(AT))
    pk = A[:, a:b].max(1); pi = np.argmax(A[:, a:b][:, :, 2], 1); wsum = lambda s: float(np.mean(BL["W"][s][a:b])); den = sum(wsum(s) for s in BL["src"]); L = []
    for s in SOURCES:
        if s not in BL["src"]: continue
        x = BL["src"][s][a:b]; ok = np.isfinite(x).all(1); M = [m for q, _, m in BL["members"] if q == s]; e = dict(id=s, name=SOURCES[s][0], kind=SOURCES[s][1], run=C[s]["run"].strftime("%Y-%m-%dT%H:%MZ"), tot=[inch(v) for v in np.nansum(x, 0)], share=round(100 * wsum(s) / den), tested=s in st["mse"], old=s in late)
        need = B[a:b, shore].sum(1); cov = float(need[ok].sum() / max(need.sum(), 1e-6)); e["cover"] = round(cov, 2)
        if cov < .97: e["to"] = int(t[a + int(np.flatnonzero(ok).max()) + 1]) if ok.any() else None
        if len(M) > 5: q = np.stack([np.nansum(m[a:b], 0) for m in M]) / 25.4; e["lo"], e["hi"], e["n"] = [round(float(v), 2) for v in np.quantile(q, .1, 0)], [round(float(v), 2) for v in np.quantile(q, .9, 0)], len(M)
        if s in ("hrrr", "hrrr48", "rrfs", "hrdps", "hrrrcast"): z = np.nan_to_num(x[:, 2]); e["peak"] = [inch(z.max()), int(t[a + int(z.argmax())])]
        L.append(e)
    res = dict(meta=dict(built=dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), sources=len(L), members=len(A), failed=[SOURCES[s][0] for s in SOURCES if s not in C], late=[SOURCES[s][0] for s in late], stretch=round(k, 2), lift=BL["lift"], method=" ".join(__doc__.split("Everything is in mm")[0].split())), places=[dict(n=p[0], lat=p[1], lon=p[2]) for p in AT], t0=int(t[0]), hours=len(t), back=BACK, mm=[[round(float(v), 1) for v in B[:, i]] for i in range(len(AT))],
               lo=[[round(_q(A[:, j, i], w, .1) * 25.4, 1) for j in range(len(t))] for i in (2,)], hi=[[round(_q(A[:, j, i], w, .9) * 25.4, 1) for j in range(len(t))] for i in (2,)], storm=dict(a=int(t[a]), b=int(t[min(b, len(t) - 1)]), mid=[inch(v) for v in B[a:b].sum(0)], raw=[inch(v) for v in BL["raw"][a:b].sum(0)], lo=lo, hi=hi, fallen=[round(float(v), 2) for v in done], peak=dict(mid=[round(_q(pk[:, i], w, .5), 2) for i in range(len(AT))], lo=[round(_q(pk[:, i], w, .1), 2) for i in range(len(AT))], hi=[round(_q(pk[:, i], w, .9), 2) for i in range(len(AT))], when=[int(t[a + int(_q(pi.astype(float), w, p))]) for p in (.25, .5, .75)])),
               src=L, fallen=dict(gauges=notes["gauges"], off=notes.get("off", []), days=[[inch(v) if np.isfinite(v) else None for v in d] for d in day]), test=st.get("test"))
    try: res["after"] = after(res, hr, now, log)
    except Exception as e: log("rain check skipped:", repr(e)[:160])                             # noqa: BLE001
    (PATHS.web_data / "rain.json").write_text(json.dumps(res, separators=(",", ":"))); np.savez_compressed(PATHS.cache / "rain_members.npz", t=t, A=A.astype(np.float32), w=w, day=day, B=B)
    s_ = res["storm"]; log(f"rain blend of {len(L)} forecasts for {dt.datetime.fromtimestamp(s_['a'], UTC):%a %d %H}Z to {dt.datetime.fromtimestamp(s_['b'], UTC):%a %d %H}Z: LBI {s_['mid'][2]} in ({s_['lo'][2]} to {s_['hi'][2]}), heaviest hour {s_['peak']['mid'][2]} in ({s_['peak']['lo'][2]} to {s_['peak']['hi'][2]}); NWS alone {next((q['tot'][2] for q in L if q['id'] == 'nws'), None)}"); return res


if __name__ == "__main__":
    build()
