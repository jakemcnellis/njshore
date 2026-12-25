"""Sea-surface temperature for the Mid-Atlantic Bight from NOAA ACSPO and JPL MUR, pulled to buoys and gliders.

Sources (free and open; credited as their data pages ask)
  - JPL MUR v4.1: daily gap-free foundation SST, 0.01 degree, from NOAA ERD's ERDDAP. PO.DAAC data policy, free of
    charge; "These data were provided by JPL under support by NASA MEaSUREs program."
  - NOAA ACSPO L3S-LEO super-collated night SST (VIIRS + AVHRR), 0.02 degree, quality level 5 only, from NOAA
    CoastWatch's ERDDAP. GHRSST free and open; "These data were provided by GHRSST and NOAA."
  - NDBC buoys (NOAA) and Rutgers COOL gliders (top 2.5 m; "may be redistributed and used without restriction").
  The RUCOOL GOES composites used before 2026-12-14 were dropped: Rutgers' pages for them state no reuse terms.

Method
  1. Background = that day's MUR (MUR lags a day or two; the newest one is carried forward).
  2. Each ACSPO night pass is compared with MUR where both see the water. Its smooth difference from MUR (Gaussian,
     OFF_KM km; or only its overall median, whichever checks better below) is removed, so a pass adds what MUR smooths
     away (fronts, eddies, the night's own change) without pulling the whole map toward one sensor's bias.
  3. Analysis: optimal interpolation in space and time (normalised convolution) of the pass anomalies within +-3 nights,
     weighted by error (ACSPO 0.35 C) and time (e-folding 1 day), in two passes: 25 km for the broad field, then 3 km for
     detail from that night's passes.
  4. Level: each day's map is pulled toward that day's buoys and gliders (optimal interpolation, 120 km, prior 0.45 C,
     measurement 0.3 C, clipped to +-1.2 C).
  5. Each cell keeps its source (0 a satellite saw it that night, 1 a satellite saw it 1-3 nights away, 3 clouds: MUR's
     analysis only) and an error estimate from the check below.
  6. Checked by leaving each buoy and glider out in turn and predicting it from the rest.
"""
from __future__ import annotations

import concurrent.futures as cf
import io
import json
import math

import numpy as np
import pandas as pd
import requests
from scipy import ndimage as ndi

from .config import PATHS
from .models import Q, write_model

GRID = dict(lon0=-76.5, lat1=42.0, dlon=0.01, dlat=0.01, nx=751, ny=701)
SIG = dict(acspo=0.35, bg=0.6, bg2=0.3)
TAU_D, WIN_D, L1_KM, L2_KM, OFF_KM = 1.0, 3, 25.0, 3.0, 60.0
INSITU = dict(L_km=120.0, sig_b=0.45, sig_o=0.3, clip=1.2)
SRC_NAMES = ["satellite that night", "satellite 1-3 nights away", "", "clouds: MUR analysis"]
MUR_HOSTS = ["https://coastwatch.pfeg.noaa.gov/erddap", "https://upwell.pfeg.noaa.gov/erddap"]   # same ERD ERDDAP data
CREDITS = ["JPL MUR SST v4.1: These data were provided by JPL under support by NASA MEaSUREs program.",
           "NOAA ACSPO L3S-LEO: These data were provided by Group for High Resolution Sea Surface Temperature (GHRSST) and the National Oceanic and Atmospheric Administration (NOAA).",
           "Buoys: NOAA National Data Buoy Center.", "Gliders: Rutgers University Center for Ocean Observing Leadership glider data team (deployments supported by NJ DEP)."]


def _dir(*p):
    d = PATHS.cache.joinpath("sst", *p); d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------------------------------------ other satellites
_SLOW: dict = {}            # timeouts per host in this run
_BAD_HOSTS: set = set()     # hosts that refused a connection during this run: not tried again until the next run


def _erddap_nc(urls, path):
    """First of `urls` (mirrors of one request) that returns a NetCDF file; cached. A host that refuses the connection is
    skipped for the rest of the run, so one unreachable server costs seconds, not minutes."""
    if path.exists() and path.stat().st_size > 2000:
        return path
    urls = [urls] if isinstance(urls, str) else urls
    for attempt in range(3):
        for url in urls:
            host = url.split("/")[2]
            if host in _BAD_HOSTS:
                continue
            try:
                r = requests.get(url, timeout=(20, 90))
                if r.status_code == 200 and r.content[:3] == b"CDF":
                    path.write_bytes(r.content); return path
                if r.status_code == 404:
                    return None
            except requests.Timeout:            # a server that accepts and then never answers: three of those and it is left alone
                _SLOW[host] = _SLOW.get(host, 0) + 1
                if _SLOW[host] >= 3:
                    _BAD_HOSTS.add(host)
            except requests.ConnectionError:
                _BAD_HOSTS.add(host)
            except requests.RequestException:
                pass
        if all(u.split("/")[2] in _BAD_HOSTS for u in urls):
            return None
        import time; time.sleep(4 + 6 * attempt)
    return None


def fetch_satellites(days, log=print):
    d = _dir("sat"); jobs = []
    for day in days:
        for ds in ["noaacwLEOACSPOSSTL3SnrtAMNight", "noaacwLEOACSPOSSTL3SnrtPMNight"]:
            for v in ["sea_surface_temperature", "quality_level"]:
                jobs.append((f"https://coastwatch.noaa.gov/erddap/griddap/{ds}.nc?{v}[({day:%Y-%m-%d}T12:00:00Z)][(42.0):1:(35.0)][(-76.5):1:(-68.5)]",
                             d / f"{ds}_{day:%Y%m%d}_{v}.nc"))
        if day > pd.Timestamp.now().normalize() - pd.Timedelta(days=1):
            continue                     # MUR is published a day or more late: don't ask for today's
        for v in ["analysed_sst", "analysis_error"]:
            jobs.append(([f"{h}/griddap/jplMURSST41.nc?{v}[({day:%Y-%m-%d}T09:00:00Z)][(35.0):1:(42.0)][(-76.5):1:(-68.5)]" for h in MUR_HOSTS],
                         d / f"mur_{day:%Y%m%d}_{v}.nc"))
    with cf.ThreadPoolExecutor(4) as ex:
        got = list(ex.map(lambda j: _erddap_nc(*j), jobs))
    log(f"satellites: {sum(g is not None for g in got)} of {len(jobs)} files")


def _read(path, var):
    import netCDF4
    with netCDF4.Dataset(path) as nc:
        v = nc.variables[var][:].astype(np.float32).filled(np.nan)[0]; la = nc.variables["latitude"][:]; lo = nc.variables["longitude"][:]
    return v, np.asarray(la), np.asarray(lo)


def regrid(v, la, lo, g=GRID):
    """Nearest-cell sampling of a regular lat/lon field onto GRID (both regular; this is exact for MUR's 0.01 degree)."""
    lats = g["lat1"] - np.arange(g["ny"]) * g["dlat"]; lons = g["lon0"] + np.arange(g["nx"]) * g["dlon"]
    ii = np.clip(np.round((lats - la[0]) / (la[1] - la[0])).astype(int), 0, len(la) - 1)
    jj = np.clip(np.round((lons - lo[0]) / (lo[1] - lo[0])).astype(int), 0, len(lo) - 1)
    out = v[np.ix_(ii, jj)]
    out[(lats < min(la[0], la[-1]) - .02) | (lats > max(la[0], la[-1]) + .02), :] = np.nan
    return out


def load_day(day):
    d = _dir("sat"); out = {}
    p = d / f"mur_{day:%Y%m%d}_analysed_sst.nc"
    if p.exists():
        v, la, lo = _read(p, "analysed_sst"); out["mur"] = regrid(v, la, lo)
        if np.nanmedian(out["mur"]) > 200:
            out["mur"] = out["mur"] - 273.15
    for k, ds in [("am", "noaacwLEOACSPOSSTL3SnrtAMNight"), ("pm", "noaacwLEOACSPOSSTL3SnrtPMNight")]:
        p = d / f"{ds}_{day:%Y%m%d}_sea_surface_temperature.nc"; q = d / f"{ds}_{day:%Y%m%d}_quality_level.nc"
        if p.exists() and q.exists():
            v, la, lo = _read(p, "sea_surface_temperature"); ql, _, _ = _read(q, "quality_level")
            v = np.where(ql >= 5, v, np.nan)
            if np.nanmedian(v) > 200:
                v = v - 273.15
            out[k] = regrid(v, la, lo)
    return out


# ------------------------------------------------------------------------------------------------------- analysis
def _gauss(a, L_km, g=GRID, lat=38.5):
    sy = L_km / (g["dlat"] * 111.2); sx = L_km / (g["dlon"] * 111.2 * math.cos(math.radians(lat)))
    return ndi.gaussian_filter(a, (sy, sx), mode="constant", truncate=3.0) * (2 * math.pi * sy * sx)


def smooth_offset(diff, L_km=OFF_KM, fallback=0.0):
    """Large-scale offset field from scattered differences (normalised convolution); fallback where none are near."""
    w = np.isfinite(diff).astype(np.float32); s = np.nan_to_num(diff)
    W, S = _gauss(w, L_km), _gauss(s * w, L_km)
    n0 = 20.0                                            # prior pseudo-count pulling toward the domain-wide offset
    return (S + n0 * fallback) / (W + n0)


def _mur(sat, day):
    """That day's MUR, else the newest earlier one (MUR lags a day or two)."""
    m = sat.get(day.normalize(), {}).get("mur")
    if m is None:
        prev = [k for k in sorted(sat) if k <= day.normalize() and sat[k].get("mur") is not None]
        m = sat[prev[-1]]["mur"] if prev else None
    return m


def analyse(sat, days, water, off_km=OFF_KM, log=print):
    """sat: {day: dict(mur, am, pm)}; days: analysis times (12Z). off_km: scale of each pass's offset from MUR that is
    removed (None: only the pass's overall median). Returns {day: dict(sst, src, err, bg)} before the in-situ pull."""
    anom = {}                      # each night pass's anomaly from its own night's MUR, offset removed (once per pass)
    for k in sorted(sat):
        mur_k = _mur(sat, k)
        for pas in ("am", "pm"):
            v = sat[k].get(pas)
            if v is None or mur_k is None:
                continue
            dk = v - mur_k; ok0 = np.isfinite(dk) & water
            if ok0.sum() < 200:
                continue
            offk = float(np.nanmedian(dk[ok0]))
            vv = v - (smooth_offset(np.where(ok0, dk, np.nan), off_km, fallback=offk) if off_km else offk)
            a = vv - mur_k; anom[(k, pas)] = (a, np.isfinite(a) & water, (k + pd.Timedelta(hours=6)).value / 864e11)
    out = {}
    for day in days:
        td = day.value / 864e11; bg = _mur(sat, day)
        if bg is None:
            continue
        Sw = np.zeros_like(bg); Ww = np.zeros_like(bg); Sw2 = np.zeros_like(bg); Ww2 = np.zeros_like(bg)
        src = np.full(bg.shape, 3, np.int8); nearest = np.full(bg.shape, np.inf, np.float32)
        for (k, pas), (a, ok, tk) in anom.items():
            dtd = abs(tk - td)
            if dtd > WIN_D + 0.5:
                continue
            w = math.exp(-dtd / TAU_D) / SIG["acspo"] ** 2
            Sw[ok] += w * a[ok]; Ww[ok] += w
            if dtd <= 0.75:
                Sw2[ok] += w * a[ok]; Ww2[ok] += w
            nearest[ok] = np.minimum(nearest[ok], dtd)
        src[nearest <= WIN_D + 0.5] = 1; src[nearest <= 0.75] = 0
        K1W, K1S = _gauss(Ww, L1_KM), _gauss(Sw, L1_KM)                # pass 1: broad field
        inc1 = K1S / (K1W + 1 / SIG["bg"] ** 2); A1 = bg + inc1
        r = np.where(Ww2 > 0, Sw2 / np.maximum(Ww2, 1e-9) - inc1, 0.0)   # pass 2: that night's detail
        K2W, K2S = _gauss(Ww2, L2_KM), _gauss(r * Ww2, L2_KM)
        A = A1 + K2S / (K2W + 1 / SIG["bg2"] ** 2)
        err = np.sqrt(1 / (1 / SIG["bg"] ** 2 + K1W / 3 + K2W))
        A[~water] = np.nan; err[~water] = np.nan
        out[day] = dict(sst=A.astype(np.float32), src=src, err=err.astype(np.float32), bg=bg.astype(np.float32))
    if out:
        d = max(out); s = out[d]["src"]
        log(f"SST {d:%Y-%m-%d}: satellite that night {float(((s == 0) & water).sum() / water.sum()):.0%}, "
            f"1-3 nights away {float(((s == 1) & water).sum() / water.sum()):.0%}, MUR only {float(((s == 3) & water).sum() / water.sum()):.0%}")
    return out


def write_viewer(res, extra=None, log=print):
    days = sorted(res); lo = math.floor(min(np.nanmin(res[d]["sst"]) for d in days)); hi = math.ceil(max(np.nanmax(res[d]["sst"]) for d in days))
    Q["sst"] = (float(lo), round((hi - lo) / 254, 5)); Q["err"] = (0.0, 0.01); Q["src"] = (0.0, 1.0)
    (PATHS.web_models / "sst").mkdir(parents=True, exist_ok=True); hist = write_hist(res)
    frames = [dict(sst=res[d]["sst"], err=res[d]["err"], src=res[d]["src"].astype(np.float32)) for d in days]
    for fr in frames:
        fr["src"][~np.isfinite(fr["sst"])] = np.nan
    meta = dict(id="sst", name="Water temp (MUR + ACSPO, buoy-matched)", org="JPL MUR + NOAA ACSPO VIIRS/AVHRR, pulled to NDBC buoys and Rutgers gliders", kind="sst",
                res="1 km daily", cycle=pd.Timestamp(days[-1]).strftime("%Y-%m-%dT%H:%MZ"), grid=GRID,
                times=[pd.Timestamp(d).strftime("%Y-%m-%dT%H:%MZ") for d in days],
                vars=[dict(key="sst", name="Sea surface temperature", units="C"), dict(key="err", name="Estimated error", units="C"),
                      dict(key="src", name="Source", units="")], sources=SRC_NAMES,
                method=" ".join(__doc__.split("Method")[1].split()), credits=CREDITS, hist=hist, **(extra or {}))
    write_model("sst", meta, frames, 1)
    log(f"SST written: {len(days)} days, {lo}-{hi} C")
    return meta


# ------------------------------------------------------------------------------------------------- checks + output
def insitu(days, log=print):
    """Daily water temperature from NDBC buoys (daily mean, 6+ readings) and Rutgers gliders (top 2.5 m, 3+ readings)."""
    import re as _re
    st = requests.get("https://www.ndbc.noaa.gov/activestations.xml", timeout=60).text
    pos = {m.group(1).upper(): (float(m.group(3)), float(m.group(2))) for m in _re.finditer(r'<station id="(\w+)" lat="([-\d.]+)" lon="([-\d.]+)"', st)}
    ids = [k for k, (lo, la) in pos.items() if _re.match(r"^4\d{4}$", k) and GRID["lon0"] < lo < GRID["lon0"] + GRID["nx"] * GRID["dlon"] and 35 < la < 42]
    rows = []
    for i in ids:
        r = requests.get(f"https://www.ndbc.noaa.gov/data/realtime2/{i}.txt", timeout=60)
        if r.status_code != 200:
            continue
        L = [l.split() for l in r.text.splitlines() if not l.startswith("#")]; hdr = r.text.splitlines()[0].lstrip("#").split()
        if not L or "WTMP" not in hdr:
            continue
        df = pd.DataFrame(L, columns=hdr[:len(L[0])]).replace("MM", np.nan)
        t = pd.to_datetime(df["YY"] + "-" + df["MM"] + "-" + df["DD"] + " " + df["hh"] + ":" + df["mm"], utc=True)
        rows.append(pd.DataFrame(dict(kind="buoy", id=i, lon=pos[i][0], lat=pos[i][1], time=t, T=pd.to_numeric(df["WTMP"], errors="coerce"))).dropna())
    try:   # Rutgers COOL gliders reporting in the window
        q = ("https://slocum-data.marine.rutgers.edu/erddap/tabledap/allDatasets.csv?datasetID,minLongitude,maxLongitude,minLatitude,maxLatitude,maxTime"
             f"&maxTime>={min(days) - pd.Timedelta(days=1):%Y-%m-%dT%H:%M:%SZ}")
        A = pd.read_csv(io.StringIO(requests.get(q, timeout=120).text), skiprows=[1])
        A = A[A.datasetID.str.contains("profile-sci") & (A.maxLongitude > -76.5) & (A.minLongitude < -69) & (A.maxLatitude > 35) & (A.minLatitude < 42)]
        for ds in A.datasetID:
            u = (f"https://slocum-data.marine.rutgers.edu/erddap/tabledap/{ds}.csv?time,latitude,longitude,depth,temperature"
                 f"&time>={min(days) - pd.Timedelta(days=1):%Y-%m-%dT%H:%M:%SZ}&depth<=2.5&depth>=0.3")
            r = requests.get(u, timeout=300)
            if r.status_code == 200:
                g = pd.read_csv(io.StringIO(r.text), skiprows=[1])
                rows.append(pd.DataFrame(dict(kind="glider", id=ds.split("-")[0], lon=g.longitude, lat=g.latitude, time=pd.to_datetime(g.time, utc=True), T=g.temperature)).dropna())
    except Exception as e:
        log("gliders skipped:", repr(e)[:120])
    R = pd.concat(rows) if rows else pd.DataFrame(columns=["kind", "id", "lon", "lat", "time", "T"])
    out = []
    for day in days:
        sub = R[(R.time >= day - pd.Timedelta(hours=12)) & (R.time < day + pd.Timedelta(hours=12))]
        for (kind, i), g in sub.groupby(["kind", "id"]):
            if len(g) >= (6 if kind == "buoy" else 3):
                out.append(dict(day=day, kind=kind, id=i, lon=g.lon.mean(), lat=g.lat.mean(), T=g["T"].mean()))
    log(f"in-situ: {sum(o['kind'] == 'buoy' for o in out)} buoy-days, {sum(o['kind'] == 'glider' for o in out)} glider-days")
    return pd.DataFrame(out)


def _cell(lon, lat, ok, g=GRID, r=3):
    i = int(round((g["lat1"] - lat) / g["dlat"])); j = int(round((lon - g["lon0"]) / g["dlon"]))
    if not (0 <= i < g["ny"] and 0 <= j < g["nx"]):
        return None
    if ok[i, j]:
        return i, j
    i0, j0 = max(0, i - r), max(0, j - r); win = ok[i0:i + r + 1, j0:j + r + 1]
    if not win.any():
        return None
    w = np.argwhere(win); k = np.argmin(((w - [i - i0, j - j0]) ** 2).sum(1))
    return i0 + w[k][0], j0 + w[k][1]


def check(res, ins, sat):
    """Each in-situ day against the map before the in-situ pull, that night's ACSPO and that day's MUR."""
    rows = []
    for r in ins.itertuples():
        A = res.get(r.day)
        if A is None:
            continue
        c = _cell(r.lon, r.lat, np.isfinite(A["sst"]))
        if c is None:
            continue
        i, j = c; dn = r.day.normalize()
        sv = [v[i, j] for v in (sat.get(dn, {}).get(k) for k in ("am", "pm")) if v is not None and np.isfinite(v[i, j])]
        m = _mur(sat, r.day)
        rows.append(dict(day=r.day, kind=r.kind, id=r.id, obs=r.T, fused=float(A["sst"][i, j]), src=int(A["src"][i, j]),
                         acspo=float(np.mean(sv)) if sv else np.nan, mur=float(m[i, j]) if m is not None else np.nan))
    return pd.DataFrame(rows)


def stats(df, col):
    d = (df[col] - df["obs"]).dropna()
    return dict(n=int(len(d)), bias=round(float(d.mean()), 2) if len(d) else None, rmse=round(float(np.sqrt((d ** 2).mean())), 2) if len(d) else None)


def _dist_km(lon1, lat1, lon2, lat2):
    return np.hypot((lon1 - lon2) * 111.2 * np.cos(np.radians(38.5)), (lat1 - lat2) * 111.2)


def _oi(lo, la, rr, qlo, qla, P=INSITU):
    """Optimal-interpolation increment at query points from measured-minus-map differences rr at (lo, la)."""
    Cm = P["sig_b"] ** 2 * np.exp(-_dist_km(lo[:, None], la[:, None], lo[None], la[None]) ** 2 / (2 * P["L_km"] ** 2))
    alpha = np.linalg.solve(Cm + P["sig_o"] ** 2 * np.eye(len(rr)), rr)
    Cq = P["sig_b"] ** 2 * np.exp(-_dist_km(np.asarray(qlo)[:, None], np.asarray(qla)[:, None], lo[None], la[None]) ** 2 / (2 * P["L_km"] ** 2))
    return np.clip(Cq @ alpha, -P["clip"], P["clip"])


def _pts(A, sub):
    pts = []
    for r in sub.itertuples():
        c = _cell(r.lon, r.lat, np.isfinite(A["sst"]))
        if c is not None:
            pts.append((r.id, r.kind, r.lon, r.lat, float(r.T), float(A["sst"][c]), int(A["src"][c])))
    return pts


def insitu_correct(res, ins, P=INSITU):
    """Pull each day's map toward that day's buoys and gliders: optimal interpolation of the measured-minus-map
    differences (Gaussian covariance, 120 km; prior 0.45 C; measurement 0.3 C), clipped to +-1.2 C."""
    g = GRID; LON = g["lon0"] + np.arange(g["nx"]) * g["dlon"]; LAT = g["lat1"] - np.arange(g["ny"]) * g["dlat"]
    out = {}
    for day, A in res.items():
        pts = _pts(A, ins[ins.day == day]) if len(ins) else []
        if not pts:
            out[day] = A["sst"]; continue
        _, _, lo, la, T, m, _ = map(np.array, zip(*pts)); rr = T - m
        Cm = P["sig_b"] ** 2 * np.exp(-_dist_km(lo[:, None], la[:, None], lo[None], la[None]) ** 2 / (2 * P["L_km"] ** 2))
        alpha = np.linalg.solve(Cm + P["sig_o"] ** 2 * np.eye(len(rr)), rr)
        inc = np.zeros((g["ny"], g["nx"]), np.float32)
        for k in range(len(rr)):
            dy = (LAT - la[k]) * 111.2; dx = (LON - lo[k]) * 111.2 * math.cos(math.radians(38.5))
            inc += (P["sig_b"] ** 2 * alpha[k]) * np.exp(-(dy[:, None] ** 2 + dx[None] ** 2) / (2 * P["L_km"] ** 2)).astype(np.float32)
        out[day] = A["sst"] + np.clip(inc, -P["clip"], P["clip"])
    return out


def leave_one_out(res, ins):
    """Each buoy/glider day predicted from that day's map pulled to all the other stations (not to itself)."""
    rows = []
    for day, A in res.items():
        pts = _pts(A, ins[ins.day == day]) if len(ins) else []
        for k, (sid, kind, lo0, la0, T0, m0, s0) in enumerate(pts):
            others = [p for q, p in enumerate(pts) if q != k]
            inc = float(_oi(*(np.array(x) for x in list(zip(*others))[2:4]), np.array([p[4] - p[5] for p in others]), [lo0], [la0])[0]) if others else 0.0
            rows.append(dict(day=day, id=sid, kind=kind, obs=T0, fused=m0, corrected=m0 + inc, src=s0))
    return pd.DataFrame(rows)


def write_hist(res, step=4):
    """4 km copy of every day, one small file, for the history chart."""
    import base64, zlib
    days = sorted(res); lo, sc = Q["sst"]
    g = dict(lon0=GRID["lon0"], lat1=GRID["lat1"], dlon=GRID["dlon"] * step, dlat=GRID["dlat"] * step,
             nx=len(range(0, GRID["nx"], step)), ny=len(range(0, GRID["ny"], step)))
    raw = b""
    for d in days:
        a = res[d]["sst"][::step, ::step]; q = np.where(np.isfinite(a), np.clip(np.round((a - lo) / sc), 0, 254), 255).astype(np.uint8); raw += q.tobytes()
    (PATHS.web_models / "sst" / "hist.txt").write_text(base64.b64encode(zlib.compress(raw, 9)).decode("ascii"))
    return dict(file="sst/hist.txt", grid=g, offset=lo, scale=sc)


BAY_STATIONS = {"44069"}          # Great South Bay: a back bay the satellites do not resolve
NJ_IDS = ["44091", "44025", "44065", "44009", "44084", "ru30", "ru40", "ru43"]


def run(days_back=16, log=print):
    """The whole chain, for the daily refresh."""
    today = pd.Timestamp.now(tz="UTC").normalize()
    days_an = [today - pd.Timedelta(days=k) + pd.Timedelta(hours=12) for k in range(days_back - 1, -1, -1)]
    sat_days = pd.date_range(days_an[0].normalize() - pd.Timedelta(days=WIN_D), today, freq="D")
    fetch_satellites([d.tz_localize(None) for d in sat_days], log)
    sat = {d: load_day(d.tz_localize(None)) for d in sat_days}
    murs = [sat[d]["mur"] for d in sorted(sat) if sat[d].get("mur") is not None]
    if not murs:
        raise RuntimeError("no MUR day could be read")
    seen = sum(np.isfinite(sat[d][k]).astype(np.int16) for d in sat for k in ("am", "pm") if sat[d].get(k) is not None)
    # water the satellites resolve: seen at least twice, with holes inside open water (persistent clouds) filled; back bays
    # touch the land, so they stay out
    water = np.isfinite(murs[-1]) & ndi.binary_fill_holes(ndi.binary_dilation(np.asarray(seen) >= 2, iterations=1))
    ins = insitu(days_an, log); ins = ins[~ins.id.isin(BAY_STATIONS)].reset_index(drop=True)
    # the offset scale removed from each pass: chosen by the leave-one-out check, not assumed
    trial = {}
    for off in (OFF_KM, None):
        r_ = analyse(sat, days_an, water, off, log=lambda *a: None); lo_ = leave_one_out(r_, ins)
        trial[off] = (r_, lo_, stats(lo_, "corrected"))
        log(f"SST offset {'%d km' % off if off else 'median only'}: leave-one-out {trial[off][2]}")
    best = min(trial, key=lambda k: trial[k][2]["rmse"] if trial[k][2]["rmse"] is not None else 9e9)
    res, LO, _ = trial[best]
    newest = max((d for d in sat if any(sat[d].get(k) is not None and (np.isfinite(sat[d][k]) & water).mean() > .02 for k in ("am", "pm"))), default=None)
    extra = finish(res, ins, LO, sat, water, log)
    extra["offset_scale"] = f"{OFF_KM:.0f} km" if best else "median only"
    extra["newest_obs"] = newest.strftime("%Y-%m-%dT06:00Z") if newest is not None else None
    extra["newest_mur"] = max(d for d in sat if sat[d].get("mur") is not None).strftime("%Y-%m-%dT09:00Z")
    analyse(sat, days_an[-1:], water, best, log)        # logs the newest day's source shares
    return write_viewer(res, extra, log)


def finish(res, ins, LO, sat, water, log=print):
    """In-situ pull, error map from the leave-one-out check, and the in-situ boxes for the viewer."""
    before = check(res, ins, sat)
    full = insitu_correct(res, ins)
    rm = {k: (stats(LO[LO.src == k], "corrected")["rmse"] if (LO.src == k).sum() >= 8 else None) for k in range(4)}
    fb = {0: 0.45, 1: 0.6, 2: 0.6, 3: 0.8}
    E = {k: max(rm[k] or fb[k], 0.2) for k in range(4)}
    for d, A in res.items():
        A["sst"] = np.where(water, full[d], np.nan).astype(np.float32)
        A["err"] = np.where(water, np.choose(A["src"].clip(0, 3), [E[0], E[1], E[2], E[3]]), np.nan).astype(np.float32)
    s_all, s_b, s_g = stats(LO, "corrected"), stats(LO[LO.kind == "buoy"], "corrected"), stats(LO[LO.kind == "glider"], "corrected")
    s_mur, s_acspo = stats(before, "mur"), stats(before.dropna(subset=["acspo"]), "acspo")
    s_seen, s_cl = stats(LO[LO.src == 0], "corrected"), stats(LO[LO.src >= 1], "corrected")
    s_nj = stats(LO[LO.id.isin(NJ_IDS)], "corrected")
    f = lambda d: f"{d['rmse']:.2f} C ({d['rmse'] * 1.8:.1f} F)" if d["rmse"] is not None else "n/a"
    text = (f"against buoys and gliders it was not given, the map is off by {f(s_all)} rms; MUR alone {f(s_mur)}; "
            f"where a satellite saw the water that night {f(s_seen)}, under clouds {f(s_cl)}; off New Jersey {f(s_nj)}.")
    days = sorted(res); boxes = []
    for (kind, i), g in ins.groupby(["kind", "id"]):
        d = []
        for day in days:
            r = g[g.day == day]
            if len(r):
                r = r.iloc[0]; c = _cell(r.lon, r.lat, np.isfinite(res[day]["sst"]))
                d.append([round(float(r.lon), 4), round(float(r.lat), 4), round(float(r["T"]), 2), round(float(res[day]["sst"][c]), 2) if c else None])
            else:
                d.append(None)
        boxes.append(dict(id=i, kind=kind, d=d))
    log("SST check (leave-one-out):", s_all, "| buoys", s_b, "| gliders", s_g, "| MUR alone", s_mur, "| ACSPO alone", s_acspo, "| error by source", E)
    return dict(insitu=boxes, validation=dict(text=text, all=s_all, buoys=s_b, gliders=s_g, mur_alone=s_mur, acspo_alone=s_acspo, seen_that_night=s_seen,
                                             under_clouds=s_cl, new_jersey=s_nj, n_buoy=int((ins.kind == "buoy").sum()), n_glider=int((ins.kind == "glider").sum()),
                                             error_by_source=E))
