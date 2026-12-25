"""The weather-model suite: every open forecast model for the Mid-Atlantic on two common grids.

Global models, 0.25 degrees over the eastern US and western Atlantic (GRID_G): GFS, GEFS mean, AIGFS, AIGEFS and HGEFS means (NOAA);
IFS, AIFS and the products of their two ensembles (ECMWF); ICON (DWD); GDPS and GDPS-GEML (Environment Canada); UKMO Global (Met Office).
Storm-scale models, 0.04 degrees over the Mid-Atlantic (GRID_C): HRRR, RRFS, REFS mean, HRRRCast mean, NBM (NOAA); HRDPS (Canada).

Every model is read to the last hour it publishes (checked 2026-12-23): HRRR, HRDPS, HRRRCast 48 h; REFS 60; RRFS 84; UKMO 168; ICON 180;
GDPS, GEML, HGEFS 240; NBM 264; IFS, AIFS and their ensembles 360; GFS, AIGFS, GEFS, AIGEFS 384; and once a day GEFS to 840 h (35 days).
Steps past day 10 are 12 hours apart: nothing finer can be forecast that far out.

Only the wanted fields are read: region cut-outs from NOAA's GRIB filter, byte ranges found through index files, single-field
files, or ranges inside the Met Office's netCDF files. Each field becomes one lossless grey WebP holding every time step as a
tile, one byte per grid point (ENC says how a byte turns into a value; 0 = no data). Output: web/data/mx/index.json, <model>.bin.

  python -m mab_data.suite OUT [model ...]
"""
from __future__ import annotations

import datetime as dt, io, json, math, os, re, sys, threading, time, urllib.parse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from PIL import Image
from .config import PATHS
from .net import get
from .pools import workers

UTC = dt.timezone.utc; NOM = "https://nomads.ncep.noaa.gov"; ECD = "https://storage.googleapis.com/ecmwf-open-data"; DD = "https://dd.weather.gc.ca"
DWD = "https://opendata.dwd.de/weather/nwp/v1/m/icon/p"; UKM = "https://met-office-atmospheric-model-data.s3.eu-west-2.amazonaws.com/global-deterministic-10km"


class Grid:
    def __init__(s, lon0, lat1, d, nx, ny): s.lon0, s.lat1, s.d, s.nx, s.ny = lon0, lat1, d, nx, ny; s.lon = lon0 + np.arange(nx) * d; s.lat = lat1 - np.arange(ny) * d
    box = property(lambda s: (s.lon0, float(s.lat[-1]), float(s.lon[-1]), s.lat1))
    meta = property(lambda s: dict(lon0=s.lon0, lat1=s.lat1, d=s.d, nx=s.nx, ny=s.ny))


GRID = dict(g=Grid(-95.0, 50.0, .25, 149, 105), c=Grid(-80.5, 43.5, .04, 301, 226))
# how a byte c (1..255) becomes a value: 'l': a + (c - 1) b ; 's': ((c - 1) / a)^2
ENC = dict(p=("l", 930, .5), u=("l", -63.5, .5), v=("l", -63.5, .5), g=("l", 0, .3), t=("l", -50, .4), r=("s", 25), rt=("s", 12.5), z=("l", 468, .6), w=("l", 0, .3), c=("s", 3.6), x=("l", 0, .3), j=("l", 0, .45), sn=("s", 8), h=("l", -45, .3), pr=("l", 0, .4), pg=("l", 0, .4))
UNIT = dict(p="hPa", u="m/s", v="m/s", g="m/s", t="C", r="mm", rt="mm", z="dam", w="mm", c="J/kg", x="dBZ", j="m/s", sn="mm", h="C", pr="%", pg="%")


def encode(k, a):
    e = ENC[k]; c = np.sqrt(np.maximum(a, 0)) * e[1] if e[0] == "s" else (a - e[1]) / e[2]
    o = np.clip(np.rint(np.nan_to_num(c, nan=-9)) + 1, 1, 255); o[~np.isfinite(a)] = 0
    if k == "x": o[a < 5] = 1
    return o.astype(np.uint8)


# ------------------------------------------------------------------------------------------------ downloads
def fetch(url, rng=None, timeout=120):
    """One download. Requests to NOMADS are spaced in net.py, for all programs together."""
    r = get(url, timeout, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else None, tries=3); return None if r is None else r.content


def exists(url):
    from .net import SESSION, pace
    try: pace(url); return SESSION.head(url, timeout=30, allow_redirects=True).status_code == 200
    except Exception: return False


def by_idx(url, want):
    """GRIB messages picked from a wgrib2 index: want = regular expressions on 'VAR:level:step'. Neighbours travel together."""
    b = fetch(url + ".idx")
    if b is None: return None
    L = [q.split(":") for q in b.decode().strip().splitlines()]; off = [int(q[1]) for q in L] + [None]; pick = []
    for i, q in enumerate(L):
        if any(re.match(w, ":".join(q[3:6])) for w in want):
            end = next((o for o in off[i + 1:] if o is None or o > off[i]), None); pick.append((off[i], end))
    runs, gap = [], 2_600_000 if url.startswith(NOM) else 60_000              # NOMADS counts requests, so near neighbours are read through
    for a, e in sorted(set(pick)):
        if runs and runs[-1][1] is not None and a - runs[-1][1] < gap: runs[-1][1] = e
        else: runs.append([a, e])
    return b"".join(fetch(url, (a, "" if e is None else e - 1)) or b"" for a, e in runs)


def nom_filter(ds, folder, file, var, lev, box):
    q = [("dir", folder), ("file", file)] + [(f"var_{v}", "on") for v in var] + [(f"lev_{x}", "on") for x in lev] + [("subregion", ""), ("toplat", box[3]), ("leftlon", box[0]), ("rightlon", box[2]), ("bottomlat", box[1])]
    b = fetch(f"{NOM}/cgi-bin/filter_{ds}.pl?" + urllib.parse.urlencode(q)); return b if b and b[:4] == b"GRIB" else None


# ------------------------------------------------------------------------------------------------ GRIB -> our grid (in worker processes)
_MAP = {}


def _index(ec, h, G, key):
    """Fractional row and column of every point of our grid in this message's grid, and the turn from grid to true wind."""
    g = lambda k: ec.codes_get(h, k); t = g("gridType"); LON, LAT = np.meshgrid(G.lon, G.lat); rot = None
    if t == "regular_ll":
        la1, lo1 = g("latitudeOfFirstGridPointInDegrees"), g("longitudeOfFirstGridPointInDegrees"); di, dj, nx, ny = g("iDirectionIncrementInDegrees"), g("jDirectionIncrementInDegrees"), g("Ni"), g("Nj")
        i = ((LON - lo1) % 360) / di; j = (la1 - LAT) / dj if not g("jScansPositively") else (LAT - la1) / dj; i = np.where(i > nx - 1 + 1e-3, np.where(abs(nx * di - 360) < di / 2, i, np.nan), i); return i, j, nx, ny, rot
    if t == "lambert":
        from pyproj import Proj
        P = Proj(proj="lcc", lat_1=g("Latin1InDegrees"), lat_2=g("Latin2InDegrees"), lat_0=g("LaDInDegrees"), lon_0=g("LoVInDegrees"), R=6371229 if g("shapeOfTheEarth") == 6 else 6371200)
        x0, y0 = P(g("longitudeOfFirstGridPointInDegrees"), g("latitudeOfFirstGridPointInDegrees")); x, y = P(LON, LAT); nx, ny = g("Nx"), g("Ny"); lov = (g("LoVInDegrees") + 180) % 360 - 180
        if ec.codes_get(h, "uvRelativeToGrid"): a = np.sin(np.deg2rad(g("Latin1InDegrees"))) * np.deg2rad(LON - lov); rot = (np.cos(a), np.sin(a))
        return (x - x0) / g("DxInMetres"), (y - y0) / g("DyInMetres"), nx, ny, rot
    if t == "rotated_ll":
        sp, sl, ang = np.deg2rad(g("latitudeOfSouthernPoleInDegrees")), g("longitudeOfSouthernPoleInDegrees"), g("angleOfRotationInDegrees"); a, b = np.deg2rad(LAT), np.deg2rad(LON - sl); th = np.pi / 2 + sp
        x, y, z = np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a); xr = np.cos(th) * x + np.sin(th) * z; zr = -np.sin(th) * x + np.cos(th) * z; la, lo = np.rad2deg(np.arcsin(zr)), np.rad2deg(np.arctan2(y, xr)) - ang
        la1, lo1 = g("latitudeOfFirstGridPointInDegrees"), g("longitudeOfFirstGridPointInDegrees"); di, dj = g("iDirectionIncrementInDegrees"), g("jDirectionIncrementInDegrees")
        return ((lo - lo1 + 180) % 360 - 180) / di, ((la - la1) if g("jScansPositively") else (la1 - la)) / dj, g("Ni"), g("Nj"), rot
    raise ValueError("grid " + t)


def _icon_index(G):
    """ICON's triangles: for each point of our grid the three nearest cells and their weights (kept on disk)."""
    f = PATHS.root / "cache" / f"icon_idx_{G.nx}x{G.ny}.npz"
    if f.exists(): z = np.load(f); return z["i"], z["w"]
    import eccodes as ec
    from scipy.spatial import cKDTree
    C = []
    for n in ("CLAT", "CLON"):
        u = f"{DWD}/{n}/r/"; run = sorted(re.findall(r'href="(2026[^"/]+|20[0-9]{2}-[^"/]+)/"', get(u, 60).text))[-1]; h = ec.codes_new_from_message(get(f"{u}{run}/s/PT000H00M.grib2", 120).content); C.append(ec.codes_get_values(h)); ec.codes_release(h)
    la, lo = (np.deg2rad(c) if np.abs(c).max() > 3.2 else c for c in C); w = (np.rad2deg(la) > 20) & (np.rad2deg(la) < 54) & (((np.rad2deg(lo) + 180) % 360 - 180) > -99) & (((np.rad2deg(lo) + 180) % 360 - 180) < -54); k = np.flatnonzero(w)
    xyz = lambda a, b: np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1); LON, LAT = np.meshgrid(np.deg2rad(G.lon), np.deg2rad(G.lat)); d, i = cKDTree(xyz(la[k], lo[k])).query(xyz(LAT.ravel(), LON.ravel()), 3)
    q = 1 / np.maximum(d, 1e-6) ** 2; q /= q.sum(1, keepdims=True); f.parent.mkdir(parents=True, exist_ok=True); np.savez(f, i=k[i].astype(np.int32), w=q.astype(np.float32)); return k[i], q


def read(b, gk):
    """Every message of a GRIB blob on our grid: [(id, step range, array)]. id = shortName@level, winds turned to true north."""
    import eccodes as ec
    G = GRID[gk]; out, p, rots = [], 0, {}
    with io.BytesIO(b) as f:
        raw = f.read()
    while True:
        p = raw.find(b"GRIB", p)
        if p < 0 or p + 16 > len(raw): break
        n = int.from_bytes(raw[p + 8:p + 16], "big"); m = raw[p:p + n]; p += max(n, 4)
        if len(m) < n or m[-4:] != b"7777": continue
        h = ec.codes_new_from_message(m); g = lambda k, d=None: ec.codes_get(h, k) if ec.codes_is_defined(h, k) else d
        try:
            t = g("gridType"); a = ec.codes_get_values(h); mv = g("missingValue", 9999); nm = f"{g('shortName')}@{g('level')}"; step = str(g("stepRange"))
            if g("shortName") == "unknown": nm = f"p{g('discipline')}.{g('parameterCategory')}.{g('parameterNumber')}@{g('level')}"
            pdt = g("productDefinitionTemplateNumber"); nm = "prob:" + nm if pdt in (5, 6, 9, 10) else "spread:" + nm if pdt in (2, 12) and g("derivedForecast") in (2, 3, 4) else nm        # chances, percentiles and spreads are never mistaken for the forecast
            if g("bitmapPresent"): a = np.where(a == mv, np.nan, a)
            if t == "unstructured_grid":
                i, w = _MAP.get(("icon", gk)) or _MAP.setdefault(("icon", gk), _icon_index(G)); v = (a[i] * w).sum(1).reshape(G.ny, G.nx)
            else:
                key = (gk, t, g("Ni") or g("Nx"), g("Nj") or g("Ny"), g("latitudeOfFirstGridPointInDegrees"), g("longitudeOfFirstGridPointInDegrees"), g("uvRelativeToGrid", 0))
                if key not in _MAP: _MAP[key] = _index(ec, h, G, key)
                I, J, nx, ny, rot = _MAP[key]; A = a.reshape(ny, nx); i0, j0 = np.floor(I), np.floor(J); fi, fj = (I - i0).astype(np.float32), (J - j0).astype(np.float32); bad = ~(np.isfinite(I) & (I >= -.51) & (J >= -.51) & (I <= nx - .49) & (J <= ny - .49))
                wrap = t == "regular_ll" and abs(nx * g("iDirectionIncrementInDegrees") - 360) < .5; c = lambda q, k: np.clip(np.nan_to_num(q), 0, k - 1).astype(np.int64); i1 = c(np.mod(i0 + 1, nx) if wrap else i0 + 1, nx); i0, j1, j0 = c(i0, nx), c(j0 + 1, ny), c(j0, ny)
                v = (A[j0, i0] * (1 - fi) + A[j0, i1] * fi) * (1 - fj) + (A[j1, i0] * (1 - fi) + A[j1, i1] * fi) * fj; v[bad] = np.nan
                if rot is not None and nm.split("@")[0] in ("10u", "10v", "u", "v"): rots[(nm, step)] = (len(out), rot)
            out.append((nm, step, v.astype(np.float32)))
        finally: ec.codes_release(h)
    for (nm, st), (k, (co, si)) in list(rots.items()):               # grid-relative wind pairs
        if nm.startswith(("10u", "u")):
            q = rots.get((nm.replace("u", "v", 1) if nm.startswith("u") else nm.replace("10u", "10v"), st))
            if q: u, v = out[k][2], out[q[0]][2]; out[k] = (nm, st, co * u + si * v); out[q[0]] = (out[q[0]][0], st, -si * u + co * v)
    return out


def uk_read(job):
    """One Met Office field over our region, by byte ranges."""
    import netCDF4
    url, gk = job; G = GRID[gk]
    for k in range(3):
        try:
            d = netCDF4.Dataset(url + "#mode=bytes"); la, lo = d["latitude"][:].data, d["longitude"][:].data; j = np.flatnonzero((la > G.lat[-1] - .3) & (la < G.lat1 + .3)); i = np.flatnonzero((lo > G.lon0 - .3) & (lo < G.lon[-1] + .3))
            v = next(x for n, x in d.variables.items() if x.ndim >= 2 and n not in ("latitude_bnds", "longitude_bnds", "time_bnds", "forecast_period_bnds")); a = np.ma.filled(v[..., j[0]:j[-1] + 1, i[0]:i[-1] + 1].astype(np.float32), np.nan).reshape(len(j), len(i)); d.close()
            from scipy.ndimage import map_coordinates
            J = (G.lat - la[j[0]]) / (la[j[1]] - la[j[0]]); I = (G.lon - lo[i[0]]) / (lo[i[1]] - lo[i[0]]); return map_coordinates(a, np.meshgrid(J, I, indexing="ij"), order=1, mode="nearest")
        except OSError as e:
            if k == 2: raise
            time.sleep(2 + 2 * k)


# ------------------------------------------------------------------------------------------------ one function per family: frames[step hours] = {field: array}
class Job:
    """What the model functions share: the pools and the log."""
    def __init__(s, log): s.cpu = workers(max(1, os.cpu_count() or 2)); s.net = ThreadPoolExecutor(14); s.log = log

    def steps(s, fn, steps, gk):
        """fn(step) -> GRIB bytes, downloaded side by side and decoded on every core. Returns {step: [(id, range, array)]}."""
        out, F = {}, {s.net.submit(fn, h): h for h in steps}
        for f in as_completed(F):
            b = f.result()
            if b: out[F[f]] = s.cpu.submit(read, b, gk)
        return {h: f.result() for h, f in sorted(out.items())}


def newest(check, cycles=(0, 6, 12, 18), back=36, now=None):
    now = now or dt.datetime.now(UTC); t = now.replace(minute=0, second=0, microsecond=0)
    for k in range(back):
        r = t - dt.timedelta(hours=k)
        if r.hour in cycles and check(r): return r
    raise RuntimeError("no complete run in the last %d h" % back)


def pull(L, *names, rng=None):
    for n in names:
        for i, r, a in L:
            if (i == n or i.split("@")[0] == n) and (rng is None or rng(r)): return a
    return None


def rain(fr, tot):
    """Totals since the start -> amount between steps (r) and total (rt), in mm."""
    last, lh = None, None
    for h in sorted(fr):
        if tot.get(h) is None: continue
        a = np.maximum(tot[h], 0); fr[h]["rt"] = a
        if last is not None: fr[h]["r"] = np.maximum(a - last, 0)
        last = a


def buckets(fr, b, key="rt"):
    """Amounts per interval -> the same plus their running sum."""
    s = 0
    for h in sorted(fr):
        if b.get(h) is not None: s = s + np.maximum(b[h], 0); fr[h][key] = s; (fr[h].__setitem__("r", np.maximum(b[h], 0)) if key == "rt" else None)


def far(end): return [*range(252, end + 1, 12)]                                   # beyond day 10


G_STEPS = [*range(0, 73, 3), *range(78, 241, 6), *far(384)]


def gfs(J, now):
    run = newest(lambda r: exists(f"{NOM}/pub/data/nccf/com/gfs/prod/gfs.{r:%Y%m%d}/{r:%H}/atmos/gfs.t{r:%H}z.pgrb2.0p25.f384.idx"), now=now); box = GRID["g"].box
    R = J.steps(lambda h: nom_filter("gfs_0p25", f"/gfs.{run:%Y%m%d}/{run:%H}/atmos", f"gfs.t{run:%H}z.pgrb2.0p25.f{h:03d}", ["PRMSL", "UGRD", "VGRD", "GUST", "TMP", "APCP", "HGT", "PWAT", "CAPE", "CSNOW"],
                                          ["mean_sea_level", "10_m_above_ground", "2_m_above_ground", "surface", "500_mb", "250_mb", "850_mb", "entire_atmosphere_(considered_as_a_single_layer)"], box), G_STEPS, "g"); fr, tot, sn = {}, {}, {}
    for h, L in R.items():
        j = pull(L, "u@250"), pull(L, "v@250"); fr[h] = dict(p=pull(L, "prmsl") / 100, u=pull(L, "10u"), v=pull(L, "10v"), g=pull(L, "gust"), t=pull(L, "2t") - 273.15, z=pull(L, "gh@500") / 10, w=pull(L, "pwat"), c=pull(L, "cape@0"), j=np.hypot(*j), h=pull(L, "t@850") - 273.15)
        tot[h] = pull(L, "tp", rng=lambda r: r.startswith("0-")) if h else np.zeros_like(fr[h]["p"]); cs = pull(L, "csnow", rng=lambda r: "-" in r); sn[h] = cs if cs is not None else pull(L, "csnow")
    rain(fr, tot); buckets(fr, {h: fr[h]["r"] * np.clip(sn[h], 0, 1) * 10 for h in fr if "r" in fr[h] and sn[h] is not None}, "sn"); return run, fr


def gefs(J, now):
    """Mean of 31 GFS members: surface fields at 0.25 degrees to day 10, then everything at 0.5; 500 mb height at 0.5."""
    B = "https://noaa-gefs-pds.s3.amazonaws.com"; run = newest(lambda r: exists(f"{B}/gefs.{r:%Y%m%d}/{r:%H}/atmos/pgrb2ap5/geavg.t{r:%H}z.pgrb2a.0p50.f384.idx"), now=now); d = f"{run:%Y%m%d}/{run:%H}/atmos"
    A = lambda h, w: by_idx(f"{B}/gefs.{d}/pgrb2ap5/geavg.t{run:%H}z.pgrb2a.0p50.f{h:03d}", w)
    def one(h):
        if h > 240: return (A(h, [r"PRMSL:", r"[UV]GRD:10 m above", r"TMP:2 m above", r"APCP:surface", r"PWAT:", r"CAPE:180", r"HGT:500 mb"]) or b"") + (A(h - 6, [r"APCP:surface"]) or b"")
        a = nom_filter("gefs_atmos_0p25s", f"/gefs.{d}/pgrb2sp25", f"geavg.t{run:%H}z.pgrb2s.0p25.f{h:03d}", ["PRMSL", "UGRD", "VGRD", "GUST", "TMP", "APCP", "PWAT", "CAPE"], ["mean_sea_level", "10_m_above_ground", "2_m_above_ground", "surface", "entire_atmosphere_(considered_as_a_single_layer)"], GRID["g"].box)
        return a and a + (A(h, [r"HGT:500 mb"]) or b"")
    fr, b = {}, {}
    for h, L in J.steps(one, [*range(0, 241, 6), *far(384)], "g").items():
        z = pull(L, "gh@500"); fr[h] = dict(p=pull(L, "prmsl") / 100, u=pull(L, "10u"), v=pull(L, "10v"), g=pull(L, "gust"), t=pull(L, "2t") - 273.15, w=pull(L, "pwat"), c=pull(L, "cape@0", "cape"), z=None if z is None else z / 10); b[h] = both(L, h)
    buckets(fr, b); return run, fr


def both(L, h):
    """Rain of a step: one 6-hour amount, or two of them where the steps are 12 hours apart."""
    a = [x for i, r, x in L if i.split("@")[0] == "tp" and (h <= 240 or r in (f"{h - 6}-{h}", f"{h - 12}-{h - 6}"))]
    return None if not a or h > 240 and len(a) != 2 else a[0] if h <= 240 else a[0] + a[1]


def gefs35(J, now):
    """The one run a day that NOAA carries on to 35 days, at 0.5 degrees: a map a day, with the rain of the whole day."""
    B = "https://noaa-gefs-pds.s3.amazonaws.com"; f_ = lambda r, h: f"{B}/gefs.{r:%Y%m%d}/{r:%H}/atmos/pgrb2ap5/geavg.t{r:%H}z.pgrb2a.0p50.f{h:03d}"; run = newest(lambda r: exists(f_(r, 840) + ".idx"), cycles=(0,), back=80, now=now); fr, b = {}, {}
    def one(h):
        q = by_idx(f_(run, h), [r"PRMSL:", r"[UV]GRD:10 m above", r"TMP:2 m above", r"HGT:500 mb", r"TMP:850 mb", r"PWAT:", *([r"APCP:surface"] if h else [])])
        return q and q + b"".join(by_idx(f_(run, k), [r"APCP:surface"]) or b"" for k in range(h - 18, h, 6) if h)
    for h, L in J.steps(one, range(0, 841, 24), "g").items():
        z, t8, a = pull(L, "gh@500"), pull(L, "t@850"), [x for i, r, x in L if i.split("@")[0] == "tp"]
        fr[h] = dict(p=pull(L, "prmsl") / 100, u=pull(L, "10u"), v=pull(L, "10v"), t=None if pull(L, "2t") is None else pull(L, "2t") - 273.15, w=pull(L, "pwat"), z=None if z is None else z / 10, h=None if t8 is None else t8 - 273.15); b[h] = sum(a) if len(a) == 4 else None
    buckets(fr, b); return run, fr


def ainoaa(kind):
    """NOAA's machine-learned global models: AIGFS (one forecast), AIGEFS (mean of 31) and HGEFS (mean of 62, with the physics ensemble)."""
    ens = kind != "aigfs"; sub = "ensstat/products" if ens else "model"; m = ".avg" if ens else ""
    def f(J, now):
        base = lambda r: f"{NOM}/pub/data/nccf/com/{kind}/prod/{kind}.{r:%Y%m%d}/{r:%H}/{sub}/atmos/grib2/{kind}.t{r:%H}z"
        end = 240 if kind == "hgefs" else 384; run = newest(lambda r: exists(f"{base(r)}.sfc{m}.f{end}.grib2"), now=now); fr, b = {}, {}; B = base(run)
        one = lambda h: (fetch(f"{B}.sfc{m}.f{h:03d}.grib2") or b"") + (by_idx(f"{B}.pres{m}.f{h:03d}.grib2", [r"HGT:500 mb", *([] if ens else [r"[UV]GRD:250 mb", r"TMP:850 mb"])]) or b"") + (by_idx(f"{B}.sfc{m}.f{h - 6:03d}.grib2", [r"APCP:surface"]) or b"" if h > 240 else b"")
        for h, L in J.steps(one, [*range(0, 241, 6), *far(end)], "g").items():
            z, j, t8 = pull(L, "gh@500"), (pull(L, "u@250"), pull(L, "v@250")), pull(L, "t@850"); q = both(L, h) if h > 240 else pull(L, "tp", rng=lambda r: not r.startswith("0-") or h == 6)
            fr[h] = dict(p=pull(L, "prmsl") / 100, u=pull(L, "10u"), v=pull(L, "10v"), t=pull(L, "2t") - 273.15, z=None if z is None else z / 10, j=None if j[0] is None else np.hypot(*j), h=None if t8 is None else t8 - 273.15); b[h] = q
        buckets(fr, b); return run, fr
    return f


def ec_index(url):
    b = fetch(url)
    if b is None: return None
    L = [json.loads(q) for q in b.decode().splitlines() if q.strip()]; n = sum(q["_length"] for q in L)
    if L and max(q["_offset"] + q["_length"] for q in L) < n:                       # three indexes glued together (AIFS ensemble): each part counts from 0 again
        o = 0
        for q in L: q["_offset"] = o; o += q["_length"]
    return L


def ec_pick(url, want):
    """ECMWF open data: the messages whose (param, level, step) are wanted, by byte range."""
    L = ec_index(url + ".index")
    if L is None: return None
    s = sorted((q["_offset"], q["_length"]) for q in L if want(q)); runs = []
    for o, n in s:
        if runs and o - (runs[-1][0] + runs[-1][1]) < 40_000: runs[-1][1] = o + n - runs[-1][0]
        else: runs.append([o, n])
    return b"".join(fetch(url + ".grib2", (o, o + n - 1)) for o, n in runs)


def ecmwf(kind):
    sfc = dict(ifs=("msl", "10u", "10v", "10fg", "10fg3", "10fg6", "2t", "tp", "sf", "tcwv", "mucape"), aifs=("msl", "10u", "10v", "2t", "tp", "sf", "tcw"))[kind]; path = dict(ifs="ifs", aifs="aifs-single")[kind]
    def f(J, now):
        u = lambda r, h: f"{ECD}/{r:%Y%m%d}/{r:%H}z/{path}/0p25/oper/{r:%Y%m%d%H}0000-{h}h-oper-fc"; run = newest(lambda r: exists(u(r, 360) + ".index"), cycles=(0, 12) if kind == "ifs" else (0, 6, 12, 18), now=now); fr, tot, sn = {}, {}, {}
        want = lambda q: (q["levtype"] == "sfc" and q["param"] in sfc) or (q["levtype"] == "pl" and (q["param"], q["levelist"]) in (("gh", "500"), ("u", "250"), ("v", "250"), ("t", "850")))
        for h, L in J.steps(lambda h: ec_pick(u(run, h), want), [*range(0, 73, 3), *range(78, 241, 6), *far(360)] if kind == "ifs" else [*range(0, 241, 6), *far(360)], "g").items():
            q = pull(L, "10fg", "fg10", "10fg3", "10fg6"); c, s = pull(L, "mucape"), pull(L, "sf"); fr[h] = dict(p=pull(L, "msl") / 100, u=pull(L, "10u"), v=pull(L, "10v"), g=q, t=pull(L, "2t") - 273.15, z=pull(L, "gh@500") / 10, j=np.hypot(pull(L, "u@250"), pull(L, "v@250")), h=pull(L, "t@850") - 273.15, w=pull(L, "tcwv", "tcw"), c=c)
            k = 1000 if kind == "ifs" else 1; a = pull(L, "tp"); tot[h] = a if a is None else a * (k if np.nanmax(a) < 3 or kind == "ifs" else 1); fr[h]["sn"] = None if s is None else np.maximum(s, 0) * (1000 if kind == "ifs" else 1) * 10
            if h == 0: tot[h] = np.zeros_like(fr[h]["p"]) if tot[h] is None else tot[h]; fr[h]["g"] = None
        rain(fr, tot); return run, fr
    return f


def ens(kind):
    """ECMWF's two 51-member ensembles (physics; machine-learned) as their own products: mean pressure, height and temperature, and the chance of heavy rain and strong gusts."""
    path = dict(ifs="ifs", aifs="aifs-ens")[kind]; K = {("msl", None): "p", ("gh", "500"): "z", ("t", "850"): "h", ("2t", None): "t"}

    def f(J, now):
        u = lambda r, e: f"{ECD}/{r:%Y%m%d}/{r:%H}z/{path}/0p25/enfo/{r:%Y%m%d%H}0000-{e}h-enfo-ep"; run = newest(lambda r: exists(u(r, 360) + ".index"), cycles=(0, 12) if kind == "ifs" else (0, 6, 12, 18), now=now); fr, want = {}, []
        for part in (240, 360):
            for q in ec_index(u(run, part) + ".index"):
                k, e = q["param"], int(str(q["step"]).split("-")[-1])
                if e % 6 or e > 240 and e % 12: continue
                if q["type"] == "em" and (k, q.get("levelist")) in K: want.append((part, q, e, K[(k, q.get("levelist"))]))
                elif q["type"] == "ep" and k in ("tpg25", "10fgg15"): want.append((part, q, e, dict(tpg25="pr", **{"10fgg15": "pg"})[k]))
        F = [(J.net.submit(fetch, u(run, part) + ".grib2", (q["_offset"], q["_offset"] + q["_length"] - 1)), e, k) for part, q, e, k in want]; D = [(J.cpu.submit(read, x.result(), "g"), e, k) for x, e, k in F]
        for x, e, k in D:
            a = x.result()[0][2]; fr.setdefault(e, {})[k] = a / 100 if k == "p" else a / 10 if k == "z" else a - 273.15 if k in "ht" else a
        # 24-hour chances exist every 12 h: keep the steps that hold the mean fields and let a chance stay until the next one
        for k in ("pr", "pg"):
            S_ = [h for h in sorted(fr) if k in fr[h]]
            for h in fr:
                if k not in fr[h] and S_ and h >= S_[0]: a, b = max(q for q in S_ if q <= h), min([q for q in S_ if q >= h] or [S_[-1]]); f_ = 0 if a == b else (h - a) / (b - a); fr[h][k] = fr[a][k] * (1 - f_) + fr[b][k] * f_
        return run, {h: x for h, x in fr.items() if "p" in x}
    return f


def icon(J, now):
    V = dict(PMSL="p", U_10M="u", V_10M="v", VMAX_10M="g", T_2M="t", TOT_PREC="rt", CAPE_ML="c", TQV="w"); iso = lambda r: f"{r:%Y-%m-%dT%H}%3A00"
    run = newest(lambda r: exists(f"{DWD}/TOT_PREC/r/{iso(r)}/s/PT180H00M.grib2"), cycles=(0, 12), now=now); fr, tot = {}, {}
    def one(h):
        q = [f"{DWD}/{v}/r/{iso(run)}/s/PT{h:03d}H00M.grib2" for v in V if not (v == "VMAX_10M" and h == 0)] + [f"{DWD}/FI/lvt1/100/lv1/50000/r/{iso(run)}/s/PT{h:03d}H00M.grib2"]; return b"".join(fetch(x) or b"" for x in q)
    for h, L in J.steps(one, [*range(0, 121, 6), *range(132, 181, 12)], "g").items():
        z = pull(L, "z@500"); z = z if z is not None else pull(L, "gh@500"); w = pull(L, "TQV", "tcwv", "tciwv", "pwat"); fr[h] = dict(p=pull(L, "prmsl", "pmsl", "msl") / 100, u=pull(L, "10u"), v=pull(L, "10v"), g=pull(L, "10fg", "max_i10fg", "fg10", "gust"), t=pull(L, "2t") - 273.15, c=pull(L, "CAPE_ML", "cape_ml", "mlcape", "cape"), w=w, z=None if z is None else z / (98.0665 if np.nanmean(z) > 20000 else 10)); tot[h] = pull(L, "tp")
    rain(fr, tot); return run, fr


def eccc(kind):
    """Environment Canada: one file per field and step."""
    D = dict(gdps=("model_gdps/15km", "GDPS", "LatLon0.15", "g", [*range(0, 73, 6), *range(84, 241, 12)], 3), geml=("model_gdps-geml/25km", "GDPS-GEML", "LatLon0.25", "g", [*range(6, 241, 6)], 3), hrdps=("model_hrdps/continental/2.5km", "HRDPS", "RLatLon0.0225", "c", [*range(0, 49, 3)], 3))[kind]
    V = dict(gdps=["Pressure_MSL", "WindU_AGL-10m", "WindV_AGL-10m", "WindGust_AGL-10m", "AirTemp_AGL-2m", "Precip-Accum_Sfc", "GeopotentialHeight_IsbL-0500", "CAPE_Sfc", "Snow-Accum_Sfc"], geml=["Pressure_MSL", "WindU_AGL-10m", "WindV_AGL-10m", "AirTemp_AGL-2m", "Geopotential_IsbL-0500"],
             hrdps=["PRMSL_MSL", "WIND_AGL-10m", "WDIR_AGL-10m", "GUST_AGL-10m", "TMP_AGL-2m", "APCP_Sfc", "CAPE_Sfc", "WEASN_Sfc"])[kind]
    path, tag, grid, gk, steps, _ = D; url = lambda r, h, v: f"{DD}/{r:%Y%m%d}/WXO-DD/{path}/{r:%H}/{h:03d}/{r:%Y%m%dT%H}Z_MSC_{tag}_{v}_{grid}_PT{h:03d}H.grib2"

    def f(J, now):
        run = newest(lambda r: exists(url(r, steps[-1], V[0])), cycles=(0, 12) if kind != "hrdps" else (0, 6, 12, 18), now=now); fr, tot = {}, {}
        F = {(h, v): J.net.submit(fetch, url(run, h, v)) for h in steps for v in V if h or not v.startswith(("Precip", "Snow", "APCP", "WEASN", "WindGust", "GUST"))}; D_ = {k: J.cpu.submit(read, x.result(), gk) for k, x in F.items() if x.result()}
        for h in steps:
            g = lambda v: D_[(h, v)].result()[0][2] if (h, v) in D_ else None; q = fr[h] = {}
            if kind == "hrdps":
                s, d = g(V[1]), g(V[2]); q.update(p=g(V[0]) / 100, u=-s * np.sin(np.deg2rad(d)), v=-s * np.cos(np.deg2rad(d)), g=g(V[3]), t=g(V[4]) - 273.15, c=g(V[6]), sn=None if g(V[7]) is None else g(V[7]) * 10); tot[h] = g(V[5]) if h else np.zeros_like(q["p"])
            elif kind == "gdps": q.update(p=g(V[0]) / 100, u=g(V[1]), v=g(V[2]), g=g(V[3]), t=g(V[4]) - 273.15, z=g(V[6]) / 10, c=g(V[7]), sn=None if g(V[8]) is None else g(V[8]) * 10); tot[h] = g(V[5]) if h else np.zeros_like(q["p"])
            else: q.update(p=g(V[0]) / 100, u=g(V[1]), v=g(V[2]), t=g(V[3]) - 273.15, z=g(V[4]) / 98.0665)
        rain(fr, tot); return run, fr
    return f


def ukmo(J, now):
    """Met Office global model, read by byte ranges inside each netCDF file."""
    u = lambda r, h, n: f"{UKM}/{r:%Y%m%dT%H%MZ}/{r + dt.timedelta(hours=h):%Y%m%dT%H%MZ}-PT{h:04d}H00M-{n}.nc"; run = newest(lambda r: exists(u(r, 168, "pressure_at_mean_sea_level")), cycles=(0, 12), now=now); S_ = [*range(0, 73, 6), *range(84, 169, 12)]
    V = dict(p="pressure_at_mean_sea_level", s="wind_speed_at_10m", d="wind_direction_at_10m", g="wind_gust_at_10m", t="temperature_at_screen_level"); jobs = [(h, k, u(run, h, n)) for h in S_ for k, n in V.items()]
    for h in range(1, 169):
        n = 1 if h <= 54 else 3 if h <= 144 else 6
        if h % n == 0: jobs.append((h, "r", u(run, h, f"precipitation_accumulation-PT{n:02d}H")))
    with ProcessPoolExecutor(12) as ex: R = {(h, k): f for (h, k, _), f in zip(jobs, [ex.submit(uk_read, (x, "g")) for _, _, x in jobs])}; R = {k: f.result() for k, f in R.items()}
    fr, tot, acc = {}, {}, 0
    for h in range(0, 169):
        if (h, "r") in R: a = R[(h, "r")]; acc = acc + np.nan_to_num(a) * (1000 if np.nanmax(a) < 2 else 1)
        if h in S_: s, d = R[(h, "s")], np.deg2rad(R[(h, "d")]); fr[h] = dict(p=R[(h, "p")] / 100, u=-s * np.sin(d), v=-s * np.cos(d), g=R[(h, "g")], t=R[(h, "t")] - 273.15); tot[h] = acc if h else np.zeros_like(s)
    rain(fr, tot); return run, fr


def cam(L, h, snow="asnow"):
    q = dict(p=pull(L, "mslma", "mslet", "prmsl"), u=pull(L, "10u"), v=pull(L, "10v"), g=pull(L, "gust@0", "gust"), t=pull(L, "2t"), x=pull(L, "refc", "p0.16.5@0"), c=pull(L, "cape@0"), w=pull(L, "pwat")); q["p"] = None if q["p"] is None else q["p"] / 100; q["t"] = q["t"] - 273.15
    s = pull(L, "asnow", "p0.1.29@0", rng=lambda r: r.startswith("0-")); q["sn"] = None if s is None else s * 1000; return q, pull(L, "tp", rng=lambda r: r.startswith("0-")) if h else np.zeros_like(q["t"])


def hrrr(J, now):
    f_ = lambda r, h: f"{NOM}/pub/data/nccf/com/hrrr/prod/hrrr.{r:%Y%m%d}/conus/hrrr.t{r:%H}z.wrfsfcf{h:02d}.grib2"; run = newest(lambda r: exists(f_(r, 48) + ".idx"), now=now); fr, tot = {}, {}
    for h, L in J.steps(lambda h: nom_filter("hrrr_2d", f"/hrrr.{run:%Y%m%d}/conus", f"hrrr.t{run:%H}z.wrfsfcf{h:02d}.grib2", ["MSLMA", "UGRD", "VGRD", "GUST", "TMP", "APCP", "REFC", "PWAT", "CAPE", "ASNOW"],
                                             ["mean_sea_level", "10_m_above_ground", "2_m_above_ground", "surface", "entire_atmosphere", "entire_atmosphere_(considered_as_a_single_layer)"], GRID["c"].box), range(0, 49), "c").items(): fr[h], tot[h] = cam(L, h)
    rain(fr, tot); return run, fr


CAMW = [r"REFC:", r"GUST:surface", r"MSL(ET|MA):", r"TMP:2 m", r"[UV]GRD:10 m", r"APCP:surface:0-", r"ASNOW:surface:0-", r"CAPE:surface", r"PWAT:"]


def rrfs(J, now):
    f_ = lambda r, h: f"{NOM}/pub/data/nccf/com/rrfs/prod/rrfs.{r:%Y%m%d}/{r:%H}/rrfs.t{r:%H}z.2dfld.3km.f{h:03d}.conus.grib2"; run = newest(lambda r: exists(f_(r, 84) + ".idx"), now=now); fr, tot = {}, {}
    for h, L in J.steps(lambda h: by_idx(f_(run, h), CAMW), [*range(0, 25), *range(27, 85, 3)], "c").items(): fr[h], tot[h] = cam(L, h)
    rain(fr, tot); return run, fr


def hrrrcast(J, now):
    f_ = lambda r, h: f"https://noaa-gsl-experimental-pds.s3.amazonaws.com/HRRRCast/{r:%Y%m%d}/{r:%H}/hrrrcast.avg.t{r:%H}z.pgrb2.f{h:02d}"; run = newest(lambda r: exists(f_(r, 48) + ".idx"), cycles=range(24), now=now); fr, tot = {}, {}
    for h, L in J.steps(lambda h: by_idx(f_(run, h), CAMW), range(0, 49, 3), "c").items(): fr[h], tot[h] = cam(L, h)
    rain(fr, tot); return run, fr


def refs(J, now):
    """Mean of the RRFS ensemble."""
    f_ = lambda r, h, k: f"{NOM}/pub/data/nccf/com/refs/prod/refs.{r:%Y%m%d}/{r:%H}/ensprod/refs.t{r:%H}z.{k}.f{h:02d}.conus.grib2"; run = newest(lambda r: exists(f_(r, 60, "mean")), now=now); fr, b = {}, {}
    for h, L in J.steps(lambda h: (by_idx(f_(run, h, "mean"), [r"REFC:", r"GUST:surface", r"MSL|PRMSL", r"TMP:2 m", r"[UV]GRD:10 m", r"WIND:10 m", r"CAPE:surface", r"PWAT:"]) or b"") + (by_idx(f_(run, h, "lpmm"), [rf"APCP:surface:{h - 3}-{h} "]) or b""), range(3, 61, 3), "c").items():
        q, _ = cam(L, h) if pull(L, "2t") is not None else ({}, None); fr[h] = q; b[h] = pull(L, "tp")
    buckets(fr, b); return run, fr


def nbm(J, now):
    """National Blend of Models: the National Weather Service's own mix of all of them."""
    B = "https://noaa-nbm-grib2-pds.s3.amazonaws.com"; run = newest(lambda r: exists(f"{B}/blend.{r:%Y%m%d}/{r:%H}/core/blend.t{r:%H}z.core.f264.co.grib2.idx"), now=now); fr, b, s = {}, {}, {}
    S_ = [*range(1, 37), *range(42, 265, 6)]
    one = lambda h: nom_filter("blend", f"/blend.{run:%Y%m%d}/{run:%H}/core", f"blend.t{run:%H}z.core.f{h:03d}.co.grib2", ["WIND", "WDIR", "GUST", "TMP", "APCP", "CAPE", "ASNOW", "PWAT"], ["10_m_above_ground", "2_m_above_ground", "surface", "entire_atmosphere_(considered_as_a_single_layer)"], GRID["c"].box)
    prev = 0
    for h, L in J.steps(one, S_, "c").items():
        n = 1 if h <= 36 else 6; sp, d = pull(L, "10si", "ws", "10ws", "wind"), pull(L, "10wdir", "wdir"); rg = lambda r: r == f"{h - n}-{h}"
        if sp is None or d is None: continue
        d = np.deg2rad(d); fr[h] = dict(u=-sp * np.sin(d), v=-sp * np.cos(d), g=pull(L, "10fg", "gust", "i10fg"), t=pull(L, "2t") - 273.15, c=pull(L, "cape@0", "cape"), w=pull(L, "pwat")); b[h] = pull(L, "tp", rng=rg); q = pull(L, "asnow", "p0.1.29@0", rng=rg); s[h] = None if q is None else q * 1000
    for h in range(3, 37, 3):                                              # every third hour of the first 36: HRRR and RRFS show each hour, and the app needed the room (24 Dec 2026)
        for q in (b, s): v = [q.get(i) for i in (h - 2, h - 1, h)]; q[h] = None if any(x is None for x in v) else sum(v)
    fr = {h: f for h, f in fr.items() if h > 36 or h % 3 == 0}; buckets(fr, b); buckets(fr, s, "sn"); return run, fr


MODELS = [  # id, name, short, who, resolution, grid, function, kind, link, credit
    ("hrrr", "HRRR", "HRRR", "NOAA", "3 km, hourly", "c", hrrr, "phys", "https://rapidrefresh.noaa.gov/hrrr/", ""),
    ("rrfs", "RRFS", "RRFS", "NOAA", "3 km", "c", rrfs, "phys", "https://rapidrefresh.noaa.gov/rrfs/", ""),
    ("refs", "REFS mean", "REFS", "NOAA", "3 km ensemble", "c", refs, "ens", "https://rapidrefresh.noaa.gov/rrfs/", ""),
    ("hrdps", "HRDPS", "HRDPS", "Environment Canada", "2.5 km", "c", eccc("hrdps"), "phys", "https://eccc-msc.github.io/open-data/msc-data/nwp_hrdps/readme_hrdps_en/", "Data source: Environment and Climate Change Canada"),
    ("hrrrcast", "HRRRCast mean", "HRRRCast", "NOAA GSL, experimental", "3 km AI ensemble", "c", hrrrcast, "ai", "https://gsl.noaa.gov/", "Experimental NOAA GSL product"),
    ("nbm", "NBM", "NBM", "NOAA NWS", "2.5 km blend", "c", nbm, "ens", "https://vlab.noaa.gov/web/mdl/nbm", ""),
    ("gfs", "GFS", "GFS", "NOAA", "13 km, read at 25 km", "g", gfs, "phys", "https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/gfs.php", ""),
    ("ifs", "ECMWF IFS", "ECMWF", "ECMWF", "9 km, read at 25 km", "g", ecmwf("ifs"), "phys", "https://www.ecmwf.int/en/forecasts/datasets/open-data", "Contains modified ECMWF open data, CC BY 4.0"),
    ("aifs", "ECMWF AIFS", "AIFS", "ECMWF", "25 km AI", "g", ecmwf("aifs"), "ai", "https://www.ecmwf.int/en/forecasts/datasets/open-data", "Contains modified ECMWF open data, CC BY 4.0"),
    ("aigfs", "AIGFS", "AIGFS", "NOAA", "25 km AI", "g", ainoaa("aigfs"), "ai", "https://www.emc.ncep.noaa.gov/", ""),
    ("icon", "ICON", "ICON", "DWD, Germany", "13 km, read at 25 km", "g", icon, "phys", "https://www.dwd.de/EN/ourservices/nwp_forecast_data/nwp_forecast_data.html", "Source: Deutscher Wetterdienst, regridded"),
    ("ukmo", "UKMO Global", "UKMO", "Met Office, UK", "10 km, read at 25 km", "g", ukmo, "phys", "https://registry.opendata.aws/met-office-global-deterministic/", "British Crown copyright, the Met Office, CC BY-SA 4.0; maps made from it carry the same licence"),
    ("gdps", "GDPS", "GDPS", "Environment Canada", "15 km, read at 25 km", "g", eccc("gdps"), "phys", "https://eccc-msc.github.io/open-data/msc-data/nwp_gdps/readme_gdps_en/", "Data source: Environment and Climate Change Canada"),
    ("geml", "GDPS-GEML", "GEML", "Environment Canada", "25 km AI", "g", eccc("geml"), "ai", "https://eccc-msc.github.io/open-data/", "Data source: Environment and Climate Change Canada"),
    ("gefs", "GEFS mean", "GEFS", "NOAA", "31 members", "g", gefs, "ens", "https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/gefs.php", ""),
    ("gefs35", "GEFS, 35 days", "35-day", "NOAA", "31 members, one map a day", "g", gefs35, "ens", "https://www.emc.ncep.noaa.gov/emc/pages/numerical_forecast_systems/gefs.php", ""),
    ("ens", "ECMWF ensemble", "ENS", "ECMWF", "51 members", "g", ens("ifs"), "ens", "https://www.ecmwf.int/en/forecasts/datasets/open-data", "Contains modified ECMWF open data, CC BY 4.0"),
    ("aifsens", "AIFS ensemble", "AIFS ENS", "ECMWF", "51 AI members", "g", ens("aifs"), "ens", "https://www.ecmwf.int/en/forecasts/datasets/open-data", "Contains modified ECMWF open data, CC BY 4.0"),
    ("aigefs", "AIGEFS mean", "AIGEFS", "NOAA", "31 AI members", "g", ainoaa("aigefs"), "ens", "https://www.emc.ncep.noaa.gov/", ""),
    ("hgefs", "HGEFS mean", "HGEFS", "NOAA", "62 members, AI + physics", "g", ainoaa("hgefs"), "ens", "https://www.emc.ncep.noaa.gov/", "")]


def sheet(k, frames, G, sub=1):
    """All steps of one field as tiles of one picture. sub > 1: smoothed and thinned to every sub-th point."""
    if sub > 1:
        from scipy.ndimage import gaussian_filter
        frames = [None if f is None else gaussian_filter(f, .9 * sub, mode="nearest")[::sub, ::sub] for f in frames]; G = Grid(G.lon0, G.lat1, G.d * sub, (G.nx - 1) // sub + 1, (G.ny - 1) // sub + 1)
    n = len(frames); cols = max(1, min(n, round(math.sqrt(n * G.ny / G.nx)))); rows = -(-n // cols); a = np.zeros((rows * G.ny, cols * G.nx), np.uint8)
    for i, f in enumerate(frames):
        if f is not None: y, x = divmod(i, cols); a[y * G.ny:(y + 1) * G.ny, x * G.nx:(x + 1) * G.nx] = encode(k, f)
    q = io.BytesIO(); Image.fromarray(a, "L").save(q, "WEBP", lossless=True, quality=60, method=4, exact=True); return q.getvalue(), cols


def save(out, m, run, fr, ex):
    """<id>.bin and the model's entry for index.json."""
    mid, name, short, by, res, gk, _, kind, url, credit = m; G = GRID[gk]; S_ = sorted(fr); K = [k for k in ENC if any(fr[h].get(k) is not None for h in S_)]; b, F = bytearray(), {}; tot = "r" in K and "rt" in K; K = [k for k in K if not (tot and k == "rt")]          # the running total of rain is not kept: the app adds up the steps (5 MB less; within one code of the model's own total)
    sub = {k: 5 if gk == "c" and k == "p" else 1 for k in K}                     # pressure of a storm-scale model: smoothed over ~25 km, every fifth point, so its lines come out clean
    for k, f in [(k, ex.submit(sheet, k, [fr[h].get(k) for h in S_], G, sub[k])) for k in K]:
        w, cols = f.result(); F[k] = dict(o=len(b), n=len(w), cols=cols, **({"sub": sub[k]} if sub[k] > 1 else {})); miss = [i for i, h in enumerate(S_) if fr[h].get(k) is None]; F[k].update({"miss": miss} if miss else {}); b += w
    if tot: miss = [i for i, h in enumerate(S_) if fr[h].get("rt") is None]; F["rt"] = dict(sum="r", cols=F["r"]["cols"], **({"miss": miss} if miss else {}))
    (out / f"{mid}.bin").write_bytes(bytes(b)); return dict(id=mid, name=name, short=short, by=by, res=res, kind=kind, grid=gk, run=int(run.timestamp()), steps=S_, fields=F, url=url, credit=credit)


def check(mid, fr):
    """Numbers that cannot be right mean a file changed its units or layout: better no map than a wrong one."""
    lim = dict(p=(920, 1070), t=(-55, 55), u=(-75, 75), v=(-75, 75), g=(-.1, 95), z=(455, 612), r=(-.1, 700), rt=(-.1, 1500), w=(-.1, 95), j=(-.1, 125), pr=(-.1, 100.1), pg=(-.1, 100.1), h=(-60, 45), x=(-60, 90), c=(-9, 12000), sn=(-.1, 6000))
    for h, f in fr.items():
        for k, a in list(f.items()):
            if a is None: continue
            if k == "c": a = f[k] = np.maximum(np.nan_to_num(a), 0)                 # no storm fuel is written as "no data" by some models
            lo, hi = np.nanmin(a), np.nanmax(a)
            if not (lo >= lim[k][0] and hi <= lim[k][1]): raise ValueError(f"{mid}: {k} at +{h} h runs {lo:.1f} to {hi:.1f}")
    if len(fr) < 5: raise ValueError(f"{mid}: only {len(fr)} steps")


def build(out, only=None, now=None, log=print):
    """All models. One that fails keeps its last good run (named with its age in the app), and never stops the others."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True); old = {}
    try: old = {m["id"]: m for m in json.loads((out / "index.json").read_text())["models"]}
    except Exception: pass
    J = Job(log); got, bad = dict(old), []
    def one(m):
        t0 = time.time(); run, fr = m[6](J, now); check(m[0], fr); e = save(out, m, run, fr, J.cpu); log(f"suite {m[0]}: run {run:%d %H}Z, {len(e['steps'])} steps to +{e['steps'][-1]} h, {' '.join(e['fields'])}, {(out / (m[0] + '.bin')).stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s"); return e
    with ThreadPoolExecutor(3) as tp:                                    # three models at a time share the download and decode pools
        F = {tp.submit(one, m): m[0] for m in MODELS if not only or m[0] in only}
        for f in as_completed(F):
            try: got[F[f]] = f.result()
            except Exception as e: bad.append(F[f]); log(f"suite {F[f]} FAILED: {e!r}"[:300] + ("; keeping the last run" if F[f] in old else ""))
    J.cpu.shutdown(); J.net.shutdown(); names = [m[0] for m in MODELS]; now_ = (now or dt.datetime.now(UTC)).timestamp(); L = [got[i] for i in names if i in got and now_ - got[i]["run"] < 4 * 86400 and (out / f"{i}.bin").exists()]
    if not L: raise RuntimeError("no model could be read")
    ix = dict(built=int(now_), enc=ENC, unit=UNIT, grids={k: g.meta for k, g in GRID.items()}, models=L, failed=bad); (out / "index.json").write_text(json.dumps(ix, separators=(",", ":"))); log(f"suite: {len(L)} models, {sum((out / (m['id'] + '.bin')).stat().st_size for m in L) / 1e6:.1f} MB" + (f", not updated: {', '.join(bad)}" if bad else "")); return ix


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2:] or None)
