"""Beach survey from the air: every open lidar elevation survey of the New Jersey oceanfront, cut into the same
shore-normal line for every street, so beaches, dunes and nearshore bars can be compared survey to survey.

Surveys (NOAA Digital Coast, public domain; 1 m bare-earth or topobathy grids, NAVD88 metres, read by window from AWS):
  see SETS. Lines: the app's streets (streets()), 200 m landward to 900 m seaward of the survey shoreline,
  every 2 m, the median of five parallel lines 5 m apart (removes people, posts and single bad cells).
Measures per street and survey (measure()): dune crest and toe, mean-high-water shoreline (+0.43 m NAVD88, the app's MHW),
dry beach width (toe to MHW), foreshore slope, sand volume above MHW from the crest seaward, and the outer bar's crest,
trough and depth where the laser reached the sea floor.

  python -m mab_data.survey --profiles     read the surveys into cache/survey_profiles.npz (about 10 minutes, once)
  python -m mab_data.survey                measures and data/survey.json (every stretch)
  MAB_REGION=ac python -m mab_data.survey --profiles     the same for Longport to Brigantine
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .config import PATHS

BUCKET = "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/"
# tag, label, survey dates, folder, vrt
SETS = [
    ("2010", "Sep 2010", "USACE NCMP topobathy lidar 2010", "USACE_NJ_DEM_2010_9456", "USACE_NJ_DEM_2010_m9456_EPSG-4269.vrt"),
    ("2012", "Nov 2012", "USACE post-Sandy topobathy lidar 2012", "USACE_post-sandy_NY-NJ_2012_9012", "USACE_post-sandy_NY-NJ_2012_m9012_EPSG-4269.vrt"),
    ("2013", "Sep 2013", "USACE NCMP topobathy lidar 2013, Barnegat Bay and Seaside Heights", "USACE_BarnBaySea_NJ_DEM_2013_9354", "USACE_BarnBaySea_NJ_DEM_2013_m9354_EPSG-6318.vrt"),
    ("2014", "winter 2013-14", "NOAA NGS post-Sandy topobathy lidar 2013-14", "Post_Sandy_DEM_2014_4967", "Post_Sandy_DEM_2014_m4967_EPSG-6347.vrt"),
    ("2014e", "2014", "USACE NCMP topobathy lidar 2014, Little Egg", "USACE_Little_Egg_NJ_DEM_2014_9293", "USACE_Little_Egg_NJ_DEM_2014_m9293_EPSG-6318.vrt"),
    ("2017", "2017", "USACE NCMP topobathy lidar 2017", "USACE_East_Coast_DEM_2017_8517", None),
    ("2018", "2018", "USACE NCMP topobathy lidar 2018", "USACE_EastCoast_DEM_2018_8691", None),
    ("2020", "2020", "USACE NCMP topobathy lidar 2020", "USACE_NJ_DEM_2020_9483", "USACE_NJ_DEM_2020_m9483_EPSG-6347.vrt"),
    ("2020n", "Jan 2020", "USACE New York District topobathy lidar 2020", "USACE_NJ_NY_DEM_2020_9022", "USACE_NJ_NY_DEM_2020_m9022_EPSG-6318.vrt"),
    ("2022", "Nov 2022", "USACE-USGS topobathy lidar 2022", "USACE_NJ_NY_DEM_2022_9851", "USACE_NJ_NY_DEM_2022_m9851_EPSG-6347.vrt"),
]
X = np.arange(-200.0, 900.1, 2.0)          # metres seaward of the street's survey shoreline point
OFFS = (-10.0, -5.0, 0.0, 5.0, 10.0)       # parallel lines (m alongshore)
MHW = 0.43                                  # m NAVD88, as elsewhere in the app


def _env():
    return dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="1", GDAL_HTTP_TIMEOUT="60",
                GDAL_HTTP_CONNECTTIMEOUT="20", VSI_CACHE="TRUE", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.vrt")


def _vrt_url(folder, vrt):
    if vrt:
        return BUCKET + f"{folder}/{vrt}"
    import re
    import urllib.request
    x = urllib.request.urlopen(f"https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/?list-type=2&prefix=dem/{folder}/&delimiter=/", timeout=60).read().decode()
    ks = [k for k in re.findall(r"<Key>([^<]*)", x) if k.endswith(".vrt")]
    return ["https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/" + k for k in ks]


def _dir(region=None):
    """Where the lines of a stretch of coast are kept: the first stretch in the cache itself, a further one (surf_region.py) in its own folder."""
    from .floodmap import REGION
    r = REGION if region is None else region
    return PATHS.cache / f"surf_{r}" if r else PATHS.cache


def streets(region=None):
    """The app's streets, each anchored where the surf meets the beach: the first mean-high-water crossing coming in from the 10 m
    point, exactly the map point surf.py writes (the raw transect point sits on the bay side of the island on one street in five)."""
    from .surf import degroin
    B = json.load(open(_dir(region) / "surf_breaks.json")); PZ = degroin(np.load(_dir(region) / "surf_profiles.npy")); dx = 4.0
    for b, z in zip(B, PZ):
        m = np.isfinite(z) & (z >= 0.55); xs = float(np.argmax(m) * dx) if m.any() else float(b["d10"]); q = math.hypot(b["nE"], b["nN"]) or 1.0; lo, la = b["p10"]
        b["shore"] = [lo - xs * b["nE"] / q / (111320 * math.cos(math.radians(la))), la - xs * b["nN"] / q / 111320]
    return B


def lines(B):
    """lon, lat of every sample: [street, offset, x]."""
    lon = np.zeros((len(B), len(OFFS), len(X))); lat = np.zeros_like(lon)
    for n, b in enumerate(B):
        lo, la = b["shore"]; kx = 111320 * math.cos(math.radians(la)); e, nn = b["nE"], b["nN"]
        for j, o in enumerate(OFFS):
            lon[n, j] = lo + (e * X - nn * o) / kx; lat[n, j] = la + (nn * X + e * o) / 111320
    return lon, lat


def _bilinear(a, r, c):
    H, W = a.shape; r0 = np.floor(r).astype(int); c0 = np.floor(c).astype(int); fr, fc = r - r0, c - c0
    ok = (r0 >= 0) & (c0 >= 0) & (r0 + 1 < H) & (c0 + 1 < W)
    r0 = np.where(ok, r0, 0); c0 = np.where(ok, c0, 0)
    v = (a[r0, c0] * (1 - fc) + a[r0, c0 + 1] * fc) * (1 - fr) + (a[r0 + 1, c0] * (1 - fc) + a[r0 + 1, c0 + 1] * fc) * fr
    return np.where(ok, v, np.nan)


def read_set(url, lon, lat, group=6, threads=8, log=print):
    """Profiles [street, x] from one survey grid (NaN where it has no data)."""
    import rasterio
    from pyproj import Transformer
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    n = lon.shape[0]; out = np.full((n, lon.shape[2]), np.nan, np.float32); order = np.argsort(lat[:, 2, 100])

    def job(idx):
        with rasterio.Env(**_env()), rasterio.open(url) as ds:
            tr = Transformer.from_crs("EPSG:4326", ds.crs, always_xy=True)
            x, y = tr.transform(lon[idx].ravel(), lat[idx].ravel()); T = ~ds.transform
            c = T.a * np.asarray(x) + T.b * np.asarray(y) + T.c - 0.5; r = T.d * np.asarray(x) + T.e * np.asarray(y) + T.f - 0.5
            r0, r1, c0, c1 = int(np.floor(r.min())) - 2, int(np.ceil(r.max())) + 3, int(np.floor(c.min())) - 2, int(np.ceil(c.max())) + 3
            r0c, r1c, c0c, c1c = max(r0, 0), min(r1, ds.height), max(c0, 0), min(c1, ds.width)
            if r1c - r0c < 4 or c1c - c0c < 4:
                return idx, None
            win = Window(c0c, r0c, c1c - c0c, r1c - r0c)
            a = ds.read(1, window=win, masked=True, resampling=Resampling.bilinear).filled(np.nan).astype(np.float32)
            a[(a < -60) | (a > 60)] = np.nan
            if not np.isfinite(a).any():
                return idx, None
            v = _bilinear(a, r - r0c, c - c0c).reshape(len(idx), len(OFFS), -1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); return idx, np.nanmedian(v, 1)

    # split each group again by position so windows stay small
    groups = [order[i:i + group] for i in range(0, n, group)]
    with ThreadPoolExecutor(threads) as ex:
        for idx, v in ex.map(lambda g: _retry(job, g, log), groups):
            if v is not None:
                out[idx] = v
    return out


def _retry(f, g, log, k=3):
    for a in range(k):
        try:
            return f(g)
        except Exception as e:  # noqa: BLE001
            err = e; time.sleep(2 * (a + 1))
    log("  survey window failed:", repr(err)[:120]); return g, None


def profiles(log=print, only=None):
    B = streets(); lon, lat = lines(B); f = _dir() / "survey_profiles.npz"
    have = dict(np.load(f)) if f.exists() else {}
    for tag, when, name, folder, vrt in SETS:
        if (only and tag not in only) or (not only and tag in have):
            continue
        t0 = time.time(); urls = _vrt_url(folder, vrt); urls = [urls] if isinstance(urls, str) else urls
        Z = np.full((len(B), len(X)), np.nan, np.float32)
        for u in urls:
            z = read_set(u, lon, lat, log=log); Z = np.where(np.isfinite(Z), Z, z)
        have[tag] = Z; np.savez_compressed(f, **have)
        log(f"survey {tag}: {int((np.isfinite(Z[:, :150]).mean(1) > .3).sum())} streets with a dry beach, "
            f"{int((np.isfinite(Z[:, 200:400]).mean(1) > .3).sum())} with sea floor 200-600 m out ({time.time() - t0:.0f} s)")
    return have



# ---------- 2018 land lidar from the flood grid (USGS 3DEP, 3.7 m average): the newest full survey of the dunes ----------
def add_3dep(log=print):
    from . import floodmap as F
    B = streets(); lon, lat = lines(B); g = F.Grid(); L = np.load(F.cdir() / "ground_lidar.npz")["g"]; x, y = g.px(lon.ravel(), lat.ravel()); x -= .5; y -= .5
    r0, c0 = np.floor(y).astype(int), np.floor(x).astype(int); fr, fc = y - r0, x - c0; ok = (r0 >= 0) & (c0 >= 0) & (r0 < g.H - 1) & (c0 < g.W - 1); r0, c0 = np.where(ok, r0, 0), np.where(ok, c0, 0)
    q = [L[r0 + a, c0 + b].astype(float) for a in (0, 1) for b in (0, 1)]; bad = ~ok
    for v in q:
        bad |= v == -32768
    z = ((q[0] * (1 - fc) + q[1] * fc) * (1 - fr) + (q[2] * (1 - fc) + q[3] * fc) * fr) / 100; z[bad] = np.nan
    f = _dir() / "survey_profiles.npz"; have = dict(np.load(f)); z = z.reshape(lon.shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); m = np.nanmedian(z, 1)
    m[:, X > 60] = np.nan                                       # bare-earth lidar has no sea floor: keep the land and the upper beach
    m[m < 0.0] = np.nan; have["2018"] = m.astype(np.float32); np.savez_compressed(f, **have); log("3DEP 2018 on", int((np.isfinite(m[:, :90]).mean(1) > .5).sum()), "streets")


LABEL = {"2010": ("Sep 2010", 2010.7), "2012": ("Nov 2012", 2012.9), "2013": ("Sep 2013", 2013.7), "2014": ("early 2014", 2014.1), "2014e": ("2014", 2014.6), "2017": ("2017", 2017.6), "2018": ("2018", 2018.9), "2020": ("2020", 2020.6), "2020n": ("Jan 2020", 2020.05), "2022": ("Nov 2022", 2022.9)}


# ---------- measures ----------
def _fillgap(z, n=6):
    ok = np.isfinite(z); k = np.arange(len(z))
    if ok.sum() < 10:
        return z
    f = np.interp(k, k[ok], z[ok]); lb = np.zeros(len(z), int); run = 0
    for i in range(len(z)):
        run = 0 if ok[i] else run + 1; lb[i] = run
    long = np.zeros(len(z), bool); i = 0
    while i < len(z):
        if not ok[i]:
            j = i
            while j < len(z) and not ok[j]:
                j += 1
            if j - i > n or i == 0 or j == len(z):
                long[i:j] = True
            i = j
        else:
            i += 1
    f[long] = np.nan; return f


def measure(z):
    """Beach and dune measures of one profile (metres NAVD88 on X). None where the lidar does not cover them."""
    f = _fillgap(np.asarray(z, float)); w = np.array([1, 2, 3, 2, 1]) / 9; g = f.copy(); c = np.convolve(np.nan_to_num(f), w, "same"); n = np.convolve(np.isfinite(f).astype(float), w, "same"); g[n > .99] = c[n > .99]
    o = dict(x_mhw=None, crest=None, x_crest=None, toe=None, x_toe=None, width=None, slope=None, vol=None, bars=[])
    win = np.nonzero((X > -190) & (X < 160) & np.isfinite(g))[0]
    if len(win) < 40:
        return o
    hi = win[np.argmax(g[win])]; k = hi
    while k + 1 < len(X) and np.isfinite(g[k + 1]) and g[k + 1] >= MHW:
        k += 1
    if k + 1 < len(X) and np.isfinite(g[k + 1]):
        o["x_mhw"] = float(X[k] + 2 * (g[k] - MHW) / max(1e-6, g[k] - g[k + 1])); xs = o["x_mhw"]
    else:
        xs = float(X[k]) if g[k] < 1.6 else None                # the lidar stops on the lower beach: good enough for the dune, not for the shoreline
    if xs is None:
        return o
    # dune crest: the most seaward ridge at least 3 m high and 0.8 of the highest ground within 160 m of the water
    land = np.nonzero((X > xs - 160) & (X < xs - 8) & np.isfinite(g))[0]
    if len(land) < 8:
        return o
    top = g[land].max(); pk = [i for i in land[1:-1] if g[i] >= g[i - 1] and g[i] >= g[i + 1] and g[i] >= max(3.0, .8 * top)]
    if pk:
        i = max(pk); o["crest"], o["x_crest"] = float(np.nanmax(f[max(0, i - 2):i + 3])), float(X[i])
        j = np.nonzero((X > X[i]) & (X <= xs))[0]; lo = j[np.argmax(g[j] <= max(1.2, MHW + .5))] if (g[j] <= max(1.2, MHW + .5)).any() else j[-1]; r = np.arange(i, lo + 1)
        if len(r) > 5:
            line = g[i] + (g[lo] - g[i]) * (X[r] - X[i]) / (X[lo] - X[i]); d = line - g[r]; t = r[np.argmax(d)]
            if d.max() > .25 and 1.2 < g[t] < min(5.0, g[i] - .7):
                o["toe"], o["x_toe"] = float(g[t]), float(X[t])
    if o["x_mhw"] is not None:
        r = np.nonzero((X > xs - 40) & (X < xs + 20) & np.isfinite(g) & (g > MHW - .55) & (g < MHW + .9))[0]
        if len(r) >= 5:
            o["slope"] = float(-np.polyfit(X[r], g[r], 1)[0])
        if o["x_toe"] is not None:
            o["width"] = o["x_mhw"] - o["x_toe"]
        if o["x_crest"] is not None:
            r = np.nonzero((X >= o["x_crest"]) & (X <= xs) & np.isfinite(g))[0]; o["vol"] = float(np.sum(np.maximum(g[r] - MHW, 0)) * 2)
        # bars: humps on the sea floor with a trough at least 0.25 m deeper on the land side
        r = np.nonzero((X > xs + 24) & np.isfinite(g))[0]
        if len(r) > 60 and r[-1] - r[0] < len(r) + 12:
            h = np.convolve(g[r], np.ones(9) / 9, "same")[4:-4]; q = r[4:-4]; low = h[0]; xl = q[0]
            for m in range(1, len(q) - 1):
                if h[m] < low:
                    low = h[m]; xl = q[m]
                if h[m] >= h[m - 1] and h[m] > h[m + 1] and h[m] - low >= .25:
                    e = m
                    while e + 1 < len(q) and h[e + 1] <= h[e] + .02:
                        e += 1
                    if h[m] - h[min(e, len(q) - 1)] >= .25 or e >= len(q) - 2:
                        o["bars"].append([round(float(X[q[m]] - xs)), round(float(h[m]), 2), round(float(low), 2)]); low = h[m]
    return o


def export_web(log=print):
    """data/survey.json: measures per street and survey, and the profiles themselves (5 m steps, 1 cm, deflated)."""
    import base64
    import zlib
    P = dict(np.load(_dir("") / "survey_profiles.npz")); B = streets(""); first = len(B)
    for r in ("ac",):                                                       # the further stretches after the first, in the order surf.py lists them
        g = _dir(r) / "survey_profiles.npz"
        if not g.exists(): continue
        C = streets(r); Q = dict(np.load(g)); n0 = len(B); none = lambda n: np.full((n, len(X)), np.nan, np.float32); P = {t: np.concatenate([P.get(t, none(n0)), Q.get(t, none(len(C)))]) for t in {*P, *Q}}; B = B + C
    tags = [t for t in sorted(P, key=lambda t: LABEL[t][1]) if np.isfinite(P[t]).any()]; xs = np.arange(-150.0, 551.0, 5.0); M = {}; Z = np.full((len(tags), len(B), len(xs)), -32768, np.int16)
    for k, t in enumerate(tags):
        m = [measure(z) for z in P[t]]; M[t] = m
        for n in range(first, len(m)):                                       # further stretches: a pier or a tower on the beach line is not a dune (Steel Pier, Showboat): more than 1.8 m over the streets around it
            q = [m[j]["crest"] for j in range(max(first, n - 6), min(len(m), n + 7)) if j != n and m[j]["crest"] is not None and B[j]["town"] == B[n]["town"]]
            if m[n]["crest"] is not None and len(q) >= 4 and m[n]["crest"] > np.median(q) + 1.8: m[n] = dict(m[n], crest=None, x_crest=None, toe=None, x_toe=None, width=None, vol=None)
        for n, z in enumerate(P[t]):
            f = _fillgap(z.astype(float)); v = np.interp(xs, X, np.nan_to_num(f)); ok = np.interp(xs, X, np.isfinite(f).astype(float)) > .99; Z[k, n, ok] = np.round(v[ok] * 100)
        c = lambda key: [q[key] for q in m if q[key] is not None]
        log(f"{LABEL[t][0]}: crest on {len(c('crest'))} streets (median {np.median(c('crest')) if c('crest') else float('nan'):.1f} m), toe {len(c('toe'))} ({np.median(c('toe')) if c('toe') else float('nan'):.1f} m), width {len(c('width'))} ({np.median(c('width')) if c('width') else float('nan'):.0f} m), slope {len(c('slope'))} ({np.median(c('slope')) if c('slope') else float('nan'):.3f}), bars on {sum(bool(q['bars']) for q in m)}")
    rnd = lambda v, d: None if v is None else round(v, d); F_ = (("x_mhw", 0), ("x_toe", 0), ("x_crest", 0), ("crest", 1), ("toe", 1), ("width", 0), ("slope", 3), ("vol", 0)); out = dict(meta=dict(x0=-150, dx=5, n=len(xs), mhw=MHW, surveys=[dict(tag=t, label=LABEL[t][0], t=LABEL[t][1], name=next((s[2] for s in SETS if s[0] == t and t != "2018"), "USGS 3DEP lidar 2018, land only")) for t in tags], method=" ".join(__doc__.split("  python -m")[0].split())))
    out["m"] = {f: [[rnd(M[t][n][f], d) for t in tags] for n in range(len(B))] for f, d in F_}; out["bars"] = [[M[t][n]["bars"] for t in tags] for n in range(len(B))]; out["z"] = base64.b64encode(zlib.compress(Z.tobytes(), 9)).decode()
    # the newest dune for each street: 2022, 2020, 2018, then 2017
    pick = [t for t in ("2022", "2020", "2020n", "2018", "2017", "2014", "2014e") if t in tags]; now = []
    for n in range(len(B)):
        t = next((t for t in pick if M[t][n]["crest"] is not None and M[t][n]["toe"] is not None), None) or next((t for t in pick if M[t][n]["crest"] is not None), None); sl = next((M[u][n]["slope"] for u in pick if M[u][n]["slope"] is not None), None)
        now.append(None if t is None else [tags.index(t), rnd(M[t][n]["crest"], 1), rnd(M[t][n]["toe"], 1), rnd(M[t][n]["x_toe"], 0), rnd(sl, 3)])
    out["dune"] = now; b = json.dumps(out, separators=(",", ":")); (PATHS.web_data / "survey.json").write_text(b); log(f"survey.json {len(b) / 1e6:.2f} MB; a dune on {sum(v is not None for v in now)} of {len(B)} streets"); return out, M


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--profiles", action="store_true"); a = ap.parse_args(); lg = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    if a.profiles:
        profiles(lg); add_3dep(lg)
    export_web(lg)
