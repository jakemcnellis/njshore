"""The beachfront as it is: a strip along the whole oceanfront, 352 m landward to 96 m seaward of a smooth line near the water's edge, in the
beach's own coordinates (s along the beach, n seaward). Ground from the newest survey at every spot (1 m), the state's 2025 aerial photos (15 cm,
kept at 50 cm), and what stands on the beach: piers, boardwalks, groins, jetties, walkovers, walls, fences, rides.

Ground   USGS 3DEP 1 m bare-earth lidar (Ocean County March to April 2019, Atlantic County 2018), USACE NCMP topobathy lidar 2017, 2018, 2020 and
         2022, NOAA NGS topobathy lidar 2013-14: public domain. The newest that has the spot wins; metres NAVD88.
Photos   NJOGIS 2025 orthophotos (ortho.py: free for any use, credit asked, derived pictures to be labelled as such).
Things   Overture Maps (piers, boardwalks, breakwaters, footways, coasters: ODbL, OpenStreetMap contributors) and groins found in the lidar itself.

  python -m mab_data.beachfront base|ground|photo|things|pack [OUT]
"""
from __future__ import annotations

import json, math, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .config import PATHS

D = PATHS.cache / "beachfront"; N0, N1 = -352, 96; TL = 512                       # n range (m), length of a tile along the beach (m)
SEGS = [("lbi", 38, 378), ("bar", 379, 763), ("man", 764, 788), ("abs", 789, 888), ("bri", 889, 954)]   # stretches between inlets: name, first and last street (0 to 37 are shoals and marsh across Beach Haven Inlet)
KY = 110990.0
kx = lambda la: 111320.0 * np.cos(np.radians(la))


def streets(): return json.load(open(PATHS.web_data / "breaks.json"))["b"]


def base(log=print, step=4.0, smooth=220.0, over=700.0):
    """The smooth line each stretch is measured from: through the streets' surveyed water's edges, bends shorter than about half a kilometre taken out."""
    B = streets(); out = {}
    for name, a, b in SEGS:
        P = np.array([q["s"] for q in B[a:b + 1]], float); la0 = P[:, 1].mean(); lo0 = P[:, 0].mean(); k = kx(la0); X = np.c_[(P[:, 0] - lo0) * k, (P[:, 1] - la0) * KY]
        d = np.r_[0, np.cumsum(np.hypot(*np.diff(X, axis=0).T))]; ok = np.r_[True, np.diff(d) > 1]; X, d = X[ok], d[ok]
        for _ in range(2):                                                                      # a street whose point sits off the line (a pier, an inlet's shoal) does not bend it
            s = np.arange(0, d[-1], step); Y = np.c_[np.interp(s, d, X[:, 0]), np.interp(s, d, X[:, 1])]; n = int(over / step); r = 100
            t0 = (Y[0] - Y[min(r, len(Y) - 1)]); t1 = (Y[-1] - Y[max(-r, -len(Y))]); t0 /= np.hypot(*t0); t1 /= np.hypot(*t1)
            E = np.r_[Y[0] + t0 * (np.arange(3 * n, 0, -1) * step)[:, None], Y, Y[-1] + t1 * (np.arange(1, 3 * n + 1) * step)[:, None]]
            w = np.exp(-.5 * (np.arange(-int(3 * smooth / step), int(3 * smooth / step) + 1) * step / smooth) ** 2); w /= w.sum(); S = np.c_[np.convolve(E[:, 0], w, "same"), np.convolve(E[:, 1], w, "same")][2 * n:-2 * n]
            q = np.r_[0, np.cumsum(np.hypot(*np.diff(S, axis=0).T))]; g = np.arange(0, q[-1], step); L = np.c_[np.interp(g, q, S[:, 0]), np.interp(g, q, S[:, 1])]
            T = np.gradient(L, axis=0); T /= np.hypot(*T.T)[:, None]; i = np.argmin(((X[:, None] - L[None]) ** 2).sum(2), 1); off = (X - L[i]) @ np.array([[0, 0], [0, 0]]) if False else (X[:, 0] - L[i, 0]) * T[i, 1] - (X[:, 1] - L[i, 1]) * T[i, 0]
            bad = np.abs(off - np.median(off)) > 45
            if bad.any() and _ == 0: X, d = X[~bad], d[~bad]; d = np.r_[0, np.cumsum(np.hypot(*np.diff(X, axis=0).T))]
        # seaward is to the right of the walk north on this coast (streets run south to north): normal = (Ty, -Tx)
        lon, lat = lo0 + L[:, 0] / k, la0 + L[:, 1] / KY; az = np.unwrap(np.arctan2(T[:, 1], -T[:, 0]))      # compass direction of the sea, radians from north
        out[name] = dict(lon=lon, lat=lat, az=az, s=g); log(name, f"{g[-1] / 1000:.1f} km", "streets off the line (m) p5 p50 p95:", np.percentile(off, [5, 50, 95]).round(0), "left out", int(bad.sum()), "bend per 500 m at most", round(float(np.degrees(np.abs(az[125:] - az[:-125]).max())), 1), "deg, sea at", round(float(np.degrees(np.median(az))) % 360))
    D.mkdir(exist_ok=True, parents=True); np.savez(D / "base.npz", **{f"{k}_{q}": v for k, d_ in out.items() for q, v in d_.items()}, step=step); return out


class Line:
    """One stretch: from beach coordinates to the map and back."""
    def __init__(s, name):
        z = np.load(D / "base.npz"); s.name = name; s.s, s.lon, s.lat, s.az = (z[f"{name}_{q}"] for q in ("s", "lon", "lat", "az")); s.step = float(z["step"]); s.len = float(s.s[-1]); s.nt = int(s.len // TL)
    def ll(s, S, N):
        S = np.asarray(S, float); N = np.asarray(N, float); lo, la, az = (np.interp(S, s.s, v) for v in (s.lon, s.lat, s.az)); return lo + N * np.sin(az) / kx(la), la + N * np.cos(az) / KY
    def sn(s, lon, lat):
        """Beach coordinates of map points (nearest place on the line)."""
        from scipy.spatial import cKDTree
        la0 = s.lat.mean(); k = kx(la0); t = getattr(s, "t_", None) or cKDTree(np.c_[s.lon * k, s.lat * KY]); s.t_ = t; lon = np.asarray(lon, float); lat = np.asarray(lat, float); _, i = t.query(np.c_[lon.ravel() * k, lat.ravel() * KY]); i = np.clip(i, 1, len(s.s) - 2)
        dx, dy = (lon.ravel() - s.lon[i]) * kx(s.lat[i]), (lat.ravel() - s.lat[i]) * KY; sa, ca = np.sin(s.az[i]), np.cos(s.az[i]); return (s.s[i] - dx * ca + dy * sa).reshape(lon.shape), (dx * sa + dy * ca).reshape(lon.shape)


# ---------------- surveys, newest first
NOAA = "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/dem/"; TNM = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/"
# tag, date (year and part of it), label, kind ("noaa": folder and vrt; "tnm": project), reaches under water
SURV = [("22", 2022.86, "USACE-USGS topobathy lidar, Nov 2022", "USACE_NJ_NY_DEM_2022_9851/USACE_NJ_NY_DEM_2022_m9851_EPSG-6347.vrt", 1),
        ("20", 2020.50, "USACE-USGS topobathy lidar, Jul 2020", "USACE_NJ_DEM_2020_9483/USACE_NJ_DEM_2020_m9483_EPSG-6347.vrt", 1),
        ("20n", 2020.06, "USACE topobathy lidar, Jan 2020", "USACE_NJ_NY_DEM_2020_9022/USACE_NJ_NY_DEM_2020_m9022_EPSG-6318.vrt", 1),
        ("19", 2019.25, "USGS 3DEP lidar, Mar-Apr 2019", "tnm:NJ_South_Jersey_Lidar_2018_B18_FEMA", 0),
        ("18c", 2018.80, "USACE NCMP topobathy lidar, 2018", "USACE_EastCoast_DEM_2018_8691/", 1),
        ("18", 2018.20, "USGS 3DEP lidar, 2018", "tnm:NJ_South_Jersey_Lidar_2018_B18", 0),
        ("17", 2017.60, "USACE NCMP topobathy lidar, 2017", "USACE_East_Coast_DEM_2017_8517/", 1),
        ("14e", 2014.20, "USACE NCMP topobathy lidar, Mar 2014", "USACE_Little_Egg_NJ_DEM_2014_9293/USACE_Little_Egg_NJ_DEM_2014_m9293_EPSG-6318.vrt", 1),
        ("14", 2014.05, "NOAA NGS post-Sandy topobathy lidar, winter 2013-14", "Post_Sandy_DEM_2014_4967/Post_Sandy_DEM_2014_m4967_EPSG-6347.vrt", 1),
        ("13", 2013.70, "USACE NCMP topobathy lidar, Sep 2013", "USACE_BarnBaySea_NJ_DEM_2013_9354/USACE_BarnBaySea_NJ_DEM_2013_m9354_EPSG-6318.vrt", 1),
        ("10", 2010.67, "USACE NCMP topobathy lidar, Sep 2010", "USACE_NJ_DEM_2010_9456/USACE_NJ_DEM_2010_m9456_EPSG-4269.vrt", 1)]
_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="1", GDAL_HTTP_TIMEOUT="60", GDAL_HTTP_CONNECTTIMEOUT="20", VSI_CACHE="TRUE", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.vrt")


def urls(tag, lon, lat):
    """The files of a survey that may hold these points."""
    import re, urllib.request
    src = next(q[3] for q in SURV if q[0] == tag)
    if not src.startswith("tnm:"):
        if not src.endswith("/"): return [NOAA + src]
        c = getattr(urls, "c", {}); urls.c = c
        if src not in c: x = urllib.request.urlopen(NOAA.replace("/dem/", "/") + f"?list-type=2&prefix=dem/{src}&delimiter=/", timeout=60).read().decode(); c[src] = [NOAA.replace("/dem/", "/") + k for k in re.findall(r"<Key>([^<]*)", x) if k.endswith(".vrt")]
        return c[src]
    from pyproj import Transformer
    e, n = Transformer.from_crs(4326, 26918, always_xy=True).transform(np.asarray(lon).ravel(), np.asarray(lat).ravel()); P = src[4:]; T = {(int(a // 10000), int(b // 10000) + 1) for a, b in zip(e, n)}
    return [f"{TNM}{P}/TIFF/USGS_1M_18_x{a}y{b}_{P}.tif" for a, b in sorted(T)]


def sample(url, lon, lat):
    """Elevation at the points from one grid (NaN where it has none), read by window, between cells."""
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window
    for a in range(4):
        try:
            with rasterio.Env(**_ENV), rasterio.open("/vsicurl/" + url) as ds:
                x, y = Transformer.from_crs(4326, ds.crs, always_xy=True).transform(lon.ravel(), lat.ravel()); T = ~ds.transform; c = T.a * np.asarray(x) + T.b * np.asarray(y) + T.c - .5; r = T.d * np.asarray(x) + T.e * np.asarray(y) + T.f - .5
                r0, r1, c0, c1 = max(int(r.min()) - 2, 0), min(int(r.max()) + 4, ds.height), max(int(c.min()) - 2, 0), min(int(c.max()) + 4, ds.width)
                if r1 - r0 < 4 or c1 - c0 < 4: return None
                z = ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), masked=True).filled(np.nan).astype(np.float32)
            z[(z < -60) | (z > 80)] = np.nan
            if not np.isfinite(z).any(): return None
            r, c = r - r0, c - c0; ri, ci = np.floor(r).astype(int), np.floor(c).astype(int); ok = (ri >= 0) & (ci >= 0) & (ri + 1 < z.shape[0]) & (ci + 1 < z.shape[1]); ri, ci = np.where(ok, ri, 0), np.where(ok, ci, 0); fr, fc = (r - ri).astype(np.float32), (c - ci).astype(np.float32)
            v = (z[ri, ci] * (1 - fc) + z[ri, ci + 1] * fc) * (1 - fr) + (z[ri + 1, ci] * (1 - fc) + z[ri + 1, ci + 1] * fc) * fr; v[~ok] = np.nan; return v.reshape(lon.shape)
        except Exception as e:                                                      # noqa: BLE001
            if "404" in repr(e) or "does not exist" in repr(e): return None
            err = e; time.sleep(1.5 * (a + 1))
    print("  window not read:", url[-60:], repr(err)[:120], flush=True); return None


def survey(tag, lon, lat):
    out = None
    for u in urls(tag, lon, lat):
        v = sample(u, lon, lat)
        if v is not None: out = v if out is None else np.where(np.isfinite(out), out, v)
    return out


def refine(log=print):
    """The line once more, now through the water's edge as the surveys have it (mean high water, 0.43 m NAVD88, coming in from the sea)."""
    global D
    Z = {}
    for L in lines():
        S = np.arange(0, L.len, 20.0); N = np.arange(-420, 300.1, 2.0); lon, lat = L.ll(S[:, None], N[None]); z = np.full(lon.shape, np.nan, np.float32); K = [slice(i, i + 25) for i in range(0, len(S), 25)]
        for tag in ("22", "20", "19", "18", "20n", "17", "14"):
            with ThreadPoolExecutor(8) as P:
                for k, v in zip(K, P.map(lambda k: survey(tag, lon[k], lat[k]), K)):
                    if v is not None: z[k] = np.where(np.isfinite(z[k]), z[k], v)
        Z[L.name] = (S, N, z); x = np.full(len(S), np.nan)
        for i, r in enumerate(z):
            up = np.isfinite(r) & (r >= .43); w = np.convolve(up, np.ones(8), "same") >= 7            # 16 m of dry ground in a row: a beach, not a rock
            if w.any(): x[i] = N[np.flatnonzero(w).max()] + 6
        Z[L.name + "_x"] = x; log(L.name, "streets with a waterline", int(np.isfinite(x).sum()), "of", len(S), "| off the first line p5 p50 p95", np.nanpercentile(x, [5, 50, 95]).round(0))
    np.savez_compressed(D / "first.npz", **{f"{k}_{i}": v for k, q in Z.items() if isinstance(q, tuple) for i, v in enumerate(q)}, **{k: v for k, v in Z.items() if not isinstance(v, tuple)})


def final(log=print, step=4.0):
    """The line the strip is cut along: the measured water's edge without its bends under about 300 m, jetties and tips left out."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    F = np.load(D / "first.npz"); out = {}
    for L in lines():
        S, x = F[f"{L.name}_0"], F[f"{L.name}_x"]; ok = np.isfinite(x); x = np.interp(S, S[ok], x[ok]); m = median_filter(x, 61, mode="nearest"); x = np.where(np.abs(x - m) > 60, m, x); x = gaussian_filter1d(median_filter(x, 25, mode="nearest"), 11, mode="nearest"); lo, la = L.ll(S, x); la0 = la.mean(); lo0 = lo.mean(); k = kx(la0)
        X = np.c_[(lo - lo0) * k, (la - la0) * KY]; X = np.c_[gaussian_filter1d(X[:, 0], 6, mode="nearest"), gaussian_filter1d(X[:, 1], 6, mode="nearest")]; q = np.r_[0, np.cumsum(np.hypot(*np.diff(X, axis=0).T))]; g = np.arange(0, q[-1], step); P = np.c_[np.interp(g, q, X[:, 0]), np.interp(g, q, X[:, 1])]; P = np.c_[gaussian_filter1d(P[:, 0], 20, mode="nearest"), gaussian_filter1d(P[:, 1], 20, mode="nearest")][24:-24]
        q = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; g = np.arange(0, q[-1], step); P = np.c_[np.interp(g, q, P[:, 0]), np.interp(g, q, P[:, 1])]; T = np.gradient(P, axis=0); T /= np.hypot(*T.T)[:, None]; az = np.unwrap(np.arctan2(T[:, 1], -T[:, 0]))
        out[L.name] = dict(lon=lo0 + P[:, 0] / k, lat=la0 + P[:, 1] / KY, az=gaussian_filter1d(az, 12, mode="nearest"), s=g); log(L.name, f"{g[-1] / 1000:.2f} km, bend per 100 m at most {np.degrees(np.abs(az[25:] - az[:-25]).max()):.1f} deg")
    np.savez(D / "base.npz", **{f"{k}_{q}": v for k, d_ in out.items() for q, v in d_.items()}, step=step)
    B = streets(); R = {}
    for L, (n, a, b) in zip(lines(), SEGS):
        P = np.array([q["s"] for q in B[a:b + 1]]); s, m = L.sn(P[:, 0], P[:, 1]); az = np.degrees(np.interp(s, L.s, L.az)); dv = (np.array([q["az"] for q in B[a:b + 1]]) - az + 180) % 360 - 180
        for i in range(a, b + 1): R[i] = [n, round(float(s[i - a]), 1), round(float(m[i - a]), 1), round(float(dv[i - a]), 1)]
        log(n, "streets seated; their old water's edge lies off the measured one by (m) p5 p50 p95", np.percentile(m, [5, 50, 95]).round(0), "over 50 m:", [(i, R[i][2]) for i in range(a, b + 1) if abs(R[i][2]) > 50][:30])
    json.dump(R, open(D / "seats.json", "w"))


# ---------------- the 2025 photos in beach coordinates
def photo_tile(L, t, px=.5, n0=N0, n1=N1, tl=TL):
    """One tile of the strip from the 2025 photos: (rows along the beach, columns toward the sea, 4) float32, red green blue infrared, mean of the photo's own pixels."""
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window
    from . import ortho
    h, w = int(tl / px), int((n1 - n0) / px); m = 3                                             # m x m samples a pixel: 50 cm from 15 cm
    S = t * tl + (np.arange(h * m) + .5) * px / m; N = n0 + (np.arange(w * m) + .5) * px / m; tr = Transformer.from_crs(4326, 6527, always_xy=True)
    gs, gn = np.arange(0, h * m + 1, 48), np.arange(0, w * m + 1, 48); lo, la = L.ll((t * tl + gs * px / m)[:, None], (n0 + gn * px / m)[None]); E, Y = tr.transform(lo, la); E, Y = np.asarray(E), np.asarray(Y)     # the map is smooth: worked out every 8 m, straight between
    from scipy.ndimage import map_coordinates
    r_, c_ = np.meshgrid((np.arange(h * m) + .5) / 48, (np.arange(w * m) + .5) / 48, indexing="ij"); x = map_coordinates(E, [r_, c_], order=1).astype(np.float64); y = map_coordinates(Y, [r_, c_], order=1).astype(np.float64)
    out = np.zeros((h * m, w * m, 4), np.uint16); have = np.zeros((h * m, w * m), bool)
    c = getattr(photo_tile, "c", {}); photo_tile.c = c
    if L.name not in c:
        q = L.lon, L.lat; c[L.name] = ortho.photo_tiles((q[0].min() - .006, q[1].min() - .004, q[0].max() + .003, q[1].max() + .004))
    for f in c[L.name]:
        i = (x >= f["x0"]) & (x < f["x1"]) & (y > f["y0"]) & (y <= f["y1"]) & ~have
        if not i.any(): continue
        cc = ((x[i] - f["x0"]) / .5).astype(int).clip(0, 4999); rr = ((f["y1"] - y[i]) / .5).astype(int).clip(0, 4999); v = np.zeros((len(cc), 4), np.uint16); key = (rr // 256) * 20 + cc // 256; o = np.argsort(key, kind="stable"); ks, st = np.unique(key[o], return_index=True); st = np.r_[st, len(o)]
        rows = {}
        for k in ks: rows.setdefault(int(k) // 20, []).append(int(k) % 20)
        def job(a):
            br, L_ = a
            for z in range(5):
                try:
                    with rasterio.Env(**ortho._ENV), rasterio.open("/vsicurl/" + f["url"]) as d: b0, b1 = min(L_), max(L_) + 1; return br, b0, np.moveaxis(d.read(window=Window(b0 * 256, br * 256, min(b1 * 256, 5000) - b0 * 256, min(256, 5000 - br * 256))), 0, -1)
                except Exception as e: err = e; time.sleep(1.5 * (z + 1))                        # noqa: BLE001
            raise err
        with ThreadPoolExecutor(10) as P: G = {br: (b0, a) for br, b0, a in P.map(job, rows.items())}
        for q, k in enumerate(ks):
            j = o[st[q]:st[q + 1]]; b0, a = G[int(k) // 20]; v[j] = a[rr[j] - (int(k) // 20) * 256, cc[j] - b0 * 256]
        out[i] = v; have |= i
    a = out.reshape(h, m, w, m, 4).astype(np.float32).mean((1, 3)); return a, have.reshape(h, m, w, m).mean((1, 3))


def lines(): return [Line(n) for n, _, _ in SEGS]


ORDER = ["22", "20", "20n", "19", "18c", "18", "17", "14e", "14", "13", "10"]; YEAR = {q[0]: q[1] for q in SURV}; WET = {q[0] for q in SURV if q[4]}


def load(name, t):
    z = np.load(D / "ground" / f"{name}_{t}.npz"); return {k: np.where(z[k] == -32768, np.nan, z[k] / 100.0).astype(np.float32) for k in z.files}


def dry(z, sea):
    """A survey's ground without the flat sheet that stands for the sea in a bare-earth grid."""
    if sea: return z
    v = z[:, -60:][np.isfinite(z[:, -60:])]
    if len(v) < 500: return z
    h, e = np.histogram(v, np.arange(-3, 3, .04)); k = int(h.argmax()); lev = e[k] + .02 if h[k] > .35 * len(v) else -9.0; return np.where(z < max(lev + .06, .25), np.nan, z)


def edge(z, n, lev=.43, run=8):
    """Where the beach goes under the level, coming in from the sea: metres on the strip, NaN where there is no beach."""
    up = np.isfinite(z) & (z >= lev); c = np.cumsum(np.pad(up, ((0, 0), (run, 0))), 1); full = c[:, run:] - c[:, :-run] >= run - 1                     # `run` cells ending here are dry
    has = full.any(1); i = full.shape[1] - 1 - np.argmax(full[:, ::-1], 1); out = np.full(len(z), np.nan)
    for r in np.flatnonzero(has):
        k = i[r]; a = z[r, k]; b = z[r, k + 1] if k + 1 < z.shape[1] else np.nan; out[r] = n[k] + ((a - lev) / (a - b) if np.isfinite(b) and a > b and b < lev else .5)
    return out


def mosaic(name, t):
    """The newest dry ground of a tile, metre by metre, with the year it is from; and the water's edge of every survey."""
    G = load(name, t); n = N0 + np.arange(N1 - N0) + .5; Z = {k: dry(G["g" + k], k in WET) for k in ORDER if "g" + k in G}; E = {k: edge(z, n) for k, z in Z.items()}
    # one survey for the whole beach of a row, so that a dune is not put together from two years: the newest that has nine tenths of the 150 m behind its own water's edge
    use = np.full(TL, -1); K = [k for k in ORDER if k in Z]
    for j, k in enumerate(K):
        e = np.where(np.isfinite(E[k]), E[k], 0); m = (n[None] < (e - 2)[:, None]) & (n[None] > (e - 150)[:, None]); ok = (np.isfinite(Z[k]) & m).sum(1) >= .9 * np.maximum(m.sum(1), 1); use = np.where((use < 0) & ok & np.isfinite(E[k]), j, use)
    from scipy.ndimage import median_filter
    if (use >= 0).any(): i = np.arange(TL); g = use >= 0; use = np.round(median_filter(np.interp(i, i[g], use[g]).round(), 31, mode="nearest")).astype(int)
    z = np.full((TL, len(n)), np.nan, np.float32); yr = np.zeros((TL, len(n)), np.float32)
    for j, k in enumerate(K): r = use == j; f = r[:, None] & np.isfinite(Z[k]); z = np.where(f, Z[k], z); yr = np.where(f, YEAR[k], yr)
    # where one year's survey takes over from another's, 40 m of the coast go from the one to the other
    if len(np.unique(use)) > 1:
        from scipy.ndimage import gaussian_filter1d
        num = np.zeros_like(z); den = np.zeros_like(z)
        for j, k in enumerate(K):
            w = gaussian_filter1d((use == j).astype(np.float32), 9, mode="nearest")[:, None]
            if w.max() > .01: f = np.isfinite(Z[k]); num += np.where(f, Z[k], 0) * w; den += f * w
        z = np.where(np.isfinite(z) & (den > .05), num / np.maximum(den, 1e-6), z)
    for k in K: f = ~np.isfinite(z) & np.isfinite(Z[k]) & (n[None] < -40); z = np.where(f, Z[k], z); yr = np.where(f, YEAR[k], yr)
    return dict(z=z, yr=yr, use=use, K=K, E=E, G=G, Z=Z, n=n)



# ---------------- what the page loads: data/front/index.json, front.bin (tiles: ground, photo), far.bin
ZS = 0.04                                                                       # height step, m
NF = -192                                                                       # fine ground (1 m) from here to the sea, every 4 m behind it


def fill(z):
    """Holes closed from their edges (nearest, then smoothed)."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    bad = ~np.isfinite(z)
    if not bad.any(): return z
    if bad.all(): return np.zeros_like(z)
    i = distance_transform_edt(bad, return_distances=False, return_indices=True); v = z[tuple(i)]; g = gaussian_filter(v, 3); return np.where(bad, g, z)


def calm(z, k=.06):
    """Laser noise off flat sand, dune edges and walls kept: a small two-sided filter."""
    import cv2
    return cv2.bilateralFilter(z.astype(np.float32), 5, k, 1.4)


def residual(q):
    """Height steps as differences to the neighbours' plane (left + up - upleft where that is best), as bytes: 0..254 around 127, 255 marks a two-byte value after the picture."""
    q = q.astype(np.int32); l = np.pad(q, ((0, 0), (1, 0)))[:, :-1]; u = np.pad(q, ((1, 0), (0, 0)))[:-1]; ul = np.pad(q, ((1, 0), (1, 0)))[:-1, :-1]
    p = np.where(ul >= np.maximum(l, u), np.minimum(l, u), np.where(ul <= np.minimum(l, u), np.maximum(l, u), l + u - ul)); d = q - p; big = np.abs(d) > 126; b = np.where(big, 255, d + 127).astype(np.uint8); return b.tobytes() + q[big].astype("<i2").tobytes()


def web_ground(z):
    """A tile's ground for the page: 512 x 288 at 1 m next to the sea, 128 x 40 at 4 m behind."""
    import zlib
    a = np.clip(np.round((z[:, NF - N0:] + 10) / ZS), 0, 32000); b = np.clip(np.round((z[:, :NF - N0].reshape(TL // 4, 4, -1, 4).mean((1, 3)) + 10) / ZS), 0, 32000); return zlib.compress(residual(a) + residual(b), 9)



def tiles():
    """Every tile that has a street on it or lies within 700 m of one: (line, number)."""
    R = json.load(open(D / "seats.json")); LL = {L.name: L for L in lines()}; T = {}
    for n, s, *_ in R.values():
        for q in (s - 700, s, s + 700):
            if 0 <= q < LL[n].nt * TL: T[(n, int(q // TL))] = 1
    for n in LL:
        k = [t for m, t in T if m == n]
        for t in range(min(k), max(k) + 1): T[(n, t)] = 1
    return [(LL[n], t) for n, t in sorted(T)]


def ground(log=print):
    """Every survey's ground at 1 m on every tile (cm, -32768 where none), and the sea floor out to 900 m at 4 m."""
    G = D / "ground"; G.mkdir(exist_ok=True); T = [q for q in tiles() if not (G / f"{q[0].name}_{q[1]}.npz").exists()]; log(len(T), "tiles to read"); t0 = time.time()
    def job(q):
        L, t = q; S = t * TL + np.arange(TL) + .5; N = N0 + np.arange(N1 - N0) + .5; lo, la = L.ll(S[:, None], N[None]); S4 = t * TL + np.arange(TL // 4) * 4 + 2.; N4 = np.arange(-40, 900, 4) + 2.; lo4, la4 = L.ll(S4[:, None], N4[None]); o = {}
        for tag, *_, sea in SURV:
            z = survey(tag, lo, la)
            if z is not None: o["g" + tag] = np.where(np.isfinite(z), np.round(z * 100), -32768).astype(np.int16)
            if sea:
                z = survey(tag, lo4, la4)
                if z is not None: o["s" + tag] = np.where(np.isfinite(z), np.round(z * 100), -32768).astype(np.int16)
        np.savez_compressed(G / f"{L.name}_{t}.npz", **o); return L.name, t, list(o)
    with ThreadPoolExecutor(10) as P:
        for i, (n, t, k) in enumerate(P.map(job, T)):
            if i % 10 == 0: log(f"{time.time() - t0:.0f} s", i, n, t, " ".join(k), flush=True)


def photo(log=print, part=0, of=1):
    """The 2025 photos on every tile, 50 cm, kept as 16-bit pictures (red green blue infrared) for the steps after."""
    G = D / "photo"; G.mkdir(exist_ok=True); T = tiles()[part::of]; t0 = time.time()
    for i, (L, t) in enumerate(T):
        f = G / f"{L.name}_{t}.npy"
        if f.exists(): continue
        a, h = photo_tile(L, t); np.save(f, np.round(a).astype(np.uint16))
        if i % 5 == 0: log(f"{time.time() - t0:.0f} s", i, "of", len(T), L.name, t, round(float(h.mean()), 2), flush=True)



# ---------------- for the page
SAND = np.array([.47, .425, .345])                                              # dry quartz sand in the sun: how much light it throws back, red green blue
lin = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
srgb = lambda v: np.where(v < .0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055)


def rows10(name, t):
    """The surveyed dune and water's edge of a tile (rows of 1 m), from the strip's 10 m rows (beachnow.dune)."""
    from . import beachnow as W
    U = W.dune(name); s = t * TL + np.arange(TL) + .5; S = (np.arange(len(U["x0"])) + .5) * W.ROW; f = lambda v: np.interp(s, S[np.isfinite(v)], v[np.isfinite(v)]); return f(U["x0"]), f(U["toe"])


def albedo(L, t):
    """The 2025 photo of a tile as surface colour: each stretch of 16 m set so that its own dry sand has the colour of dry sand (flight lines differ), the water and wet sand of that day left out.
    Gives (1024 x 896 x 3 linear, dry limit per 16 m)."""
    from scipy.ndimage import median_filter, gaussian_filter1d, uniform_filter1d
    from scipy.ndimage import distance_transform_edt
    import cv2
    built = np.zeros((1024, 896), np.uint8)                                     # piers, decks and what stands on them: kept as they are, whatever lies under them
    for q in json.load(open(D / "things.json"))[L.name]:
        if q["t"] in ("pier", "deck"):
            P = np.array(q["p"], float)
            if P[:, 0].max() > t * TL - 9 and P[:, 0].min() < t * TL + TL + 9: cv2.fillPoly(built, [np.round(np.c_[(P[:, 1] - N0) * 2, (P[:, 0] - t * TL) * 2]).astype(np.int32)], 1)
    pier = np.zeros(32, bool); b_ = built[:, 480:].reshape(32, 32, -1).max((1, 2)); pier[:] = b_ > 0; keep = np.clip(1 - (distance_transform_edt(built == 0) - 3) / 6, 0, 1)
    p = np.load(D / "photo" / f"{L.name}_{t}.npy").astype(np.float32); v = lin(np.clip(p[..., :3] / 65535.0, 0, 1)); n = N0 + (np.arange(896) + .5) / 2; x0, toe = rows10(L.name, t); lum = v @ np.array([.3, .6, .1]); B = 32; ref = np.full((B, 3), np.nan)
    for b in range(B):
        if pier[b]: continue
        r = slice(b * 32, b * 32 + 32); a, c = toe[b * 16:b * 16 + 16].mean(), x0[b * 16:b * 16 + 16].mean(); m = (n > a + 6) & (n < max(c - 8, a + 14)); q = v[r][:, m].reshape(-1, 3); l = lum[r][:, m].ravel()
        if len(l) > 200: k = l >= np.percentile(l, 60); ref[b] = np.median(q[k], 0)
    ok = np.isfinite(ref[:, 0]) & (ref[:, 0] > .12)
    if ok.sum() < 3: ref[:] = np.median(v[lum > np.percentile(lum, 93)], 0) if (lum > 0).any() else .5
    else:
        i = np.arange(B); ref = np.stack([np.interp(i, i[ok], ref[ok, c]) for c in range(3)], 1); ref = median_filter(ref, (5, 1), mode="nearest")
    R = np.stack([np.interp(np.arange(1024) / 32 - .5, np.arange(B), ref[:, c]) for c in range(3)], 1); al = v / np.maximum(R[:, None], .02) * SAND; q = al @ np.array([.3, .6, .1]) / (SAND @ np.array([.3, .6, .1])); dry = np.zeros(B)
    for b in range(B):                                                          # where the sand turns dark or the water begins, coming from the dune
        m = uniform_filter1d(np.median(q[b * 32:b * 32 + 32], 0), 7); a, c = toe[b * 16:b * 16 + 16].mean(), x0[b * 16:b * 16 + 16].mean(); j = np.flatnonzero((n > a + 8) & (m < .80) & (np.roll(m, -8) < .86)); dry[b] = min(n[j[0]] if len(j) else c - 4, c + 25)
    if pier.any() and not pier.all(): i = np.arange(B); dry = np.interp(i, i[~pier], dry[~pier])
    dry = median_filter(dry, 5, mode="nearest"); d = np.interp(np.arange(1024) / 32 - .5, np.arange(B), gaussian_filter1d(dry, 1.2, mode="nearest")); w = np.clip((n[None] - d[:, None] + 6) / 8, 0, 1)[..., None]; w = w * w * (3 - 2 * w) * (1 - keep[..., None]); return al * (1 - w) + SAND * w, dry


def seafloor(M, xt):
    """Under water, by distance from the water's edge (0 to 256 m every 4 m, rows of 8 m): the newest survey that saw the bottom there, each hung on its own water's edge. Bytes of 5 cm down from 0.43 m, 255 not seen."""
    from scipy.ndimage import gaussian_filter
    d = np.arange(64) * 4 + 2.0; out = np.full((64, 64), np.nan, np.float32); N4 = np.arange(-40, 900, 4) + 2.0
    for k in ORDER:
        if k not in WET or "s" + k not in M["G"]: continue
        z = M["G"]["s" + k]; e = M["E"].get(k)
        if e is None: continue
        for r in range(64):
            x = np.nanmedian(e[r * 8:r * 8 + 8]) if np.isfinite(e[r * 8:r * 8 + 8]).any() else np.nan
            if not np.isfinite(x): continue
            a = z[min(r * 2, 127):r * 2 + 2].mean(0) if r * 2 < 128 else z[-1]; f = np.isfinite(a)
            if f.sum() < 8: continue
            q = np.interp(x + d, N4[f], a[f], left=np.nan, right=np.nan); g = np.interp(x + d, N4, f.astype(float)) > .6; out[r] = np.where(np.isfinite(out[r]) | ~g, out[r], q)
    ok = np.isfinite(out); v = np.where(ok, out, 0); g = gaussian_filter(v, (1.2, .7)) / np.maximum(gaussian_filter(ok.astype(np.float32), (1.2, .7)), 1e-3); q = np.clip(np.round((.43 - g) / .05), 0, 250); return np.where(ok, q, 255).astype(np.uint8)


def pack(log=print, out=None, q=46, only=None):
    """data/front/index.json and front.bin. A tile: ground (residual bytes, deflated), sea floor (deflated), photo (AVIF), and the pieces of a coarse strip for the coast farther off."""
    import base64, io, zlib
    from PIL import Image
    O = out or PATHS.web_data / "front"; O.mkdir(parents=True, exist_ok=True); R = json.load(open(D / "seats.json")); T = tiles(); J = dict(tl=TL, n0=N0, n1=N1, nf=NF, zs=ZS, seg={}, seats=R, credit="2025 photos: Source: NJ Office of Information Technology, Office of GIS, recoloured and cut to the beachfront by this app. Ground: USGS 3DEP, USACE and NOAA lidar", surveys=[[k, YEAR[k], lab] for k, _, lab, *_ in SURV]); b = bytearray(); t0 = time.time(); sz = np.zeros(4)
    def job(a):
        L, t = a; M = mosaic(L.name, t); z = M["z"]; x0, toe = rows10(L.name, t); n = M["n"]; w = np.isfinite(z); z = fill(np.where(w & (n[None] < x0[:, None] + 12), z, np.nan)); z = calm(z)
        # beyond the water's edge the sheet goes down with the beach: the sea floor itself is laid in by the page
        k = np.clip(n[None] - x0[:, None], 0, None); z = np.where(k > 0, np.minimum(z, .43 - .055 * k), z); g = web_ground(np.clip(z, -9.9, 60)); y = float(np.median(M["yr"][M["yr"] > 0])) if (M["yr"] > 0).any() else 0; sf = zlib.compress(seafloor(M, None).tobytes(), 9); f = D / "photo" / f"{L.name}_{t}.npy"; ph = b""; dry = np.zeros(32); far = np.tile(srgb(SAND), (128, 112, 1))
        if f.exists():
            al, dry = albedo(L, t); im = np.clip(np.round(srgb(np.clip(al, 0, 1)) * 255), 0, 255).astype(np.uint8); s = io.BytesIO(); Image.fromarray(im).save(s, "AVIF", quality=q, speed=5, subsampling="4:2:0"); ph = s.getvalue(); far = srgb(np.clip(al.reshape(128, 8, 112, 8, 3).mean((1, 3)), 0, 1))
        return L.name, t, g, sf, ph, y, dry, far, z.reshape(64, 8, 56, 8).mean((1, 3))
    if only: T = [q_ for q_ in T if (q_[0].name, q_[1]) in only]
    F_ = {}
    with ThreadPoolExecutor(2) as P:
        for i, (nm, t, g, sf, ph, y, dry, far, zf) in enumerate(P.map(job, T)):
            S = J["seg"].setdefault(nm, dict(t0=t, tiles=[])); e = [t]
            for j, v in enumerate((g, sf, ph)): e += [len(b), len(v)]; b += v; sz[j] += len(v)
            S["tiles"].append(e + [round(y, 1), base64.b64encode(np.clip(np.round((dry - N0) / 2), 0, 255).astype(np.uint8).tobytes()).decode()]); F_.setdefault(nm, []).append((far, zf))
            if i % 20 == 0: log(f"{time.time() - t0:.0f} s", i, "of", len(T), nm, t, flush=True)
    for L in lines():
        if L.name not in F_: continue
        f = np.clip(np.round(np.concatenate([a for a, _ in F_[L.name]]) * 255), 0, 255).astype(np.uint8); z = np.clip(np.round((np.concatenate([c for _, c in F_[L.name]]) + 2) / .1), 0, 255).astype(np.uint8); s = io.BytesIO(); Image.fromarray(f).save(s, "WEBP", quality=72, method=6); v = s.getvalue(); w = zlib.compress(np.diff(z.astype(np.int16), axis=1, prepend=0).astype(np.uint8).tobytes(), 9); S = J["seg"][L.name]; S["far"] = [len(b), len(v), len(b) + len(v), len(w)]; b += v + w; sz[3] += len(v) + len(w)
        g = np.arange(0, L.len + 64, 64.0).clip(0, L.len); S["line"] = dict(step=64, len=round(L.len, 1), lon=[round(float(q_), 6) for q_ in np.interp(g, L.s, L.lon)], lat=[round(float(q_), 6) for q_ in np.interp(g, L.s, L.lat)], az=[round(float(np.degrees(q_)), 2) for q_ in np.interp(g, L.s, L.az)])
    th = json.load(open(D / "things.json"))
    for nm, S in J["seg"].items(): v = zlib.compress(json.dumps(th[nm], separators=(",", ":")).encode(), 9); S["things"] = [len(b), len(v)]; b += v
    (O / "front.bin").write_bytes(bytes(b)); (O / "index.json").write_text(json.dumps(J, separators=(",", ":"))); log(f"beachfront: {len(T)} tiles, ground {sz[0] / 1e6:.1f}, sea floor {sz[1] / 1e6:.1f}, photos {sz[2] / 1e6:.1f}, far {sz[3] / 1e6:.1f} MB; index {(O / 'index.json').stat().st_size / 1e3:.0f} KB; {time.time() - t0:.0f} s"); return J


if __name__ == "__main__":
    import sys
    for w in sys.argv[1:] or ["base"]: f, *k = w.split(":"); globals()[f](*([print] + [int(q) for q in k] if k else []))
