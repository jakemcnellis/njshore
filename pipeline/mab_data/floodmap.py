"""Storm mode, the still part: at what water level does each spot on the coast get wet, over land and up through storm drains?

Ground     USGS 3DEP bare-earth lidar averaged to 3.7 m (web-mercator z15) where it exists, else the app's own elevation tiles;
           NAVD88. Box: Holgate to Manasquan, ocean to the bay's mainland shore (lon -74.375..-73.965, lat 39.455..40.14).
Over land  Priority flood (floodfill.c) from the bay through the three inlets: the lowest water level at which a path of
           connected ground is under water. Low ground behind higher ground stays dry until the water can really get there.
           A second flood from the ocean side gives the level at which the sea itself comes over the beach.
Drains     A storm drain whose pipe ends in tidal water lets the bay in when the bay is higher than its grate. Inlets: the
           NJDEP MS4 inventory where a town has filed them; elsewhere "likely" inlets = closed dips of 5 cm or more in the
           street surface (1.8 m lidar) within 350 m of a mapped tidal outfall. Drains flood from their own grate level.
           Not known: which outfalls have check valves (they stop this), pipe sizes, pumps.
Streets    NJOGIS road centrelines: the level that first wets the centreline, and the level that puts 6 inches on it.

Credit (NJDEP terms): "This map was developed using New Jersey Department of Environmental Protection Geographic
Information System digital data, but this secondary product has not been verified by NJDEP and is not state-authorized
or endorsed." Roads: NJ Office of Information Technology, Office of GIS.

  python -m mab_data.floodmap --fetch     drains, streets, lidar dips (about 15 min, once)
  python -m mab_data.floodmap             flood levels and the web files
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import pickle
import re
import subprocess
import time
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from . import dem as DEM
from .config import PATHS

Z = 15
REGION = os.environ.get("MAB_REGION", "")        # "" = Holgate to Manasquan; "ac" = Atlantic City to Longport and Brigantine (2026-12-24), its own grid, merged by regions.py
BOXES = {"": (-74.375, 39.455, -73.965, 40.14), "ac": (-74.565, 39.2838, -74.292, 39.4530)}; BOX = BOXES[REGION]
MS4 = "https://mapsdep.nj.gov/arcgis/rest/services/Applications/MS4_Map/MapServer/"
ROADS = "https://maps.nj.gov/arcgis/rest/services/Framework/Transportation/MapServer/14"
R_MERC = 20037508.342789244
# short walls across the three inlets, in pixels of the z15 grid below (drawn on the 2017/2022 beach lidar)
INLET_WALLS = [((6385, 11590), (6565, 11540)), ((7955, 1295), (7995, 1225)), ((1655, 19590), (1235, 19640))]
BAY_SEEDS = [(-74.13, 39.85), (-74.20, 39.62), (-74.054, 40.103), (-74.32, 39.505), (-74.11, 39.77)]
if REGION == "ac":                           # Absecon, Great Egg Harbor and Brigantine inlets; Absecon Bay, Lakes Bay, the thorofares behind Atlantic City, Ventnor and Margate, Great Egg Harbor
    INLET_WALLS = [((3895, 2672), (3985, 2458)), ((3985, 2458), (3945, 2385)), ((885, 4495), (520, 4650)), ((520, 4650), (430, 4750)), ((5735, 235), (5770, 165)), ((5770, 165), (5800, 0))]
    BAY_SEEDS = [(-74.437, 39.405), (-74.500, 39.376), (-74.459, 39.3525), (-74.533, 39.330), (-74.385, 39.4035), (-74.552, 39.303)]
SKIP_TOWNS = {"ac": ("OCEAN CITY",)}.get(REGION, ())          # only the tip of it lies in this grid
LMIN, LMAX = -100, 500                       # cm NAVD88
CANAL_WALL = ((-74.0685, 40.0862), (-74.0662, 40.0862))      # half way up the Point Pleasant Canal: Barnegat Bay south of it, Manasquan River north
RIVER_SEEDS = [(-74.054, 40.103), (-74.062, 40.0965)]
DIP_CM, DIP_PX, LINK_M = 5.0, 10, 350.0      # likely inlets: dip depth, size (1.8 m cells), distance to a tidal outfall


def cdir() -> Path:
    p = PATHS.cache / ("surge_" + REGION if REGION else "surge"); p.mkdir(parents=True, exist_ok=True); return p


def folder(region="") -> Path:
    """The working folder of a region, whichever one this run is about."""
    return PATHS.cache / ("surge_" + region if region else "surge")


def webdir() -> Path:
    """Where the static web files of this region go: the app's data/storm, or for a further region its own folder (regions.py joins them)."""
    p = cdir() / "web" if REGION else PATHS.web_data / "storm"; p.mkdir(parents=True, exist_ok=True); return p


def _json(u, data=None, t=120, n=4, headers=None):
    for a in range(n):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(u, data=data, headers={"User-Agent": "mab-surf/1.0", **(headers or {})}), timeout=t))
        except Exception as e:  # noqa: BLE001
            err = e; time.sleep(3 * (a + 1))
    raise err


# ---------- grid ----------
class Grid:
    """Web-mercator pixel grid at zoom z over whole tiles covering a lon/lat box."""
    def __init__(self, bbox=BOX, z=Z, whole=True):
        self.z = z; n = 2 ** z * 256; self.n = n
        c0, r0 = self._f(bbox[0], bbox[3]); c1, r1 = self._f(bbox[2], bbox[1])
        if whole:
            self.x0, self.y0 = int(c0 // 256), int(r0 // 256); self.nx, self.ny = int(math.ceil(c1 / 256)) - self.x0, int(math.ceil(r1 / 256)) - self.y0
            self.c0, self.r0, self.W, self.H = self.x0 * 256, self.y0 * 256, self.nx * 256, self.ny * 256
        else:
            self.c0, self.r0 = int(c0), int(r0); self.W, self.H = int(math.ceil(c1)) - self.c0, int(math.ceil(r1)) - self.r0
        self.res = 2 * R_MERC / n

    def _f(self, lon, lat):
        n = 2 ** self.z * 256; return (lon + 180) / 360 * n, (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n

    def px(self, lon, lat):
        lon = np.asarray(lon, float); lat = np.asarray(lat, float)
        return (lon + 180) / 360 * self.n - self.c0, (1 - np.log(np.tan(np.radians(lat)) + 1 / np.cos(np.radians(lat))) / np.pi) / 2 * self.n - self.r0

    def ll(self, x, y):
        return (np.asarray(x) + self.c0) / self.n * 360 - 180, np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (np.asarray(y) + self.r0) / self.n))))

    @property
    def m(self):
        return self.res * math.cos(math.radians(39.8))


# ---------- fetching ----------
def _esri(url, bbox, fields, page):
    out, off = [], 0
    while True:
        q = dict(f="json", where="1=1", outFields=",".join(fields), returnGeometry="true", outSR=4326, geometry=",".join(map(str, bbox)), geometryType="esriGeometryEnvelope",
                 inSR=4326, spatialRel="esriSpatialRelIntersects", resultOffset=off, resultRecordCount=page, orderByFields="OBJECTID", geometryPrecision=6)
        r = _json(url + "/query?" + urllib.parse.urlencode(q)); fs = r.get("features", []); out += fs; off += len(fs)
        if not fs or (len(fs) < page and not r.get("exceededTransferLimit")):
            return out


def fetch_ms4(log=print, bbox=(-74.75, 38.90, -73.95, 40.20)):
    d = cdir(); res = {}
    for layer, f, cols in ((3, "ms4_inlets.csv", ["OBJECTID", "MUNICIPALITY", "ROADNAME", "OWNERTYPE", "INLETTYPE", "COLLECTIONMETHOD", "LAST_EDITED_DATE"]),
                           (5, "ms4_outfalls.csv", ["OBJECTID", "MUNICIPALITY", "ROADNAME", "OWNERTYPE", "OUTFALLTYPE", "PIPEHEIGHT", "PIPEWIDTH", "TYPEAREARECEIVING", "COLLECTIONMETHOD", "LAST_EDITED_DATE"])):
        fs = _esri(MS4 + str(layer), bbox, cols, 2000)
        t = pd.DataFrame([{**x["attributes"], "lon": x["geometry"].get("x"), "lat": x["geometry"].get("y")} for x in fs if x.get("geometry")])
        t.to_csv(d / f, index=False); res[f] = len(t)
    log("NJDEP storm drains:", res); return res


def fetch_roads(log=print, bbox=BOX):
    f = cdir() / "roads.pkl"; w, s, e, n = bbox; k = 12
    bands = [(w, s + (n - s) * i / k, e, s + (n - s) * (i + 1) / k) for i in range(k)]; seen, out = set(), []
    with ThreadPoolExecutor(6) as ex:
        for fs in ex.map(lambda b: _esri(ROADS, b, ["OBJECTID", "PRIMENAME", "MSAGCOMM_L", "MSAGCOMM_R"], 1000), bands):
            for x in fs:
                a = x["attributes"]
                if a["OBJECTID"] in seen:
                    continue
                seen.add(a["OBJECTID"])
                for p in (x.get("geometry") or {}).get("paths", []):
                    out.append((a["PRIMENAME"], a["MSAGCOMM_L"] or a["MSAGCOMM_R"], np.array(p, float)[:, :2]))
    out = [r for r in out if not (r[1] or "").upper().startswith(SKIP_TOWNS)] if SKIP_TOWNS else out; pickle.dump(out, open(f, "wb")); log(len(out), "street pieces"); return out


def lidar_grid(bbox, z=16, minyear=2014, log=print):
    """USGS 3DEP bare-earth lidar (Planetary Computer COGs) on the web-mercator grid at zoom z (m NAVD88, NaN where none)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds
    from . import eo as EO
    g = Grid(bbox, z, whole=False); out = np.full((g.H, g.W), np.nan, np.float32)
    T = from_origin(-R_MERC + g.c0 * g.res, R_MERC - g.r0 * g.res, g.res, g.res)
    j = _json("https://planetarycomputer.microsoft.com/api/stac/v1/search", json.dumps(dict(collections=["3dep-lidar-dtm"], bbox=list(bbox), limit=250)).encode(), headers={"Content-Type": "application/json"})
    items = []
    for it in j["features"]:
        y = re.search(r"(?:19|20)\d\d", it["properties"].get("3dep:usgs_id", "")); y = int(y.group()) if y else 0
        if y >= minyear:
            items.append((y, it))

    def job(a):
        y, it = a; err = None
        for k in range(4):
            try:
                with rasterio.open(EO.sign(it["assets"]["data"]["href"], "3dep-lidar-dtm")) as ds:
                    b = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds); ib = it["bbox"]
                    if abs((b[0] + b[2]) / 2 - (ib[0] + ib[2]) / 2) > .01 or abs((b[1] + b[3]) / 2 - (ib[1] + ib[3]) / 2) > .01:
                        return None
                    m = transform_bounds(ds.crs, "EPSG:3857", *ds.bounds)
                    c0, c1 = max(0, int((m[0] - T.c) / g.res)), min(g.W, int((m[2] - T.c) / g.res) + 1); r0, r1 = max(0, int((T.f - m[3]) / g.res)), min(g.H, int((T.f - m[1]) / g.res) + 1)
                    if c1 <= c0 or r1 <= r0:
                        return None
                    with WarpedVRT(ds, crs="EPSG:3857", transform=from_origin(T.c + c0 * g.res, T.f - r0 * g.res, g.res, g.res), width=c1 - c0, height=r1 - r0,
                                   resampling=Resampling.bilinear, src_nodata=-9999, nodata=np.nan) as v:
                        return y, r0, c0, v.read(1).astype(np.float32)
            except Exception as e:  # noqa: BLE001
                err = e; time.sleep(2 * (k + 1))
        log("  lidar tile failed:", repr(err)[:90]); return None
    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(job, sorted(items, key=lambda a: a[0])):
            if r is None:
                continue
            _, r0, c0, a = r; blk = out[r0:r0 + a.shape[0], c0:c0 + a.shape[1]]; m = np.isfinite(a) & (a > -30) & (a < 200); blk[m] = a[m]
    return out, g


# ---------- flood ----------
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        so = cdir() / "floodfill.so"; src = Path(__file__).with_name("floodfill.c")
        if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
            subprocess.run(["gcc", "-O3", "-march=x86-64-v3", "-shared", "-fPIC", "-o", str(so), str(src)], check=True)
        _LIB = ctypes.CDLL(str(so))
    return _LIB


def flood(z, block, seeds, stop=None, dcell=None, dlev=None, lmin=LMIN, lmax=LMAX, want_from=False):
    H, W = z.shape; z = np.ascontiguousarray(z, np.int16); block = np.ascontiguousarray(block, np.uint8)
    T = np.empty((H, W), np.int16); lab = np.empty((H, W), np.uint8); fr = np.empty((H, W), np.int32) if want_from else None
    sd = np.ascontiguousarray(seeds, np.int64); dc = np.ascontiguousarray([] if dcell is None else dcell, np.int64); dl = np.ascontiguousarray([] if dlev is None else dlev, np.int16)
    st = np.ascontiguousarray(stop, np.uint8) if stop is not None else None
    p = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t)) if a is not None and a.size else None
    r = _lib().flood(p(z, ctypes.c_int16), p(block, ctypes.c_uint8), p(st, ctypes.c_uint8), H, W, p(sd, ctypes.c_int64), ctypes.c_int64(len(sd)), p(dc, ctypes.c_int64), p(dl, ctypes.c_int16),
                     ctypes.c_int64(len(dc)), lmin, lmax, p(T, ctypes.c_int16), p(lab, ctypes.c_uint8), p(fr, ctypes.c_int32))
    if r:
        raise MemoryError("floodfill")
    return T, lab, fr


def ground_app(g: Grid) -> np.ndarray:
    """The app's own elevation tiles on the grid (cm)."""
    tiles, _ = DEM.read_tiles(DEM.dem_folder()); G = np.full((g.H, g.W), -300, np.int16)
    for ty in range(g.ny):
        for tx in range(g.nx):
            for dz in range(6):
                k = (g.z - dz, (g.x0 + tx) >> dz, (g.y0 + ty) >> dz)
                if k in tiles:
                    a = DEM.decode_tile(tiles[k]); s = 256 >> dz; ox = ((g.x0 + tx) - (k[1] << dz)) * s; oy = ((g.y0 + ty) - (k[2] << dz)) * s; b = a[oy:oy + s, ox:ox + s]
                    if dz:
                        b = cv2.resize(b.astype(np.float32), (256, 256), interpolation=cv2.INTER_LINEAR)
                    G[ty * 256:(ty + 1) * 256, tx * 256:(tx + 1) * 256] = np.clip(np.round(b * 100), -6000, 30000); break
    return G


def road_mask(g, rd, width_px):
    m = np.zeros((g.H, g.W), np.uint8)
    for _, _, p in rd:
        x, y = g.px(p[:, 0], p[:, 1])
        if x.max() < -50 or y.max() < -50 or x.min() > g.W + 50 or y.min() > g.H + 50:
            continue
        cv2.polylines(m, [np.round(np.c_[x, y] * 8).astype(np.int32)], False, 1, width_px, cv2.LINE_8, 3)
    return m > 0


def dips(G, road, min_cm=DIP_CM, min_px=DIP_PX):
    """Closed dips in the street surface: [col, row, depth cm, cells, grate level m] of the lowest street cell of each."""
    g = np.where(np.isfinite(G), G, -5.0).astype(np.float32); g = cv2.medianBlur(g, 3)
    z = (np.clip(np.round(g * 200), -6000, 1600)).astype(np.int16)                     # 5 mm steps
    H, W = z.shape; wet = np.argwhere(z <= -20)
    if not len(wet):
        return np.zeros((0, 5))
    sd = (wet[:, 0].astype(np.int64) * W + wet[:, 1])[::5]
    T, _, _ = flood(z, np.zeros((H, W), np.uint8), sd, lmin=-200, lmax=1400)
    dep = np.where(T < 32767, (T - np.maximum(z, -200)) * 0.5, 0); m = (dep >= min_cm) & road & (z < 1000); lb, k = ndi.label(m, np.ones((3, 3)))
    if not k:
        return np.zeros((0, 5))
    ids = np.arange(1, k + 1); ar = ndi.sum(m, lb, ids); pos = ndi.minimum_position(z, lb, ids); dm = ndi.maximum(dep, lb, ids)
    return np.array([(c, r, d, a, g[r, c]) for (r, c), d, a in zip(pos, dm, ar) if a >= min_px], float).reshape(-1, 5)


def scan_streets(log=print, step=0.05):
    """Over the whole box in small tiles: likely inlets (dips) and the lidar ground averaged to the z15 grid."""
    d = cdir(); rd = pickle.load(open(d / "roads.pkl", "rb")); g = Grid(); G0 = ground_app(g)
    acc = np.zeros((g.H, g.W), np.float32); cnt = np.zeros((g.H, g.W), np.uint8); found = []
    lons = np.arange(BOX[0], BOX[2], step); lats = np.arange(BOX[1], BOX[3], step); rc = np.array([r[2].mean(0) for r in rd]); t0 = time.time()
    for la in lats:
        for lo in lons:
            pad = 0.004; b = (lo - pad, la - pad, lo + step + pad, la + step + pad)
            near = [rd[i] for i in np.nonzero((rc[:, 0] > b[0] - .01) & (rc[:, 0] < b[2] + .01) & (rc[:, 1] > b[1] - .01) & (rc[:, 1] < b[3] + .01))[0]]
            if len(near) < 3:
                continue
            x0, y0 = g.px(b[0], b[3]); x1, y1 = g.px(b[2], b[1]); w = G0[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)]
            if not ((w > 0) & (w < 350)).any():
                continue
            try:
                L, gl = lidar_grid(b, 16, log=log)
            except Exception as e:  # noqa: BLE001
                log("  lidar box failed", b, repr(e)[:80]); continue
            if not np.isfinite(L).any():
                continue
            S = dips(L, road_mask(gl, near, 6))
            if len(S):
                lon, lat = gl.ll(S[:, 0] + .5, S[:, 1] + .5); k = (lon >= lo) & (lon < lo + step) & (lat >= la) & (lat < la + step)
                found += [(a, c, *s) for a, c, s, q in zip(lon, lat, S[:, 2:], k) if q]
            # average 2x2 z16 cells onto the z15 grid
            r0, c0 = gl.r0, gl.c0; pr, pc = r0 & 1, c0 & 1; A = L[pr:, pc:]; h, wd = A.shape[0] // 2, A.shape[1] // 2; A = A[:h * 2, :wd * 2].reshape(h, 2, wd, 2)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); m = np.nanmean(A, (1, 3))
            R0, C0 = (r0 + pr) // 2 - g.r0, (c0 + pc) // 2 - g.c0; a0, b0 = max(0, -R0), max(0, -C0); h1, w1 = min(h, g.H - R0), min(wd, g.W - C0)
            if h1 > a0 and w1 > b0:
                q = m[a0:h1, b0:w1]; ok = np.isfinite(q); blk = acc[R0 + a0:R0 + h1, C0 + b0:C0 + w1]; blk[ok] = q[ok]; cnt[R0 + a0:R0 + h1, C0 + b0:C0 + w1][ok] = 1
        log(f"  streets scanned to {la + step:.2f} N: {len(found)} dips ({time.time() - t0:.0f} s)")
    pd.DataFrame(found, columns=["lon", "lat", "dip_cm", "cells", "grate_m"]).to_csv(d / "dips.csv", index=False)
    np.savez_compressed(d / "ground_lidar.npz", g=np.where(cnt > 0, np.round(acc * 100), -32768).astype(np.int16))
    log(len(found), "street dips;", round(float((cnt > 0).mean()), 3), "of the grid has lidar ground")


# ---------- build ----------
OUTFALL_WET = 70                             # an outfall is tidal when bay water at 70 cm NAVD88 or less reaches within 30 m of it
MAPPED_LINK_M = 500.0                        # a mapped inlet belongs to the tide when a tidal outfall is this near
SIX_IN, TWELVE_IN = 15, 30                   # cm of water on the street


def _walls(g):
    m = np.zeros((g.H, g.W), np.uint8)
    for a, b in INLET_WALLS:
        cv2.line(m, a, b, 1, 3)
    return m


def _seeds(g, z, pts):
    out = []
    for lo, la in pts:
        x, y = g.px(lo, la); r, c = int(y), int(x); w = z[max(0, r - 60):r + 60, max(0, c - 60):c + 60]; k = np.unravel_index(int(np.argmin(w)), w.shape)
        out.append((max(0, r - 60) + k[0]) * g.W + max(0, c - 60) + k[1])
    return out


def _winmin(T, r, c, k):
    """Minimum of T in a (2k+1) window around points (r, c)."""
    H, W = T.shape; out = np.full(len(r), 32767, np.int32)
    for dr in range(-k, k + 1):
        for dc in range(-k, k + 1):
            rr, cc = np.clip(r + dr, 0, H - 1), np.clip(c + dc, 0, W - 1); out = np.minimum(out, T[rr, cc])
    return out


UNFILED = {"ac": ("ATLANTIC CITY",)}.get(REGION, ())           # towns whose own pipes are not in the NJDEP inventory (only the state's roads are)


def street_ends(g, z, T, towns, reach=45.0):
    """Where a street of these towns ends at the bay: that is where its storm drain lets out. In Brigantine, which has filed its pipes,
    90 % of such ends have a mapped outfall within 45 m (Longport 75 %, Margate 50 %, Ventnor 42 %; any piece of shoreline there 36 to 77 %)."""
    rd = pickle.load(open(cdir() / "roads.pkl", "rb")); n, own = {}, {}
    for _, town, p in rd:
        for q in (p[0], p[-1]): k = (round(q[0], 5), round(q[1], 5)); n[k] = n.get(k, 0) + 1; own[k] = (town or "").upper()
    bay = ((T <= 45) & (z < 0)).astype(np.uint8); d, lab = cv2.distanceTransformWithLabels(1 - bay, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL); r, c = np.nonzero(bay); at = np.zeros(lab.max() + 1, np.int64); at[lab[r, c]] = r * g.W + c; out = []
    for (lo, la), m in n.items():
        if m != 1 or own[(lo, la)] not in towns: continue
        x, y = (int(v) for v in g.px(lo, la))
        if 5 < x < g.W - 5 and 5 < y < g.H - 5 and d[y, x] * g.m <= reach: q = at[lab[y, x]]; a, b = g.ll(q % g.W + .5, q // g.W + .5); out.append((float(a), float(b)))
    return pd.DataFrame(out, columns=["lon", "lat"])


def drains(g, z, T, log=print):
    """Storm drains that the tide can use: mapped and likely inlets with the level (cm) at which each starts to back up, and the tidal outfalls."""
    d = cdir(); o = pd.read_csv(d / "ms4_outfalls.csv", low_memory=False); i = pd.read_csv(d / "ms4_inlets.csv", low_memory=False); p = pd.read_csv(d / "dips.csv")
    k = np.cos(np.radians(39.8)) * 111320.0; xy = lambda t: np.c_[t.lon * k, t.lat * 110990.0]
    def inside(t):
        x, y = g.px(t.lon.values, t.lat.values); ok = np.isfinite(x) & np.isfinite(y) & (x > 5) & (y > 5) & (x < g.W - 5) & (y < g.H - 5); return t[ok].reset_index(drop=True), x[ok].astype(int), y[ok].astype(int)
    if UNFILED: q = street_ends(g, z, T, UNFILED); log(len(q), "street ends at the bay stand in for outfalls in", UNFILED); o = pd.concat([o.assign(guess=0), q.assign(guess=1)], ignore_index=True)
    o, ox, oy = inside(o); lv = _winmin(T, oy, ox, 8); wet = lv <= OUTFALL_WET; o["level"] = lv; to = o[wet].reset_index(drop=True); tree = cKDTree(xy(to))
    log(f"{len(o)} mapped outfalls in the box, {len(to)} of them tidal")
    i, ix, iy = inside(i); i["grate"] = _winmin(z, iy, ix, 1); dist, j = tree.query(xy(i)); i["of"], i["dist"] = j, dist
    n0 = len(i); i = i[(dist <= MAPPED_LINK_M) & (i.grate < 350) & (i.grate > 20)].copy(); i["kind"] = 0
    p, px, py = inside(p); p["grate"] = np.round(p.grate_m * 100); dist, j = tree.query(xy(p)); p["of"], p["dist"] = j, dist; q0 = len(p)
    p = p[(dist <= LINK_M) & (p.grate < 350) & (p.grate > 20)].copy(); p["kind"] = 1
    if len(i):
        dm, _ = cKDTree(xy(i)).query(xy(p)); p = p[dm > 20]                             # a dip beside a mapped inlet is that inlet
    t = pd.concat([i[["lon", "lat", "grate", "of", "dist", "kind"]], p[["lon", "lat", "grate", "of", "dist", "kind", "dip_cm"]]], ignore_index=True)
    t["open"] = np.maximum(t.grate.values, to.level.values[t.of.values]).astype(int)
    log(f"inlets the tide can use: {int((t.kind == 0).sum())} mapped (of {n0} in the box), {int((t.kind == 1).sum())} likely (of {q0} street dips)")
    return t.reset_index(drop=True), to


SEA_M, SEA_LINK_M = 250.0, 250.0             # an outfall this near the open ocean, and nearer to it than to the bay, lets out on the beach; its inlets lie within the second


def sea_drains(g, z, log=print):
    """Storm drains that let out on the ocean beach, with the level (cm) of their grates: the inlets of the state's list whose nearest outfall lies on the
    ocean side, and in towns that have filed no pipes the street lows on that side."""
    d, k = cdir(), 4; zz = np.asarray(z[::k, ::k]); Ts, Tb = (np.asarray(np.load(d / f, mmap_mode="r")[::k, ::k]) for f in ("Ts.npy", "Tb.npy")); sea = (Ts <= 20) & (zz < 0); bay = (Tb <= 20) & (zz < 0) & ~sea
    far = lambda m: cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) * g.m * k; ds, db = far(sea), far(bay); q = np.cos(np.radians(39.8)) * 111320.0; xy = lambda t: np.c_[t.lon * q, t.lat * 110990.0]; L = []
    def inside(t): x, y = g.px(t.lon.values, t.lat.values); ok = np.isfinite(x) & np.isfinite(y) & (x > 5) & (y > 5) & (x < g.W - 5) & (y < g.H - 5); return t[ok].reset_index(drop=True), x[ok].astype(int), y[ok].astype(int)
    at = lambda m, x, y: m[np.clip(y // k, 0, m.shape[0] - 1), np.clip(x // k, 0, m.shape[1] - 1)]
    o, x, y = inside(pd.read_csv(d / "ms4_outfalls.csv", low_memory=False)); a, b = at(ds, x, y), at(db, x, y); on = (a < SEA_M) & (a < b)
    if on.any(): i = inside(pd.read_csv(d / "ms4_inlets.csv", low_memory=False))[0]; e, j = cKDTree(xy(o)).query(xy(i)); L.append(i.loc[on[j] & (e <= SEA_LINK_M), ["lon", "lat"]]); log(f"{int(on.sum())} outfalls of the state's list on the ocean side, {len(L[-1])} inlets on them")
    if UNFILED:
        rd = pickle.load(open(d / "roads.pkl", "rb")); p = np.vstack([r[2] for r in rd]); town = np.concatenate([[(r[1] or "").upper()] * len(r[2]) for r in rd]); t, x, y = inside(pd.read_csv(d / "dips.csv"))
        own = town[cKDTree(np.c_[p[:, 0] * q, p[:, 1] * 110990.0]).query(xy(t))[1]]; a, b = at(ds, x, y), at(db, x, y); m = np.isin(own, UNFILED) & (a <= SEA_M) & (a < b); L.append(t.loc[m, ["lon", "lat"]]); log(f"{int(m.sum())} street lows on the ocean side of", UNFILED, "count as drains to the beach")
    t, x, y = inside(pd.concat(L, ignore_index=True)); t["open"] = _winmin(z, y, x, 1); return t[(t.open > 60) & (t.open < 350)].reset_index(drop=True)


NEST_CM, NEST_PX = 8, 4                      # a street low inside a bowl gets an inlet of its own: how far under the way out for its water, on how many cells (3.7 m)


def nested(g, z, W, sd, dr, to, log=print, rounds=8):
    """Inlets in the street lows that the first search passes over. dips() gives all connected streets of a bowl one inlet, at the lowest point, so a second low
    behind the crown of the road had to wait until the water came over the top: the ramp into Seaside Heights (closed at 2.9 ft on Dec 24 2026) stayed dry to
    3.2 ft, 20 yd from a street with 6 in. Flood with the inlets known so far, put one at the bottom of every street low that still lies NEST_CM or more under the
    level its water needs, if a tidal outfall is within LINK_M, and look again."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    rd = pickle.load(open(cdir() / "roads.pkl", "rb")); R = np.flatnonzero(road_mask(g, rd, 3).ravel()); zr = z.ravel()[R].astype(np.int32); k = (zr > 20) & (zr < 350); R, zr = R[k], zr[k]
    k = np.cos(np.radians(39.8)) * 111320.0; tree = cKDTree(np.c_[to.lon * k, to.lat * 110990.0]); x, y = g.px(dr.lon.values, dr.lat.values); cell = y.astype(np.int64) * g.W + x.astype(np.int64); op = dr.open.values.astype(int); new = []
    for n in range(rounds):
        Ta = flood(z, W, sd, dcell=cell, dlev=op)[0]; t = Ta.ravel()[R].astype(np.int32); m = (t < 32000) & (t - zr >= NEST_CM)
        if not m.any(): break
        c, zc, dc, e = R[m], zr[m], (t - zr)[m], []                                      # the lows as connected groups of street cells (8 neighbours)
        for s in (1, g.W - 1, g.W, g.W + 1): i = np.searchsorted(c, c + s); i[i == len(c)] = 0; q = c[i] == c + s; e.append(np.c_[np.flatnonzero(q), i[q]])
        e = np.vstack(e); N, lb = connected_components(coo_matrix((np.ones(len(e), bool), (e[:, 0], e[:, 1])), shape=(len(c), len(c))), directed=False); o = np.lexsort((zc, lb)); low = c[o[np.r_[0, np.flatnonzero(np.diff(lb[o])) + 1]]]; dm = np.zeros(N, int); np.maximum.at(dm, lb, dc)
        k_ = np.bincount(lb) >= NEST_PX; low, dm = low[k_], dm[k_]; lo, la = g.ll(low % g.W + .5, low // g.W + .5); dist, j = tree.query(np.c_[lo * k, la * 110990.0]); gr = z.ravel()[low].astype(int); lv = np.maximum(gr, to.level.values[j]).astype(int)
        q = (dist <= LINK_M) & ~np.isin(low, cell) & (lv < Ta.ravel()[low] - 2); log(f"  inlets in bowls, round {n + 1}: {N} street lows, {int(q.sum())} more near a tidal outfall")
        if q.sum() < 5: break
        new.append(pd.DataFrame(dict(lon=lo[q], lat=la[q], grate=gr[q].astype(float), of=j[q], dist=dist[q], kind=1, dip_cm=dm[q].astype(float), open=lv[q]))); cell, op = np.r_[cell, low[q]], np.r_[op, lv[q]]
    log(f"{sum(map(len, new))} inlets in lows inside bowls beside {len(dr)}"); return pd.concat([dr, *new], ignore_index=True)


def fill_north(log=print, bbox=(-74.115, 40.09, -74.0, 40.14)):
    """Monmouth County's low ground (north of the Manasquan River) from NOAA NGS post-Sandy topobathy lidar 2013-14: 3DEP has none since 2014."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT
    from . import survey as S
    gg = Grid(bbox, Z, whole=False); T = from_origin(-R_MERC + gg.c0 * gg.res, R_MERC - gg.r0 * gg.res, gg.res, gg.res)
    s = next(x for x in S.SETS if x[0] == "2014")
    with rasterio.Env(**S._env()), rasterio.open(S._vrt_url(s[3], s[4])) as ds, WarpedVRT(ds, crs="EPSG:3857", transform=T, width=gg.W, height=gg.H, resampling=Resampling.average, nodata=np.nan) as v:
        a = v.read(1).astype(np.float32)
    a[(a < -60) | (a > 200)] = np.nan; np.savez_compressed(cdir() / "ground_north.npz", g=np.where(np.isfinite(a), np.round(a * 100), -32768).astype(np.int16), r0=gg.r0, c0=gg.c0)
    log("north fill:", round(float(np.isfinite(a).mean()), 2), "covered"); return a


def ground(g, log=print):
    """Bare ground in cm NAVD88: 3DEP lidar, else the 2013-14 lidar in the north, else the app's own tiles (10 cm steps); under water always the app's."""
    d = cdir(); z = ground_app(g); land = z > -30; L = np.load(d / "ground_lidar.npz")["g"]; m = land & (L > -32768)
    if (d / "ground_north.npz").exists():
        n = np.load(d / "ground_north.npz"); a = n["g"]; r0, c0 = int(n["r0"]) - g.r0, int(n["c0"]) - g.c0; h, w = a.shape; sl = (slice(r0, r0 + h), slice(c0, c0 + w))
        q = land[sl] & ~m[sl] & (a > -32768); z[sl][q] = a[q]
    z[m] = L[m]; log("ground: lidar on", round(float(m.sum() / max(1, (land & (z < 400)).sum())), 3), "of land under 4 m"); return z


def levels(log=print, g=None):
    """Flood levels on the grid (cm NAVD88): ground, over land from the bay, with drains, from the sea."""
    g = g or Grid(); d = cdir(); t0 = time.time(); z = ground(g, log); W = _walls(g); sd = _seeds(g, z, BAY_SEEDS)
    Tb, _, _ = flood(z, W, sd); log(f"bay fill over land done ({time.time() - t0:.0f} s)"); np.save(d / "Tb.npy", Tb)
    dr, of = drains(g, z, Tb, log); dr = nested(g, z, W, sd, dr, of, log); x, y = g.px(dr.lon.values, dr.lat.values); cell = y.astype(np.int64) * g.W + x.astype(np.int64)
    Ta, lab, _ = flood(z, W, sd, dcell=cell, dlev=dr.open.values); log(f"with drains done ({time.time() - t0:.0f} s)"); np.save(d / "Ta.npy", Ta); del lab
    e = np.nonzero(z[:, g.W - 2] < LMIN)[0].astype(np.int64) * g.W + g.W - 2; stop = (Tb <= 45).astype(np.uint8)
    Ts, _, _ = flood(z, W, e, stop=stop); log(f"sea fill done ({time.time() - t0:.0f} s)"); np.save(d / "Ts.npy", Ts)
    np.save(d / "gz.npy", z); dr.to_pickle(d / "drains.pkl"); of.to_pickle(d / "outfalls_tidal.pkl"); return g, z, Tb, Ta, Ts, dr, of


def street_levels(g, z, Tb, Ta, Ts, log=print):
    """Per street piece (cm NAVD88): first water on the centreline, 6 inches, 12 inches on 10 m or more of it; the same with drains shut; from the sea."""
    rd = pickle.load(open(cdir() / "roads.pkl", "rb")); rows = []; stepm = 4.0
    for n, (name, town, p) in enumerate(rd):
        x, y = g.px(p[:, 0], p[:, 1]); s = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))] * g.m
        if s[-1] < 6 or x.min() < 3 or y.min() < 3 or x.max() > g.W - 4 or y.max() > g.H - 4:
            continue
        q = np.arange(0, s[-1] + .1, stepm); cx, cy = np.interp(q, s, x).astype(int), np.interp(q, s, y).astype(int); gz = z[cy, cx].astype(int)
        ok = gz > 35                                                             # bridges and ramps read as low or wet ground: leave them out
        if ok.sum() < 3 or ok.mean() < .5:
            continue
        gz, ta, tb, ts = gz[ok], Ta[cy, cx][ok].astype(int), Tb[cy, cx][ok].astype(int), Ts[cy, cx][ok].astype(int)
        k3 = lambda a: int(np.partition(a, min(2, len(a) - 1))[min(2, len(a) - 1)])
        l0 = k3(ta)
        if l0 > 420:
            continue
        rows.append((n, name or "", town or "", l0, k3(np.maximum(ta, gz + SIX_IN)), k3(np.maximum(ta, gz + TWELVE_IN)), int(np.median(ta)), k3(tb), k3(np.maximum(tb, gz + SIX_IN)), min(k3(ts), 999), int(np.percentile(gz, 20)), round(float(s[-1]))))
    t = pd.DataFrame(rows, columns=["i", "name", "town", "l0", "l6", "l12", "half", "land0", "land6", "sea0", "ground", "len"]); log(len(t), "street pieces that water at 4.2 m or less can reach"); return t, rd


def sat_water(g):
    """Share of clear satellite views in which each ~15 m cell was water, as a function of a z15 window (eo.py's grid, bilinear)."""
    from . import eo
    if REGION == "ac": eo.use_box("south1")
    f = np.load(eo.C("eo_freq13.npy")).astype(np.float32); f = np.nan_to_num(f, nan=0.0); _, W, H, px0, py0 = eo.grid(13)
    def win(r0, c0, h, w):
        x = ((c0 + g.c0 + np.arange(w) + .5) / 4 - px0 - .5).astype(np.float32); y = ((r0 + g.r0 + np.arange(h) + .5) / 4 - py0 - .5).astype(np.float32)
        return cv2.remap(f, np.repeat(x[None], h, 0), np.repeat(y[:, None], w, 1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return win


def pack_tiles(g, z, Tb, Ta, river, rd, out, near_m=110, top=420, log=print):
    """Flood tiles (z15, 256 px, lossless WebP) for ground within 110 m of a street that water at 4.2 m or less can reach.
    R = ground (2 R - 12 cm NAVD88; 0 = not covered here), G = extra height the water must reach first (2 cm steps, 255 = never),
    B = how much later the water comes when every drain is shut (2 cm steps, up to 127), + 128 where the water comes from the
    Manasquan River instead of Barnegat Bay."""
    from PIL import Image
    import io
    rm = road_mask(g, rd, 2).astype(np.uint8); near = cv2.distanceTransform(1 - rm, cv2.DIST_L2, 3) <= near_m / g.m; out = Path(out); out.mkdir(parents=True, exist_ok=True)
    blob, idx = bytearray(), {}; sat = sat_water(g)
    for ty in range(g.ny):
        for tx in range(g.nx):
            sl = (slice(ty * 256, ty * 256 + 256), slice(tx * 256, tx * 256 + 256)); m = near[sl]
            if m.sum() < 40:
                continue
            zz, ta, tb = z[sl].astype(int), Ta[sl].astype(int), Tb[sl].astype(int); ok = m & (ta <= top)
            if (ok & (zz > 20)).sum() < 40:
                continue
            R = np.clip(np.round((zz + 12) / 2), 1, 255); G = np.clip(np.ceil((ta - zz) / 2), 0, 254); G[ta > top] = 255; B = np.clip(np.round((np.minimum(tb, 700) - ta) / 2), 0, 127)
            sea = (sat(ty * 256, tx * 256, 256, 256) > .5) & (zz < 70); R[sea] = 1; G[sea] = 0; R[~m & ~sea] = 0; G[~m] = 0; B[~ok] = 0; R[m & (ta > top)] = 255; B = B + 128 * (river[sl] & ok)
            f = io.BytesIO(); Image.fromarray(np.stack([R, G, B], -1).astype(np.uint8)).save(f, "WEBP", lossless=True, quality=80, method=4, exact=True); b = f.getvalue()
            idx[f"{g.x0 + tx}/{g.y0 + ty}"] = [len(blob), len(b)]; blob += b
    log(f"{len(idx)} flood tiles, {len(blob) / 1e6:.1f} MB"); return bytes(blob), idx


def basins(g, z, sd, walls):
    """True where the first water comes from the Manasquan River side (the canal cut half way)."""
    W = walls.copy(); x0, y0 = g.px(*CANAL_WALL[0]); x1, y1 = g.px(*CANAL_WALL[1]); cv2.line(W, (int(x0), int(y0)), (int(x1), int(y1)), 1, 3)
    riv = _seeds(g, z, RIVER_SEEDS); bay = [s for s, p in zip(sd, BAY_SEEDS) if p[1] < 40.09]; cells = np.array(bay + riv, np.int64)
    _, _, fr = flood(z, W, np.zeros(0, np.int64), dcell=cells, dlev=np.full(len(cells), LMIN, np.int16), want_from=True); return fr >= len(bay)


def build(log=print):
    d = cdir()
    if not REGION and not (d / "ground_north.npz").exists():
        fill_north(log)
    g, z, Tb, Ta, Ts, dr, of = levels(log); river = basins(g, z, _seeds(g, z, BAY_SEEDS), _walls(g)) if not REGION else np.zeros((g.H, g.W), bool); np.save(d / "river.npy", np.packbits(river)); log("river side:", round(float(river.mean()), 4), "of the grid")
    t, rd = street_levels(g, z, Tb, Ta, Ts, log)
    t["river"] = [bool(np.median(river[np.clip(y.astype(int), 0, g.H - 1), np.clip(x.astype(int), 0, g.W - 1)])) for x, y in (g.px(rd[i][2][:, 0], rd[i][2][:, 1]) for i in t.i)]; t.to_pickle(d / "streets.pkl")
    blob, idx = pack_tiles(g, z, Tb, Ta, river, rd, d, log=log); (d / "tiles.bin").write_bytes(blob); (d / "tiles.json").write_text(json.dumps(idx))
    x, y = g.px(of.lon.values, of.lat.values); of["river"] = river[y.astype(int), x.astype(int)]; of.to_pickle(d / "outfalls_tidal.pkl"); overview(g, z, Ta, river, log); return t


def repack(log=print):
    """Tiles, overview and web files again from the saved grids (after a change in how they are packed)."""
    d = cdir(); g = Grid(); z, Tb, Ta = (np.load(d / f"{n}.npy", mmap_mode="r") for n in ("gz", "Tb", "Ta")); river = np.unpackbits(np.load(d / "river.npy"))[:g.H * g.W].reshape(g.H, g.W).astype(bool); rd = pickle.load(open(d / "roads.pkl", "rb"))
    blob, idx = pack_tiles(g, z, Tb, Ta, river, rd, d, log=log); (d / "tiles.bin").write_bytes(blob); (d / "tiles.json").write_text(json.dumps(idx)); overview(g, z, Ta, river, log); export_web(log=log)


def overview(g, z, Ta, river, log=print, k=8):
    """The whole coast at 29 m for the zoomed-out view: ground (median) and flood level (median) of each 8 x 8 block, one WebP."""
    from PIL import Image
    import io
    h, w = g.H // k, g.W // k; f = lambda a: np.median(a[:h * k, :w * k].reshape(h, k, w, k).transpose(0, 2, 1, 3).reshape(h, w, k * k), -1)
    zz, ta = np.zeros((h, w), np.int16), np.zeros((h, w), np.int16)
    for r in range(0, h, 256):
        sl = slice(r * k, min(h, r + 256) * k); q = min(h, r + 256) - r
        zz[r:r + q] = np.median(z[sl, :w * k].reshape(q, k, w, k).transpose(0, 2, 1, 3).reshape(q, w, k * k), -1); ta[r:r + q] = np.median(Ta[sl, :w * k].reshape(q, k, w, k).transpose(0, 2, 1, 3).reshape(q, w, k * k), -1)
    R = np.clip(np.round((zz.astype(int) + 12) / 4), 1, 255); G = np.clip(np.ceil((ta.astype(int) - zz) / 4), 0, 254); G[ta > 420] = 255; dry = (ta > 420) | (zz > 420); R[dry] = 255; G[dry] = 255; sw = sat_water(g); wf = np.vstack([sw(r * k, 0, min(256, h - r) * k, w * k)[k // 2::k, k // 2::k] for r in range(0, h, 256)]); deep = (zz < -20) | ((wf > .5) & (zz < 70)); R[deep] = 1; G[deep] = 0
    B = 128 * river[k // 2:h * k:k, k // 2:w * k:k][:h, :w] * (~dry & ~deep); f = io.BytesIO(); Image.fromarray(np.stack([R, G, B], -1).astype(np.uint8)).save(f, "WEBP", lossless=True, quality=100, method=6, exact=True)
    (cdir() / "overview.webp").write_bytes(f.getvalue()); lo0, la1 = g.ll(0, 0); lo1, la0 = g.ll(w * k, h * k); json.dump(dict(w=w, h=h, z=g.z, c0=g.c0, r0=g.r0, k=k, bbox=[float(lo0), float(la0), float(lo1), float(la1)]), open(cdir() / "overview.json", "w")); log("overview", w, "x", h, round(len(f.getvalue()) / 1e6, 2), "MB")


# ---------- web files ----------
def _simplify(x, y, tol):
    keep = np.zeros(len(x), bool); keep[[0, -1]] = True; st = [(0, len(x) - 1)]
    while st:
        a, b = st.pop()
        if b - a < 2:
            continue
        dx, dy = x[b] - x[a], y[b] - y[a]; L = math.hypot(dx, dy); px, py = x[a + 1:b] - x[a], y[a + 1:b] - y[a]
        d = np.abs(px * dy - py * dx) / L if L > 1e-9 else np.hypot(px, py); k = int(np.argmax(d))
        if d[k] > tol:
            keep[a + 1 + k] = True; st += [(a, a + 1 + k), (a + 1 + k, b)]
    return keep


_AB = {"BLVD": "Boulevard", "AVE": "Avenue", "ST": "Street", "RD": "Road", "DR": "Drive", "PKWY": "Parkway", "LN": "Lane", "NB": "north", "SB": "south", "EB": "east", "WB": "west", "GSP": "Parkway"}


def nice(n):
    """The state's road names the way people say them: State Highway 35 Avenue North -> Route 35 North; FR CO 629 to RT 37 WB -> Ramp to Route 37 west."""
    n = n or ""; m = re.match(r"^(?:State|US) Highway (\d+)(?: (?:Avenue|Street|Road|Boulevard))?(?: (North|South|East|West))?$", n)
    if m:
        return f"Route {m[1]}" + (f" {m[2]}" if m[2] else "")
    m = re.match(r"^FR .+? [Tt][Oo] (.+)$", n)
    if not m:
        return n
    t = re.sub(r"\b(?:NJ|RT|US) (\d+)", r"Route \1", re.sub(r"\b(?:CO|CR) (\d+)", r"County Road \1", re.sub(r"\b(?:RAMP )?[AXY]\d{5,}\b", "", m[1]))).strip()
    return "Ramp to " + " ".join(_AB.get(w, w if not w.isupper() or re.match(r"^I-", w) else w.capitalize()) for w in t.split()) if t else "Ramp"


def _title(town):
    if town.upper() in ("ATLANTIC CITY", "EGG HARBOR TWP", "EGG HARBOR CITY"): return town.title().replace("Twp", "Township")
    t = re.sub(r"\s+(BORO|TWP|CITY|VILLAGE)$", "", town).title(); return {"Point Pleasant": "Point Pleasant Borough"}.get(t, t)


def web_table(region=None):
    """The street blocks of streets.json, in its order (wayout.py ties its own numbers to the same rows). A further region's blocks follow after the first's (regions.py)."""
    d = cdir() if region is None else folder(region); t = pd.read_pickle(d / "streets.pkl"); rd = pickle.load(open(d / "roads.pkl", "rb")); t = t[t.l0 <= 330].copy(); t["town"] = t.town.map(_title); t.loc[t.name.isin(["", "Unnamed Segment"]), "name"] = ""
    t = t[~t.name.str.contains(r"^(?:FR |TO |RAMP)", regex=True)]; return t.sort_values(["town", "name", "l0"]), rd


def export_web(out=None, log=print):
    """data/storm/: flood tiles (base64 packs, one per z13 tile), streets.json, drains.json, overview.txt."""
    import base64
    from collections import Counter
    d = cdir(); out = Path(out or webdir()); out.mkdir(parents=True, exist_ok=True); [f.unlink() for f in out.glob("f_*.txt")]; g = Grid()
    idx = json.loads((d / "tiles.json").read_text()); blob = (d / "tiles.bin").read_bytes(); packs, ix = {}, {}
    for k, (o, n) in sorted(idx.items()):
        x, y = map(int, k.split("/")); p = f"{x >> 2}_{y >> 2}"; b = base64.b64encode(blob[o:o + n]).decode(); q = packs.setdefault(p, []); off = sum(map(len, q)); q.append(b); ix[k] = [p, off, len(b)]
    for p, q in packs.items():
        (out / f"f_{p}.txt").write_text("".join(q))
    (out / "overview.txt").write_text(base64.b64encode((d / "overview.webp").read_bytes()).decode())
    t, rd = web_table(); names, towns = sorted(set(t.name)), sorted(set(t.town)); ni, ti = {n: i for i, n in enumerate(names)}, {n: i for i, n in enumerate(towns)}
    cols = dict(n=[ni[v] for v in t.name], t=[ti[v] for v in t.town], a=[int(v) for v in t.l0], b=[int(v) for v in t.l6 - t.l0], c=[int(v) for v in t.l12 - t.l0], d=[int(min(v, 400)) for v in t.land0 - t.l0], e=[int(min(v, 400)) for v in t.land6 - t.l6], r=[int(v) for v in t.river], m=[int(round(v)) for v in t["len"]])
    P, K = [], []; k = math.cos(math.radians(39.8)) * 111320
    for i in t.i:
        q = rd[i][2]; kp = _simplify(q[:, 0] * k, q[:, 1] * 110990, 2.5); q = np.round(q[kp] * 1e5).astype(int); K.append(len(q)); P += q.tolist()
    P = np.array(P); D = np.diff(np.vstack([[0, 0], P]), axis=0); cols.update(k=K, p=D.ravel().tolist())
    (out / "streets.json").write_text(json.dumps(dict(names=[nice(x) for x in names], towns=towns, **cols), separators=(",", ":")))
    dr = pd.read_pickle(d / "drains.pkl"); of = pd.read_pickle(d / "outfalls_tidal.pkl").reset_index(drop=True); dr["river"] = of.river.values[dr.of.values]; dr = dr.sort_values(["lat", "lon"]).reset_index(drop=True); o_all = of
    q = lambda v: np.diff(np.r_[0, np.round(np.asarray(v) * 1e5).astype(int)]).tolist()
    (out / "drains.json").write_text(json.dumps(dict(lon=q(dr.lon), lat=q(dr.lat), g=[int(v) for v in dr.grate], o=[int(v) for v in dr.open], k=[int(v) for v in dr.kind], of=[int(v) for v in dr.of], dist=[int(v) for v in dr["dist"]], dip=[0 if not np.isfinite(v) else int(round(v)) for v in dr.dip_cm], r=[int(v) for v in dr.river],
                                                     olon=q(o_all.lon), olat=q(o_all.lat)), separators=(",", ":")))
    ov = json.loads((d / "overview.json").read_text()); (out / "index.json").write_text(json.dumps(dict(z=Z, tiles=ix, overview=ov, streets=len(t), drains=len(dr), mapped=int((dr.kind == 0).sum()), outfalls=len(o_all), names=len(names)), separators=(",", ":")))
    tot = sum(f.stat().st_size for f in out.glob("*")); log(f"web files: {len(packs)} flood packs, {len(t)} street pieces, {len(dr)} drains, {len(o_all)} tidal outfalls, {tot / 1e6:.1f} MB in all"); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--fetch", action="store_true"); ap.add_argument("--repack", action="store_true"); a = ap.parse_args()
    lg = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    if a.fetch:
        if not (cdir() / "ms4_inlets.csv").exists():
            fetch_ms4(lg)
        if not (cdir() / "roads.pkl").exists():
            fetch_roads(lg)
        scan_streets(lg)
    elif a.repack:
        repack(lg)
    else:
        from . import floodmap as F
        F.build(lg); F.export_web(log=lg)
