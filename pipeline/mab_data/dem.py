"""Best-available bathymetry/topography from NOAA NCEI and the multi-resolution tile pyramid used by the viewer.

Sources (NCEI DEM_all mosaic service, finest first):
  ncei19  CUDEM 1/9 arc-second (~3 m) topobathy, NAVD88
  ncei13  CUDEM 1/3 arc-second (~10 m)
  crm_vol1_2023 / crm_vol2_2023  Coastal Relief Model 2023, 1 arc-second (~30 m)
  ETOPO_2022_v1_15s_bed_elev  ETOPO 2022 15 arc-second (deep-ocean fill)

The service mosaics at most 100 rasters per request, so large areas are requested from the regional sources only and
the CUDEM tiles are requested in chunks of about one degree or less.
"""
from __future__ import annotations

import base64
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
from rasterio.io import MemoryFile
from scipy import ndimage as ndi

from .config import DEM_SHIFT, DEM_STEP, DOMAIN, FOCUS, NJ_COAST, PATHS
from .net import SESSION

SERVICE = "https://gis.ngdc.noaa.gov/arcgis/rest/services/DEM_mosaics/DEM_all/ImageServer/exportImage"
REGIONAL = "Name LIKE 'crm_vol%' OR Name = 'ETOPO_2022_v1_15s_bed_elev'"
NEARSHORE = "Name LIKE 'ncei19%' OR Name LIKE 'ncei13%' OR Name LIKE 'crm_vol%' OR Name = 'ETOPO_2022_v1_15s_bed_elev'"
O = 20037508.342789244  # web-mercator half-width (m)


def dem_folder(dem_dir=None) -> Path:
    """The viewer's dem/ folder the tiles live in: dem_dir, else $MAB_DEM_DIR, else web/dem."""
    return Path(dem_dir or os.environ.get("MAB_DEM_DIR") or PATHS.web_dem)


def tsize(z: int) -> float:
    return 2 * O / 2 ** z


def tile_bounds(z, x, y):
    T = tsize(z); minx = -O + x * T; maxy = O - y * T
    return minx, maxy - T, minx + T, maxy


def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    return (lon + 180) / 360 * n, (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n


def tile_center(z, x, y):
    b = tile_bounds(z, x, y); cx = (b[0] + b[2]) / 2; cy = (b[1] + b[3]) / 2
    return cx / 6378137.0 * 180 / math.pi, math.degrees(2 * math.atan(math.exp(cy / 6378137.0)) - math.pi / 2)


def export_mercator(z: int, x0: int, y0: int, nx: int, ny: int, where: str) -> np.ndarray:
    """Export a tile-aligned web-mercator block (nx*256 x ny*256 px) at zoom z, finest source first."""
    minx, _, _, maxy = tile_bounds(z, x0, y0); T = tsize(z)
    rule = json.dumps({"mosaicMethod": "esriMosaicAttribute", "sortField": "LowPS", "sortValue": "0", "ascending": True,
                       "mosaicOperation": "MT_FIRST", "where": where})
    params = dict(bbox=f"{minx:.4f},{maxy - ny * T:.4f},{minx + nx * T:.4f},{maxy:.4f}", bboxSR=3857, imageSR=3857,
                  size=f"{nx * 256},{ny * 256}", format="tiff", pixelType="F32", noData=-99999,
                  interpolation="RSP_BilinearInterpolation", compression="LZ77", mosaicRule=rule, f="image")
    for attempt in range(5):
        try:
            r = SESSION.get(SERVICE, params=params, timeout=900)
            if r.status_code == 200 and r.headers.get("Content-Type", "").startswith("image"):
                with MemoryFile(r.content) as mf, mf.open() as ds:
                    a = ds.read(1).astype(np.float32)
                a[a <= -9e4] = np.nan
                return a
        except Exception:
            pass
        time.sleep(8 * (attempt + 1))
    raise RuntimeError("NCEI export failed")


def quantize(e: np.ndarray) -> np.ndarray:
    """0.1 m steps in the coastal zone; coarser where finer steps carry no information (deep water, uplands)."""
    e = np.clip(np.nan_to_num(e, nan=-10.0), -5299.9, 1253.0); q = e.copy()
    deep = e < -500; mid = (e < -50) & ~deep; hi = e > 40
    q[deep] = np.round(e[deep]); q[mid] = np.round(e[mid] * 2) / 2; q[hi] = np.round(e[hi] * 2) / 2
    return q


def encode_tile(e: np.ndarray) -> bytes:
    code = np.clip(np.round((quantize(e) + DEM_SHIFT) / DEM_STEP).astype(np.int64), 0, 65535)
    img = np.zeros(e.shape + (3,), np.uint8); img[..., 2] = code >> 8; img[..., 1] = code & 255  # BGR: R=high, G=low, B=0
    return cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 6])[1].tobytes()


def decode_tile(b: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    return img[..., 2] * 25.6 + img[..., 1] * 0.1 - DEM_SHIFT


def depth_at(lon, lat, z: int = 9, dem_dir=None) -> np.ndarray:
    """Water depth (m, positive down; <= 0 on land, NaN outside the tiles) at any points, from the web tile pyramid
    (nearest pixel at zoom z, falling back to coarser zooms where z is missing). dem_dir: a built web/dem folder
    (default PATHS.web_dem, or $MAB_DEM_DIR)."""
    import os
    lon = np.asarray(lon, float); lat = np.asarray(lat, float); shp = lon.shape; lon = lon.ravel(); lat = lat.ravel()
    d = Path(dem_dir or os.environ.get("MAB_DEM_DIR") or PATHS.web_dem)
    if not (d / "index.json").exists():
        return np.full(shp, np.nan)
    idx = json.load(open(d / "index.json")); packs = {}
    out = np.full(lon.size, np.nan)
    for zz in range(z, 4, -1):
        todo = ~np.isfinite(out)
        if not todo.any():
            break
        n = 2 ** zz; X = (lon + 180) / 360 * n
        Y = (1 - np.log(np.tan(np.radians(np.clip(lat, -85, 85))) + 1 / np.cos(np.radians(np.clip(lat, -85, 85)))) / np.pi) / 2 * n
        ix, iy = np.floor(X).astype(int), np.floor(Y).astype(int)
        for key in {(a, b) for a, b in zip(ix[todo], iy[todo])}:
            ent = idx["tiles"].get(f"{zz}/{key[0]}/{key[1]}")
            if ent is None:
                continue
            pi, off, ln = ent; name = idx["packs"][pi]
            if name not in packs:
                packs[name] = (d / "p" / f"{name}.txt").read_text()
            e = decode_tile(base64.b64decode(packs[name][off:off + ln])); H, W_ = e.shape
            m = todo & (ix == key[0]) & (iy == key[1])
            px = np.clip(((X[m] - key[0]) * W_).astype(int), 0, W_ - 1); py = np.clip(((Y[m] - key[1]) * H).astype(int), 0, H - 1)
            out[m] = -e[py, px]
    return out.reshape(shp)


def build_tiles(log=print) -> dict:
    """Build the full pyramid (z5-z15) and write packs + index.json for the viewer. About 5 minutes, ~115 MB."""
    tiles: dict[tuple[int, int, int], bytes] = {}
    fx0, fy0 = lonlat_to_tile(DOMAIN.lon0, DOMAIN.lat1, 10); fx1, fy1 = lonlat_to_tile(DOMAIN.lon1, DOMAIN.lat0, 10)
    X0, Y0 = int(fx0), int(fy0); NX, NY = int(fx1) - X0 + 1, int(fy1) - Y0 + 1
    Z10 = export_mercator(10, X0, Y0, NX, NY, REGIONAL)
    np.save(PATHS.cache / "z10_dem.npy", Z10); json.dump(dict(X0=X0, Y0=Y0, NX=NX, NY=NY), open(PATHS.cache / "z10_meta.json", "w"))
    land = Z10 > 0
    lat_rows = np.degrees(2 * np.arctan(np.exp((O - Y0 * tsize(10) - (np.arange(Z10.shape[0]) + .5) * tsize(10) / 256) / 6378137.0)) - np.pi / 2)
    SD = np.where(land, ndi.distance_transform_edt(land), ndi.distance_transform_edt(~land)) * tsize(10) / 256 * np.cos(np.radians(lat_rows))[:, None] / 1000

    def block(z, x, y, arr):
        f = 2 ** (z - 10); s = max(1, 256 // f); X10, Y10 = x // f - X0, y // f - Y0
        if not (0 <= X10 < NX and 0 <= Y10 < NY):
            return None
        i0 = Y10 * 256 + (y % f) * s; j0 = X10 * 256 + (x % f) * s
        return arr[i0:i0 + s, j0:j0 + s]

    def tiles_at(z):
        f = 2 ** (z - 10)
        for y in range(Y0 * f, (Y0 + NY) * f):
            for x in range(X0 * f, (X0 + NX) * f):
                yield x, y

    def add_chunked(z, need, where, chunk):
        groups = {}
        for (x, y) in set(need):
            groups.setdefault((x // chunk, y // chunk), []).append((x, y))
        log(f"z{z}: {len(set(need))} tiles in {len(groups)} requests")
        for lst in groups.values():
            xs = [t[0] for t in lst]; ys = [t[1] for t in lst]; x0, y0 = min(xs), min(ys)
            a = export_mercator(z, x0, y0, max(xs) - x0 + 1, max(ys) - y0 + 1, where)
            for (x, y) in lst:
                tiles[(z, x, y)] = encode_tile(a[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256])

    for z in range(5, 10):  # overview levels straight from the service
        xa, ya = X0 >> (10 - z), Y0 >> (10 - z); xb, yb = (X0 + NX - 1) >> (10 - z), (Y0 + NY - 1) >> (10 - z)
        a = export_mercator(z, xa, ya, xb - xa + 1, yb - ya + 1, REGIONAL)
        for y in range(ya, yb + 1):
            for x in range(xa, xb + 1):
                tiles[(z, x, y)] = encode_tile(a[(y - ya) * 256:(y - ya + 1) * 256, (x - xa) * 256:(x - xa + 1) * 256])
    for x, y in tiles_at(10):
        e, d = block(10, x, y, Z10), block(10, x, y, SD)
        if (e < 0).any() or d.min() <= 40:
            tiles[(10, x, y)] = encode_tile(e)
    add_chunked(11, [(x, y) for x, y in tiles_at(11) if ((block(11, x, y, Z10) < 0).any() and np.nanmin(block(11, x, y, Z10)) > -2600)
                     or (block(11, x, y, SD).min() <= 6 and np.nanmax(block(11, x, y, Z10)) < 200)], REGIONAL, 16)
    need12 = []
    for x, y in tiles_at(12):
        lon, lat = tile_center(12, x, y); canyon = 38.95 <= lat <= 39.85 and -72.9 <= lon <= -71.6
        if (block(12, x, y, SD).min() <= 5 and np.nanmax(block(12, x, y, Z10)) < 40) or canyon:
            need12.append((x, y))
    add_chunked(12, need12, NEARSHORE, 10)
    add_chunked(13, [(x, y) for x, y in tiles_at(13) if NJ_COAST.contains(*tile_center(13, x, y))
                     and block(13, x, y, SD).min() <= 4 and np.nanmax(block(13, x, y, Z10)) < 40], NEARSHORE, 16)
    need14 = [(x, y) for x, y in tiles_at(14) if FOCUS.contains(*tile_center(14, x, y)) and ((block(14, x, y, Z10) > -18) & (block(14, x, y, Z10) < 6)).any()]
    add_chunked(14, need14, NEARSHORE, 16)
    # z15 within 1.2 km of the ocean-connected shoreline of the focus coast
    xs = [t[0] for t in need14]; ys = [t[1] for t in need14]; fx0_, fy0_ = min(xs), min(ys)
    M14 = np.full(((max(ys) - fy0_ + 1) * 256, (max(xs) - fx0_ + 1) * 256), np.nan, np.float32)
    for (x, y) in need14:
        M14[(y - fy0_) * 256:(y - fy0_ + 1) * 256, (x - fx0_) * 256:(x - fx0_ + 1) * 256] = decode_tile(tiles[(14, x, y)])
    np.save(PATHS.cache / "focus_z14_mosaic.npy", M14)
    json.dump(dict(z=14, x0=fx0_, y0=fy0_, nx=M14.shape[1] // 256, ny=M14.shape[0] // 256), open(PATHS.cache / "focus_z14_meta.json", "w"))
    water = np.nan_to_num(M14, nan=5) < 0; lab, _ = ndi.label(water); east = np.unique(lab[:, -1]); east = east[east > 0]
    ocean = lab == east[np.argmax(ndi.sum(water, lab, east))]
    dist = ndi.distance_transform_edt(~(ndi.binary_dilation(ocean) & ~ocean & ~np.isnan(M14))) * tsize(14) / 256 * math.cos(math.radians(39.8))
    need15 = []
    for (x, y) in need14:
        for dy in (0, 1):
            for dx in (0, 1):
                X, Y = 2 * x + dx, 2 * y + dy; i0 = (Y - 2 * fy0_) * 128; j0 = (X - 2 * fx0_) * 128
                if dist[i0:i0 + 128, j0:j0 + 128].min() <= 1200:
                    need15.append((X, Y))
    add_chunked(15, need15, NEARSHORE, 16)
    return write_packs(tiles)


def pack_key(z, x, y) -> str:
    """Packs of up to a few hundred tiles, at most ~7 MB (about 130 files for the whole coast; an artifact version holds
    at most 512 files). The viewer reads one tile out of a pack with an HTTP Range request."""
    if z <= 7:
        return "bl"
    pz = {8: 6, 9: 6, 10: 8, 11: 8, 12: 9, 13: 9, 14: 11, 15: 11}[z]
    return f"b{pz}_{x >> (z - pz)}_{y >> (z - pz)}"     # "b": no name shared with the older, finer grouping


def read_tiles(dem_dir=None) -> tuple[dict, dict]:
    """Every tile of the built pyramid as PNG bytes, keyed (z, x, y), and the index it came from."""
    dem_dir = dem_folder(dem_dir); idx = json.load(open(dem_dir / "index.json")); names = idx["packs"]; texts = {}
    out = {}
    for k, (pi, off, ln) in idx["tiles"].items():
        if pi not in texts:
            texts[pi] = (dem_dir / "p" / f"{names[pi]}.txt").read_text()
        out[tuple(map(int, k.split("/")))] = base64.b64decode(texts[pi][off:off + ln])
    return out, idx


# NOAA Office for Coastal Management's copies of the same NCEI CUDEM files on AWS (Digital Coast; public domain): the
# fallback when the NCEI image service is down. Finest first, as the service's NEARSHORE rule; what neither covers is
# filled from the coarser tiles already in the pyramid (export_tiles' fill).
COG_BUCKET = "https://noaa-nos-coastal-lidar-pds.s3.amazonaws.com/"
COG_SETS = ("dem/NCEI_ninth_Topobathy_2014_8483/", "dem/NCEI_third_Topobathy_2014_8580/")
_COG = {}


def service_up(timeout: float = 30) -> bool:
    """Whether the NCEI image service answers (a 503 or a timeout means it is down)."""
    try:
        return SESSION.get(SERVICE.rsplit("/", 1)[0], params={"f": "json"}, timeout=timeout).status_code == 200
    except Exception:
        return False


def _cog_files() -> list[tuple[str, tuple]]:
    """[(url, (west, south, east, north))] for every CUDEM file in COG_SETS, finest set first, listed once and cached."""
    if "files" in _COG:
        return _COG["files"]
    import re
    cache = PATHS.cache / "cudem_cog_index.json"
    if cache.exists():
        _COG["files"] = [(u, tuple(b)) for u, b in json.load(open(cache))]
        return _COG["files"]
    out = []
    for pre in COG_SETS:
        tok = None
        while True:
            p = {"list-type": "2", "prefix": pre, "max-keys": "1000"}
            if tok:
                p["continuation-token"] = tok
            t = SESSION.get(COG_BUCKET, params=p, timeout=60).text
            for k in sorted(re.findall(r"<Key>([^<]+\.tif)</Key>", t)):
                m = re.search(r"n(\d+)x(\d+)_w(\d+)x(\d+)", k, re.I)
                if m:                                     # name gives the north-west corner of a 0.25-degree tile
                    n = int(m[1]) + int(m[2]) / 100; w = -(int(m[3]) + int(m[4]) / 100)
                    out.append((COG_BUCKET + k, (w, n - 0.25, w + 0.25, n)))
            nt = re.findall(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", t)
            if not nt:
                break
            tok = nt[0]
    json.dump(out, open(cache, "w")); _COG["files"] = out
    return out


def export_mercator_cog(z: int, x0: int, y0: int, nx: int, ny: int) -> np.ndarray:
    """export_mercator(..., NEARSHORE) from the AWS copies of the CUDEM 1/9 and 1/3 arc-second files: bilinear, finest
    first; NaN where neither covers. Matches the service's tiles to a few cm (checked on north and south z13 tiles)."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.vrt import WarpedVRT
    minx, _, _, maxy = tile_bounds(z, x0, y0); _, miny, maxx, _ = tile_bounds(z, x0 + nx - 1, y0 + ny - 1)
    out = np.full((ny * 256, nx * 256), np.nan, np.float32)
    lon0, lat0 = minx / O * 180, math.degrees(2 * math.atan(math.exp(miny / 6378137.0)) - math.pi / 2)
    lon1, lat1 = maxx / O * 180, math.degrees(2 * math.atan(math.exp(maxy / 6378137.0)) - math.pi / 2)
    tr = from_bounds(minx, miny, maxx, maxy, nx * 256, ny * 256)
    for url, (w, s, e, n) in _cog_files():
        if e < lon0 or w > lon1 or n < lat0 or s > lat1 or not np.isnan(out).any():
            continue
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2"), \
                rasterio.open("/vsicurl/" + url) as ds, \
                WarpedVRT(ds, crs="EPSG:3857", transform=tr, width=nx * 256, height=ny * 256, resampling=Resampling.bilinear,
                          src_nodata=ds.nodata, nodata=np.nan) as v:
            a = v.read(1).astype(np.float32)
        a[a < -11000] = np.nan; fill = np.isnan(out) & np.isfinite(a); out[fill] = a[fill]
    return out


def export_tiles(z: int, need, where: str, chunk: int = 16, log=print, cog: bool = False, fill=None) -> dict:
    """Tiles (z, x, y) -> PNG bytes for the listed (x, y), exported in blocks of up to chunk x chunk tiles. Every tile
    exported is also kept in the cache (cache/ncei_tiles/<source hash>/), so a service outage halfway through costs
    nothing already fetched and a rerun asks only for what is missing. cog: read the AWS copies of the CUDEM files
    instead of the service (NEARSHORE only). fill(z, x, y, array): fills what no source covered (NaN) before encoding,
    so a gap never becomes a -5300 m hole."""
    import hashlib
    key = ("cog:" if cog else "") + where
    cdir = PATHS.cache / "ncei_tiles" / hashlib.sha1(key.encode()).hexdigest()[:10]; cdir.mkdir(parents=True, exist_ok=True)
    out, missing = {}, []
    for (x, y) in set(need):
        p = cdir / f"{z}_{x}_{y}.png"
        if p.exists():
            out[(z, x, y)] = p.read_bytes()
        else:
            missing.append((x, y))
    groups = {}
    for (x, y) in missing:
        groups.setdefault((x // chunk, y // chunk), []).append((x, y))
    log(f"z{z}: {len(set(need))} tiles ({len(out)} from the cache) in {len(groups)} {'reads of the AWS copies' if cog else 'requests'}")
    for lst in groups.values():
        xs = [t[0] for t in lst]; ys = [t[1] for t in lst]; x0, y0 = min(xs), min(ys)
        a = (export_mercator_cog(z, x0, y0, max(xs) - x0 + 1, max(ys) - y0 + 1) if cog
             else export_mercator(z, x0, y0, max(xs) - x0 + 1, max(ys) - y0 + 1, where))
        for (x, y) in lst:
            t = a[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256].copy()
            if fill is not None and np.isnan(t).any():
                t = fill(z, x, y, t)
            b = encode_tile(t)
            out[(z, x, y)] = b; (cdir / f"{z}_{x}_{y}.png").write_bytes(b)
    return out


def _nearest_fill(t: np.ndarray) -> np.ndarray:
    """NaN pixels take the nearest valid value (a last resort where no coarser tile covers them either)."""
    m = np.isnan(t)
    if m.all() or not m.any():
        return np.nan_to_num(t, nan=-20.0) if m.all() else t
    idx = ndi.distance_transform_edt(m, return_distances=False, return_indices=True)
    return t[tuple(idx)]


def coast_detail(boxes=None, log=print, dem_dir=None) -> dict:
    """z14 and z15 elevation tiles (NCEI CUDEM 1/9 arc-second, finest first) for the coast boxes outside FOCUS, which
    build_tiles already covers: z14 wherever a tile of the box reaches between -18 and +6 m, z15 within 1.2 km of the
    open-ocean shore (the beaches and the mouths of the inlets; the back bays keep z14). Adds them to the pyramid and
    rewrites every pack (pack_key). Run eo.topo() for each box afterwards to put the 3DEP land lidar in."""
    from . import eo
    dem_dir = dem_folder(dem_dir); tiles, idx = read_tiles(dem_dir); done = {}
    cog = not service_up()
    if cog:
        log("NCEI image service down: reading NOAA's AWS copies of the CUDEM files instead")
    for name in boxes or [b for b in eo.BOXES if b != "focus"]:
        if name == "focus":
            continue
        eo.use_box(name); B = eo.BOXES[name]; E = eo.dem14(); x0, y0, nx, ny = eo.focus14()
        need14 = []
        for j in range(ny):
            for i in range(nx):
                x, y = x0 + i, y0 + j
                if (14, x, y) in tiles or not B.contains(*tile_center(14, x, y)):
                    continue
                blk = E[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256]
                if ((blk > -18) & (blk < 6)).any():
                    need14.append((x, y))
        def fill14(z, x, y, t, E=E, x0=x0, y0=y0):     # gaps from the box's coarser (z12/z13) elevation, then the nearest value
            c = E[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256]
            if c.shape == t.shape:
                m = np.isnan(t) & np.isfinite(c); t[m] = c[m]
            return _nearest_fill(t)
        new = export_tiles(14, need14, NEARSHORE, 8 if cog else 16, log, cog=cog, fill=fill14)
        for (_, x, y), b in new.items():
            E[(y - y0) * 256:(y - y0 + 1) * 256, (x - x0) * 256:(x - x0 + 1) * 256] = decode_tile(b)
        # the open-ocean shore, on a ~15 m grid: water joined to the box's offshore edge (missing tiles offshore count
        # as water), keeping only the part within 500 m of water that is itself 500 m or more from land
        h, w = E.shape[0] // 2, E.shape[1] // 2; E13 = np.nanmean(E[:2 * h, :2 * w].reshape(h, 2, w, 2), (1, 3))
        lat = math.degrees(2 * math.atan(math.exp((O - (y0 + ny / 2) * tsize(14)) / 6378137.0)) - math.pi / 2)
        px = tsize(13) / 256 * math.cos(math.radians(lat)); r = int(round(500 / px))
        nan = np.isnan(E13); lab, _ = ndi.label(nan); off = np.unique(lab[:, -1]); off = off[off > 0]
        water = (np.nan_to_num(E13, nan=1) < 0) | np.isin(lab, off)
        lab, _ = ndi.label(water); east = np.unique(lab[:, -1]); east = east[east > 0]
        need15 = []
        if len(east):
            ocean = lab == east[np.argmax(ndi.sum(water, lab, east))]
            core = ndi.distance_transform_edt(ocean) > r; lab2, _ = ndi.label(core); e2 = np.unique(lab2[:, -1]); e2 = e2[e2 > 0]
            openo = ocean & (ndi.distance_transform_edt(~np.isin(lab2, e2)) <= r)
            shore = ndi.binary_dilation(openo) & ~openo & ~nan
            dist = ndi.distance_transform_edt(~shore) * px
            for (_, x, y) in new:
                for dy in (0, 1):
                    for dx in (0, 1):
                        X, Y = 2 * x + dx, 2 * y + dy; i0 = (Y - 2 * y0) * 64; j0 = (X - 2 * x0) * 64
                        if dist[i0:i0 + 64, j0:j0 + 64].min() <= 1200:
                            need15.append((X, Y))
        def fill15(z, x, y, t, new=new):                # gaps from the z14 tile above it, doubled
            p = new.get((14, x // 2, y // 2)) or tiles.get((14, x // 2, y // 2))
            if p is not None:
                c = decode_tile(p)[(y % 2) * 128:(y % 2 + 1) * 128, (x % 2) * 128:(x % 2 + 1) * 128].repeat(2, 0).repeat(2, 1)
                m = np.isnan(t); t[m] = c[m]
            return _nearest_fill(t)
        new.update(export_tiles(15, need15, NEARSHORE, 8 if cog else 16, log, cog=cog, fill=fill15))
        tiles.update(new); done[name] = dict(z14=len(need14), z15=len(need15))
        p = eo.C("eo_dem14.npy")
        if p.exists():
            p.unlink()                                   # the box's elevation as the map shows it has changed
        log(f"{name}: {len(need14)} z14 and {len(need15)} z15 tiles")
    eo.use_box("focus")
    if cog:      # say where the new detail tiles came from
        line = "NOAA NCEI CUDEM 1/9 and 1/3 arc-second, read from NOAA Office for Coastal Management's copies on AWS (z14/z15 outside the focus box)"
        idx["sources"] = [s for s in idx.get("sources", []) if "Office for Coastal Management" not in s] + [line]
    meta = write_packs(tiles, idx, dem_dir)
    log("elevation packs:", len(meta["packs"]), "files,", len(meta["tiles"]), "tiles")
    return done


def write_packs(tiles: dict, keep: dict | None = None, out=None) -> dict:
    """Each tile's PNG is base64-encoded (artifact hosting serves text, not raw binary) and appended to its pack,
    dem/p/<key>.txt. index.json maps "z/x/y" -> [pack number, character offset, length], so the page can fetch a single
    tile with an HTTP Range request, or the whole (small) pack where ranges are not supported."""
    packs: dict[str, list] = {}
    for (z, x, y), b in tiles.items():
        packs.setdefault(pack_key(z, x, y), []).append(((z, x, y), b))
    out = dem_folder(out); (out / "p").mkdir(parents=True, exist_ok=True)
    names = sorted(packs); index = {}
    for old in (out / "p").glob("*.txt"):          # packs of an earlier grouping
        if old.stem not in packs:
            old.unlink()
    for pi, key in enumerate(names):
        parts, off = [], 0
        for (z, x, y), b in sorted(packs[key]):
            s = base64.b64encode(b).decode("ascii"); index[f"{z}/{x}/{y}"] = [pi, off, len(s)]; off += len(s); parts.append(s)
        (out / "p" / f"{key}.txt").write_text("".join(parts))
    counts = {}
    for (z, _, _) in tiles:
        counts[z] = counts.get(z, 0) + 1
    meta = dict(encoding=dict(redFactor=25.6, greenFactor=0.1, blueFactor=0.000390625, baseShift=DEM_SHIFT), counts=counts,
                format="per-tile base64 ranges", packs=names, tiles=index, focus=FOCUS.__dict__, built=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()))
    for k in ("sources", "beach", "land"):              # what earlier steps recorded about the tiles they changed
        if keep and k in keep:
            meta[k] = keep[k]
    json.dump(meta, open(out / "index.json", "w"), separators=(",", ":"))
    return meta


def training_channels(dem: np.ndarray, dx_m: float, dy_m: float, period_s: float = 10.0) -> dict[str, np.ndarray]:
    """The six bathymetry channels used by the v2 training code, from any DEM grid (elevation, m, negative below MSL)."""
    depth = np.clip(-dem, 0, None)
    ocean = (dem < 0).astype(np.float32)
    dzdy, dzdx = np.gradient(depth, dy_m, dx_m)
    g = 9.81; w = 2 * np.pi / period_s; k0 = w * w / g; x = k0 * np.maximum(depth, 0.01)
    kh = np.where(x > 20, x, x / np.sqrt(np.tanh(x)))
    return dict(ocean_mask=ocean, log_depth=np.log1p(depth), dz_dlat=dzdy, dz_dlon=dzdx,
                shallow_shoaling_index=(1 - np.tanh(kh)) * ocean, shelf_slope_mag=np.hypot(dzdx, dzdy))


def beach_lidar_update(dem_dir=None, log=print) -> int:
    """Put the newest USACE NCMP topobathy lidar (2017 coast-wide; 2020 / 2022 at Holgate) into the viewer's z12-z15
    elevation tiles on the beach and inner surf zone, so the map shows the same beach and bars the surf model uses
    (CUDEM there predates the 2015-2018 beach fills). Feathered over 4 px at the edge of the lidar coverage.
    Needs usace2017_z14.npy / usace2020_z14.npy / usace2022_z14.npy and focus_z14_meta.json in the cache.
    Rewrites only the packs that hold changed tiles. Returns the number of tiles changed."""
    from scipy import ndimage as nd
    dem_dir = dem_folder(dem_dir); idx = json.load(open(dem_dir / "index.json")); names = idx["packs"]; T = idx["tiles"]
    fm = json.load(open(PATHS.cache / "focus_z14_meta.json")); fx0, fy0 = fm["x0"], fm["y0"]
    LID = None
    for yr in (2017, 2020, 2022):
        p = PATHS.cache / f"usace{yr}_z14.npy"
        if p.exists():
            a = np.load(p); LID = np.full(a.shape, np.nan, np.float32) if LID is None else LID; m = np.isfinite(a); LID[m] = a[m]
    if LID is None:
        log("beach lidar update skipped: no lidar grids"); return 0
    H, W = LID.shape; packs = {}
    def b64(k):
        pi, off, ln = T[k]
        if pi not in packs:
            packs[pi] = (dem_dir / "p" / f"{names[pi]}.txt").read_text()
        return packs[pi][off:off + ln]
    def block(z, x, y):
        if z == 14:
            i0, j0 = (y - fy0) * 256, (x - fx0) * 256
            return LID[i0:i0 + 256, j0:j0 + 256] if 0 <= i0 and 0 <= j0 and i0 + 256 <= H and j0 + 256 <= W else None
        if z == 15:
            i0, j0 = (y - 2 * fy0) * 128, (x - 2 * fx0) * 128
            if i0 < 0 or j0 < 0 or i0 + 129 > H or j0 + 129 > W:
                return None
            b = LID[i0:i0 + 129, j0:j0 + 129]; m = np.isfinite(b).astype(np.float32); g = np.clip((np.arange(256) + .5) / 2 - .5, 0, 128); G2 = np.meshgrid(g, g, indexing="ij")
            vi = nd.map_coordinates(np.nan_to_num(b), G2, order=1); mi = nd.map_coordinates(m, G2, order=1)
            return np.where(mi > .99, vi / np.maximum(mi, 1e-6), np.nan).astype(np.float32)
        f = 2 ** (14 - z); i0, j0 = (y * f - fy0) * 256, (x * f - fx0) * 256
        if i0 + 256 * f <= 0 or j0 + 256 * f <= 0 or i0 >= H or j0 >= W:
            return None
        blk = np.full((256 * f, 256 * f), np.nan, np.float32); a0, b0 = max(0, i0), max(0, j0); a1, b1 = min(H, i0 + 256 * f), min(W, j0 + 256 * f)
        blk[a0 - i0:a1 - i0, b0 - j0:b1 - j0] = LID[a0:a1, b0:b1]; r = blk.reshape(256, f, 256, f); cnt = np.isfinite(r).sum((1, 3))
        return np.where(cnt >= f * f * .75, np.nansum(r, (1, 3)) / np.maximum(cnt, 1), np.nan).astype(np.float32)
    changed = {}
    for k in T:
        z, x, y = map(int, k.split("/"))
        if z < 12:
            continue
        L = block(z, x, y)
        if L is None or not np.isfinite(L).any():
            continue
        old = decode_tile(base64.b64decode(b64(k))).astype(np.float32); m = np.isfinite(L); w = np.clip(nd.distance_transform_edt(m) / 4.0, 0, 1)
        changed[k] = base64.b64encode(encode_tile(np.where(m, w * L + (1 - w) * old, old))).decode("ascii")
    byp = {}
    for k, (pi, off, ln) in T.items():
        byp.setdefault(pi, []).append(k)
    newT = {}
    for pi, keys in byp.items():
        keys.sort(key=lambda k: T[k][1]); off = 0; parts = []
        for k in keys:
            s = changed.get(k) or b64(k); newT[k] = [pi, off, len(s)]; off += len(s); parts.append(s)
        if any(k in changed for k in keys):
            (dem_dir / "p" / f"{names[pi]}.txt").write_text("".join(parts))
    idx["tiles"] = newT; idx["beach"] = "USACE NCMP topobathy lidar 2017 (2020/2022 at Holgate) on the beach and inner surf zone"
    json.dump(idx, open(dem_dir / "index.json", "w"), separators=(",", ":"))
    log("beach lidar in", len(changed), "tiles")
    return len(changed)
