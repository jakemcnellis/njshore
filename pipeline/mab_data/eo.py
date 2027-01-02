"""Satellite layers for the New Jersey coast, Sandy Hook to Cape May, in four boxes (BOXES), refreshed daily; land
elevation (the lidar join) for the focus box (Manasquan Inlet to Little Egg Inlet) only.

  optical()  newest cloud-free Sentinel-2 / Landsat scene over the box as true-colour map tiles, and an NDWI water /
             land mask from every clear scene of the last 90 days (how often each ~15 m cell was water), flagged where
             it disagrees with the elevation survey (new islands such as Horseshoe Island, land lost since the survey).
  radar()    newest Sentinel-1 RTC radar pass (VV) as map tiles and, on the ocean beach, sand marked wet or dry from the
             same pass. Radar sees through clouds. The wet/dry marking is experimental.
  topo()     USGS 3DEP lidar (2 m bare earth) on land, Copernicus GLO-30 as gap fill, joined to the CUDEM seafloor in the
             viewer's z12-z15 elevation tiles: the newest survey wins, feathered where sources meet.

Imagery and lidar come from Microsoft Planetary Computer (public STAC, short-lived SAS tokens). Every layer records the
acquisition time of what it shows, and the viewer prints it on the layer.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.errors import RasterioIOError
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from scipy import ndimage as ndi

from .config import FOCUS, MHW_NAVD88, PATHS, Box
from .net import SESSION

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
O = 20037508.342789244
BBOX = [FOCUS.lon0, FOCUS.lat0, FOCUS.lon1, FOCUS.lat1]
# The coast in four boxes. "focus" (Manasquan to Little Egg Inlet) is the survey box: its grid comes from dem.py and it
# has the lidar join. The others get the satellite layers on their own z14 grids, with the NCEI 1/9 arc-second
# elevation the map already shows there (z13) for the beach and new-land checks.
BOXES = {"focus": FOCUS,
         "north": Box(-74.10, 40.13, -73.95, 40.48),     # Sea Girt to Sandy Hook
         "south1": Box(-74.62, 39.25, -74.26, 39.46),    # Brigantine and Atlantic City to Ocean City's north end
         "south2": Box(-74.99, 38.91, -74.52, 39.25)}    # Ocean City to Cape May Point
BOX_NAMES = {"focus": "Manasquan Inlet to Little Egg Inlet", "north": "Sea Girt to Sandy Hook", "south1": "Brigantine to Ocean City",
             "south2": "Ocean City to Cape May"}
BOX = "focus"


def use_box(name: str) -> None:
    """Point every function here at one box: its search bbox, its z14 grid, its cache files and its output folders."""
    global BOX, BBOX
    b = BOXES[name]; BOX = name; BBOX = [b.lon0, b.lat0, b.lon1, b.lat1]


def sfx() -> str:
    return "" if BOX == "focus" else "_" + BOX


def C(name: str) -> Path:
    """This box's cache file: eo_freq13.npy for the focus box, eo_freq13_north.npy for the north box, ..."""
    stem, ext = os.path.splitext(name)
    return PATHS.cache / f"{stem}{sfx()}{ext}"
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MULTIPLEX="YES", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
           VSI_CACHE="TRUE", VSI_CACHE_SIZE=str(64 << 20), GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="3", GDAL_CACHEMAX=512,
           CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff,.vrt")   # Sentinel-1 files end in .tiff; other modules allow only .tif
S2B = dict(g="B03", n="B08", s="B11", q="SCL", r="B04", b="B02")
LSB = dict(g="green", n="nir08", s="swir16", q="qa_pixel", r="red", b="blue")
_TOK: dict[str, tuple[str, float]] = {}


# ----------------------------------------------------------------------------------------------- access and grids
def sign(href: str, coll: str) -> str:
    """Planetary Computer assets are read with a short-lived SAS token per collection (anonymous, no key)."""
    t = _TOK.get(coll)
    if not t or t[1] < time.time() + 300:
        j = SESSION.get(f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{coll}", timeout=60).json()
        try:   # the token says when it expires (some last only minutes)
            exp = datetime.fromisoformat(j["msft:expiry"].replace("Z", "+00:00")).timestamp()
        except Exception:
            exp = time.time() + 900
        _TOK[coll] = t = (j["token"], exp)
    return href.split("?")[0] + "?" + t[0]


def search(coll: str, days: int | None = None, query: dict | None = None, bbox=None, limit: int = 500) -> list:
    from pystac_client import Client
    dt = None
    if days:
        now = datetime.now(timezone.utc); dt = f"{now - timedelta(days=days):%Y-%m-%dT%H:%M:%SZ}/{now:%Y-%m-%dT%H:%M:%SZ}"
    for attempt in range(4):
        try:
            return list(Client.open(STAC).search(collections=[coll], bbox=bbox or BBOX, datetime=dt, query=query, max_items=limit).items())
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def focus14():
    """The box's z14 tile origin and size in tiles (the grid every layer here is built on): the survey mosaic's grid
    for the focus box, the tiles covering the bbox for the others."""
    if BOX != "focus":
        n = 2 ** 14; tx = lambda lon: int((lon + 180) / 360 * n)
        ty = lambda lat: int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n)
        x0, x1, y0, y1 = tx(BBOX[0]), tx(BBOX[2]), ty(BBOX[3]), ty(BBOX[1])
        return x0, y0, x1 - x0 + 1, y1 - y0 + 1
    fm = json.load(open(PATHS.cache / "focus_z14_meta.json"))
    if "nx" in fm:
        return fm["x0"], fm["y0"], fm["nx"], fm["ny"]
    h, w = np.load(PATHS.cache / "focus_z14_mosaic.npy", mmap_mode="r").shape
    return fm["x0"], fm["y0"], w // 256, h // 256


def grid(z: int):
    """The focus box as a web-mercator grid at zoom z: (transform, width, height, x0 px, y0 px) in 256-px tile pixels."""
    x0, y0, nx, ny = focus14(); f = 2.0 ** (z - 14); res = 2 * O / (256 * 2 ** z)
    px0, py0 = x0 * 256 * f, y0 * 256 * f
    return Affine(res, 0, -O + px0 * res, 0, -res, O - py0 * res), int(round(nx * 256 * f)), int(round(ny * 256 * f)), int(round(px0)), int(round(py0))


def px_m(z: int, lat: float = 39.8) -> float:
    return 2 * O / (256 * 2 ** z) * math.cos(math.radians(lat))


def merc(lon, lat):
    return np.asarray(lon) * O / 180.0, np.log(np.tan((90 + np.asarray(lat)) * np.pi / 360)) * 6378137.0


def win_for(bbox, z: int, pad: int = 4):
    """Rows/cols (r0, r1, c0, c1) of the zoom-z focus grid covering a lon/lat bbox, or None if they do not overlap."""
    tr, W, H, _, _ = grid(z); res = tr.a
    (x0, x1), (y0, y1) = merc([bbox[0], bbox[2]], [bbox[1], bbox[3]])
    c0 = max(0, int(math.floor((x0 - tr.c) / res)) - pad); c1 = min(W, int(math.ceil((x1 - tr.c) / res)) + pad)
    r0 = max(0, int(math.floor((tr.f - y1) / res)) - pad); r1 = min(H, int(math.ceil((tr.f - y0) / res)) + pad)
    return (r0, r1, c0, c1) if r1 > r0 and c1 > c0 else None


def read(href: str, z: int, resampling=Resampling.bilinear, dtype: str = "float32", src_nodata=None, win=None, overview=None):
    """One raster band warped onto the zoom-z focus grid (or the window win=(r0, r1, c0, c1) of it). Retries a failed
    read with a fresh token (Planetary Computer tokens can expire mid-run; storage can answer 5xx)."""
    for attempt in range(4):
        try:
            return _read(href, z, resampling, dtype, src_nodata, win, overview)
        except rasterio.errors.RasterioIOError:
            if attempt == 3:
                raise
            time.sleep(4 * (attempt + 1))
            coll = next((c for c, h in (("sentinel-1-rtc", "sentinel1"), ("sentinel-2-l2a", "sentinel2"), ("landsat-c2-l2", "landsat"), ("3dep-lidar-dtm", "3dep"), ("cop-dem-glo-30", "cop")) if h in href), None)
            if coll:
                _TOK.pop(coll, None); href = sign(href, coll)


def _read(href, z, resampling, dtype, src_nodata, win, overview):
    tr, W, H, _, _ = grid(z)
    out_nd = np.nan if np.dtype(dtype).kind == "f" else 0
    with rasterio.Env(**ENV):
        with (rasterio.open(href) if overview is None else rasterio.open(href, overview_level=overview)) as src:
            nd = src.nodata if src_nodata is None else src_nodata
            with WarpedVRT(src, crs="EPSG:3857", transform=tr, width=W, height=H, resampling=resampling, src_nodata=nd,
                           nodata=out_nd, dtype=dtype) as v:
                return v.read(1, window=None if win is None else Window(win[2], win[0], win[3] - win[2], win[1] - win[0]))


def taper(r0, c0, h, w, H, W, n) -> np.ndarray:
    """0 at the focus-grid border rising to 1 over n px: the window (r0, c0, h, w) of an H x W grid. New elevation fades
    into the old at the box edge, so the edge of the box never shows as a seam."""
    r = np.arange(r0, r0 + h, dtype=np.float32)[:, None]; c = np.arange(c0, c0 + w, dtype=np.float32)[None, :]
    return np.clip(np.minimum(np.minimum(r, H - 1 - r), np.minimum(c, W - 1 - c)) / max(n, 1), 0, 1)


def b64z(a: np.ndarray) -> str:
    return base64.b64encode(zlib.compress(np.ascontiguousarray(a).tobytes(), 9)).decode("ascii")


# ----------------------------------------------------------------------------------------------- tiles and packs
def cut_tiles(img: np.ndarray, z: int, keep=None):
    """256-px map tiles (x, y, block) of a zoom-z focus-grid image; tiles at the grid edge are padded with zeros."""
    _, W, H, px0, py0 = grid(z)
    for ty in range(py0 // 256, (py0 + H - 1) // 256 + 1):
        for tx in range(px0 // 256, (px0 + W - 1) // 256 + 1):
            if keep is not None and (tx, ty) not in keep:
                continue
            r0, c0 = ty * 256 - py0, tx * 256 - px0
            blk = np.zeros((256, 256) + img.shape[2:], img.dtype)
            a0, b0, a1, b1 = max(0, r0), max(0, c0), min(H, r0 + 256), min(W, c0 + 256)
            blk[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = img[a0:a1, b0:b1]
            yield tx, ty, blk


def webp(rgba: np.ndarray, q: int = 78) -> bytes:
    from PIL import Image
    im = Image.fromarray(np.ascontiguousarray(rgba[..., :3]), "RGB") if rgba[..., 3].min() == 255 else Image.fromarray(np.ascontiguousarray(rgba), "RGBA")
    buf = io.BytesIO(); im.save(buf, "WEBP", quality=q, method=4); return buf.getvalue()


def avif(rgba: np.ndarray, q: int = 50) -> bytes:
    """A photo or radar tile: as good as webp at 78 and a third smaller."""
    from PIL import Image, features
    if not features.check("avif"): return webp(rgba)
    im = Image.fromarray(np.ascontiguousarray(rgba[..., :3]), "RGB") if rgba[..., 3].min() == 255 else Image.fromarray(np.ascontiguousarray(rgba), "RGBA")
    buf = io.BytesIO(); im.save(buf, "AVIF", quality=q, speed=7); return buf.getvalue()


def down2(rgba: np.ndarray) -> np.ndarray:
    """Half-size RGBA, averaging colour over the opaque pixels only (no dark fringe at no-data edges)."""
    H, W = rgba.shape[:2]; out = np.zeros((H // 2, W // 2, 4), np.uint8)
    for r in range(0, H, 2048):
        blk = rgba[r:r + 2048]; h = blk.shape[0]
        a = (blk[..., 3:4] > 127).astype(np.float32); c = blk[..., :3].astype(np.float32) * a
        cs = c.reshape(h // 2, 2, W // 2, 2, 3).sum((1, 3)); n = a.reshape(h // 2, 2, W // 2, 2, 1).sum((1, 3))
        o = out[r // 2:(r + h) // 2]; o[..., :3] = np.clip(cs / np.maximum(n, 1e-6) + .5, 0, 255).astype(np.uint8); o[..., 3] = np.where(n[..., 0] >= 2, 255, 0)
    return out


def pyramid(rgba14: np.ndarray, keep14: set, zmin: int = 10, q: int = 50, log=print) -> dict:
    """Tiles z14 (only where keep14) down to zmin (all), from one z14 focus-grid RGBA image."""
    tiles = {}; img = rgba14
    for z in range(14, zmin - 1, -1):
        for x, y, blk in cut_tiles(img, z, keep14 if z == 14 else None):
            if blk[..., 3].max() > 0:
                tiles[(z, x, y)] = avif(blk, q)
        if z > zmin:
            img = down2(img)
    log("  tiles", {z: sum(1 for k in tiles if k[0] == z) for z in range(zmin, 15)}, f"{sum(map(len, tiles.values())) / 1e6:.1f} MB")
    return tiles


def write_packs(tiles: dict, out_dir: Path) -> dict:
    """Tiles base64-encoded into packs by z10 parent (z12-z14) or one pack for z<=11, as the elevation tiles are."""
    key = lambda z, x, y: "lo" if z <= 11 else f"{x >> (z - 10)}_{y >> (z - 10)}"
    packs: dict[str, list] = {}
    for (z, x, y), b in tiles.items():
        packs.setdefault(key(z, x, y), []).append(((z, x, y), b))
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.txt"):
        old.unlink()
    names = sorted(packs); index = {}
    for pi, k in enumerate(names):
        parts, off = [], 0
        for (z, x, y), b in sorted(packs[k]):
            s = base64.b64encode(b).decode("ascii"); index[f"{z}/{x}/{y}"] = [pi, off, len(s)]; off += len(s); parts.append(s)
        (out_dir / f"{k}.txt").write_text("".join(parts))
    return dict(path=str(out_dir.relative_to(PATHS.web)).replace(os.sep, "/"), packs=names, tiles=index,
                zooms=sorted({z for z, _, _ in tiles}))


def coast_tiles14(freq13: np.ndarray) -> set:
    """z14 tiles that hold a shoreline (water and land within the tile), grown by one tile: where z14 detail matters."""
    _, W, H, px0, py0 = grid(13); f = np.nan_to_num(freq13, nan=1.0)
    water = f >= 0.5; shore = water ^ ndi.binary_erosion(water, iterations=1, border_value=1)
    keep = set()
    rr, cc = np.nonzero(shore)
    for gy, gx in {(int((py0 + r) // 128), int((px0 + c) // 128)) for r, c in zip(rr[::3], cc[::3])}:
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                keep.add((gx + dx, gy + dy))
    return keep


# ----------------------------------------------------------------------------------------------- optical
def _scenes(days: int, log=print) -> list[dict]:
    s2 = search("sentinel-2-l2a", days, query={"eo:cloud_cover": {"lt": 60}})
    ls = search("landsat-c2-l2", days, query={"eo:cloud_cover": {"lt": 60}, "platform": {"in": ["landsat-8", "landsat-9"]}})
    g: dict[tuple, list] = {}
    for it in s2 + ls:
        g.setdefault((it.collection_id, it.properties.get("platform", "").lower(), it.datetime.strftime("%Y-%m-%d")), []).append(it)
    out = [dict(coll=c, platform=p, date=d, items=its, dt=min(i.datetime for i in its)) for (c, p, d), its in g.items()]
    log("optical: %d Sentinel-2 and %d Landsat items in %d days -> %d scenes" % (len(s2), len(ls), days, len(out)))
    return sorted(out, key=lambda s: s["dt"], reverse=True)


def _is_s2(sc):
    return sc["coll"] == "sentinel-2-l2a"


def _clear(sc, q: np.ndarray) -> np.ndarray:
    if _is_s2(sc):  # SCL: 0 no data, 1 saturated, 3 cloud shadow, 8/9 cloud, 10 cirrus, 11 snow
        return (q > 0) & ~np.isin(q, (1, 3, 8, 9, 10, 11))
    q = q.astype(np.uint16)  # QA_PIXEL bits: 0 fill, 1 dilated cloud, 2 cirrus, 3 cloud, 4 shadow, 5 snow
    return (q > 1) & ((q & 63) == 0)


def _covered(sc, q):
    return (q > 1) if not _is_s2(sc) else (q > 0)


def _refl(sc, dn: np.ndarray) -> np.ndarray:
    dn = dn.astype(np.float32); dn[dn == 0] = np.nan
    if _is_s2(sc):
        off = 1000.0 if float(sc["items"][0].properties.get("s2:processing_baseline") or 0) >= 4 else 0.0
        return (dn - off) * 1e-4
    return dn * 2.75e-5 - 0.2


def _screen(sc) -> dict:
    """Coverage of the box, and the clear share of what is covered, from the scene's own cloud mask at ~60 m."""
    B = S2B if _is_s2(sc) else LSB; tot = None
    for it in sc["items"]:
        q = read(sign(it.assets[B["q"]].href, sc["coll"]), 11, Resampling.nearest, dtype="uint16", src_nodata=0)
        tot = q if tot is None else np.where(_covered(sc, tot), tot, q)
    cov = _covered(sc, tot); sc.update(cover=float(cov.mean()), clear=float(_clear(sc, tot).sum() / max(1, cov.sum())))
    return sc


def _bands(sc, keys) -> dict:
    """The scene's bands on the z14 grid (uint16 DN; several tiles of one pass merged)."""
    B = S2B if _is_s2(sc) else LSB; out = {}
    for it in sc["items"]:
        def one(k):
            return k, read(sign(it.assets[B[k]].href, sc["coll"]), 14, Resampling.nearest if k == "q" else Resampling.bilinear, dtype="uint16", src_nodata=0)
        with ThreadPoolExecutor(len(keys)) as ex:
            for k, a in ex.map(one, keys):
                out[k] = a if k not in out else np.where(out[k] > 0, out[k], a)
    return out


def _otsu(v: np.ndarray, lo=-0.5, hi=0.6) -> float:
    v = v[(v > lo) & (v < hi)]
    if v.size < 1000:
        return 0.0
    h, e = np.histogram(v, 220, (lo, hi)); c = (e[:-1] + e[1:]) / 2; w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = ((h * c).sum() - np.cumsum(h * c)) / np.maximum(w1, 1)
    t = float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])
    return t if -0.15 < t < 0.25 else 0.0   # no clear split between water and land in this scene: the usual NDWI 0


def _tone(r, g, b) -> np.ndarray:
    """Surface reflectance to display RGB with a soft shoulder (sand stays sand-coloured, water stays dark)."""
    rgb = np.stack([r, g, b], -1)
    y = 1 - np.exp(-np.clip(np.nan_to_num(rgb), 0, 1.2) * 4.6)
    return (np.clip(y, 0, 1) ** 0.92 * 255 + .5).astype(np.uint8)


def optical(days: int = 90, max_scenes: int = 16, log=print, force: bool = False) -> dict:
    """Newest cloud-free scene as true colour, and water frequency from all clear scenes (NDWI, with MNDWI for foam).
    Skips the downloads when the usable scenes are the same as last time (most days there is no new clear pass)."""
    t0 = time.time(); scenes = _scenes(days, log)
    with ThreadPoolExecutor(6) as ex:
        scenes = list(ex.map(_screen, scenes))
    ok = [s for s in scenes if s["cover"] >= 0.25 and s["clear"] >= 0.3]
    photo = next((s for s in ok if s["cover"] >= 0.9 and s["clear"] >= 0.97), None) or max(ok, key=lambda s: (s["clear"] * s["cover"], s["dt"]))
    use = ok[:max_scenes] if photo in ok[:max_scenes] else ok[:max_scenes - 1] + [photo]
    log("optical: %d usable scenes; the clearest new one %s %s (cover %.2f, clear %.3f)" % (len(ok), photo["platform"], photo["dt"], photo["cover"], photo["clear"]))
    ids = sorted(i.id for sc in use for i in sc["items"]); prev = C("eo_optical.json")
    if not force and prev.exists() and (C("eo_freq13.npy")).exists() and json.load(open(prev)).get("used_ids") == ids:
        log("optical: no new clear scene since the last run; layers kept"); mask_codes(log=log); return json.load(open(prev))["photo"]
    _, W14, H14, _, _ = grid(14); WS = np.zeros((H14 // 2, W14 // 2), np.float32); VS = np.zeros_like(WS); rec = []
    rgba = None
    for sc in use:
        want = sc is photo; t1 = time.time()
        b = _bands(sc, ["g", "n", "s", "q"] + (["r", "b"] if want else []))
        G, N, S = _refl(sc, b["g"]), _refl(sc, b["n"]), _refl(sc, b["s"]); valid = _clear(sc, b["q"]) & np.isfinite(G) & np.isfinite(N)
        nd = np.where(valid, (G - N) / np.maximum(G + N, 1e-3), np.nan); mnd = (G - np.nan_to_num(S, nan=1)) / np.maximum(G + np.nan_to_num(S, nan=1), 1e-3)
        thr = _otsu(nd[valid][::7])
        water = valid & ((nd > thr) | ((mnd > 0.35) & (nd > -0.2)))
        w = 1.0 if _is_s2(sc) else 0.33   # Landsat pixels are 9x the area of Sentinel-2's: count them a third
        VS += w * valid.reshape(H14 // 2, 2, W14 // 2, 2).sum((1, 3)); WS += w * water.reshape(H14 // 2, 2, W14 // 2, 2).sum((1, 3))
        rec.append(dict(date=sc["date"], t=sc["dt"].strftime("%Y-%m-%dT%H:%MZ"), platform=_plat(sc), clear=round(float(valid.mean() / max(1e-6, _covered(sc, b["q"]).mean())), 3), thr=round(thr, 3)))
        if want:
            R = _refl(sc, b["r"]); Bb = _refl(sc, b["b"]); rgba = np.zeros((H14, W14, 4), np.uint8)
            for r0 in range(0, H14, 1024):
                sl = slice(r0, r0 + 1024); rgba[sl, :, :3] = _tone(R[sl], G[sl], Bb[sl]); rgba[sl, :, 3] = np.where(np.isfinite(G[sl]) & (b["g"][sl] > 0), 255, 0)
            bare = valid & (((N - R) / np.maximum(N + R, 1e-3)) < 0.2) & (nd < thr)
            np.save(C("eo_bare14.npy"), np.packbits(bare))
            np.save(C("eo_bright14.npy"), np.packbits(np.nan_to_num((R + G + Bb) / 3, nan=0) > 0.08)); del R, Bb
        log("  %s %s: clear %.2f, NDWI threshold %.2f (%.0fs)" % (sc["date"], _plat(sc), rec[-1]["clear"], thr, time.time() - t1))
        del b, G, N, S, nd, mnd, water, valid
    freq = np.where(VS >= 4 * 1.5, WS / np.maximum(VS, 1e-6), np.nan).astype(np.float32)
    np.save(C("eo_freq13.npy"), freq.astype(np.float16))
    keep = coast_tiles14(freq)
    nw = C("eo_newest.json")                                # the photo of the map is the newest look at every spot (passes.py); only a box without one yet gets this scene
    if nw.exists(): meta = json.loads(nw.read_text())["photo"]
    else:
        meta = dict(platform=_plat(photo), datetime=photo["dt"].strftime("%Y-%m-%dT%H:%M:%SZ"), ids=[i.id for i in photo["items"]],
                    cover=round(photo["cover"], 3), clear=round(photo["clear"], 4), res="10 m" if _is_s2(photo) else "30 m",
                    src=("ESA Copernicus Sentinel-2 L2A" if _is_s2(photo) else "USGS Landsat Collection 2 Level-2") + " via Microsoft Planetary Computer",
                    tiles=write_packs(pyramid(rgba, keep, log=log), PATHS.web / "eo" / ("photo" + sfx())))
    del rgba
    water = dict(scenes=rec, n_s2=sum(1 for r in rec if r["platform"].startswith("Sentinel")), n_landsat=sum(1 for r in rec if r["platform"].startswith("Landsat")),
                 first=min(r["date"] for r in rec), last=max(r["date"] for r in rec), days=days)
    json.dump(dict(photo=meta, scene=dict(platform=_plat(photo), ids=[i.id for i in photo["items"]]), water=water, used_ids=ids), open(C("eo_optical.json"), "w"), default=str)
    mask_codes(log=log)
    log("optical done in %.0fs" % (time.time() - t0))
    return meta


def photo_bright(log=print) -> None:
    """eo_bright14.npy for the current photo scene (optical() writes it too): mean visible reflectance > 0.08."""
    P = json.load(open(C("eo_optical.json"))); P = P.get("scene") or P["photo"]; ids = P["ids"]
    coll = "sentinel-2-l2a" if P["platform"].startswith("Sentinel") else "landsat-c2-l2"
    from pystac_client import Client
    its = list(Client.open(STAC).search(collections=[coll], ids=ids).items())
    sc = dict(coll=coll, platform=P["platform"].lower(), items=its)
    b = _bands(sc, ["r", "g", "b"]); m = (_refl(sc, b["r"]) + _refl(sc, b["g"]) + _refl(sc, b["b"])) / 3
    np.save(C("eo_bright14.npy"), np.packbits(np.nan_to_num(m, nan=0) > 0.08)); log("photo brightness saved from", ids)


def _plat(sc) -> str:
    p = sc["platform"]
    return ("Sentinel-" + p.split("-", 1)[1].upper()) if p.startswith("sentinel") else ("Landsat " + p.split("-")[-1])


def dem14() -> np.ndarray:
    """The z14 elevation of the box as the map shows it: for the focus box the survey mosaic (land-lidar version once
    topo() has run); for the others the map's own tiles (z14 where built, else z13, else z12) put onto the z14 grid, kept
    in the cache until the tiles change."""
    if BOX == "focus":
        p = PATHS.cache / "focus_z14_land.npy"
        return np.load(p if p.exists() else PATHS.cache / "focus_z14_mosaic.npy")
    p = C("eo_dem14.npy"); dem_dir = Path(os.environ.get("MAB_DEM_DIR") or PATHS.web_dem)
    if p.exists() and p.stat().st_mtime >= (dem_dir / "index.json").stat().st_mtime:
        return np.load(p).astype(np.float32)
    from .dem import decode_tile
    ix = json.load(open(dem_dir / "index.json"))
    packs, T = ix["packs"], ix["tiles"]; texts = {}
    x0, y0, nx, ny = focus14(); E = np.full((ny * 256, nx * 256), np.nan, np.float32)
    for z in (12, 13, 14):                              # each finer zoom written over the coarser, so the finer survey wins
        f = 2 ** (14 - z); s = 256 * f
        for ty in range(y0 // f, (y0 + ny - 1) // f + 1):
            for tx in range(x0 // f, (x0 + nx - 1) // f + 1):
                e = T.get(f"{z}/{tx}/{ty}")
                if not e:
                    continue
                name = packs[e[0]]
                if name not in texts:
                    texts[name] = (dem_dir / "p" / f"{name}.txt").read_text()
                a = decode_tile(base64.b64decode(texts[name][e[1]:e[1] + e[2]])).astype(np.float32)
                a = np.repeat(np.repeat(a, f, 0), f, 1)
                r0, c0 = ty * s - y0 * 256, tx * s - x0 * 256
                ra, ca, rb, cb = max(0, r0), max(0, c0), min(E.shape[0], r0 + s), min(E.shape[1], c0 + s)
                if rb > ra and cb > ca:
                    E[ra:rb, ca:cb] = a[ra - r0:rb - r0, ca - c0:cb - c0]
    np.save(p, E.astype(np.float16))
    return E


def _sea_connected(wet: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """The part of `wet` joined to the open sea: components (bridged across gaps up to ~30 m, so bridges and culverts do
    not cut off a bay) that reach the box's east-most columns with a clear view, which lie offshore in every box, plus the
    largest one. Lakes and ponds behind the dunes are left out: their surveyed surface sits above sea level, which would
    otherwise read as lost land."""
    lab, n = ndi.label(ndi.binary_dilation(wet, np.ones((3, 3), bool)))
    if not n:
        return np.zeros_like(wet)
    cols = np.flatnonzero(ok.any(0)); keep = set(np.unique(lab[:, cols[-3:]]).tolist()) - {0} if len(cols) else set()
    keep.add(int(np.argmax(np.bincount(lab.ravel())[1:])) + 1)
    return np.isin(lab, sorted(keep)) & wet


def mask_codes(log=print) -> dict:
    """watermask.txt: z13 bytes. Bits 0-5: share of clear views that saw water (0-62 = 0-100%); bit 6 (+64): that
    disagrees with the newest elevation survey the map shows close up (z12-z15: CUDEM + USACE + 3DEP lidar); bit 7
    (+128): it disagrees with the regional CUDEM survey the map shows zoomed out (z11 and below). New land = always dry
    in the images but below sea level in the survey; lost land = always water, joined to the sea, but over 1 m up in the
    survey (lakes and ponds behind the dunes are not counted).
    255 = no clear view. Bridges, piers and boats (thin features) are not flagged."""
    freq = np.load(C("eo_freq13.npy")).astype(np.float32); ok = np.isfinite(freq)
    code = np.full(freq.shape, 255, np.uint8); code[ok] = np.round(freq[ok] * 62).astype(np.uint8)
    H, W = freq.shape; feats = []; tr, _, _, _, _ = grid(13); sea = _sea_connected(ok & (freq > 0.5), ok)
    E14 = dem14()          # other boxes: one elevation (NCEI 1/9 arc-second) is both what the map shows close up and zoomed out
    for bit, E in ((64, E14), (128, np.load(PATHS.cache / "focus_z14_mosaic.npy") if BOX == "focus" else E14)):
        E13 = np.nanmean(E[:2 * H, :2 * W].reshape(H, 2, W, 2), (1, 3)); flags = np.zeros(freq.shape, bool)
        for kind, m in (("new_land", ok & (freq < 0.2) & (E13 < 0.0)), ("lost_land", ok & sea & (freq > 0.8) & (E13 > MHW_NAVD88 + 0.5))):
            lab, n = ndi.label(m)
            if not n:
                continue
            thick = ndi.maximum(ndi.distance_transform_edt(m), lab, np.arange(1, n + 1)); area = ndi.sum(m, lab, np.arange(1, n + 1))
            good = np.flatnonzero((np.asarray(thick) >= 3) & (np.asarray(area) >= 12)) + 1     # >= ~45 m across and >= ~0.25 ha
            flags |= np.isin(lab, good)
            if bit != 64:
                continue
            for k, (r, c) in zip(good, ndi.center_of_mass(m, lab, good) if len(good) else []):
                xm = tr.c + (c + .5) * tr.a; ym = tr.f - (r + .5) * tr.a
                feats.append(dict(kind=kind, lon=round(float(xm / O * 180), 5), lat=round(float(np.degrees(2 * np.arctan(np.exp(ym / 6378137.0)) - np.pi / 2)), 5),
                                  ha=round(float(area[k - 1] * px_m(13) ** 2 / 1e4), 1)))
        code[flags & ok] |= bit
    (PATHS.web_data / f"watermask{sfx()}.txt").write_text(b64z(code))
    _, W13, H13, px0, py0 = grid(13)
    # a feature is listed by the box that holds its centre (the tile-aligned grids overlap a little at shared edges)
    feats = [f for f in feats if BBOX[0] <= f["lon"] <= BBOX[2] and BBOX[1] <= f["lat"] <= BBOX[3]]
    m = dict(file=f"watermask{sfx()}.txt", z=13, x0=px0, y0=py0, w=W13, h=H13, features=sorted(feats, key=lambda f: -f["ha"])[:40],
             new_land_ha=round(sum(f["ha"] for f in feats if f["kind"] == "new_land"), 1), lost_land_ha=round(sum(f["ha"] for f in feats if f["kind"] == "lost_land"), 1))
    json.dump(m, open(C("eo_mask.json"), "w"))
    log("water mask: %d flagged features, new land %.1f ha, lost land %.1f ha" % (len(feats), m["new_land_ha"], m["lost_land_ha"]))
    return m


# ----------------------------------------------------------------------------------------------- radar
def lee(I: np.ndarray, size: int = 5, enl: float = 4.4) -> np.ndarray:
    """Lee speckle filter on linear backscatter (NaN-aware)."""
    m = np.isfinite(I).astype(np.float32); x = np.nan_to_num(I).astype(np.float32)
    k = (size, size); n = np.maximum(cv2.boxFilter(m, -1, k, normalize=True), 1e-6)
    mu = cv2.boxFilter(x, -1, k, normalize=True) / n; m2 = cv2.boxFilter(x * x, -1, k, normalize=True) / n
    var = np.maximum(m2 - mu * mu, 0); nv = mu * mu / enl
    w = np.clip((var - nv) / np.maximum(var, 1e-12), 0, 1)
    out = mu + w * (x - mu); out[m == 0] = np.nan
    return out


TIDE_GAUGE = {"north": ("8531680", "Sandy Hook")}    # NOAA CO-OPS gauge per coast box; the rest use Atlantic City


def _tide_at(t: datetime) -> dict | None:
    """Water level at the box's tide gauge (Atlantic City, NOAA CO-OPS 8534720, unless TIDE_GAUGE names another), ft above
    MLLW, at time t, with its trend."""
    sid, sname = TIDE_GAUGE.get(BOX, ("8534720", "Atlantic City"))
    b, e = (t - timedelta(hours=1)).strftime("%Y%m%d %H:%M"), (t + timedelta(hours=1)).strftime("%Y%m%d %H:%M")
    for prod, key in (("water_level", "data"), ("predictions", "predictions")):
        try:
            r = SESSION.get("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter", timeout=40, params=dict(
                product=prod, station=sid, begin_date=b, end_date=e, datum="MLLW", units="english", time_zone="gmt", format="json", application="mab_surf"))
            rows = [x for x in (r.json().get(key) or []) if x.get("v") not in (None, "")]
            if len(rows) < 3:
                continue
            ts = np.array([(datetime.strptime(x["t"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc) - t).total_seconds() for x in rows]); vs = np.array([float(x["v"]) for x in rows])
            near = np.abs(ts) <= 1800; slope = np.polyfit(ts[near], vs[near], 1)[0] * 3600 if near.sum() >= 3 else 0.0
            return dict(station=sname, id=sid, ft_mllw=round(float(np.interp(0, ts, vs)), 1), kind="observed" if prod == "water_level" else "predicted",
                        trend="rising" if slope > 0.15 else "falling" if slope < -0.15 else "near high or low tide")
        except Exception:
            continue
    return None


def radar(days: int = 40, log=print, force: bool = False) -> dict:
    """Newest Sentinel-1 RTC pass covering the box: VV as map tiles, and wet/dry sand on the ocean beach. Skips the
    downloads when the newest pass is the one already shown."""
    t0 = time.time(); items = sorted(search("sentinel-1-rtc", days), key=lambda i: i.datetime, reverse=True)
    prev = C("eo_radar.json")
    if not force and items and prev.exists() and items[0].id in json.load(open(prev)).get("ids", []):
        log("radar: no new pass since %s; layer kept" % json.load(open(prev))["datetime"]); return json.load(open(prev))
    groups: dict[tuple, list] = {}
    for it in items:
        groups.setdefault((it.datetime.strftime("%Y-%m-%d"), it.properties.get("sat:relative_orbit")), []).append(it)
    _, W14, H14, _, _ = grid(14); vv = None; pick = None
    shown = set(json.load(open(prev)).get("ids", [])) if prev.exists() and not force else set()
    from shapely.geometry import box as _bx, shape as _sh
    from shapely.ops import unary_union as _uu
    me = _bx(*BBOX)
    for key, its in sorted(groups.items(), key=lambda kv: max(i.datetime for i in kv[1]), reverse=True):
        foot = _uu([_sh(i.geometry).buffer(0) for i in its if i.geometry]).intersection(me).area / me.area   # before any download
        if foot < 0.80:
            log("radar: %s orbit %s reaches only %.2f of the box; passed over" % (key[0], key[1], foot)); continue
        if shown & {i.id for i in its}:
            log("radar: no newer pass covers the box since %s; layer kept" % json.load(open(prev))["datetime"]); return json.load(open(prev))
        acc = None
        for it in its:
            a = read(sign(it.assets["vv"].href, "sentinel-1-rtc"), 14, Resampling.bilinear)
            a[~(a > 0)] = np.nan; acc = a if acc is None else np.where(np.isfinite(acc), acc, a)
        cover = float(np.isfinite(acc).mean())
        log("radar: %s orbit %s covers %.2f of the box" % (key[0], key[1], cover))
        if cover >= 0.85:
            vv, pick = acc, its; break
    if vv is None:
        raise RuntimeError("no Sentinel-1 pass covers the box in %d days" % days)
    it0 = pick[0]; when = min(i.datetime for i in pick); orb = it0.properties.get("sat:relative_orbit")
    f = lee(vv); del vv
    # buildings, jetties and piers are bright on every pass; wet sand is not: the median of up to three earlier passes
    # from the same orbit (same viewing geometry) marks what to leave out of the wet/dry sand
    acc = []
    for key, its in sorted(groups.items(), key=lambda kv: max(i.datetime for i in kv[1]), reverse=True):
        if key[1] != orb or its is pick or len(acc) >= 3:
            continue
        a = None
        for it in its:
            b = read(sign(it.assets["vv"].href, "sentinel-1-rtc"), 14, Resampling.bilinear); b[~(b > 0)] = np.nan
            a = b if a is None else np.where(np.isfinite(a), a, b)
        acc.append((10 * np.log10(np.maximum(lee(a), 1e-6))).astype(np.float16)); del a, b
        log("  earlier pass %s for the building screen" % key[0])
    ps = np.nanmedian(np.stack(acc).astype(np.float32), 0) if acc else None; del acc
    np.save(C("eo_db14.npy"), (10 * np.log10(np.maximum(f, 1e-6))).astype(np.float16))   # lets wet_again() rerun the
    if ps is not None:                                                                                 # beach step alone
        np.save(C("eo_ps14.npy"), ps.astype(np.float16))
    dB = 10 * np.log10(np.maximum(f, 1e-6)); dB[~np.isfinite(f)] = np.nan
    v = np.clip((np.nan_to_num(dB, nan=-40) + 24) / 22, 0, 1) ** 0.9 * 255
    rgba = np.zeros((H14, W14, 4), np.uint8); rgba[..., 0] = (v * .93).astype(np.uint8); rgba[..., 1] = (v * .97).astype(np.uint8); rgba[..., 2] = v.astype(np.uint8)
    rgba[..., 3] = np.where(np.isfinite(dB), 255, 0); del v
    freq = np.load(C("eo_freq13.npy")).astype(np.float32)
    tiles = pyramid(rgba, coast_tiles14(freq), q=46, log=log); del rgba
    plat = it0.properties.get("platform", "sentinel-1").replace("sentinel", "Sentinel"); plat = plat[:-1] + plat[-1].upper()
    meta = dict(platform=plat, datetime=when.strftime("%Y-%m-%dT%H:%M:%SZ"), ids=[i.id for i in pick],
                orbit=it0.properties.get("sat:orbit_state"), rel_orbit=it0.properties.get("sat:relative_orbit"), pol="VV", res="10 m (about 20 m resolution)",
                src="ESA Copernicus Sentinel-1 radiometrically terrain corrected (RTC) via Microsoft Planetary Computer", db=[-24, -2],
                tiles=write_packs(tiles, PATHS.web / "eo" / ("radar" + sfx())))
    try:
        meta["wet"] = wet_sand(dB, when, ps=ps, log=log)
    except Exception as e:  # the radar layer stands without the experimental beach product
        log("wet/dry sand failed:", repr(e)); meta["wet"] = dict(error=repr(e))
    json.dump(meta, open(C("eo_radar.json"), "w"), default=str)
    log("radar done in %.0fs" % (time.time() - t0))
    return meta


def wet_again(log=print) -> dict:
    """Redo only the wet/dry sand from the cached radar pass (after the elevation or the masks change)."""
    meta = json.load(open(C("eo_radar.json"))); dB = np.load(C("eo_db14.npy")).astype(np.float32)
    pp = C("eo_ps14.npy"); ps = np.load(pp).astype(np.float32) if pp.exists() else None
    when = datetime.fromisoformat(meta["datetime"].replace("Z", "+00:00"))
    meta["wet"] = wet_sand(dB, when, ps=ps, log=log); json.dump(meta, open(C("eo_radar.json"), "w"), default=str)
    return meta["wet"]


def wet_sand(dB: np.ndarray, when: datetime, ps=None, log=print) -> dict:
    """Ocean-beach sand from the same pass, marked wet where the radar return is >= 3 dB above the driest quarter of
    that ~1 km stretch of beach (dry sand returns little; water in the sand raises the return). Beach = low-lying,
    mostly-dry, unvegetated, bright (in the photo) ground within 220 m of the open ocean and seaward of the dunes
    (> 4 m NAVD88), leaving out anything bright in earlier radar passes (buildings, boardwalks, jetties)."""
    _, W14, H14, px0, py0 = grid(14); pm = px_m(14)
    freq = np.load(C("eo_freq13.npy")).astype(np.float32)
    F = np.nan_to_num(np.repeat(np.repeat(freq, 2, 0), 2, 1)[:H14, :W14], nan=0.5)
    E = dem14(); bare = np.unpackbits(np.load(C("eo_bare14.npy")))[:H14 * W14].reshape(H14, W14).astype(bool)
    land = ndi.binary_opening(F < 0.5, iterations=2)
    east = np.flip(np.maximum.accumulate(np.flip(land, 1), axis=1), 1); ocean = ~land & ~np.concatenate([east[:, 1:], np.zeros((H14, 1), bool)], 1)
    dist = ndi.distance_transform_edt(~ocean) * pm
    low = (np.nan_to_num(E, nan=-5) < 4.0) | ocean
    lab, _ = ndi.label(low & (dist <= 260)); seaward = np.isin(lab, np.unique(lab[ocean & (dist == 0)]))
    bp = C("eo_bright14.npy")
    bright = np.unpackbits(np.load(bp))[:H14 * W14].reshape(H14, W14).astype(bool) if bp.exists() else np.ones((H14, W14), bool)
    urban = ndi.binary_dilation((np.nan_to_num(ps, nan=-30) > -7.0) if ps is not None else (np.nan_to_num(dB, nan=-30) > -5.0), iterations=1)
    beach = seaward & ~ocean & (dist <= 220) & (F < 0.6) & bare & bright & ~urban & (np.nan_to_num(E, nan=-5) > -1.0) & np.isfinite(dB) & (dB < -3)
    # the beach runs unbroken from the waterline: keep only sand connected to the ocean edge (drops lots and roofs in town)
    lab, n = ndi.label(beach, structure=np.ones((3, 3), bool)); edge = np.unique(lab[beach & (dist <= 36)]); n0 = int(beach.sum())
    beach = np.isin(lab, edge[edge > 0])
    log("  beach: %d px kept, %d px not joined to the waterline dropped" % (int(beach.sum()), n0 - int(beach.sum())))
    tr, _, _, _, _ = grid(14); rows = np.arange(H14); lat = np.degrees(2 * np.arctan(np.exp((tr.f - (rows + .5) * tr.a) / 6378137.0)) - np.pi / 2)
    seg = np.floor(lat / 0.009).astype(int)
    cls = np.zeros((H14, W14), np.uint8); segs = []
    rr, cc = np.nonzero(beach); sv = seg[rr]; vals = dB[rr, cc]
    for s in np.unique(sv):
        k = sv == s
        if k.sum() < 40:
            continue
        ref = np.percentile(vals[k], 25); wet = vals[k] >= ref + 3.0
        cls[rr[k], cc[k]] = np.where(wet, 2, 1); segs.append([round(float((s + .5) * 0.009), 4), round(float(wet.mean()), 3), int(k.sum())])
    from PIL import Image
    pal = np.array([[0, 0, 0, 0], [236, 205, 140, 215], [40, 190, 215, 235]], np.uint8)
    r_, c_ = np.nonzero(cls)
    keep = {(px0 // 256 + int(c), py0 // 256 + int(r)) for r, c in np.unique(np.stack([r_ // 256, c_ // 256], 1), axis=0)} if r_.size else set()
    tiles = {}; full = cls
    for zz in (14, 13, 12):
        img = pal[cls]
        for x, y, blk in cut_tiles(img, zz, keep if zz == 14 else None):
            if blk[..., 3].max():
                buf = io.BytesIO(); Image.fromarray(blk, "RGBA").save(buf, "PNG"); tiles[(zz, x, y)] = buf.getvalue()
        if zz > 12:   # majority of the beach cells under each coarser cell (so the overview is not biased to wet)
            h2, w2 = cls.shape[0] // 2, cls.shape[1] // 2
            n1 = (cls == 1).reshape(h2, 2, w2, 2).sum((1, 3)); n2 = (cls == 2).reshape(h2, 2, w2, 2).sum((1, 3))
            cls = np.where(n1 + n2 == 0, 0, np.where(n2 > n1, 2, 1)).astype(np.uint8)
    cls = full
    n_b = int(beach.sum()); wet_px = int(sum(s[1] * s[2] for s in segs))
    out = dict(datetime=when.strftime("%Y-%m-%dT%H:%M:%SZ"), tide=_tide_at(when), beach_px=n_b, beach_ha=round(n_b * pm * pm / 1e4, 1),
               wet_share=round(wet_px / max(1, sum(s[2] for s in segs)), 3), segments=segs, rule="wet = at least 3 dB above the driest quarter of the same ~1 km of beach", screened="buildings, boardwalks and jetties (bright in earlier passes) and pavement (dark in the photo) left out",
               tiles=write_packs(tiles, PATHS.web / "eo" / ("wet" + sfx())))
    log("wet/dry sand: %.0f ha of beach in %d stretches, %.0f%% wet; tide %s" % (out["beach_ha"], len(segs), 100 * out["wet_share"], out["tide"]))
    return out


# ----------------------------------------------------------------------------------------------- land elevation
SRC = {1: ("NOAA CUDEM 1/9 arc-second topobathy", "built 2014-15 from surveys to 2014"), 2: ("USACE NCMP topobathy lidar", "2017"),
       3: ("USACE NCMP topobathy lidar", "2020"), 4: ("USACE NCMP topobathy lidar", "2022"), 5: ("USGS 3DEP lidar, bare earth", "2014"),
       6: ("USGS 3DEP lidar, bare earth", "2018"), 7: ("Copernicus GLO-30 (radar surface model)", "2011-15, released 2021")}


LIDAR_MIN_YEAR = 2014    # the CUDEM land it would replace was built from surveys up to 2014: older lidar never wins


def _lidar_name(pid: str) -> str:
    """'USGS_Lidar_Point_Cloud_NJ_SdL5_2014_LAS_2015' -> 'NJ SdL5 2014' (the project as people cite it)."""
    n = re.sub(r"_LAS_\d{4}$", "", re.sub(r"^USGS_Lidar_Point_Cloud_", "", pid)).replace("_", " ")
    for a, b in (("SouthernNJ", "Southern NJ"), ("CapeMayCo", "Cape May Co"), ("CumberlandCo", "Cumberland Co")):
        n = n.replace(a, b)                             # as the existing credit line spells them
    return n


def _footprint_ok(it) -> bool:
    """True where a lidar tile's file puts its data where its catalogue entry says. Some 3DEP DTM tiles on Planetary
    Computer (NJ SdL5 2014 over Monmouth, NJ Cape May / Cumberland 2008) carry a georeference 0.3-1 degree off their
    footprint; read as they are, they would paint one town's ground onto another."""
    try:
        with rasterio.open(sign(it.assets["data"].href, "3dep-lidar-dtm")) as ds:
            b = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
    except (RasterioIOError, OSError):      # unreadable: left out (a bug in this check must not pass as "off")
        return False
    ib = it.bbox
    return abs((b[0] + b[2]) / 2 - (ib[0] + ib[2]) / 2) < 0.01 and abs((b[1] + b[3]) / 2 - (ib[1] + ib[3]) / 2) < 0.01


def topo(dem_dir=None, usace_dir=None, log=print) -> dict:
    """Land elevation from USGS 3DEP lidar (and Copernicus where lidar has nothing) put into the viewer's elevation
    tiles z12-z15 over the current box (z14/z15 outside the focus box exist once dem.coast_detail() has run). Lidar is used on ground that is mostly dry in the satellite water mask and at
    least 0.3 m below NAVD88 zero or higher; newer USACE beach lidar (2020/2022 at Holgate) is kept where it exists,
    and 2014 lidar never replaces USACE 2017. Joined to the existing seafloor (CUDEM + USACE) with a 4-pixel feather."""
    from .dem import decode_tile, encode_tile
    t0 = time.time(); dem_dir = Path(dem_dir or os.environ.get("MAB_DEM_DIR") or PATHS.web_dem)
    usace_dir = Path(usace_dir or PATHS.cache)
    idx = json.load(open(dem_dir / "index.json")); T = idx["tiles"]; names = idx["packs"]
    tr14, W14, H14, px14, py14 = grid(14)
    fp = C("eo_freq13.npy")
    F13 = np.load(fp).astype(np.float32) if fp.exists() else np.zeros((H14 // 2, W14 // 2), np.float32)
    # the 15 m water mask only rules out open water (always water, 30 m or more from any shore): at the shoreline the
    # lidar's own ground returns decide, so the 4 m lidar is never cut along the 15 m mask's staircase edge
    deep13 = ndi.binary_erosion(np.nan_to_num(F13, nan=0) > 0.9, iterations=2)
    F14 = np.repeat(np.repeat(deep13.astype(np.float32), 2, 0), 2, 1)
    U = {}
    for yr in (2017, 2020, 2022):
        p = usace_dir / f"usace{yr}_z14.npy"
        U[yr] = np.isfinite(np.load(p)) if p.exists() and BOX == "focus" else np.zeros((H14, W14), bool)   # USACE grids: focus box only
    Unew = U[2020] | U[2022]
    found = search("3dep-lidar-dtm"); proj = {}
    for it in found:
        pid = it.properties.get("3dep:usgs_id", ""); yy = re.search(r"(?:19|20)\d\d", pid)   # survey year from the project name
        proj[it.id] = (pid, int(yy.group(0)) if yy else int(str(it.properties.get("start_datetime") or it.datetime)[:4]))
    with ThreadPoolExecutor(8) as ex:
        placed = dict(zip([it.id for it in found], ex.map(_footprint_ok, found)))
    items = [it for it in found if placed[it.id] and proj[it.id][1] >= LIDAR_MIN_YEAR]
    skip = {}
    for it in found:
        if it not in items:
            k = f"{_lidar_name(proj[it.id][0])}: " + ("georeference off its footprint" if not placed[it.id] else f"older than {LIDAR_MIN_YEAR}")
            skip[k] = skip.get(k, 0) + 1
    if skip:
        log("  lidar tiles left out:", skip)
    proj = {k: v for k, v in proj.items() if k in {it.id for it in items}}
    years = sorted({y for _, y in proj.values()}, reverse=True)
    log("topo: %d lidar tiles from %s" % (len(items), sorted({p for p in proj.values()})))
    L = {y: np.full((H14, W14), np.nan, np.float32) for y in years}

    def rd(it, z=14, win=None):
        w = win or win_for(it.bbox, z)
        if w is None:
            return it, None, None
        return it, w, read(sign(it.assets["data"].href, "3dep-lidar-dtm"), z, Resampling.average, src_nodata=-9999, win=w, overview=0)
    with ThreadPoolExecutor(4) as ex:
        for it, w, a in ex.map(rd, items):
            if a is None:
                continue
            blk = L[proj[it.id][1]][w[0]:w[1], w[2]:w[3]]; m = np.isfinite(a) & np.isnan(blk); blk[m] = a[m]
    log("  lidar z14 read (%.0fs)" % (time.time() - t0))

    def merge(Ls, Fz, U17, Un):
        lnd = np.full(Fz.shape, np.nan, np.float32); src = np.zeros(Fz.shape, np.uint8)
        for y in years:
            a = Ls[y]; ok = np.isfinite(a) & (a > -0.3) & (Fz < 0.6) & ~Un & np.isnan(lnd)
            if y < 2017:
                ok &= ~U17
            lnd[ok] = a[ok]; src[ok] = 6 if y >= 2018 else 5
        return lnd, src
    LND, SRC14 = merge(L, F14, U[2017], Unew)
    # Copernicus GLO-30: vertical offset to NAVD88 from open, flat, bare ground where lidar exists; then gap fill only
    cop = {}
    try:
        C13 = np.full(F13.shape, np.nan, np.float32)
        for it in search("cop-dem-glo-30"):
            a = read(sign(it.assets["data"].href, "cop-dem-glo-30"), 13, Resampling.bilinear); m = np.isfinite(a) & np.isnan(C13); C13[m] = a[m]
        h, w = F13.shape; L13 = np.nanmean(LND[:2 * h, :2 * w].reshape(h, 2, w, 2), (1, 3))
        bp = C("eo_bare14.npy")
        bare13 = (np.unpackbits(np.load(bp))[:H14 * W14].reshape(H14, W14)[::2, ::2].astype(bool)) if bp.exists() else np.ones(F13.shape, bool)
        gy, gx = np.gradient(np.nan_to_num(L13, nan=0), px_m(13))
        sel = np.isfinite(L13) & np.isfinite(C13) & (F13 < 0.05) & bare13 & (np.hypot(gx, gy) < 0.01) & (L13 > 0.5) & (L13 < 10)
        off = float(np.median(L13[sel] - C13[sel])) if sel.sum() > 500 else float("nan")
        anyV13 = np.isfinite(LND[:2 * h, :2 * w]).reshape(h, 2, w, 2).any((1, 3))
        E13 = np.nanmean(dem14()[:2 * h, :2 * w].reshape(h, 2, w, 2), (1, 3))
        # only new land: dry in the satellite views, water in the survey, no lidar, and low (a surface model reads
        # trees and roofs, so it never replaces a survey that has land)
        gap = np.isfinite(off) & ~anyV13 & (F13 < 0.15) & np.isfinite(C13) & (C13 + off > MHW_NAVD88 + 0.3) & (C13 + off < 8) & np.isfinite(E13) & (E13 < MHW_NAVD88)
        gap14 = np.repeat(np.repeat(gap, 2, 0), 2, 1)[:H14, :W14]; c14 = np.repeat(np.repeat(C13 + (off if np.isfinite(off) else 0), 2, 0), 2, 1)[:H14, :W14]
        LND[gap14] = c14[gap14]; SRC14[gap14] = 7
        cop = dict(offset_m=round(off, 2) if np.isfinite(off) else None, offset_px=int(sel.sum()), filled_px=int(gap.sum()),
                   median_abs_diff_m=round(float(np.median(np.abs(L13[sel] - C13[sel] - off))), 2) if sel.sum() > 500 else None)
        log("  Copernicus: NAVD88 - EGM2008 offset %s m from %d px; gap-filled %d px" % (cop["offset_m"], cop["offset_px"], cop["filled_px"]))
    except Exception as e:
        cop = dict(error=repr(e)); log("  Copernicus failed:", repr(e))
    V = np.isfinite(LND); Wf = np.clip(ndi.distance_transform_edt(V) / 4.0, 0, 1).astype(np.float32) * taper(0, 0, H14, W14, H14, W14, 24)

    packs = {}
    def b64(k):
        pi, off_, ln = T[k]
        if pi not in packs:
            packs[pi] = (dem_dir / "p" / f"{names[pi]}.txt").read_text()
        return packs[pi][off_:off_ + ln]
    changed = {}
    def blend(k, Lb, Wb):
        if not (Wb > 0).any():
            return
        old = decode_tile(base64.b64decode(b64(k))).astype(np.float32)
        changed[k] = base64.b64encode(encode_tile(np.where(Wb > 0, Wb * np.nan_to_num(Lb) + (1 - Wb) * old, old))).decode("ascii")
    def place(z, x, y, Lz, Wz, px0, py0):
        Hz, Wz_ = Lz.shape; r0, c0 = y * 256 - py0, x * 256 - px0
        a0, b0, a1, b1 = max(0, r0), max(0, c0), min(Hz, r0 + 256), min(Wz_, c0 + 256)
        if a1 <= a0 or b1 <= b0:
            return
        Lb = np.zeros((256, 256), np.float32); Wb = np.zeros((256, 256), np.float32)
        Lb[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = Lz[a0:a1, b0:b1]; Wb[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = Wz[a0:a1, b0:b1]
        blend(f"{z}/{x}/{y}", Lb, Wb)
    for z in (14, 13, 12):
        f = 2 ** (14 - z)
        if f == 1:
            Lz, Wz = LND, Wf
        else:
            r = LND.reshape(H14 // f, f, W14 // f, f); cnt = np.isfinite(r).sum((1, 3)); Vz = cnt >= 0.75 * f * f
            Lz = np.where(Vz, np.nansum(r, (1, 3)) / np.maximum(cnt, 1), np.nan).astype(np.float32)
            Wz = (np.clip(ndi.distance_transform_edt(Vz) / 4.0, 0, 1) * taper(0, 0, H14 // f, W14 // f, H14 // f, W14 // f, 24 // f)).astype(np.float32)
        _, _, _, px0, py0 = grid(z)
        for k in T:
            zz, x, y = map(int, k.split("/"))
            if zz == z:
                place(z, x, y, Lz, Wz, px0, py0)
        log("  z%d: %d tiles changed so far" % (z, len(changed)))
    # z15 straight from the 4 m lidar, block by block along the ocean shore
    _, W15, H15, px15, py15 = grid(15); blocks = {}
    for k in T:
        zz, x, y = map(int, k.split("/"))
        if zz == 15:
            blocks.setdefault((x >> 3, y >> 3), []).append((x, y))
    n15 = 0
    for (bx, by), tl in blocks.items():
        r0 = max(0, min(y for _, y in tl) * 256 - py15 - 32); r1 = min(H15, (max(y for _, y in tl) + 1) * 256 - py15 + 32)
        c0 = max(0, min(x for x, _ in tl) * 256 - px15 - 32); c1 = min(W15, (max(x for x, _ in tl) + 1) * 256 - px15 + 32)
        if r1 <= r0 or c1 <= c0:
            continue
        tr15 = grid(15)[0]
        lon0, lat1 = tr15.c + c0 * tr15.a, tr15.f - r0 * tr15.a; lon1, lat0 = tr15.c + c1 * tr15.a, tr15.f - r1 * tr15.a
        bb = [lon0 / O * 180, math.degrees(2 * math.atan(math.exp(lat0 / 6378137.0)) - math.pi / 2), lon1 / O * 180, math.degrees(2 * math.atan(math.exp(lat1 / 6378137.0)) - math.pi / 2)]
        Ls = {y: np.full((r1 - r0, c1 - c0), np.nan, np.float32) for y in years}
        its = [it for it in items if not (it.bbox[2] < bb[0] or it.bbox[0] > bb[2] or it.bbox[3] < bb[1] or it.bbox[1] > bb[3])]
        with ThreadPoolExecutor(4) as ex:
            for it, w, a in ex.map(lambda it: rd(it, 15, (r0, r1, c0, c1)), its):
                if a is not None:
                    blk = Ls[proj[it.id][1]]; m = np.isfinite(a) & np.isnan(blk); blk[m] = a[m]
        ri, ci = np.arange(r0, r1), np.arange(c0, c1)
        F15 = F14[np.ix_(np.clip(ri // 2, 0, H14 - 1), np.clip(ci // 2, 0, W14 - 1))]
        u = lambda a: a[np.ix_(np.clip(ri // 2, 0, H14 - 1), np.clip(ci // 2, 0, W14 - 1))]
        L15, _ = merge(Ls, F15, u(U[2017]), u(Unew))
        g15 = u(SRC14 == 7); L15[g15 & np.isnan(L15)] = u(LND)[g15 & np.isnan(L15)]
        W15b = (np.clip(ndi.distance_transform_edt(np.isfinite(L15)) / 4.0, 0, 1) * taper(r0, c0, r1 - r0, c1 - c0, H15, W15, 48)).astype(np.float32)
        for x, y in tl:
            place(15, x, y, L15, W15b, px15 + c0, py15 + r0); n15 += 1
    log("  z15: %d blocks, %d tiles changed in all (%.0fs)" % (len(blocks), len(changed), time.time() - t0))
    byp = {}
    for k, (pi, off_, ln) in T.items():
        byp.setdefault(pi, []).append(k)
    newT = {}
    for pi, keys in byp.items():
        keys.sort(key=lambda k: T[k][1]); o = 0; parts = []
        for k in keys:
            s = changed.get(k) or b64(k); newT[k] = [pi, o, len(s)]; o += len(s); parts.append(s)
        if any(k in changed for k in keys):
            (dem_dir / "p" / f"{names[pi]}.txt").write_text("".join(parts))
    idx["tiles"] = newT
    prior_boxes = idx.get("land_boxes", ["focus"] if idx.get("land") else [])    # an older index: only the focus box had lidar
    # a box is named only where the lidar changed a real share of it (north: one usable tile at its edge, so not named)
    done = sorted((set(prior_boxes) - {BOX}) | ({BOX} if proj and len(changed) >= 10 else set()), key=list(BOXES).index)
    idx["land_boxes"] = done
    rest = [BOX_NAMES[b] for b in BOXES if b not in done]
    idx["land"] = ("USGS 3DEP lidar (newest survey wins) on land and dunes: " + ", ".join(BOX_NAMES[b] for b in done)
                   + (f" ({', '.join(rest)}: the NCEI survey, as no usable newer lidar was found)" if rest else "")
                   + "; USACE 2020/2022 kept at Holgate; Copernicus GLO-30 gap fill")
    prior = idx.get("lidar_projects")
    if prior is None:     # an index from before per-box lidar: its projects are in the 3DEP sources line
        line = next((s for s in idx.get("sources", []) if s.startswith("USGS 3DEP lidar DTM")), "")
        prior = [p.strip() for p in line[line.find("(") + 1:line.rfind(")")].split(",") if p.strip()] if "(" in line else []
    projs = sorted(set(prior) | {_lidar_name(p) for p, _ in proj.values()}); idx["lidar_projects"] = projs
    idx["sources"] = [s for s in idx.get("sources", []) if "3DEP" not in s and "Copernicus" not in s] + ["USGS 3DEP lidar DTM 2 m (" + ", ".join(projs) + ")", "Copernicus GLO-30 DEM (gap fill)"]
    json.dump(idx, open(dem_dir / "index.json", "w"), separators=(",", ":"))
    # the box's elevation as the map now shows it, and a per-cell source map for the viewer's inspector
    if BOX == "focus":
        M = np.load(PATHS.cache / "focus_z14_mosaic.npy")
        for k in newT:
            zz, x, y = map(int, k.split("/"))
            if zz == 14:
                r0, c0 = y * 256 - py14, x * 256 - px14
                if 0 <= r0 and 0 <= c0 and r0 + 256 <= H14 and c0 + 256 <= W14:
                    M[r0:r0 + 256, c0:c0 + 256] = decode_tile(base64.b64decode(changed.get(k) or b64(k)))
        np.save(PATHS.cache / "focus_z14_land.npy", M)
    else:
        M = dem14()                                     # rebuilt from the tiles just written
    S = np.where(np.isfinite(M), 1, 0).astype(np.uint8)
    for yr, c in ((2017, 2), (2020, 3), (2022, 4)):
        S[U[yr]] = c
    S[Wf > 0.5] = SRC14[Wf > 0.5]
    (PATHS.web_data / f"elevsrc{sfx()}.txt").write_text(b64z(S[::2, ::2]))
    _, W13, H13, px13, py13 = grid(13)
    used = {int(c): int((S == c).sum()) for c in np.unique(S) if c}
    codes = {str(c): dict(name=SRC[c][0], when=SRC[c][1]) for c in SRC}
    for c, newer in ((6, True), (5, False)):          # the lidar survey years actually found over this box
        yrs = sorted({y for _, y in proj.values() if (y >= 2018) == newer})
        if yrs:
            codes[str(c)]["when"] = ", ".join(map(str, yrs))
    meta = dict(file=f"elevsrc{sfx()}.txt", z=13, x0=px13, y0=py13, w=W13, h=H13, codes=codes,
                px14=used, lidar_projects=sorted({f"{_lidar_name(p)} ({y})" for p, y in proj.values()}), lidar_left_out=skip, copernicus=cop, tiles_changed=len(changed),
                built=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()))
    json.dump(meta, open(C("eo_topo.json"), "w"))        # per box (C() keeps the focus box's name unsuffixed)
    log("topo done: %d tiles changed in %.0fs; cells by source %s" % (len(changed), time.time() - t0, used))
    return meta


# ----------------------------------------------------------------------------------------------- publish
def finalize(log=print) -> dict:
    """data/eo.json: everything the viewer needs about the satellite layers and the land elevation, with dates. The focus
    box's layers sit at the top level (as before); the other boxes' under "boxes"."""
    def j(n):
        p = C(n)
        return json.load(open(p)) if p.exists() else None

    def one():
        opt, rad, msk = j("eo_optical.json"), j("eo_radar.json"), j("eo_mask.json"); o = dict(box=list(BBOX))
        if opt:
            o["photo"] = opt["photo"]; o["water"] = dict(opt["water"], **(msk or {}))
            if j("eo_fine.json") and (PATHS.web_data / j("eo_fine.json")["file"]).exists():
                o["water"]["fine"] = j("eo_fine.json")     # beach cells split from the 2025 aerial photos (ortho.py)
        if rad:
            o["radar"] = {k: v for k, v in rad.items() if k != "wet"}
            if rad.get("wet"):
                o["wet"] = dict(rad["wet"], radar_datetime=rad["datetime"], platform=rad["platform"])
        if BOX != "focus" and j("eo_topo.json"):
            o["elev"] = j("eo_topo.json")
        return o
    use_box("focus"); out = dict(built=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), **one())
    top = PATHS.cache / "eo_topo.json"
    if top.exists():
        out["elev"] = json.load(open(top))
    others = {}
    for name in BOXES:
        if name != "focus":
            use_box(name); o = one()
            if "photo" in o or "radar" in o:
                others[name] = o
    use_box("focus")
    if others:
        out["boxes"] = others
    json.dump(out, open(PATHS.web_data / "eo.json", "w"), separators=(",", ":"), default=str)
    log("eo.json written:", [k for k in out if k not in ("built", "box", "boxes")], "+ boxes", list(others))
    return out


def run(log=print, topo_too: bool = False, boxes=None) -> dict:
    """Daily, box by box: optical (photo + water mask) then radar (+ wet/dry sand); with topo_too, the land lidar join
    (topo) and the land/water flags again. Each part, and each box, stands alone if another fails."""
    for name in boxes or BOXES:
        use_box(name); log(f"--- {name} box {BBOX}")
        steps = [("optical", optical)] + ([("topo", topo)] if topo_too else []) + [("radar", radar)]
        for label, fn in steps:
            try:
                fn(log=log)
            except Exception as e:
                log(f"FAILED {name} {label}:", re.sub(r"\?[^'\" ]*", "?…", repr(e))[:500], "| cause:", re.sub(r"\?[^'\" ]*", "?…", repr(e.__cause__))[:300])
        if topo_too:
            try:
                mask_codes(log=log)
            except Exception as e:
                log("FAILED mask flags:", repr(e))
    use_box("focus")
    return finalize(log=log)
