"""Sharper land/water edges on the ocean beaches and inlet mouths, from the NJOGIS 2025 aerial photos.

The satellites' water mask (eo.mask_codes) has 15 m cells: along the beach many of them are partly water, partly sand.
For those cells only, the 2025 statewide orthophotos (6-inch pixels; red, green, blue and near-infrared; leaf-off,
winter 2025) split each cell into 8 x 8 parts (~1.9 m) as water or land.

How a cell is split: for each photo tile a small classifier is trained on that tile's own pixels in cells the
satellites saw as water (or as land) in at least 95% of clear views, so surf foam, wet sand and the tile's colour
balance are learnt as they look there. It then labels every pixel of the mixed cells, and each part is water where
most of its pixels are. A cell keeps its split only where the 2025 waterline crosses it (the beach can have moved
since), and only from tiles whose classifier scored at least 90% on held-back pixels.

Read in place from the AWS Open Data bucket (s3://njogis-imagery/2025/cog/, public, no sign-in): only the
256 x 256-pixel blocks under those cells are fetched, never whole tiles.

Licence (NJOGIS, 2025 orthophotography metadata): free for any use, commercial included, no permission needed. Asked:
"Source: NJ Office of Information Technology, Office of GIS." Required for anything derived and shared: label it as a
derivative product, say what was changed and who made it, never present it as original NJOGIS data (credit implies no
endorsement). The split cells are such a product: DERIVATIVE below travels with them. Cite the AWS copy as: "New Jersey
Statewide Digital Aerial Imagery Catalog was accessed on <date> from https://registry.opendata.aws/nj-imagery".
NJOGIS has not published the 2025 flight dates (its flight-date layers stop at 2020; Gloucester County's copy of the
same program gives January 29 to February 3, 2025).
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import rasterio
import requests
import scipy.ndimage as ndi
from pyproj import Transformer
from rasterio.windows import Window
from sklearn.ensemble import HistGradientBoostingClassifier

from . import eo
from .config import PATHS

GRID = ("https://services2.arcgis.com/XVOqAjTOJ5P6ngMu/arcgis/rest/services/"
        "NJ_Statewide_Ortho_Grid_2025_6in_AWS/FeatureServer/0/query")
CREDIT = "Source: NJ Office of Information Technology, Office of GIS."
DERIVATIVE = ("Derivative product, made by the MAB Bathymetry & Swell app: water/land parts (about 1.9 m) classified from the "
              "NJOGIS 2025 orthophotos with a classifier trained per photo tile on the Sentinel-2/Landsat water mask, and kept "
              "only in cells where that mask sees both. Not original NJOGIS data; no endorsement by NJOGIS is implied.")
SUB = 8                       # parts per cell side (z13 cell / 8 = ~1.9 m)
MIX = (0.15, 0.85)            # the satellite water share of the cells split (as the viewer draws "changes with the tide")
PURE = 0.05                   # training cells: water share <= PURE (land) or >= 1 - PURE (water)
BAND_M = 300                  # cells within this distance of open-ocean water (beaches and inlet mouths)
PX_FT = 0.5                   # photo pixel (US survey feet)
MIN_ACC = 0.90                # a tile's classifier must score this on held-back pixels
O = 20037508.342789244
_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="4",
            GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="FALSE")


def photo_tiles(bbox) -> list[dict]:
    """The 2025 photo tiles over a lon/lat box: name, COG address and bounds in NJ State Plane feet (EPSG:6527)."""
    p = dict(f="json", geometry=",".join(map(str, bbox)), geometryType="esriGeometryEnvelope", inSR=4326, outSR=6527,
             spatialRel="esriSpatialRelIntersects", outFields="Tile_Name_,AWS_2025_COG", returnGeometry="true",
             resultRecordCount=1000, orderByFields="OBJECTID")
    out, off = [], 0
    while True:
        p["resultOffset"] = off
        r = requests.get(GRID, params=p, timeout=120); r.raise_for_status(); J = r.json(); F = J.get("features", [])
        for f in F:
            ring = np.asarray(f["geometry"]["rings"][0]); a = f["attributes"]
            out.append(dict(name=a["Tile_Name_"], url=a["AWS_2025_COG"], x0=float(ring[:, 0].min()), y0=float(ring[:, 1].min()),
                            x1=float(ring[:, 0].max()), y1=float(ring[:, 1].max())))
        if not J.get("exceededTransferLimit") or not F:
            return out
        off += len(F)


def edge_cells() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The current box's mixed cells near the open ocean (row, col arrays on the z13 mask grid) and its water share."""
    f = np.load(eo.C("eo_freq13.npy")).astype(np.float32); ok = np.isfinite(f)
    px = eo.px_m(13, (eo.BBOX[1] + eo.BBOX[3]) / 2); r = int(round(500 / px))
    water = ok & (f > 0.5); lab, _ = ndi.label(water)
    cols = np.flatnonzero(ok.any(0)); east = np.unique(lab[:, cols[-3:]]) if len(cols) else np.array([0]); east = east[east > 0]
    ocean = np.isin(lab, east)
    core = ndi.distance_transform_edt(ocean) > r; l2, _ = ndi.label(core); e2 = np.unique(l2[:, cols[-3:]]); e2 = e2[e2 > 0]
    openo = ocean & (ndi.distance_transform_edt(~np.isin(l2, e2)) <= r)        # open water, not the back bays
    band = ndi.distance_transform_edt(~openo) * px <= BAND_M
    rr, cc = np.nonzero(ok & (f > MIX[0]) & (f < MIX[1]) & band)
    return rr, cc, f


def _features(A: np.ndarray) -> np.ndarray:
    """Per-pixel features of a (rows, cols, 4) uint16 block: brightness (log), colour, near-infrared ratio, NDWI and
    local texture. Shape (rows, cols, 8), float32."""
    A = A.astype(np.float32) + 1.0
    R, G, B, N = A[..., 0], A[..., 1], A[..., 2], A[..., 3]
    s = (R + G + B) / 3.0
    sm = cv2.blur(s, (5, 5)); tex = np.sqrt(np.maximum(cv2.blur(s * s, (5, 5)) - sm * sm, 0)) / sm
    return np.dstack([np.log(s), R / s, G / s, B / s, N / s, (G - N) / (G + N), tex, cv2.blur(N / s, (9, 9))]).astype(np.float32)


def _read_blocks(url: str, blocks: list[tuple[int, int]]) -> dict:
    """The listed 256-px blocks of one photo tile as (256, 256, 4) uint16 arrays (edge blocks padded with zeros)."""
    out = {}
    with rasterio.Env(**_ENV), rasterio.open("/vsicurl/" + url) as ds:
        for (br, bc) in blocks:
            w = Window(bc * 256, br * 256, 256, 256)
            a = ds.read(window=w, boundless=True, fill_value=0)           # (4, 256, 256)
            out[(br, bc)] = np.moveaxis(a, 0, -1)
    return out


def _tile_job(t: dict, pts: np.ndarray, lab_pts: np.ndarray, lab_y: np.ndarray, given=None):
    """One photo tile: read the blocks under its mixed-cell parts, train on its pure cells, split the parts.

    pts: (n, 64, 2) part centres (State Plane feet) of the n mixed cells assigned to this tile; lab_pts / lab_y: training
    points (feet) with 1 = water, 0 = land; given: a model to use instead of training one (the pooled fallback).
    Returns (water share per part (n, 64) or None, holdout accuracy, blocks read, training sample (X, y) kept for pooling)."""
    col = (pts[..., 0] - t["x0"]) / PX_FT; row = (t["y1"] - pts[..., 1]) / PX_FT
    lc = (lab_pts[:, 0] - t["x0"]) / PX_FT; lr = (t["y1"] - lab_pts[:, 1]) / PX_FT
    half = 6                                                              # a part is ~12 x 12 photo pixels
    need = set()
    for r_, c_ in zip(row.ravel(), col.ravel()):
        for rr_ in (r_ - half, r_ + half):
            for cc_ in (c_ - half, c_ + half):
                if 0 <= rr_ < 5000 and 0 <= cc_ < 5000:
                    need.add((int(rr_) // 256, int(cc_) // 256))
    if not need:
        return None, None, 0, None
    B = _read_blocks(t["url"], sorted(need))
    feats = {k: _features(v) for k, v in B.items() if v.any()}
    # training pixels: pure cells' points that fall in the blocks just read, with a little jitter around each
    X, y = [], []
    rng = np.random.default_rng(0)
    for (r_, c_, yy) in zip(lr, lc, lab_y):
        k = (int(r_) // 256, int(c_) // 256)
        if k in feats and 0 <= r_ < 5000 and 0 <= c_ < 5000:
            F = feats[k]; i0, j0 = int(r_) - k[0] * 256, int(c_) - k[1] * 256
            for di, dj in rng.integers(-40, 41, size=(16, 2)):              # within ~6 m of the cell centre
                i, j = min(max(i0 + di, 0), 255), min(max(j0 + dj, 0), 255); X.append(F[i, j]); y.append(yy)
    X = np.asarray(X, np.float32); y = np.asarray(y, np.int8)
    keep_n = rng.permutation(len(y))[:4000]; sample = (X[keep_n], y[keep_n]) if len(y) else None
    model, acc = given, None
    if given is None and len(y) and (y == 1).sum() >= 300 and (y == 0).sum() >= 300:
        idx = rng.permutation(len(y)); cut = int(0.8 * len(y))
        m = HistGradientBoostingClassifier(max_iter=80, max_depth=6, learning_rate=0.15, class_weight="balanced")
        m.fit(X[idx[:cut]], y[idx[:cut]]); acc = float((m.predict(X[idx[cut:]]) == y[idx[cut:]]).mean())
        if acc >= MIN_ACC:
            model = m
    if model is None:
        return None, acc, len(need), sample
    # each part's water share from 16 of its pixels (a 4 x 4 grid inside its ~12 x 12-pixel footprint), all parts at once
    off = np.array([-4.5, -1.5, 1.5, 4.5])
    R_ = (row[..., None, None] + off[:, None]).astype(int); C_ = (col[..., None, None] + off[None, :]).astype(int)
    R_, C_ = np.broadcast_arrays(R_, C_); R_ = R_.reshape(*row.shape, 16); C_ = C_.reshape(*row.shape, 16)
    inside = (R_ >= 0) & (R_ < 5000) & (C_ >= 0) & (C_ < 5000)
    br, bc = R_ // 256, C_ // 256
    X = np.full(R_.shape + (8,), np.nan, np.float32)
    for k, F in feats.items():
        m = inside & (br == k[0]) & (bc == k[1])
        if m.any():
            X[m] = F[R_[m] - k[0] * 256, C_[m] - k[1] * 256]
    valid = np.isfinite(X).all(-1)
    wet = np.zeros(R_.shape, bool)
    if valid.any():
        wet[valid] = model.predict_proba(X[valid])[:, 1] > 0.5
    n_ok = valid.sum(-1)
    share = np.where(n_ok >= 8, (wet & valid).sum(-1) / np.maximum(n_ok, 1), np.nan).astype(np.float32)
    return share, acc, len(need), sample


def run_box(log=print, threads: int = 6, area=None) -> dict:
    """Split the current box's mixed beach cells with the 2025 photos; writes data/waterfine{sfx}.txt and C(eo_fine.json).
    area: an optional lon/lat box (lon0, lat0, lon1, lat1) to do only part of it (for checks; nothing is written)."""
    t0 = time.time()
    rr, cc, f = edge_cells(); H, W = f.shape
    tr, _, _, _, _ = eo.grid(13); res = tr.a
    if area is not None:
        lon = (tr.c + (cc + 0.5) * res) / O * 180; lat = np.degrees(2 * np.arctan(np.exp((tr.f - (rr + 0.5) * res) / 6378137.0)) - np.pi / 2)
        k = (lon >= area[0]) & (lon <= area[2]) & (lat >= area[1]) & (lat <= area[3]); rr, cc = rr[k], cc[k]
    to_sp = Transformer.from_crs("EPSG:3857", "EPSG:6527", always_xy=True)
    # part centres of each mixed cell, in State Plane feet
    sub = (np.arange(SUB) + 0.5) / SUB
    mx = tr.c + (cc[:, None, None] + sub[None, None, :]) * res; my = tr.f - (rr[:, None, None] + sub[None, :, None]) * res
    mx = np.broadcast_to(mx, (len(rr), SUB, SUB)); my = np.broadcast_to(my, (len(rr), SUB, SUB))
    X, Y = to_sp.transform(mx.ravel(), my.ravel()); pts = np.stack([X, Y], -1).reshape(len(rr), SUB * SUB, 2)
    # training points: pure cells within 3 cells of a mixed one
    near = ndi.binary_dilation(np.zeros_like(f, bool) | _mark(rr, cc, f.shape), iterations=3)
    ok = np.isfinite(f); lr_, lc_ = np.nonzero(near & ok & ((f <= PURE) | (f >= 1 - PURE)))
    lX, lY = to_sp.transform(tr.c + (lc_ + 0.5) * res, tr.f - (lr_ + 0.5) * res); lab_pts = np.stack([lX, lY], -1)
    lab_y = (f[lr_, lc_] >= 1 - PURE).astype(np.int8)
    tiles = photo_tiles(area or eo.BBOX)
    cen = pts.mean(1); owner = np.full(len(rr), -1)
    for i, t in enumerate(tiles):
        inside = (cen[:, 0] >= t["x0"]) & (cen[:, 0] < t["x1"]) & (cen[:, 1] >= t["y0"]) & (cen[:, 1] < t["y1"])
        owner[inside] = i
    todo = [i for i in range(len(tiles)) if (owner == i).any()]
    log(f"ortho {eo.BOX}: {len(rr)} mixed cells over {len(todo)} photo tiles")
    share = np.full((len(rr), SUB * SUB), np.nan, np.float32); stats = dict(tiles=0, blocks=0, no_model=0, pooled=0, acc=[])
    samples, failed = [], []

    def job(i, given=None):
        t = tiles[i]; sel = owner == i
        lin = (lab_pts[:, 0] >= t["x0"] - 50) & (lab_pts[:, 0] < t["x1"] + 50) & (lab_pts[:, 1] >= t["y0"] - 50) & (lab_pts[:, 1] < t["y1"] + 50)
        try:
            return i, sel, _tile_job(t, pts[sel], lab_pts[lin], lab_y[lin], given)
        except Exception as e:                                             # one tile failing leaves the rest
            log(f"  {t['name']}: {repr(e)[:160]}")
            return i, sel, (None, None, 0, None)

    with ThreadPoolExecutor(threads) as ex:
        for k, (i, sel, (s, acc, nb, smp)) in enumerate(ex.map(job, todo)):
            stats["tiles"] += 1; stats["blocks"] += nb
            if smp is not None:
                samples.append(smp)
            if acc is not None:
                stats["acc"].append(acc)
            if s is None:
                failed.append(i)
            else:
                share[sel] = s
            if (k + 1) % 25 == 0:
                log(f"  {k + 1}/{len(todo)} tiles, {stats['blocks']} blocks ({stats['blocks'] * 0.5:.0f} MB), {time.time() - t0:.0f}s")
    # tiles too thin to train their own: a second pass with one model trained on every tile's pixels in the box
    if failed and samples:
        Xp = np.concatenate([a for a, _ in samples]); yp = np.concatenate([b for _, b in samples]); rng = np.random.default_rng(1)
        idx = rng.permutation(len(yp)); cut = int(0.8 * len(yp))
        pm = HistGradientBoostingClassifier(max_iter=120, max_depth=8, learning_rate=0.15, class_weight="balanced").fit(Xp[idx[:cut]], yp[idx[:cut]])
        pacc = float((pm.predict(Xp[idx[cut:]]) == yp[idx[cut:]]).mean()); stats["pooled_accuracy"] = round(pacc, 3)
        log(f"  pooled model for {len(failed)} tiles: accuracy {pacc:.3f} on {len(yp) - cut} held-back pixels")
        if pacc >= MIN_ACC:
            with ThreadPoolExecutor(threads) as ex:
                for i, sel, (s, acc, nb, smp) in ex.map(lambda i: job(i, pm), failed):
                    stats["blocks"] += nb
                    if s is not None:
                        share[sel] = s; stats["pooled"] += 1
    stats["no_model"] = len(failed) - stats["pooled"]
    # keep a cell where the 2025 waterline crosses it: some parts water, some land
    wet = share > 0.5; have = np.isfinite(share).all(1); frac = np.where(have, wet.mean(1), np.nan)
    keep = have & (frac >= 1 / 64) & (frac <= 63 / 64)
    idx = (rr[keep] * W + cc[keep]).astype("<i4"); order = np.argsort(idx); idx = idx[order]
    bits = np.packbits(wet[keep][order].reshape(-1, SUB, SUB), axis=-1, bitorder="little").reshape(-1, SUB)   # row j: 8 parts, bit i = column i
    fname = f"waterfine{eo.sfx()}.txt"
    if area is not None:                                                   # a check of part of the box: return, write nothing
        return dict(rr=rr, cc=cc, share=share, keep=keep, W=W, stats=stats, tr=tr)
    (PATHS.web_data / fname).write_text(eo.b64z(np.concatenate([idx.view(np.uint8), bits.ravel()])))
    acc = np.asarray(stats["acc"]) if stats["acc"] else np.array([np.nan])
    meta = dict(file=fname, n=int(keep.sum()), sub=SUB, mixed_cells=int(len(rr)), tiles=stats["tiles"], blocks=stats["blocks"],
                tiles_pooled_model=stats["pooled"], pooled_accuracy=stats.get("pooled_accuracy"),
                tiles_without_model=stats["no_model"], accuracy_median=round(float(np.nanmedian(acc)), 3),
                accuracy_p10=round(float(np.nanpercentile(acc, 10)), 3),
                photo="NJOGIS 2025 orthophotos, 6-inch, leaf-off (flown winter 2025; flight dates not yet published)",
                credit=CREDIT, derivative=DERIVATIVE, cite=f"New Jersey Statewide Digital Aerial Imagery Catalog was accessed on {time.strftime('%Y-%m-%d')} from https://registry.opendata.aws/nj-imagery",
                built=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()))
    json.dump(meta, open(eo.C("eo_fine.json"), "w"), indent=1)
    log(f"ortho {eo.BOX}: {meta['n']} of {len(rr)} cells split; classifier accuracy median {meta['accuracy_median']}, "
        f"{stats['no_model']} tiles without a usable model; {stats['blocks']} blocks read in {time.time() - t0:.0f}s")
    return meta


def _mark(rr, cc, shape):
    m = np.zeros(shape, bool); m[rr, cc] = True
    return m


def run(log=print, boxes=None) -> dict:
    """Every coast box (or those listed); each stands alone if another fails."""
    out = {}
    for name in boxes or list(eo.BOXES):
        eo.use_box(name)
        try:
            out[name] = run_box(log)
        except Exception as e:
            log(f"ortho {name} failed: {repr(e)[:200]}")
    eo.use_box("focus")
    return out
