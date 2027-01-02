"""Satellite shoreline tracker for the focus coast (Manasquan Inlet to Little Egg Inlet).

Method (CoastSat-style, adapted):
  1. Baseline = smoothed mean-high-water contour from NOAA CUDEM; shore-normal transects every 100 m.
  2. Each Sentinel-2 L2A pass (Element 84 Earth Search, public COGs): MNDWI from green (B03) and SWIR (B11) so breaking
     whitewater counts as water, scene-classification cloud mask, Otsu threshold, sub-pixel contour.
  3. Waterline crossing on each transect, shifted to MHW (0.55 m NAVD88) for tide (CO-OPS 8534720 Atlantic City)
     and Stockdon (2006) wave setup (NDBC 44091 Hs/Tp) using the transect's lidar beach-face slope.
  4. Trend = robust harmonic regression (straight line + annual cycle, one reweighting pass) over calm passes
     (Hs <= 2 m at buoy 44091), so the winter-narrow / summer-wide cycle does not read as erosion; the cycle's
     amplitude is kept as the seasonal swing. Annual change = same-season median vs one year earlier.

`update()` adds only passes newer than the last one in the record, so it can run daily.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
from pathlib import Path
import math
import os

import cv2, numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy.ndimage import map_coordinates, uniform_filter1d, zoom as ndzoom
from shapely.geometry import LineString, MultiLineString, Point, shape
from skimage.filters import threshold_otsu
from skimage.measure import find_contours

from .config import MHW_NAVD88, PATHS
from .dem import O, tsize
from .obs import coops_water_level, ndbc_history

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff,.vrt", GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES",
                  VSI_CACHE="TRUE", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2")
STAC = "https://earth-search.aws.element84.com/v1"
BAD_SCL = {0, 1, 3, 8, 9, 10}
utm2ll = Transformer.from_crs(32618, 4326, always_xy=True)


def transects(spacing: float = 100.0) -> list[dict]:
    M = np.load(PATHS.cache / "focus_z14_mosaic.npy"); mm = json.load(open(PATHS.cache / "focus_z14_meta.json"))
    px = tsize(14) / 256; minx = -O + mm["x0"] * tsize(14); maxy = O - mm["y0"] * tsize(14); ny, nx = M.shape
    xm = minx + (np.arange(nx) + .5) * px; ym = maxy - (np.arange(ny) + .5) * px
    m2ll = Transformer.from_crs(3857, 4326, always_xy=True); ll2utm = Transformer.from_crs(4326, 32618, always_xy=True); utm2m = Transformer.from_crs(32618, 3857, always_xy=True)
    pts = []
    for i in range(ny):  # scan from the ocean (east) for the first sustained land above MHW
        row = np.nan_to_num(M[i], nan=-50); land = row >= MHW_NAVD88; j = nx - 1
        while j > 0 and not land[j]:
            j -= 1
        if j <= 0 or land[max(0, j - 5):j + 1].sum() < 5:
            continue
        f = (MHW_NAVD88 - row[j + 1]) / (row[j] - row[j + 1] + 1e-9) if j + 1 < nx else 0
        pts.append((xm[j + 1] - f * px, ym[i]))
    pts = np.array(pts); E, N = ll2utm.transform(*m2ll.transform(pts[:, 0], pts[:, 1]))
    o = np.argsort(N); E, N = E[o], N[o]
    k = np.abs(E - pd.Series(E).rolling(41, center=True, min_periods=5).median().values) < 250; E, N = E[k], N[k]   # drop inlet jumps
    base = LineString(list(zip(uniform_filter1d(E, 61, mode="nearest"), N))).simplify(5); L = base.length; out = []
    for kk, s in enumerate(np.arange(spacing / 2, L - spacing / 2, spacing)):
        p = base.interpolate(s); a = base.interpolate(max(0, s - 50)); b = base.interpolate(min(L, s + 50))
        tx, ty = b.x - a.x, b.y - a.y; n = math.hypot(tx, ty); nxv, nyv = ty / n, -tx / n
        if nxv < 0:
            nxv, nyv = -nxv, -nyv
        t = dict(id=kk, x0=p.x - 250 * nxv, y0=p.y - 250 * nyv, x1=p.x + 350 * nxv, y1=p.y + 350 * nyv, bx=p.x, by=p.y, nx=nxv, ny=nyv)
        d = np.arange(-250, 351, 2.0); mx, my = utm2m.transform(t["bx"] + d * nxv, t["by"] + d * nyv)
        z = map_coordinates(np.nan_to_num(M, nan=-50), [(maxy - my) / px - .5, (mx - minx) / px - .5], order=1, mode="nearest")

        def cross(level):
            idx = np.where((z[:-1] >= level) & (z[1:] < level))[0]
            if len(idx) == 0:
                return None
            i = idx[-1]; return d[i] + (z[i] - level) / (z[i] - z[i + 1] + 1e-9) * 2
        xh, xl, x0_ = cross(MHW_NAVD88 + 1), cross(MHW_NAVD88 - 1), cross(MHW_NAVD88)
        t["slope"] = float(np.clip(2 / (xl - xh), .03, .2)) if (xh is not None and xl is not None and xl > xh) else .08
        t["dem_mhw"] = None if x0_ is None else round(float(x0_), 1)
        out.append(t)
    return out


def _band(g, wt, shp, back=130., out=280.):
    """Beach and surf of a group of lines on the scene's grid."""
    a, b = (np.array([[t["bx"] + d * t["nx"], t["by"] + d * t["ny"]] for t in g]) for d in (-back, out)); P = np.r_[a, b[::-1]]; m = np.zeros(shp, np.uint8); cv2.fillPoly(m, [np.round(np.c_[(P[:, 0] - wt.c) / wt.a, (P[:, 1] - wt.f) / wt.e]).astype(np.int32)], 1); return m.astype(bool)


def _process_item(it, groups):
    out = []
    geom = shape(it.geometry); hrefs = {k: it.assets[k].href for k in ["green", "swir16", "scl"]}
    with rasterio.open(hrefs["green"]) as dg, rasterio.open(hrefs["swir16"]) as dsw, rasterio.open(hrefs["scl"]) as dsc:
        for g in groups:
            if not any(geom.contains(Point(utm2ll.transform(t["bx"], t["by"]))) for t in g):
                continue
            xs = [t["x0"] for t in g] + [t["x1"] for t in g]; ys = [t["y0"] for t in g] + [t["y1"] for t in g]
            b = (min(xs) - 60, min(ys) - 60, max(xs) + 60, max(ys) + 60)
            w = from_bounds(*b, transform=dg.transform).round_offsets().round_lengths()
            G = dg.read(1, window=w, boundless=True, fill_value=0).astype(np.float32)
            ws = from_bounds(*b, transform=dsw.transform).round_offsets().round_lengths()
            SW = dsw.read(1, window=ws, boundless=True, fill_value=0, out_shape=G.shape, resampling=Resampling.bilinear).astype(np.float32)
            sc = dsc.read(1, window=ws, boundless=True, fill_value=0); sc = ndzoom(sc, (G.shape[0] / sc.shape[0], G.shape[1] / sc.shape[1]), order=0)
            data = (G > 0) & (SW > 0); wt = dg.window_transform(w); bad = np.isin(sc, list(BAD_SCL)); band = _band(g, wt, G.shape)
            # the scene's own cloud mask often takes bright sand and white water for cloud, and the contour then runs round the mask: on the beach only the sky over the sea and the land beside it counts
            cloud = cv2.GaussianBlur((bad & ~band & data).astype(np.float32), (0, 0), 30) / np.maximum(cv2.GaussianBlur((~band & data).astype(np.float32), (0, 0), 30), 1e-3)
            valid = data & ~np.where(band, cloud > .25, bad)
            if valid.mean() < .6:
                continue
            mndwi = (G - SW) / (G + SW + 1e-6)
            try:
                thr = float(np.clip(threshold_otsu(mndwi[valid]), -.2, .4))
            except Exception:
                thr = 0.0
            lines = [LineString(list(zip(wt.c + (c[:, 1] + .5) * wt.a, wt.f + (c[:, 0] + .5) * wt.e)))
                     for c in find_contours(np.where(valid, mndwi, thr - 1), thr) if len(c) >= 8]
            if not lines:
                continue
            ml = MultiLineString(lines)
            for t in g:
                cy, cx = int(round((t["by"] - wt.f) / wt.e)), int(round((t["bx"] - wt.c) / wt.a))
                if not (0 <= cy < G.shape[0] and 0 <= cx < G.shape[1]) or cloud[cy, cx] > .25: continue
                inter = LineString([(t["x0"], t["y0"]), (t["x1"], t["y1"])]).intersection(ml)
                pts_ = [] if inter.is_empty else ([inter] if inter.geom_type == "Point" else [p for p in getattr(inter, "geoms", []) if p.geom_type == "Point"])
                if pts_:
                    xo = min([((p.x - t["bx"]) * t["nx"] + (p.y - t["by"]) * t["ny"]) for p in pts_], key=abs)
                    if abs(xo) <= 220:
                        out.append((t["id"], float(xo)))
    return dict(date=it.datetime.strftime("%Y-%m-%dT%H:%MZ"), sat=it.properties.get("platform", it.id[:3]), res=out)


def _stats(X, meta_rows, now):
    T = pd.to_datetime([m["date"] for m in meta_rows]); tyr = ((T - T[0]).total_seconds() / 86400 / 365.25).values
    calm = np.array([(m["hs"] is not None and m["hs"] <= 2.0) for m in meta_rows]); stats = []
    for j in range(X.shape[1]):
        y = X[:, j]; mk = np.isfinite(y) & calm; rate = season = None
        if mk.sum() >= 16 and np.ptp(tyr[mk]) > 1.5:
            A = np.vstack([np.ones(mk.sum()), tyr[mk], np.sin(2 * np.pi * tyr[mk]), np.cos(2 * np.pi * tyr[mk])]).T
            coef = np.linalg.lstsq(A, y[mk], rcond=None)[0]; res = y[mk] - A @ coef
            w = 1 / np.maximum(np.abs(res), 1.4826 * np.median(np.abs(res)) + 1e-6)
            coef = np.linalg.lstsq(A * w[:, None], y[mk] * w, rcond=None)[0]
            rate = float(coef[1]); season = float(np.hypot(coef[2], coef[3]))
        recent = [y[i] for i, ts in enumerate(T) if np.isfinite(y[i]) and calm[i] and (now - ts).days <= 45]
        lastyr = [y[i] for i, ts in enumerate(T) if np.isfinite(y[i]) and calm[i] and 320 <= (now - ts).days <= 410]
        ann = float(np.median(recent) - np.median(lastyr)) if (len(recent) >= 2 and len(lastyr) >= 2) else None
        stats.append(dict(rate=None if rate is None else round(rate, 2), change=None if ann is None else round(ann, 1),
                          season=None if season is None else round(season, 1), n=int(np.isfinite(y).sum())))
    return stats, calm


def second(region: str = "ac") -> tuple:
    """The lines and the record of a further stretch of coast (surf_region.py): its transects with the beach slope of the newest lidar at
    each street (survey.py), and where its passes are kept (the app only gets what weekly.py makes of them)."""
    d = PATHS.cache / f"replay_{region}"; T = json.load(open(d / "transects.json")); f = PATHS.web_data / "survey.json"
    if f.exists():
        m = json.load(open(f))["m"]["slope"][-len(T):]
        for t, v in zip(T, m):
            q = [x for x in v if x is not None]; t["slope"] = float(np.clip(np.median(q), .03, .2)) if q else t.get("slope", .05)
    return T, d / "sat_shorelines.json"


def update(start: str = "2024-12-01", log=print, trans=None, path=None, until=None) -> dict:
    """Build or extend the record. Existing passes are kept; only newer Sentinel-2 items are processed. trans, path: another stretch
    (second()); until: stop there (a window around an old survey)."""
    from pystac_client import Client
    path = Path(path) if path else PATHS.web_data / "sat_shorelines.json"
    prev = json.load(open(path)) if path.exists() else None
    trans = trans or transects(); nT = len(trans); now = pd.Timestamp(until, tz="UTC") if until else pd.Timestamp.now(tz="UTC")
    if prev and len(prev["transects"]) == nT and prev["meta"].get("v", 1) < 2 and not until:
        try: prev = again(prev, trans, log); json.dump(prev, open(path, "w"), separators=(",", ":"))
        except Exception as e: log("record not read anew, the old one goes on:", repr(e)[:160])                       # noqa: BLE001
    if prev and len(prev["transects"]) == nT and prev["meta"].get("v") == 2 and not until:
        try: prev = retide(prev, trans, log); json.dump(prev, open(path, "w"), separators=(",", ":"))
        except Exception as e: log("tide of the record not put right, tried again next time:", repr(e)[:160])          # noqa: BLE001
    since = pd.Timestamp(prev["dates"][-1]) + pd.Timedelta(hours=1) if prev and len(prev["transects"]) == nT else pd.Timestamp(start, tz="UTC")
    lon_b, lat_b = utm2ll.transform([t["x0"] for t in trans] + [t["x1"] for t in trans], [t["y0"] for t in trans] + [t["y1"] for t in trans])
    items = list(Client.open(STAC).search(collections=["sentinel-2-l2a"], bbox=[min(lon_b) - .01, min(lat_b) - .01, max(lon_b) + .01, max(lat_b) + .01],
                                          datetime=f"{since:%Y-%m-%dT%H:%M:%SZ}/{now:%Y-%m-%dT%H:%M:%SZ}", query={"eo:cloud_cover": {"lt": 60}}, max_items=2000).items())
    log("new Sentinel-2 items", len(items))
    groups = [trans[i:i + 40] for i in range(0, nT, 40)]
    with cf.ThreadPoolExecutor(8) as ex:
        done = [r for r in ex.map(lambda it: _safe(_process_item, it, groups), items) if r]
    wl = coops_water_level("8534720", since - pd.Timedelta(days=1), now, "NAVD", "water_level")
    wav = ndbc_history("44091", list(range(since.year, now.year + 1)))
    by = {}
    for d in done:
        e = by.setdefault(d["date"][:10], dict(date=d["date"], sat=d["sat"], obs={}))
        for tid, v in d["res"]:
            e["obs"].setdefault(tid, []).append(v)
    sl = np.array([t["slope"] for t in trans]); rows, metas = [], []
    for k in sorted(by):
        e = by[k]; t = pd.Timestamp(e["date"]); eta = at(wl, t); hs = at(wav["WVHT"], t, 3); tp = at(wav["DPD"], t, 3)
        raw = np.full(nT, np.nan)
        for tid, v in e["obs"].items():
            raw[tid] = float(np.median(v))
        setup = .35 * sl * np.sqrt(hs * 9.81 * tp ** 2 / (2 * np.pi)) if (hs is not None and tp is not None) else 0
        if eta is None or np.isfinite(raw).sum() < max(15, .15 * nT):
            continue
        rows.append(raw + (eta + setup - MHW_NAVD88) / sl)
        metas.append(dict(date=e["date"], sat=e["sat"], eta=round(eta, 3), hs=None if hs is None else round(hs, 2), tp=None if tp is None else round(tp, 1)))
    if prev and len(prev["transects"]) == nT:
        X = np.vstack([np.array([[np.nan if v is None else v for v in r] for r in prev["x"]], float)] + ([np.array(rows)] if rows else []))
        metas = [dict(date=d, sat=s, eta=e, hs=h, tp=p) for d, s, e, h, p in zip(prev["dates"], prev["sats"], prev["eta"], prev["hs"], prev["tp"])] + metas
    else:
        X = np.array(rows)
    med = np.nanmedian(X, 0); mad = np.nanmedian(np.abs(X - med), 0) + 3; X[np.abs(X - med) > 4 * 1.4826 * mad] = np.nan
    stats, calm = _stats(X, metas, now)
    ll = lambda x, y: [round(v, 6) for v in utm2ll.transform(x, y)]
    out = dict(meta=dict(method=" ".join(__doc__.split("Method")[1].split("`update()`")[0].split()), mhw_navd88=MHW_NAVD88, dates=len(metas), calm=int(calm.sum()), start=start, v=(prev or dict(meta=dict(v=3)))["meta"].get("v", 1),
                         built=now.strftime("%Y-%m-%dT%H:%MZ")),
               transects=[dict(id=t["id"], a=ll(t["x0"], t["y0"]), b=ll(t["x1"], t["y1"]), c=ll(t["bx"], t["by"]), slope=round(t["slope"], 3), dem_mhw=t["dem_mhw"], **stats[k])
                          for k, t in enumerate(trans)],
               dates=[m["date"] for m in metas], sats=[m["sat"] for m in metas], eta=[m["eta"] for m in metas], hs=[m["hs"] for m in metas], tp=[m["tp"] for m in metas],
               calm=[bool(c) for c in calm], x=[[None if not np.isfinite(v) else round(float(v), 1) for v in row] for row in X])
    json.dump(out, open(path, "w"), separators=(",", ":"))
    log("passes in record", len(metas))
    return out


def at(series, t, win=2):
    """A series at the minute t. Both times in nanoseconds: pandas 3 may keep the index in microseconds, and until 2027-01-02 every pass therefore got the last value of its window, the water
    two hours and the waves three hours after the picture."""
    s = series[(series.index >= t - pd.Timedelta(hours=win)) & (series.index <= t + pd.Timedelta(hours=win))].dropna()
    return float(np.interp(t.as_unit("ns").value, s.index.as_unit("ns").asi8, s.values)) if len(s) >= 2 else None


def retide(prev, trans, log=print, wl=None, wav=None):
    """The record with the water level and waves of the minute of each pass in place of those hours later (see at()). The edges as seen stay, only what was added for tide and set-up is
    changed. Tried on the passes of two years against the gauge: a place scattered 10.5 m about its own months where it was 12.4 (around Atlantic City 13.2 and 22.2)."""
    t = [pd.Timestamp(q) for q in prev["dates"]]; sl = np.array([q["slope"] for q in trans]); X = np.array([[np.nan if v is None else v for v in r] for r in prev["x"]], float); su = lambda h, p: .35 * sl * np.sqrt(h * 9.81 * p ** 2 / (2 * np.pi)) if h is not None and p is not None else 0 * sl
    if wl is None: wl = coops_water_level("8534720", t[0] - pd.Timedelta(days=1), t[-1] + pd.Timedelta(days=1), "NAVD", "water_level")
    if wav is None: wav = ndbc_history("44091", list(range(t[0].year, t[-1].year + 1)))
    E, H, P, D, n = [], [], [], [], 0
    for i, q in enumerate(t):
        e0, h0, p0 = prev["eta"][i], prev["hs"][i], prev["tp"][i]; e, h, p = at(wl, q), at(wav["WVHT"], q, 3), at(wav["DPD"], q, 3); n += e is not None; e = e0 if e is None else round(e, 3); h, p = (h0, p0) if h is None or p is None else (round(h, 2), round(p, 1))
        X[i] += (e - e0 + su(h, p) - su(h0, p0)) / sl; E.append(e); H.append(h); P.append(p); D.append(e - e0)
    if n < .8 * len(D): raise RuntimeError(f"the gauge answered for only {n} of {len(D)} passes")
    log(f"record with the tide of the right minute: {len(D)} passes, the level had been off by {np.std(D):.2f} m (sd)")
    return {**prev, "meta": {**prev["meta"], "v": 3}, "eta": E, "hs": H, "tp": P, "calm": [bool(h is not None and h <= 2.0) for h in H], "x": [[None if not np.isfinite(v) else round(float(v), 1) for v in r] for r in X]}


def again(prev, trans, log=print):
    """Every pass of a record read once more with the better cloud test (2027-01-01: on the passes of half a year 2.6 % of the edges stood over 40 m off the passes around them, 7.0 % before;
    a place against its neighbours 6.2 m, 7.4 before). Tide and waves of each pass stay as they were."""
    from pystac_client import Client
    nT = len(trans); lon, lat = utm2ll.transform([t["x0"] for t in trans] + [t["x1"] for t in trans], [t["y0"] for t in trans] + [t["y1"] for t in trans]); a, b = prev["dates"][0], prev["dates"][-1]; box = [min(lon) - .01, min(lat) - .01, max(lon) + .01, max(lat) + .01]
    its = list(Client.open(STAC).search(collections=["sentinel-2-l2a"], bbox=box, datetime=f"{a[:10]}T00:00:00Z/{b[:10]}T23:59:59Z", query={"eo:cloud_cover": {"lt": 60}}, max_items=2000).items()); groups = [trans[i:i + 40] for i in range(0, nT, 40)]; obs = {}
    with cf.ThreadPoolExecutor(8) as ex:
        for r in ex.map(lambda it: _safe(_process_item, it, groups), its):
            if r:
                for k, v in r["res"]: obs.setdefault(r["date"][:10], {}).setdefault(k, []).append(v)
    sl = np.array([t["slope"] for t in trans]); X = np.full((len(prev["dates"]), nT), np.nan); n = 0
    for i, q in enumerate(prev["dates"]):
        o = obs.get(q[:10])
        if not o: X[i] = [np.nan if v is None else v for v in prev["x"][i]]; continue
        n += 1; raw = np.full(nT, np.nan); hs, tp = prev["hs"][i], prev["tp"][i]
        for k, v in o.items(): raw[k] = float(np.median(v))
        X[i] = raw + (prev["eta"][i] + (.35 * sl * np.sqrt(hs * 9.81 * tp ** 2 / (2 * np.pi)) if hs is not None and tp is not None else 0) - MHW_NAVD88) / sl
    if n < .8 * len(prev["dates"]): raise RuntimeError(f"only {n} of {len(prev['dates'])} passes could be read")
    med = np.nanmedian(X, 0); mad = np.nanmedian(np.abs(X - med), 0) + 3; X[np.abs(X - med) > 4 * 1.4826 * mad] = np.nan; log(f"record read anew with the better cloud test: {n} of {len(prev['dates'])} passes, {int(np.isfinite(X).sum())} edges, {sum(v is not None for r in prev['x'] for v in r)} before")
    return {**prev, "meta": {**prev["meta"], "v": 2}, "x": [[None if not np.isfinite(v) else round(float(v), 1) for v in r] for r in X]}


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception:
        return None
