"""Sandbars from space: where waves break over the bars, from Sentinel-2 whitewater (experimental).

Method
  1. Shore-normal transects every 100 m from Manasquan Inlet to Little Egg Inlet (the shoreline tracker's), reaching
     700 m seaward of the mean-high-water line measured in the lidar/CUDEM elevation model.
  2. Clear Sentinel-2 L2A passes of the last 45 days with waves breaking: buoy 44091 Hs at least 0.6 m from the open-sea
     sector (30-190 deg) at the pass time. Per pass and transect, near-infrared reflectance (B08, 10 m) sampled every
     5 m. Water absorbs near-infrared, so open water is dark and foam from breaking waves is bright.
  3. The pass's own waterline (green/SWIR water index, as in the shoreline tracker) is found on the transect, and the
     swash and shore break within 30 m of it are left out. The open-water background (median 500-700 m out) is
     subtracted and the profile smoothed over 20 m.
  4. Passes are averaged in the fixed shoreline frame ("satellite time exposure", like the Argus time exposures in
     which the band of bright foam marks the bar crest; Lippmann & Holman 1989).
  5. Bars are peaks of the averaged foam profile that stand at least 0.015 reflectance above the background and above
     the darker trough on their landward side, and that at least two separate passes (and 40% of the passes seeing
     that transect) put within 30 m: foam that keeps coming back to one place is held there by the seafloor.
     Days with Hs above 2.5 m are left out, since the whole surf zone breaks then. Distances are from the
     mean-high-water shoreline. Waves break on and just
     seaward of a crest and the foam drifts shoreward, so a position is good to roughly +-25 m. Bars move after storms,
     and a bar too deep to break the waves of those days does not show.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import math

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from scipy.ndimage import map_coordinates, uniform_filter1d, zoom as ndzoom
from shapely.geometry import Point, shape
from skimage.filters import threshold_otsu

from .config import PATHS
from .shoreline import BAD_SCL, STAC, transects, utm2ll

D = np.arange(-150.0, 700.1, 5.0)                     # metres from the MHW baseline, positive seaward
_TR = None                                              # transects can be handed in (they take minutes to build)
BG = (D >= 500) & (D <= 700)


def _profiles(it, groups):
    """NIR and water-index profiles along every transect this pass covers."""
    geom = shape(it.geometry); A = it.assets
    out = {}
    with rasterio.open(A["nir"].href) as dn, rasterio.open(A["green"].href) as dg, rasterio.open(A["swir16"].href) as dsw, rasterio.open(A["scl"].href) as dsc:
        for g in groups:
            if not any(geom.contains(Point(utm2ll.transform(t["bx"], t["by"]))) for t in g):
                continue
            xs = np.concatenate([t["bx"] + D[[0, -1]] * t["nx"] for t in g]); ys = np.concatenate([t["by"] + D[[0, -1]] * t["ny"] for t in g])
            b = (xs.min() - 60, ys.min() - 60, xs.max() + 60, ys.max() + 60)
            w = from_bounds(*b, transform=dn.transform).round_offsets().round_lengths()
            N = dn.read(1, window=w, boundless=True, fill_value=0).astype(np.float32)
            G = dg.read(1, window=from_bounds(*b, transform=dg.transform).round_offsets().round_lengths(), boundless=True, fill_value=0, out_shape=N.shape).astype(np.float32)
            ws = from_bounds(*b, transform=dsw.transform).round_offsets().round_lengths()
            SW = dsw.read(1, window=ws, boundless=True, fill_value=0, out_shape=N.shape, resampling=Resampling.bilinear).astype(np.float32)
            sc = dsc.read(1, window=ws, boundless=True, fill_value=0); sc = ndzoom(sc, (N.shape[0] / sc.shape[0], N.shape[1] / sc.shape[1]), order=0)
            valid = (N > 0) & (G > 0) & (SW > 0) & ~np.isin(sc, list(BAD_SCL))
            if valid.mean() < .5:
                continue
            mndwi = (G - SW) / (G + SW + 1e-6)
            try:
                thr = float(np.clip(threshold_otsu(mndwi[valid]), -.2, .4))
            except Exception:
                thr = 0.0
            wt = dn.window_transform(w)
            for t in g:
                x = t["bx"] + D * t["nx"]; y = t["by"] + D * t["ny"]
                col = (x - wt.c) / wt.a - .5; row = (y - wt.f) / wt.e - .5
                ok = map_coordinates(valid.astype(np.float32), [row, col], order=0, mode="constant", cval=0) > .5
                if ok.mean() < .85:
                    continue
                nir = map_coordinates(N, [row, col], order=1, mode="nearest"); wi = map_coordinates(mndwi, [row, col], order=1, mode="nearest")
                out[t["id"]] = (nir, wi > thr)
    return dict(date=it.datetime.strftime("%Y-%m-%dT%H:%MZ"), sat=it.properties.get("platform", it.id[:3]), prof=out)


def _foam(nir, wet):
    """Background-subtracted, smoothed foam profile seaward of this pass's waterline (NaN elsewhere)."""
    run = np.convolve(wet.astype(float), np.ones(6), "full")[5:] >= 6          # 30 m of continuous water from here on
    if not run.any():
        return None
    iw = int(np.argmax(run)); start = iw + 6                                  # skip 30 m of swash / shore break
    if start >= len(D) - 20:
        return None
    bg = float(np.median(nir[BG])); f = uniform_filter1d(nir - bg, 4, mode="nearest")
    f[:start] = np.nan
    return f


def _bars(f, min_amp=150.0, min_drop=60.0):
    """Peaks of a foam profile (DN; 150 = 0.015 reflectance) with a trough on their landward side. Up to two, seaward last."""
    if f is None or not np.isfinite(f).any():
        return []
    v = np.nan_to_num(f, nan=-1e9); out = []
    for i in range(2, len(D) - 2):
        if v[i] < min_amp or D[i] > 600 or not (v[i] >= v[i - 1] and v[i] >= v[i + 1] and v[i] >= v[i - 2] and v[i] >= v[i + 2]):
            continue
        land = f[:i][np.isfinite(f[:i])]
        if len(land) < 3 or v[i] - land.min() < min_drop:                      # needs a darker trough shoreward
            continue
        out.append((float(D[i]), float(v[i])))
    keep = []                                                                  # merge peaks closer than 40 m
    for d, a in out:
        if keep and d - keep[-1][0] < 40:
            if a > keep[-1][1]:
                keep[-1] = (d, a)
        else:
            keep.append((d, a))
    keep = sorted(sorted(keep, key=lambda p: -p[1])[:2])
    return [round(d) for d, a in keep]


def _wave_obs():
    """Buoy 44091, last 45 days: height, dominant period and mean direction."""
    from .net import get
    from .obs import parse_ndbc
    df = parse_ndbc(get("https://www.ndbc.noaa.gov/data/realtime2/44091.txt", 60).text)
    df = df[["WVHT", "DPD", "MWD"]].apply(pd.to_numeric, errors="coerce")
    return df[(df["WVHT"] < 90)][~df.index.duplicated()].sort_index()


def update(days: int = 45, log=print) -> dict:
    from pystac_client import Client
    trans = _TR or transects(); nT = len(trans); now = pd.Timestamp.now(tz="UTC"); since = now - pd.Timedelta(days=days)
    lon_b, lat_b = utm2ll.transform([t["bx"] for t in trans], [t["by"] for t in trans])
    items = list(Client.open(STAC).search(collections=["sentinel-2-l2a"], bbox=[min(lon_b) - .02, min(lat_b) - .02, max(lon_b) + .03, max(lat_b) + .02],
                                          datetime=f"{since:%Y-%m-%dT%H:%M:%SZ}/{now:%Y-%m-%dT%H:%M:%SZ}", query={"eo:cloud_cover": {"lt": 50}}, max_items=500).items())
    wav = _wave_obs()

    def sea(t):
        s = wav[(wav.index >= t - pd.Timedelta(hours=2)) & (wav.index <= t + pd.Timedelta(hours=2))]
        h = s["WVHT"].dropna(); d = s["MWD"].dropna(); p = s["DPD"].dropna()
        return (float(h.median()) if len(h) else None, float(p.median()) if len(p) else None, float(d.median()) if len(d) else None)
    keep = []
    for it in items:
        hs, tp, mwd = sea(pd.Timestamp(it.datetime))
        if hs is not None and .6 <= hs <= 2.5 and (mwd is None or 30 <= mwd <= 190):   # big days break everywhere
            keep.append((it, hs, tp, mwd))
    log(f"sandbars: {len(items)} Sentinel-2 items in {days} days, {len(keep)} with waves breaking from the open sea")
    groups = [trans[i:i + 40] for i in range(0, nT, 40)]

    def one(k):
        try:
            return _profiles(k[0], groups), k
        except Exception as e:
            return None, (k, repr(e)[:120])
    with cf.ThreadPoolExecutor(6) as ex:
        res = list(ex.map(one, keep))
    by_day = {}
    for r, k in res:
        if r is None or not r["prof"]:
            continue
        day = r["date"][:10]; e = by_day.setdefault(day, dict(date=r["date"], sat=r["sat"], hs=k[1], tp=k[2], mwd=k[3], prof={}))
        for tid, pr in r["prof"].items():
            e["prof"].setdefault(tid, pr)
    days_ = sorted(by_day)
    F = np.full((len(days_), nT, len(D)), np.nan, np.float32)
    for a, day in enumerate(days_):
        for tid, (nir, wet) in by_day[day]["prof"].items():
            f = _foam(nir, wet)
            if f is not None:
                F[a, tid] = f
    with np.errstate(all="ignore"):
        comp = np.nanmean(F, 0) if len(days_) else np.full((nT, len(D)), np.nan)
    ncov = np.isfinite(F[:, :, len(D) // 2]).sum(0) if len(days_) else np.zeros(nT, int)
    # a bar counts only if separate passes, days apart and in different waves, put foam within 30 m of it: foam that
    # comes back to the same place is held there by the seafloor, a one-off is not
    per = [[_bars(F[a, j]) if np.isfinite(F[a, j]).any() else None for j in range(nT)] for a in range(len(days_))]
    bars_c, supp = [], []
    for j in range(nT):
        keep, sp = [], []
        for d in (_bars(comp[j]) if ncov[j] >= 2 else []):
            n = sum(1 for a in range(len(days_)) if per[a][j] and any(abs(d - x) <= 30 for x in per[a][j]))
            if n >= 2 and n >= .4 * ncov[j]:
                keep.append(d); sp.append(n)
        bars_c.append(keep); supp.append(sp)
    last = None
    for a in range(len(days_) - 1, -1, -1):                                    # newest pass with wide coverage
        cov = np.isfinite(F[a, :, len(D) // 2]).mean()
        if cov >= .3:
            last = dict(date=by_day[days_[a]]["date"], cov=round(float(cov), 2), bars=[_bars(F[a, j]) if np.isfinite(F[a, j]).any() else None for j in range(nT)]); break
    ll = lambda x, y: [round(v, 6) for v in utm2ll.transform(x, y)]
    T = []
    for t in trans:
        c = ll(t["bx"], t["by"]); e = ll(t["bx"] + 100 * t["nx"], t["by"] + 100 * t["ny"])
        T.append(dict(id=t["id"], c=c, n=[round((e[0] - c[0]) / 100, 9), round((e[1] - c[1]) / 100, 9)]))
    out = dict(meta=dict(method=" ".join(__doc__.split("Method")[1].split()), built=now.strftime("%Y-%m-%dT%H:%MZ"), days=days,
                         passes=[dict(date=by_day[d]["date"], sat=by_day[d]["sat"], hs=round(by_day[d]["hs"], 2), tp=by_day[d]["tp"], mwd=by_day[d]["mwd"],
                                      n=int(np.isfinite(F[a, :, len(D) // 2]).sum())) for a, d in enumerate(days_)]),
               t=T, comp=bars_c, support=supp, ncov=[int(v) for v in ncov], last=last,
               prof_step_m=5, prof_from_m=float(D[0]),
               prof=[[None if not np.isfinite(v) else int(round(v)) for v in comp[j][::2]] if ncov[j] else None for j in range(nT)])
    json.dump(out, open(PATHS.web_data / "sandbars.json", "w"), separators=(",", ":"))
    nb = sum(1 for b in bars_c if b)
    log(f"sandbars: {len(days_)} passes used, bars found on {nb} of {nT} transects" + (f"; newest pass {last['date']} ({last['cov']:.0%} of the coast)" if last else ""))
    return out
