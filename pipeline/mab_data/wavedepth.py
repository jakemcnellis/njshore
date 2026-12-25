"""Depth from wave speed (experimental): the sea floor from space, from how fast swell crests move between bands.

Sentinel-2 records its 10 m bands a fraction of a second apart (B02 -> B04 about 1.005 s, 0.986-1.025 across the
swath; ESA, Binet et al. 2022, ISPRS J. Photogramm.), so on a long-swell day every crest has moved a little between the
blue and the red image. In shallow water, swell slows down and its crests bunch up: from the crest spacing k and the
swell's frequency w, linear dispersion w^2 = g k tanh(k h) gives the depth h.

Points every 100 m along every 3rd street's shore-normal line (surf_breaks.json), 200 m to 4 km out. Passes: clear
(> 80% of streets seen), long swell (buoy 44091 peak period >= 9 s, 0.3-2.2 m), 2023 on (the surf record's own list).
For each pass and point:
  * the largest window (800, 640, 480 or 320 m) that is >= 97% open water with no foam;
  * k: the 2D spectrum's peak (slope spectrum divided by k^2, giving the height spectrum), searched only in the
    shoreward half-plane within 75 deg of the swell's travel and in the band of wavenumbers the buoy's period allows
    for 1-60 m of water;
  * w: the buoy's peak period; the band-to-band phase shift gives a second, independent w, kept only within 0.8-1.25
    of the buoy's (otherwise the peak is not the swell);
  * h: depth below the water at the pass; minus that pass's tide at the street (NAVD88) gives depth below NAVD88 zero.
Kept: k*h <= KH_MAX (beyond that the swell barely feels the bottom and the depth is not determined; chosen on the 2023
passes and tested on 2024-2026). Composite: per point, the median over passes (needs MIN_PASSES); spread = median
absolute deviation.

Tests (export_web meta.tests): against the survey map (NOAA CUDEM; mean over a 300 m box), by depth band, composites
from 2024-2026 passes only; and once against the Army Corps' Barnegat Inlet channel survey of 2026-09-29 (INLET_TEST).
"""
from __future__ import annotations

import datetime as dt
import glob
import json
import math
import os
import time
import warnings

import numpy as np
import pandas as pd
import requests

from .config import PATHS

G = 9.81
DT_24 = 1.005                      # s, B02 -> B04
SIZES = (80, 64, 48, 32)           # windows in 10 m pixels
WREL = (0.8, 1.25)                 # measured / buoy frequency
KH_MAX = 1.0
MIN_PASSES = 3
SHOW = (3.0, 18.0)                 # depths shown in the app (m): deeper than ~18 m the swell barely feels the bottom
STAC = "https://earth-search.aws.element84.com/v1"
BBOX = (-74.40, 39.40, -73.85, 40.20)
BANDS = [(4, 6), (6, 8), (8, 10), (10, 12), (12, 15), (15, 18), (18, 22)]
# One-off check against USACE Philadelphia District, Barnegat Inlet "Atlantic Ocean to End of Jetty" condition survey
# BI_01_BIE_20260929_CS (eHydro, public domain): 1,967 thinned soundings, ft below MLLW, NJ State Plane ftUS; MLLW taken
# as -0.60 m NAVD88 (-0.36 m at CO-OPS 8533615 inside the inlet, -0.80 m at Atlantic City). 100 m grid over the survey,
# 12 passes 2025-2026, same filters; soundings within 150 m of a grid point averaged. Script: tools/wavedepth_inlet.py.
INLET_TEST = dict(survey="BI_01_BIE_20260929_CS", date="2026-09-29", by="USACE Philadelphia District (eHydro)", passes=12,
                  grid_points_with_reading=9, sat_minus_usace_m=2.18, survey_map_minus_usace_m=1.09,
                  note="Few readings: jetties, breaking on the bar and tidal currents defeat the method in the inlet")


def _dir():
    p = PATHS.cache / "wavedepth"; p.mkdir(parents=True, exist_ok=True); return p


def k_of(w, h):
    """Wavenumber from linear dispersion (Newton), w rad/s, h m (arrays)."""
    k = w * w / G / np.sqrt(np.tanh(w * w * h / G))
    for _ in range(30):
        f = G * k * np.tanh(k * h) - w * w
        k = k - f / (G * np.tanh(k * h) + G * k * h / np.cosh(k * h) ** 2)
    return k


def depth_of(w, k):
    r = w * w / (G * k)
    return np.where(r < 0.995, np.arctanh(np.clip(r, 0, 0.995)) / k, np.nan)


def points(every=3, dists=range(200, 4001, 100)) -> pd.DataFrame:
    B = json.load(open(PATHS.cache / "surf_breaks.json")); rows = []
    for n in range(0, len(B), every):
        b = B[n]; lon0, lat0 = b["shore"]; kx = 111320 * math.cos(math.radians(lat0))
        for d in dists:
            rows.append((n, d, lon0 + b["nE"] * d / kx, lat0 + b["nN"] * d / 111320))
    return pd.DataFrame(rows, columns=["n", "d", "lon", "lat"])


def items_for(day, bbox=BBOX):
    r = requests.post(f"{STAC}/search", json={"collections": ["sentinel-2-l2a"], "bbox": list(bbox),
                      "datetime": f"{day[:4]}-{day[4:6]}-{day[6:]}T00:00:00Z/{day[:4]}-{day[4:6]}-{day[6:]}T23:59:59Z", "limit": 20}, timeout=60).json()
    return r.get("features", [])


def _read(item, bounds_ll):
    """Windows of the four 10 m bands over a lon/lat box (read windows only, never whole scenes)."""
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds
    env = dict(GDAL_HTTP_TIMEOUT="30", GDAL_HTTP_CONNECTTIMEOUT="15", GDAL_HTTP_MAX_RETRY="3", GDAL_HTTP_RETRY_DELAY="1",
               GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", VSI_CACHE="TRUE")
    out = {}
    with rasterio.Env(**env):
        for b in ("blue", "green", "red", "nir"):
            with rasterio.open(item["assets"][b]["href"]) as ds:
                bb = transform_bounds("EPSG:4326", ds.crs, *bounds_ll)
                win = from_bounds(*bb, ds.transform).round_offsets().round_lengths()
                out[b] = ds.read(1, window=win, boundless=True, fill_value=0).astype(np.float32)
                out["transform"] = ds.window_transform(win); out["crs"] = ds.crs
    return out


class Spec:
    """FFT grids per window size, for one pass's period and direction."""
    def __init__(self, T, dir_from, dx=10.0):
        self.w = 2 * math.pi / T; to = math.radians((dir_from + 180) % 360); self.u = (math.sin(to), math.cos(to))
        self.g = {}
        for s in SIZES:
            pad = 256 if s > 48 else 128
            kf = np.fft.fftfreq(pad, d=dx) * 2 * math.pi; KN, KE = np.meshgrid(kf, kf, indexing="ij"); KK = np.hypot(KE, KN)
            k_lo = 0.8 * self.w ** 2 / G; k_hi = min(float(k_of(np.array(self.w), np.array(1.0))), 2 * math.pi / (2.6 * dx))
            band = (KK >= k_lo) & (KK <= k_hi) & ((KE * self.u[0] + KN * self.u[1]) > math.cos(math.radians(75)) * KK)
            self.g[s] = dict(pad=pad, KN=KN, KE=KE, KK=KK, band=band, han=np.outer(np.hanning(s), np.hanning(s)), dk=kf[1] - kf[0],
                             wt=1.0 / np.maximum(KK, 1e-6) ** 2)

    def one(self, A, B, s):
        g = self.g[s]
        FA = np.fft.fft2((A - A.mean()) * g["han"], s=(g["pad"], g["pad"])); FB = np.fft.fft2((B - B.mean()) * g["han"], s=(g["pad"], g["pad"]))
        P = (np.abs(FA) ** 2 + np.abs(FB) ** 2) * g["wt"]; Pb = np.where(g["band"], P, 0)
        i = np.unravel_index(np.argmax(Pb), Pb.shape)
        if Pb[i] <= 0:
            return None
        nb = (np.abs(g["KN"] - g["KN"][i]) <= 1.5 * g["dk"]) & (np.abs(g["KE"] - g["KE"][i]) <= 1.5 * g["dk"])
        wgt = P * nb; kn = (g["KN"] * wgt).sum() / wgt.sum(); ke = (g["KE"] * wgt).sum() / wgt.sum(); k = math.hypot(kn, ke)
        C = (FA * np.conj(FB) * nb).sum(); ph = float(np.angle(C))
        return k, math.degrees(math.atan2(ke, kn)) % 360, ph, abs(ph) / DT_24, float(Pb[i] / (P[g["band"]].sum() + 1e-9))


def run_pass(day, T, dir_from, pts, log=print) -> pd.DataFrame:
    """Depth estimates at the points for one pass (every tile that covers them), with the window size used."""
    from rasterio.transform import rowcol
    from rasterio.warp import transform as wtrans
    from shapely.geometry import Point, shape
    items = items_for(day); sp = Spec(T, dir_from); out = []
    done = np.zeros(len(pts), bool)
    for it in items:
        poly = shape(it["geometry"]); pb = float(str(it["properties"].get("s2:processing_baseline", "4")).split(".")[0] or 4)
        inside = np.array([poly.contains(Point(x, y)) for x, y in zip(pts.lon, pts.lat)]) & ~done
        if inside.sum() < 20:
            continue
        P = pts[inside]
        bounds = (P.lon.min() - .02, P.lat.min() - .02, P.lon.max() + .02, P.lat.max() + .02)
        t0 = time.time(); img = _read(it, bounds)
        g, n_ = img["green"], img["nir"]; foam_dn = (1000 if pb >= 4 else 0) + 600
        water = ((g - n_) / (g + n_ + 1e-6) > 0.05) & (n_ < foam_dn) & (g > 0)
        xs, ys = wtrans("EPSG:4326", img["crs"], list(P.lon), list(P.lat)); rr, cc = rowcol(img["transform"], xs, ys)
        A0, B0 = img["blue"], img["red"]; H, W = A0.shape
        for (idx, row), r, c in zip(P.iterrows(), rr, cc):
            for s in SIZES:
                r0, c0 = r - s // 2, c - s // 2
                if r0 < 0 or c0 < 0 or r0 + s > H or c0 + s > W or water[r0:r0 + s, c0:c0 + s].mean() < 0.97:
                    continue
                res = sp.one(A0[r0:r0 + s, c0:c0 + s][::-1], B0[r0:r0 + s, c0:c0 + s][::-1], s)
                if res is None:
                    break
                k, dto, ph, w_m, share = res
                out.append(dict(idx=idx, n=row.n, d=row.d, lon=row.lon, lat=row.lat, size=s, k=k, dirto=dto, ph=ph, w_m=w_m,
                                wrel=w_m / sp.w, share=share, h=float(depth_of(np.array(sp.w), np.array(k))), day=day, tile=it["id"].split("_")[1]))
                break
        done |= inside
        log(f"  wavedepth {day} {it['id']}: {int(inside.sum())} points, read {time.time() - t0:.0f} s")
    return pd.DataFrame(out)


def passes(rec) -> list:
    d = rec["days"].astype(str); im = rec["IM"].mean(1)
    return [i for i in range(len(d)) if rec["tp"][i] >= 9 and 0.3 <= rec["hs"][i] <= 2.2 and im[i] > 0.8 and d[i] >= "2023"]


def update(log=print) -> int:
    """Run every selected pass not yet done; returns how many were added."""
    from . import surfrecord as SR
    rec = SR.load(); d = rec["days"].astype(str); pts = None; added = 0
    for i in passes(rec):
        f = _dir() / f"sdb_{d[i]}.csv.gz"
        if f.exists() or (_dir() / f"sdb_{d[i]}.csv").exists():
            continue
        pts = points() if pts is None else pts
        try:
            df = run_pass(d[i], float(rec["tp"][i]), float(rec["mwd"][i]), pts, log)
        except Exception as e:  # noqa: BLE001 - one bad pass does not stop the rest
            log(f"  wavedepth {d[i]} failed: {e!r}"[:200]); continue
        if len(df):
            df["eta"] = [float(rec["eta"][i][int(n)]) for n in df.n]
        _save(df, f); added += 1
        log(f"  wavedepth {d[i]}: {len(df)} estimates, {int(df.wrel.between(*WREL).sum()) if len(df) else 0} pass the frequency check")
    return added


COLS = ["n", "d", "lon", "lat", "size", "k", "wrel", "h", "day", "eta"]


def _save(df, f):
    """Keep only the estimates that pass the frequency check (the rest are never used), compactly; an empty file marks
    a pass that gave none."""
    if len(df):
        df = df[df.wrel.between(*WREL)][COLS]
    else:
        df = pd.DataFrame(columns=COLS)
    df.round(dict(lon=5, lat=5, k=6, wrel=4, h=3, eta=3)).to_csv(f, index=False, compression="gzip")


def survey_points(pts, half=150.0) -> pd.DataFrame:
    """Survey-map depth (m below NAVD88; NOAA CUDEM) as the mean over a 300 m box at each point, cached."""
    f = _dir() / "survey_points.csv"
    if f.exists():
        D = pd.read_csv(f)
        if len(D) == len(pts):
            return D
    from . import dem
    off = np.linspace(-half, half, 5); acc = []
    for dy in off:
        for dx in off:
            acc.append(dem.depth_at(pts.lon + dx / (111320 * np.cos(np.radians(pts.lat))), pts.lat + dy / 111320, z=11))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        D = pts.copy(); D["h_dem"] = np.nanmean(np.vstack(acc), 0)
    D.to_csv(f, index=False)
    return D


def load() -> pd.DataFrame:
    """Every kept single-pass estimate: frequency check passed, k h <= KH_MAX; h0 = depth below NAVD88 zero."""
    fs = sorted(glob.glob(str(_dir() / "sdb_2*.csv*"))); dfs = [x for x in (pd.read_csv(f) for f in fs) if len(x)]
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    df = df[df.wrel.between(*WREL) & np.isfinite(df.h)].copy()
    df["kh"] = df.k * df.h; df["h0"] = df.h - df.eta; df["day"] = df.day.astype(str)
    return df[df.kh <= KH_MAX]


def composite(df, min_passes=MIN_PASSES) -> pd.DataFrame:
    g = df.groupby(["n", "d"]).agg(lon=("lon", "first"), lat=("lat", "first"), h0=("h0", "median"), np_=("h0", "count"),
                                   mad=("h0", lambda x: float((x - x.median()).abs().median())), first=("day", "min"), last=("day", "max")).reset_index()
    return g[g.np_ >= min_passes]


def tests(df, D) -> dict:
    """Error against the survey map by depth band: composites from 2024-2026 passes only (the thresholds were set on
    2023), and single passes."""
    out = {}
    for tag, sub in (("composite", composite(df[df.day >= "2024"])), ("single", df[df.day >= "2024"])):
        s = sub.merge(D[["n", "d", "h_dem"]], on=["n", "d"]); s = s[np.isfinite(s.h_dem)]
        e = s.h0 - s.h_dem; rows = []
        for a, b in BANDS:
            m = (s.h_dem > a) & (s.h_dem <= b)
            if m.sum() >= 5:
                rows.append(dict(band=[a, b], n=int(m.sum()), mae=round(float(e[m].abs().median()), 2), bias=round(float(e[m].median()), 2),
                                 p90=round(float(e[m].abs().quantile(0.9)), 2), rel=round(float((e[m].abs() / s.h_dem[m]).median()), 3)))
        m = s.h_dem.between(4, 22)
        out[tag] = dict(bands=rows, n=int(m.sum()), mae=round(float(e[m].abs().median()), 2), bias=round(float(e[m].median()), 2),
                        p90=round(float(e[m].abs().quantile(0.9)), 2))
    out["passes_tested"] = int(df[df.day >= "2024"].day.nunique())
    return out


def export_web(log=print) -> dict:
    df = load()
    if not len(df):
        log("  wavedepth: no passes yet"); return {}
    pts = points(); D = survey_points(pts); C = composite(df).merge(D[["n", "d", "h_dem"]], on=["n", "d"], how="left")
    C = C[C.h0.between(*SHOW) & ~(C.h_dem > SHOW[1])]
    days = sorted(df.day.unique()); T = tests(df, D)
    rnd = lambda v, k=1: None if v is None or not np.isfinite(v) else round(float(v), k)
    out = dict(meta=dict(built=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), passes=len(days), first=days[0], last=days[-1],
                         days=days, every_street=3, step_m=100, d0=200, windows_m=[s * 10 for s in SIZES], kh_max=KH_MAX, min_passes=MIN_PASSES,
                         wrel=list(WREL), show_m=list(SHOW), tests=T, inlet=INLET_TEST,
                         method=("Swell crests move between Sentinel-2's blue and red bands (recorded about 1 s apart); crest spacing and "
                                 "the buoy's period give the depth by linear wave dispersion. Median of clear long-swell passes; depth below NAVD88."),
                         credit="Contains modified Copernicus Sentinel data (ESA), via Element 84 Earth Search; NOAA NDBC 44091; survey map NOAA CUDEM"),
               p=[[int(r.n), int(r.d), round(r.lon, 5), round(r.lat, 5), rnd(r.h0), rnd(r.mad), int(r.np_), rnd(r.h_dem), r["first"], r["last"]]
                  for _, r in C.iterrows()],
               sv={str(n): [rnd(v) for v in g.sort_values("d").h_dem] for n, g in D.groupby("n")})
    json.dump(out, open(PATHS.web_data / "wavedepth.json", "w"), separators=(",", ":"))
    log(f"  wavedepth: {len(out['p'])} points from {len(days)} passes ({days[0]}-{days[-1]}); 2024-26 composite "
        f"median miss {T['composite']['mae']} m over {T['composite']['n']} points")
    return out


def run(log=print, refresh=True) -> dict:
    if refresh:
        update(log)
    return export_web(log)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Depth from wave speed: new passes (--refresh), then data/wavedepth.json")
    ap.add_argument("--refresh", action="store_true")
    run(refresh=ap.parse_args().refresh)
