"""Storm mode, the moving part: hourly water level at twelve tide gauges from Margate to Manasquan, 5 days ahead.

The NWS issues a water-level forecast for the ocean at Atlantic City, Barnegat Light and Manasquan. The nine other bay
gauges (Margate, Atlantic City's Inside Thorofare and Marina, Absecon Creek, Little Egg Inlet, Ship Bottom, Waretown, Seaside,
Mantoloking) have flood stages but no forecast. Here each of them gets one from how it has answered the ocean since 2016:

  level = weights x (the ocean level at Atlantic City over the past 48 h, wind stress, offshore wave height, and terms that
          switch on when the ocean stays high), ridge regression with extra weight on high water (train()).
  Two sets of weights since 24 Dec 2026, averaged: one reads the ocean at the Steel Pier gauge, one at the Marina gauge inside
          the inlet. In high waves the pier gauge stands 3 to 7 inches lower at high water than the Marina does, and the bays
          follow the Marina: on 30 floods since Feb 2025, forecast 6 to 78 hours ahead, the crest was missed by 1.8 inches
          instead of 2.1, and came out 1.0 too low instead of 1.4.
  Drivers ahead of now: the NWS Atlantic City forecast (3 days), then tide + NOAA P-ETSS mean surge; GFS wind at buoy
          44065; GFS-Wave height at buoy 44091. The band runs the P-ETSS 10% and 90% scenarios and a wind 12% stronger or 15%
          weaker through the same weights and adds the model's own tested error. GFS wind is taken at 0.9 for the buoy's 5 m
          height (mild air over cold water).
  Then the gauge corrects it: half of the average miss of the past 24 h is taken off, fading over two days, and 90% of what the
  newest reading still misses by, fading over 8 hours.
  Every driver is held inside the range seen since 2016, so a stronger wind than any on record cannot run away with the answer.

Tested on storms it had not seen (train 2016-2024, test Jan 2025 - Nov 2026): see meta.test in the output.
All heights are NAVD88 (cm); each gauge's own MLLW (what NWS flood stages use) = NAVD88 + off ft, measured by comparing the
NWS relay with the USGS NAVD88 record of the same gauge.

  python -m mab_data.surge --train      fit the weights from the gauge history (static/surge_coef.json)
  python -m mab_data.surge              write web/data/surge.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PATHS
from .net import get

UTC = dt.timezone.utc
F2C = 30.48
NODES = [
    dict(id="TKTN4", name="Little Egg Inlet", lat=39.5089, lon=-74.3247, off=1.83),
    dict(id="SBTN4", name="Ship Bottom", lat=39.6542, lon=-74.1858, off=0.94),
    dict(id="WATN4", name="Waretown", lat=39.7700, lon=-74.1883, off=0.52),
    dict(id="BGLN4", name="Barnegat Light", lat=39.7608, lon=-74.1106, off=1.18),
    dict(id="BASN4", name="Seaside", lat=39.9461, lon=-74.1025, off=0.47),
    dict(id="MTLN4", name="Mantoloking", lat=40.0406, lon=-74.0544, off=0.30),
    dict(id="MSNN4", name="Manasquan", lat=40.1117, lon=-74.0447, off=2.37),
    dict(id="ACYN4", name="Atlantic City ocean", lat=39.3567, lon=-74.4183, off=2.61),
    dict(id="ATLN4", name="Atlantic City Marina", lat=39.3778, lon=-74.4236, off=2.39),            # these four since 24 Dec 2026, after the first eight: the app counts on the order
    dict(id="ALCN4", name="Atlantic City, Inside Thorofare", lat=39.3536, lon=-74.4569, off=2.40),
    dict(id="MGTN4", name="Margate", lat=39.3375, lon=-74.5131, off=2.33),
    dict(id="ASCN4", name="Absecon Creek", lat=39.4231, lon=-74.5000, off=2.41),
]
AC_OFF = 2.61                                                            # MLLW of the ocean gauge at Atlantic City
FIT = ["TKTN4", "SBTN4", "WATN4", "BGLN4", "MTLN4", "MSNN4", "ATLN4", "ALCN4", "MGTN4", "ASCN4"]
LAG = 48
NWPS = "https://api.water.noaa.gov/nwps/v1/gauges/"
STATIC = Path(__file__).with_name("static_surge.json")
DAYS = [0.2, 0.5, 1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 365]


# ---------- features ----------
def features(ac: pd.Series, tx: pd.Series, ty: pd.Series, hs: pd.Series) -> np.ndarray:
    """One row per hour. ac: ocean level (ft NAVD88); tx, ty: wind speed x (east, north) wind (m2/s2); hs: wave height (m)."""
    X = [ac.shift(k).values for k in range(LAG + 1)]
    for s in (tx, ty):
        for a, b in ((0, 3), (3, 8), (8, 20)):
            X.append(s.shift(a).rolling(b - a, min_periods=1).mean().values)
    l13, l25, pk = ac.rolling(13, min_periods=6).mean(), ac.rolling(25, min_periods=12).mean(), ac.rolling(3, min_periods=1).max()
    for s in (l13, l25, pk.shift(1), pk.shift(4), pk.shift(13)):
        for h0 in (1.0, 2.0):
            X.append((np.maximum(s - h0, 0) ** 1.5).values)
    X.append((np.maximum(l25, 0) ** 2).values)
    for a, b in ((0, 6), (6, 18), (18, 36)):
        w = hs.shift(a).rolling(b - a, min_periods=1).mean(); X += [w.values, (w ** 2).values]
    X.append((hs.rolling(12, min_periods=1).mean() * np.maximum(l25, 0)).values)
    return np.column_stack(X)


RAINS = ((0, 12), (12, 24), (24, 48), (48, 96))


def rain_features(cum: pd.Series) -> np.ndarray:
    """Inches of rain on the shore in the hours before, from a running total: rain falls on the bay and runs off into it."""
    return np.column_stack([(cum.shift(a) - cum.shift(b)).values for a, b in RAINS])


def rain_step(miss, R, use):
    """What rain adds to the bay (ft an inch, by age), found on what the first step still misses in wet hours, never below zero and pulled
    towards nothing. Kept apart from the first step on purpose: fitted together, rain took credit from wind and the flood peaks got worse."""
    from scipy.optimize import nnls
    a = use & np.isfinite(miss) & np.isfinite(R).all(1) & (R[:, :3].sum(1) >= .5); n = R.shape[1]; return nnls(np.vstack([R[a], np.sqrt(a.sum() * .02) * np.eye(n)]), np.concatenate([miss[a], np.zeros(n)]))[0]


def ridge(X, y, use, lam=60.0, wt=6.0):
    ok = np.isfinite(X).all(1) & np.isfinite(y) & use; A, b = X[ok], y[ok]; t, tt = np.quantile(b, [.9, .999])
    w = 1 + wt * np.clip((b - t) / (tt - t), 0, 1.5); mu = (A * w[:, None]).sum(0) / w.sum(); sd = np.sqrt((w[:, None] * (A - mu) ** 2).sum(0) / w.sum()) + 1e-9
    Z = (A - mu) / sd; bm = (b * w).sum() / w.sum(); c = np.linalg.solve((Z * w[:, None]).T @ Z + lam * np.eye(Z.shape[1]), (Z * w[:, None]).T @ (b - bm)); g = c / sd
    return g, float(bm - mu @ g)


# ---------- history (training only) ----------
def _hist(folder):
    """Hourly history 2016 on: bay gauges and Atlantic City in ft NAVD88 (USGS, CO-OPS files written by p5_gauges.py)."""
    out = {}
    for l in FIT:
        parts = []
        for f in sorted(glob.glob(f"{folder}/{l}_*.csv")):
            if os.path.getsize(f) < 100:
                continue
            d = pd.read_csv(f, low_memory=False); c = [k for k in d.columns if k.endswith("_72279")]
            if c:
                parts.append(pd.Series(pd.to_numeric(d[c[0]], errors="coerce").values, index=pd.to_datetime(d["t"])).dropna())
        s = pd.concat(parts).sort_index(); s = s[~s.index.duplicated()]; s = s[(s > -6) & (s < 14)]; out[l] = s.groupby(s.index.round("1h")).mean()
    H = pd.DataFrame(out).asfreq("1h"); a = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{folder}/AC_*.csv"))]); a.index = pd.to_datetime(a["t"]); a = a.sort_index(); a = a[~a.index.duplicated()]
    H["AC"] = a["hourly_height"].reindex(H.index); return H.loc["2016-01-01":]


def _fill(A, first):
    a = A[first].copy()
    for k in A.columns:
        if k != first:
            m = a.notna() & A[k].notna(); a = a.fillna(A[k] * float((a[m] * A[k][m]).sum() / (A[k][m] ** 2).sum()))
    return a.interpolate(limit=8)


def _hist_wind_waves(idx, windpkl):
    W = pd.read_pickle(windpkl); U, V = {}, {}
    for k, d in W.items():
        q = pd.DataFrame(dict(u=-d.ws * np.sin(np.radians(d.wd)), v=-d.ws * np.cos(np.radians(d.wd)))); q.index = q.index.round("1h"); q = q.groupby(level=0).mean().reindex(idx); U[k], V[k] = q.u, q.v
    u, v = _fill(pd.DataFrame(U), "44065"), _fill(pd.DataFrame(V), "44065"); sp = np.hypot(u, v)
    from . import replay as R
    hs = {}
    for st in ("44091", "44065", "44025", "44009"):
        o = R.load_obs(st)
        if len(o):
            x = o["WVHT"].copy(); x.index = x.index.tz_convert(None).round("1h"); hs[st] = x.groupby(level=0).mean().reindex(idx)
    return u * sp, v * sp, _fill(pd.DataFrame(hs), "44091")


def _event_peaks(y, p, thr, idx, gap=36):
    s = pd.Series(y, index=idx); q = s[s >= thr].index; ev = []
    for t in q:
        if not ev or (t - ev[-1][1]) > pd.Timedelta(hours=gap):
            ev.append([t, t])
        else:
            ev[-1][1] = t
    out = []
    for a, b in ev:
        i, j = max(0, idx.get_loc(a) - 3), idx.get_loc(b) + 4; out.append((np.nanmax(p[i:j]) - np.nanmax(y[i:j])) * F2C)
    return np.array(out)


def train(folder="training/gauges", windpkl="training/wind_ndbc.pkl", log=print):
    H = _hist(folder); idx = H.index; tx, ty, hs = _hist_wind_waves(idx, windpkl); X = features(H.AC, tx, ty, hs); info = _info(); S = dict(fit={}, test={}, rain={}, seaside=None)
    # daily rain on our shore (middle of the volunteers' and airport gauges, read at 7 AM), laid evenly over its 24 hours
    rd = pd.read_csv(f"{folder}/rain_daily.csv", index_col=0, parse_dates=True)["inch"].fillna(0); c = pd.Series(np.cumsum(rd.values), index=rd.index + pd.Timedelta(hours=12)); R = rain_features(c.reindex(c.index.union(idx)).interpolate("time").reindex(idx)); wet = np.nan_to_num(R[:, :3].sum(1)) >= 1
    tr, te = np.asarray(idx < "2025-01-01"), np.asarray((idx >= "2025-01-01") & (idx < "2026-12-01")); off = {n["id"]: n["off"] for n in NODES}
    for l in FIT:
        y = H[l].values; g, c = ridge(X, y, tr); p0 = X @ g + c; p = p0 + np.nan_to_num(R) @ rain_step(y - p0, R, tr); m = te & np.isfinite(y) & np.isfinite(p); thr = info[l]["flood"]["minor"] - off[l]; q = m & wet
        pk = _event_peaks(np.where(m, y, np.nan), p, thr, idx); hi = m & (y >= thr)
        S["test"][l] = dict(rmse_cm=round(float(np.sqrt(np.mean((y - p)[m] ** 2)) * F2C), 1), storms=int(len(pk)), peak_miss_cm=round(float(np.abs(pk).mean()), 1), peak_bias_cm=round(float(pk.mean()), 1),
                            peak_p90_cm=round(float(np.quantile(np.abs(pk), .9)), 1), flood_hours_hit=round(float(100 * ((p >= thr) & hi).sum() / max(1, hi.sum()))),
                            wet_rmse_cm=[round(float(np.sqrt(np.mean((y - v)[q] ** 2)) * F2C), 1) for v in (p0, p)], peak_miss_no_rain_cm=round(float(np.abs(_event_peaks(np.where(m, y, np.nan), p0, thr, idx)).mean()), 1))
        g, c = ridge(X, y, np.ones(len(idx), bool)); S["fit"][l] = dict(w=[float(f"{v:.6g}") for v in g], c=round(c, 5)); S["rain"][l] = [round(float(v), 5) for v in rain_step(y - X @ g - c, R, np.ones(len(idx), bool))]; log(l, S["test"][l], "cm an inch of rain, by age:", [round(v * F2C, 1) for v in S["rain"][l]])
    ok = np.isfinite(X).all(1); S["range"] = dict(lo=[float(f"{v:.5g}") for v in X[ok].min(0)], hi=[float(f"{v:.5g}") for v in X[ok].max(0)])   # drivers are held inside these ahead of time
    # exceedance: the level the day's highest water passes on D days a year, 2022-2026
    cut = "2022-01-01"; S["exceed"] = {}
    for l in FIT:
        d = H[l].loc[cut:].groupby(H.loc[cut:].index.normalize()).agg(["max", "count"]); d = d["max"][d["count"] >= 20]
        S["exceed"][l] = [round(float(np.quantile(d, max(0, 1 - q / 365.25))) * F2C) for q in DAYS]
    a = H.AC.loc[cut:]; d = a.groupby(a.index.normalize()).agg(["max", "count"]); d = d["max"][d["count"] >= 20]; S["exceed"]["ACYN4"] = [round(float(np.quantile(d, max(0, 1 - q / 365.25))) * F2C) for q in DAYS]
    # Seaside (USGS 01408205) has no hourly archive: its last 30 days against its neighbours, and its daily highs since 2015
    ob = {l: _observed(l) for l in ("BASN4", "MTLN4", "WATN4", "SBTN4")}; hb = pd.DataFrame({l: s for l, s in ob.items()}).asfreq("1h"); Q = _seaside_x(hb); y = hb["BASN4"].values
    ok = np.isfinite(Q).all(1) & np.isfinite(y); wk = (np.arange(len(y)) // 120)[ok]; A, b = Q[ok], y[ok]; e = np.zeros(len(b))
    def rr(A, b, lam=2.0):
        mu, sd = A.mean(0), A.std(0); Z = (A - mu) / sd; c = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (b - b.mean())); return c / sd, b.mean() - mu @ (c / sd)
    for k in np.unique(wk):
        g, c = rr(A[wk != k], b[wk != k]); e[wk == k] = A[wk == k] @ g + c - b[wk == k]
    g, c = rr(A, b); S["seaside"] = dict(w=[float(f"{v:.6g}") for v in g], c=round(float(c), 5)); S["test"]["BASN4"] = dict(from_neighbours_rmse_cm=round(float(np.sqrt(np.mean(e ** 2)) * F2C), 1), hours=int(ok.sum()))
    log("BASN4 from its neighbours, held-out 5-day blocks:", S["test"]["BASN4"])
    j = get("https://waterservices.usgs.gov/nwis/dv/?format=json&sites=01408205&startDT=2022-01-01&endDT=" + dt.date.today().isoformat() + "&siteStatus=all", 120).json()
    for ts in j["value"]["timeSeries"]:
        if ts["variable"]["options"]["option"][0].get("optionCode") == "00021":
            v = np.array([float(x["value"]) for x in ts["values"][0]["value"]]); v = v[v > -50]; S["exceed"]["BASN4"] = [round(float(np.quantile(v, max(0, 1 - q / 365.25))) * F2C) for q in DAYS]
    # storms on record: crests from the NWS tables. "events": every flood since 2016, made once on 22 Dec 2026 (cloud notes in PLAN.md, Phase 2G)
    S["events"] = (json.loads(STATIC.read_text()).get("events") if STATIC.exists() else None) or []; S["storms"] = _storms(info); S["trained"] = f"{idx[0]:%Y-%m-%d} to {idx[-1]:%Y-%m-%d}"; STATIC.write_text(json.dumps(S, separators=(",", ":"))); log("wrote", STATIC); return S


def marina(H):
    """The Marina gauge (ft NAVD88) on the footing of the ocean gauge: its middle distance from it taken off quarter by quarter (the two
    drifted by 1 to 7 cm over the years), the ocean gauge where the Marina has none. (series, what to add to a reading of today)"""
    q = [H.index.year, H.index.quarter]; d = (H.ATLN4 - H.AC).groupby(q).transform("median"); keep = 0.0427; return (H.ATLN4 - d + keep).combine_first(H.AC), round(float(keep - d.dropna().iloc[-1]), 4)


def train_more(folder="training/gauges", windpkl="training/wind_ndbc.pkl", log=print):
    """Weights for the four gauges at Atlantic City, and the second set (read at the Marina) for all. What the first eight had stays as it was.
    test: both sets averaged, trained on 2016-2024, judged on 2025 to Nov 2026 with the wind, waves and ocean that came."""
    S = json.loads(STATIC.read_text()); H = _hist(folder); idx = H.index; tx, ty, hs = _hist_wind_waves(idx, windpkl); ma, tie = marina(H); X, X2 = features(H.AC, tx, ty, hs), features(ma, tx, ty, hs); info = _info(); off = {n["id"]: n["off"] for n in NODES}; al = np.ones(len(idx), bool)
    rd = pd.read_csv(f"{folder}/rain_daily.csv", index_col=0, parse_dates=True)["inch"].fillna(0); c = pd.Series(np.cumsum(rd.values), index=rd.index + pd.Timedelta(hours=12)); R = rain_features(c.reindex(c.index.union(idx)).interpolate("time").reindex(idx)); wet = np.nan_to_num(R[:, :3].sum(1)) >= 1
    tr, te = np.asarray(idx < "2025-01-01"), np.asarray((idx >= "2025-01-01") & (idx < "2026-12-01")); S["fit2"], S["tie"] = {}, tie; fl = lambda g: [float(f"{v:.6g}") for v in g]
    for l in FIT:
        y = H[l].values; g, c = ridge(X, y, tr); one = X @ g + c; p0 = one
        if l != "ATLN4": g2, c2 = ridge(X2, y, tr); p0 = (one + X2 @ g2 + c2) / 2
        p = p0 + np.nan_to_num(R) @ rain_step(y - p0, R, tr); m = te & np.isfinite(y) & np.isfinite(p); thr = info[l]["flood"]["minor"] - off[l]; q = m & wet; pk = _event_peaks(np.where(m, y, np.nan), p, thr, idx); hi = m & (y >= thr); old = (S["test"].get(l) or {}).get("peak_miss_cm")
        S["test"][l] = dict(rmse_cm=round(float(np.sqrt(np.mean((y - p)[m] ** 2)) * F2C), 1), storms=int(len(pk)), peak_miss_cm=round(float(np.abs(pk).mean()), 1), peak_bias_cm=round(float(pk.mean()), 1), peak_p90_cm=round(float(np.quantile(np.abs(pk), .9)), 1), flood_hours_hit=round(float(100 * ((p >= thr) & hi).sum() / max(1, hi.sum()))),
                            wet_rmse_cm=[round(float(np.sqrt(np.mean((y - v)[q] ** 2)) * F2C), 1) for v in (p0, p)], peak_miss_one_cm=round(float(np.abs(_event_peaks(np.where(m, y, np.nan), one, thr, idx)).mean()), 1))
        if l not in S["fit"]: g, c = ridge(X, y, al); S["fit"][l] = dict(w=fl(g), c=round(c, 5))
        g, c = np.array(S["fit"][l]["w"]), S["fit"][l]["c"]; p0 = X @ g + c
        if l != "ATLN4": g2, c2 = ridge(X2, y, al); S["fit2"][l] = dict(w=fl(g2), c=round(c2, 5)); p0 = (p0 + X2 @ g2 + c2) / 2
        S["rain"][l] = [round(float(v), 5) for v in rain_step(y - p0, R, al)]
        if l not in S["exceed"]: d = H[l].loc["2022-01-01":].groupby(H.loc["2022-01-01":].index.normalize()).agg(["max", "count"]); d = d["max"][d["count"] >= 20]; S["exceed"][l] = [round(float(np.quantile(d, max(0, 1 - q / 365.25))) * F2C) for q in DAYS]
        log(l, S["test"][l], "was", old, "| cm an inch of rain:", [round(v * F2C, 1) for v in S["rain"][l]])
    ok = np.isfinite(X2).all(1); S["range2"] = dict(lo=fl(X2[ok].min(0)), hi=fl(X2[ok].max(0))); new = [n["id"] for n in NODES[8:]]
    for e in S["events"]:                                                # every flood since 2016 at the new gauges too
        d = pd.Timestamp(e["id"][1:]); w = H.loc[d - pd.Timedelta(hours=18):d + pd.Timedelta(hours=48)]; e["lv"] = e["lv"][:8] + [None if w[l].notna().sum() < 20 else round(float(w[l].max()) * F2C) for l in new]
    S["storms"] = _storms(info); STATIC.write_text(json.dumps(S, separators=(",", ":"))); log("tie", tie, "storms", S["storms"]); return S


STORMS = [("sandy", "Sandy", "Oct 2012", "2012-10-28", "2012-11-01"), ("jonas", "Jonas", "Jan 2016", "2016-01-22", "2016-01-25"), ("oct18", "Oct 27", "2018", "2018-10-26", "2018-10-29"),
          ("sep26", "Sept nor'easter", "2026", "2026-09-24", "2026-09-29"), ("nov26", "Thanksgiving", "2026", "2026-11-25", "2026-11-29")]
# waves within 3 h of each storm's highest water at Atlantic City, from the NDBC archive: height m, peak period s, direction they came
# from, depth m at the buoy, buoy (44091 Barnegat; Sandy came before it, so 44025). For the 3-D wave scenes.
STORM_WAVES = dict(sandy=[9.65, 13.3, 90, 40, "44025"], jonas=[7.58, 9.9, 68, 26, "44091"], oct18=[5.61, 9.9, 91, 26, "44091"], sep26=[5.41, 11.1, 80, 26, "44091"], nov26=[5.4, 10.0, 93, 26, "44091"])


def _storms(info):
    """Highest water of each named storm at each gauge, cm NAVD88: the NWS crest tables, else the recorded hourly maximum."""
    H = _hist("training/gauges") if os.path.isdir("training/gauges") else None; out = []
    for sid, name, when, a, b in STORMS:
        lv = []
        for n in NODES:
            v = None
            for c in (info[n["id"]].get("crests") or []):
                if a <= c["t"][:10] <= b:
                    v = max(v or -99, c["stage"] - n["off"])
            if v is None and H is not None:
                col = "AC" if n["id"] == "ACYN4" else n["id"]
                if col in H and H[col].loc[a:b].notna().sum() > 20:
                    v = float(H[col].loc[a:b].max())
            lv.append(None if v is None else round(v * F2C))
        out.append(dict(id=sid, name=name, when=when, lv=lv))
    return out


# ---------- live inputs ----------
def _info():
    def one(n):
        j = get(NWPS + n["id"], 60).json(); fl = {k: v["stage"] for k, v in j["flood"]["categories"].items() if v.get("stage") not in (None, -9999)}
        cr = [dict(t=c["occurredTime"], stage=c["stage"]) for c in ((j["flood"].get("crests") or {}).get("historic") or []) + ((j["flood"].get("crests") or {}).get("recent") or []) if c.get("stage") and c.get("occurredTime")]
        return n["id"], dict(flood=fl, crests=cr, name=j.get("name"))
    with ThreadPoolExecutor(4) as ex:
        return dict(ex.map(one, NODES))


def _series(j):
    r = [(x["validTime"], x["primary"]) for x in j.get("data", []) if x.get("primary") is not None and x["primary"] > -900]
    return pd.Series([b for _, b in r], index=pd.to_datetime([a for a, _ in r]).tz_localize(None), dtype=float) if r else pd.Series(dtype=float, index=pd.DatetimeIndex([]))


CATCH = (.9, 8.0)                                                        # share of the newest miss that is taken off, and the hours over which that fades
USGS = dict(TKTN4="01409335", SBTN4="01409146", WATN4="01409124", BGLN4="01409125", BASN4="01408205", MTLN4="01408168", MSNN4="01408048", ATLN4="01410600", ALCN4="01410560", MGTN4="01411330", ASCN4="01410510")
RAW = {}                                                                 # each gauge's readings as they came, for what they say after the last whole hour


def _raw(l):
    """A gauge's 6-minute readings (ft NAVD88): the Weather Service's feed, and after its last one the owner's own (USGS; for the ocean NOAA CO-OPS),
    set to the same level. On 24 Dec 2026 the owner's was up to half an hour ahead at six of twelve gauges."""
    from . import waterlevel as WL
    off = next(n["off"] for n in NODES if n["id"] == l); a = _series(get(f"{NWPS}{l}/stageflow/observed", 90).json()) - off; t1 = dt.datetime.now(UTC)
    try:
        if l == "ACYN4": r = [(pd.Timestamp(t, unit="s"), v - off) for t, v in WL._coops("8534720", "water_level", t1 - dt.timedelta(hours=6), t1)]
        else:
            j = get(f"https://waterservices.usgs.gov/nwis/iv/?format=json&sites={USGS[l]}&parameterCd=72279&period=PT6H", 60).json()["value"]["timeSeries"]
            r = [(pd.Timestamp(x["dateTime"]).tz_convert("UTC").tz_localize(None), float(x["value"])) for q in j[:1] for x in q["values"][0]["value"] if float(x["value"]) > -900]
        b = pd.Series(dict(r), dtype=float).sort_index()
    except Exception:                                                    # noqa: BLE001 - the first feed carries on alone
        return a
    if not len(a) or not len(b): return a if len(a) else b
    d = (a - b).dropna(); more = b[b.index > a.index.max()]; return pd.concat([a, more + (float(d.tail(10).mean()) if len(d) >= 3 else 0.0)])


def _observed(l):
    """Hourly means, half an hour to either side; the newest hour only once a reading has passed it, and then with the same reach before as after."""
    s = _raw(l); RAW[l] = s
    if not len(s): return s
    h = s.groupby(s.index.round("1h")).mean(); e = s.index.max(); h = h[h.index <= e]; k = h.index[-1]; w = max(pd.Timedelta(minutes=6), min(e - k, pd.Timedelta(minutes=30))); q = s[(s.index >= k - w) & (s.index <= k + w)]
    if len(q): h.iloc[-1] = float(q.mean())
    return h


def _newer(l, base, idx, fade=CATCH[1]):
    """What the newest readings (the last quarter hour) say against a forecast: how much to add at each hour, and the newest reading. For our own
    line, which the hourly readings have already corrected, that is little (24 Dec 2026, 11 runs of a storm week: the miss one hour ahead fell from
    1.1 to 0.9 in, two hours ahead from 1.5 to 1.4). The NWS line comes as it was issued hours before: there it fell from 4.7 to 1.8 in one hour
    ahead, from 5.4 to 2.8 after two, from 5.1 to 3.0 after four and from 5.2 to 4.0 after six, with a slower fade (18 h)."""
    s = RAW.get(l)
    if s is None or not len(s): return 0.0, None
    e = s.index.max(); last = [int(e.tz_localize("UTC").timestamp()), int(round(float(s.iloc[-1]) * F2C))]; z = s[s.index > e - pd.Timedelta(minutes=15)]; t = z.index[0] + (z.index - z.index[0]).mean(); b = base.dropna(); now = pd.Timestamp(dt.datetime.now(UTC).replace(tzinfo=None))
    if now - e > pd.Timedelta(hours=2) or t <= b.index[0] or t >= b.index[-1]: return 0.0, last
    d = float(np.clip(z.mean() - np.interp((t - b.index[0]) / pd.Timedelta(hours=1), (b.index - b.index[0]) / pd.Timedelta(hours=1), b.values), -1.5, 1.5)); h = (idx - t) / pd.Timedelta(hours=1)
    return np.where(h > 0, CATCH[0] * d * np.exp(-np.maximum(h, 0) / fade), 0.0), last


def _nws(l):
    off = next(n["off"] for n in NODES if n["id"] == l); j = get(f"{NWPS}{l}/stageflow/forecast", 90).json(); return _series(j) - off, j.get("issuedTime")




def _catch_up(miss, idx, lead):
    """What the gauge itself says about the forecast: half of the average miss of the past 24 h is taken off, fading over two days,
    and 90% of what the newest reading still misses by, fading over 8 h. Chosen on 2022-2024 with weights fitted to 2021; in the
    flood hours of 2025-2026, which neither had seen, the average miss fell from 2.5 to 1.0 inch one hour after a reading, from
    2.6 to 1.9 after three and from 2.7 to 2.4 after six."""
    b = float(miss.mean()) * .5 if miss.notna().sum() >= 8 else 0.0; out = b * np.exp(-lead / 48); z = miss.dropna()
    if len(z):
        out = out + CATCH[0] * float(np.clip(z.iloc[-1] - b, -1.5, 1.5)) * np.exp(-np.maximum((idx - z.index[-1]) / pd.Timedelta(hours=1), 0).values / CATCH[1])
    return out


def _seaside_x(hb):
    return np.column_stack([hb[l].shift(k).values for l in ("MTLN4", "WATN4", "SBTN4") for k in (-2, 0, 2)])


def _buoy(B, sid, mid, idx, keys):
    """Hourly series at a buoy: its readings, then the model at the same point (vars in keys)."""
    b = next((x for x in B if x["id"] == sid), None); out = {}
    if not b:
        return {k: pd.Series(np.nan, idx) for k in keys}
    ob, mo = b.get("obs") or {}, (b.get("models") or {}).get(mid) or {}
    for k, (ko, km, f) in keys.items():
        o = pd.Series([np.nan if v is None else float(v) for v in ob.get(ko, [])], index=pd.to_datetime([t.replace("Z", "") for t in ob.get("time", [])])) if ob.get(ko) else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        m = pd.Series([np.nan if v is None else float(v) * f for v in mo.get(km, [])], index=pd.to_datetime([t.replace("Z", "") for t in mo.get("time", [])])) if mo.get(km) else pd.Series(dtype=float, index=pd.DatetimeIndex([]))
        o.index = o.index.round("1h"); o = o.groupby(level=0).mean().reindex(idx); m = m[~m.index.duplicated()]
        m = m.reindex(m.index.union(idx)).interpolate("time", limit_area="inside").reindex(idx); out[k] = (o, m)
    return out


def _rain_members():
    z = np.load(PATHS.cache / "rain_members.npz"); return dict(t=z["t"], A=z["A"], w=z["w"], day=z["day"]) if time.time() - z["t"][36] < 7 * 3600 else None


def build(log=print, rain_on=True) -> dict:
    from . import waterlevel as WL
    S = json.loads(STATIC.read_text()); now = dt.datetime.now(UTC).replace(minute=0, second=0, microsecond=0, tzinfo=None); idx = pd.date_range(now - dt.timedelta(hours=144), now + dt.timedelta(hours=108), freq="1h")
    info = _info(); ob, src = {}, {}
    with ThreadPoolExecutor(4) as ex:
        for l, r in zip([n["id"] for n in NODES], ex.map(lambda n: _try(lambda: _observed(n["id"]), log, n["name"] + " readings"), NODES)):
            ob[l] = r.reindex(idx) if r is not None else pd.Series(np.nan, idx)
    nws, issued = {}, None
    for l in ("ACYN4", "BGLN4", "MSNN4"):
        r = _try(lambda: _nws(l), log, l + " NWS forecast"); nws[l] = r[0].reindex(idx) if r else pd.Series(np.nan, idx); issued = (r[1] if r else None) or issued
    # ocean at Atlantic City: readings, then the NWS forecast, then tide + P-ETSS surge joined on at the hand-over. Gaps between
    # readings are bridged, but never the hours after the last one: until 22 Dec 2026 those stood flat for 3 h and spoiled the bay's next 8 h
    t0, t1 = idx[0].to_pydatetime().replace(tzinfo=UTC), idx[-1].to_pydatetime().replace(tzinfo=UTC) + dt.timedelta(hours=1)
    tide = pd.Series(dict((pd.Timestamp(t, unit="s"), v) for t, v in WL._coops("8534720", "predictions", t0, t1, "h"))).reindex(idx) - AC_OFF
    P = _try(lambda: WL._petss([dict(id="8534720")], log), log, "P-ETSS"); pe = {}
    for k in ("e10", "mean", "e90"):
        v = ((P or {}).get("8534720") or {}).get(k); pe[k] = pd.Series({pd.Timestamp(t, unit="s"): x for t, x in v}).reindex(idx) if v else pd.Series(np.nan, idx)
    ac = ob["ACYN4"].interpolate(limit=3, limit_area="inside"); last = ac.last_valid_index(); an = ac - tide; anom = an.last(  # noqa: E1101
        "24h").mean() if False else float(an.loc[:last].tail(24).mean()) if last is not None else 0.0
    fc = nws["ACYN4"].copy(); ext = tide + pe["mean"].where(pe["mean"].notna(), anom); end = fc.last_valid_index()
    if end is not None:
        gapv = float((fc - ext).loc[:end].tail(12).mean()); h = np.maximum((idx - end) / pd.Timedelta(hours=1), 0); ext = ext + gapv * np.exp(-h / 24)
    mid = ac.copy(); mid = mid.where(mid.index <= (last or idx[0]), np.nan).combine_first(fc).combine_first(ext).interpolate(limit=6)
    sp_hi, sp_lo = (pe["e10"] - pe["mean"]).fillna(0).clip(lower=0), (pe["e90"] - pe["mean"]).fillna(0).clip(upper=0); fut = pd.Series((idx > now).astype(float), idx)
    # wind at 44065 and waves at 44091: readings, then GFS and GFS-Wave at the same points
    B = json.load(open(PATHS.web_data / "buoys.json")); w = _buoy(B, "44065", "gfs", idx, dict(ws=("WSPD", "ws", .90), wd=("WDIR", "wd", 1.0))); uv = {}
    for part in (0, 1):
        s, d = w["ws"][part], np.radians(w["wd"][part]); uv[part] = (-s * np.sin(d), -s * np.cos(d))
    u, v = (uv[0][i].combine_first(uv[1][i]).interpolate(limit=8).bfill(limit=60).ffill(limit=48) for i in (0, 1)); sp = np.hypot(u, v); hw = _buoy(B, "44091", "gfswave", idx, dict(hs=("WVHT", "hs", 1.0)))["hs"]
    r = float((hw[0] / hw[1]).tail(200).median()) if (hw[0].notna() & hw[1].notna()).any() else 1.0; hs = hw[0].combine_first(hw[1] * np.clip(r, .7, 1.4)).interpolate(limit=8).bfill(limit=60).ffill(limit=48)
    out, lead = {}, np.maximum((idx - now) / pd.Timedelta(hours=1), 0).values
    RLO, RHI = np.array(S["range"]["lo"]), np.array(S["range"]["hi"]); XF = features(mid, u * sp, v * sp, hs); k = np.asarray(idx > now); beyond = bool((XF[k][:, LAG + 1:LAG + 7] > RHI[LAG + 1:LAG + 7]).any() | (XF[k][:, LAG + 1:LAG + 7] < RLO[LAG + 1:LAG + 7]).any())
    for l in FIT:
        f = S["fit"][l]; g = np.array(f["w"]); run = lambda a, k=1.0: pd.Series(np.clip(features(a, u * sp * (1 + (k ** 2 - 1) * fut), v * sp * (1 + (k ** 2 - 1) * fut), hs), RLO, RHI) @ g + f["c"], idx)
        m, hi, lo = run(mid), run(mid + sp_hi * fut), run(mid + sp_lo * fut); a, b_ = run(mid, 1.12) - m, run(mid, .85) - m      # and the wind 12% stronger or 15% weaker
        hi, lo = m + np.hypot((hi - m).clip(lower=0), np.maximum(np.maximum(a, b_), 0)), m - np.hypot((m - lo).clip(lower=0), np.maximum(-np.minimum(a, b_), 0)); miss = (ob[l] - m).loc[now - dt.timedelta(hours=24):now]; corr = _catch_up(miss, idx, lead)
        out[l] = dict(m=m + corr, hi=hi + corr, lo=lo + corr, live=round(float(miss.mean()) * F2C, 1) if miss.notna().any() else None)
    hb = lambda k: pd.DataFrame({l: ob[l].where(idx <= now).combine_first(out[l][k]) for l in ("MTLN4", "WATN4", "SBTN4")}); g = np.array(S["seaside"]["w"])
    q = {k: pd.Series(_seaside_x(hb(k)) @ g + S["seaside"]["c"], idx) for k in ("m", "hi", "lo")}; miss = (ob["BASN4"] - q["m"]).loc[now - dt.timedelta(hours=24):now]; corr = _catch_up(miss, idx, lead)
    out["BASN4"] = {**{k: s + corr for k, s in q.items()}, "live": round(float(miss.mean()) * F2C, 1) if miss.notna().any() else None}
    out["ACYN4"] = dict(m=mid, hi=mid + sp_hi * fut, lo=mid + sp_lo * fut, live=None)
    # many sources at once (levels.py). The chain above stays as what is used when they cannot be read
    RN = _try(_rain_members, log, "rain members") if rain_on else None; ML = None
    try:
        from . import levels as LV
        rn = None
        if RN is not None:                                                # each rain member on this clock: the mean of our shore, inches an hour
            et = np.array([x.timestamp() for x in idx.tz_localize("UTC")]); rn = ([np.interp(et, RN["t"], q, left=0, right=0) for q in RN["A"][:, :, 1:8].mean(2)], RN["w"])
        ML = LV.multi(pd.Timestamp(now), idx, ob, tide, nws, pe, B, S, _catch_up, rn, log)
        for l in FIT + ["ACYN4"]: out[l] = dict(m=ML["mid"][l], hi=ML["hi"][l], lo=ML["lo"][l], live=out[l]["live"], old=out[l]["m"])
        j = [ML["ids"].index(x) for x in ("MTLN4", "WATN4", "SBTN4")]; past = np.asarray(idx <= now); qs = []                                                   # Seaside from its neighbours, member by member
        for A in ML["A"]:
            h = pd.DataFrame({l: ob[l].where(past).combine_first(pd.Series(A[:, i], idx)) for l, i in zip(("MTLN4", "WATN4", "SBTN4"), j)}); qs.append(_seaside_x(h) @ g + S["seaside"]["c"])
        q0 = pd.Series(_seaside_x(pd.DataFrame({l: ob[l].where(past).combine_first(ML["mid"][l]) for l in ("MTLN4", "WATN4", "SBTN4")})) @ g + S["seaside"]["c"], idx); miss = (ob["BASN4"] - q0).loc[now - dt.timedelta(hours=24):now]; corr = _catch_up(miss, idx, lead); qs = pd.DataFrame(np.array(qs)).ffill(axis=1).values
        i = ML["ids"].index("BASN4"); ML["A"][:, :, i] = qs + np.asarray(corr); out["BASN4"] = dict(m=q0 + corr, hi=pd.Series(np.nanquantile(ML["A"][:, :, i], .9, 0), idx), lo=pd.Series(np.nanquantile(ML["A"][:, :, i], .1, 0), idx), live=out["BASN4"]["live"], old=out["BASN4"]["m"])
    except Exception as e:  # noqa: BLE001 - one chain is better than none
        import traceback
        log("MANY-SOURCE WATER LEVEL FAILED, the single chain is used:", repr(e)[:200], traceback.format_exc()[-400:]); ML = None
    keep = (idx >= now - pd.Timedelta(hours=36)); T = [int(t.timestamp()) for t in idx[keep].tz_localize("UTC")]; cm = lambda s: [None if not np.isfinite(x) else int(round(x * F2C)) for x in s[keep]]; nodes = []
    for n in NODES:
        l = n["id"]; o = out[l]; own = nws.get(l); official = own is not None and own.notna().sum() > 12; seen = ob[l].where(idx <= now); c, last = _newer(l, seen.combine_first(o["m"]), idx); m, o_hi, o_lo, line = o["m"] + c, o["hi"] + c, o["lo"] + c, None
        if ML is not None: ML["A"][:, :, ML["ids"].index(l)] += np.asarray(c)
        if official:                                                     # the NWS forecast stands where there is one, set to the gauge's newest reading; ours carries on after it ends
            e = own.last_valid_index(); d = float((own - m).loc[:e].tail(12).mean()); hh = np.maximum((idx - e) / pd.Timedelta(hours=1), 0); shift = pd.Series(d * np.exp(-hh / 24), idx)
            line = own.combine_first(m + shift); cn, _ = _newer(l, seen.combine_first(line), idx, 18.0); m2 = line + cn; mv = int(round(float(cn[np.argmax(np.abs(cn))]) * F2C)) if np.any(cn) else 0
        else:
            m2, mv = m, 0
        half = (o_hi - m), (m - o_lo)
        if ML is None:
            err = (S["test"].get(l) or {}).get("peak_miss_cm", 7.0) / F2C * 1.6 * np.minimum(1, .5 + lead / 48) * (lead > 0); hi, lo = m2 + np.hypot(half[0], err), m2 - np.hypot(half[1], err)
        else:                                                            # the band of the members, moved half-way to the NWS line where there is one
            sh = (m2 - m) / 2 if official else 0; hi, lo = np.maximum(o_hi + sh, m2), np.minimum(o_lo + sh, m2); ML["A"][:, :, ML["ids"].index(l)] += np.nan_to_num(np.asarray(sh, float)) if official else 0
        if last: log(f"  {n['name']}: newest reading {last[1] / F2C + n['off']:.2f} ft MLLW at {dt.datetime.fromtimestamp(last[0], UTC):%H:%M}Z; ours {float(c[np.argmax(np.abs(c))]) * F2C if np.any(c) else 0:+.1f} cm" + (f", the NWS line {mv:+d} cm" if official else ""))
        obs = seen; fl = {k: round((v - n["off"]) * F2C) for k, v in info[l]["flood"].items() if k in ("minor", "moderate", "major")}
        nodes.append(dict(id=l, name=n["name"], lat=n["lat"], lon=n["lon"], off=n["off"], flood=fl, src="NWS" if official else "model", obs=cm(obs), fc=cm(m2.where(idx >= now - pd.Timedelta(hours=1))), lo=cm(lo.where(idx > now)), hi=cm(hi.where(idx > now)),
                          q=S["exceed"].get(l), test=S["test"].get(l), live_miss_cm=o["live"], last=last, **(dict(ours=cm(m.where(idx >= now - pd.Timedelta(hours=1)))) if official and ML is not None else {}), **(dict(nws=cm(line.where(idx >= now - pd.Timedelta(hours=1))), mv=mv) if official else {})))
        f = m2[idx > now]; pk = f.idxmax(); log(f"{n['name']}: now {obs.dropna().iloc[-1] * F2C if obs.notna().any() else float('nan'):.0f} cm, highest {f.max() + n['off']:.1f} ft MLLW ({f.max() * F2C:.0f} cm NAVD88) at {pk:%a %d %H}Z, flood stages {info[l]['flood']}, live miss {o['live']}")
    rain = []
    for nm, la, lo in RAIN_AT:
        r = _try(lambda: _nws_grid(la, lo), log, nm + " rain forecast")
        if r:
            q = r[0].reindex(idx[keep]); gu = r[1].reindex(idx[keep]); rain.append(dict(name=nm, lat=la, lon=lo, updated=r[2], mm=[None if not np.isfinite(v) else round(float(v), 2) for v in q], gust=[None if not np.isfinite(v) else int(round(v)) for v in gu]))
            log(f"{nm}: {q.sum() / 25.4:.1f} in of rain in the NWS grid over the next days, gusts to {gu.max():.0f} kt")
    if RN is not None:
        J = json.loads((PATHS.web_data / "rain.json").read_text()); at = {J["t0"] + 3600 * i: i for i in range(J["hours"])}; near = lambda la: min(rain, key=lambda r: abs(r["lat"] - la)) if rain else None; new = []
        for i, p in enumerate(J["places"]):
            if p["n"] in ("Toms River", "Pinelands"): continue
            g_ = near(p["lat"]); new.append(dict(name=p["n"], lat=p["lat"], lon=p["lon"], updated=J["meta"]["built"], mm=[J["mm"][i][at[t]] if t in at else None for t in T], nws=g_ and g_["mm"], gust=g_["gust"] if g_ else [None] * len(T), src=J["meta"]["sources"]))
        rain = new or rain
    old = _try(lambda: json.loads((PATHS.web_data / "surge.json").read_text()), lambda *x: None, "") or {}; at = {t: i for i, t in enumerate(old.get("t", []))}
    for r in rain:                                                        # the grid starts now: hours already past keep what it last said for them, so a storm under way stays whole in the app
        q = next((x for x in old.get("rain", []) if x["name"] == r["name"]), None)
        for k in ("mm", "gust") if q else ():
            r[k] = [q[k][at[t]] if v is None and t in at and t <= now.replace(tzinfo=UTC).timestamp() else v for t, v in zip(T, r[k])]
    al = _try(_alerts, log, "NWS alerts"); log("NWS alerts in force:", [a["event"] for a in al or []])
    res = dict(meta=dict(built=dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), nws_issued=issued, petss=(P or {}).get("cycle"), days=DAYS, days_period="2022-2026", trained=S["trained"], test_period="Jan 2025 to Nov 2026", beyond_record_wind=beyond,
                         method=" ".join(__doc__.split("  python -m")[0].split())), t=T, nodes=nodes, storms=[dict(x, wv=STORM_WAVES.get(x["id"])) for x in S["storms"]], rain=rain, alerts=al, alerts_checked=dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"))
    if ML is not None: res["meta"]["src"] = ML["src"]
    res["like"] = _like(S.get("events") or [], res, log)
    try:
        res["meta"]["score"] = keep_and_score(res, log, one={l: cm(o["old"].where(idx >= now - pd.Timedelta(hours=1))) for l, o in out.items() if o.get("old") is not None and l not in ("ACYN4", "BGLN4", "MSNN4")})
    except Exception as e:  # noqa: BLE001 - the forecast stands without its score
        log("surge score skipped:", repr(e)[:160])
    (PATHS.web_data / "surge.json").write_text(json.dumps(res, separators=(",", ":")))
    if ML is not None and RN is not None:                                 # tide and rain together, street by street
        try:
            from . import compound as CP
            hrs = np.array([x.timestamp() for x in idx.tz_localize("UTC")]); i0 = int(np.searchsorted(hrs, RN["t"][0])); n = min(len(hrs) - i0, len(RN["t"])); A = ML["A"][:, i0:i0 + n] * F2C; past = hrs[i0:i0 + n] <= now.replace(tzinfo=UTC).timestamp()
            for k, x in enumerate(ML["ids"]):                             # what has been read stands in every member
                o = ob[x].values[i0:i0 + n] * F2C; A[:, :, k] = np.where(past & np.isfinite(o), o, A[:, :, k])
            CP.build(RN["t"][:n], int(np.searchsorted(RN["t"], now.replace(tzinfo=UTC).timestamp())), pd.DataFrame(A.reshape(len(A), -1)).ffill(axis=1).values.reshape(A.shape), RN["A"][:, :n], RN["w"], RN["day"], log=log)
        except Exception as e:  # noqa: BLE001
            import traceback
            log("STREET CHANCES FAILED:", repr(e)[:200], traceback.format_exc()[-500:])
    return res


def _like(events, res, log=print, n=3):
    """The past floods (since 2016, static_surge.json "events") whose highest water at the twelve gauges was nearest to what is
    forecast for the next days, with the average distance in inches. Empty when no gauge is due to reach a flood stage."""
    now = time.time() - 3600; pk = [max([v for t, v in zip(res["t"], q["fc"]) if v is not None and t >= now], default=None) for q in res["nodes"]]
    if not any(p is not None and p >= q["flood"]["minor"] for p, q in zip(pk, res["nodes"])):
        return []
    out = []
    for e in events:
        d = [a - b for a, b in zip(e["lv"], pk) if a is not None and b is not None]
        if len(d) >= 6:
            out.append(dict(e, off=round(float(np.sqrt(np.mean(np.square(d)))) / 2.54, 1)))
    out = sorted(out, key=lambda e: e["off"])[:n]; log("past floods most like it:", [(e["name"], e["when"], e["off"]) for e in out]); return out


# ---------- how these forecasts did, once the water has come and gone ----------
LEADS = ((0, 24), (24, 48), (48, 72), (72, 110))


def keep_and_score(res, log=print, days=90, one=None):
    """Keep every run (cache/surge_runs.json.gz) and score it against the readings that came in after it: the average miss by hours
    ahead, for our five gauges and for the NWS ones, and the highest water of every tide that reached a flood stage, as it stood
    12 to 48 hours before."""
    import gzip
    f = PATHS.cache / "surge_runs.json.gz"; K = json.load(gzip.open(f, "rt")) if f.exists() else dict(runs=[], obs={}); T = res["t"]; now = time.time()
    for n in res["nodes"]:
        o = K["obs"].setdefault(n["id"], {}); o.update({str(t): v for t, v in zip(T, n["obs"]) if v is not None})
    if not K["runs"] or now - K["runs"][-1]["at"] > 3 * 3600:
        K["runs"].append(dict(at=int(now), t=T, fc={n["id"]: n.get("nws") or n["fc"] for n in res["nodes"]}, use={n["id"]: n["fc"] for n in res["nodes"] if n.get("nws")}, **({"one": one} if one else {}), ours={n["id"]: n["ours"] for n in res["nodes"] if n.get("ours")}))      # ours: at the NWS gauges, since 24 Dec 2026, to be judged on the same hours
    K["runs"] = [r for r in K["runs"] if now - r["at"] < days * 86400]; K["obs"] = {k: {t: v for t, v in o.items() if now - int(t) < (days + 6) * 86400} for k, o in K["obs"].items()}
    with gzip.open(f, "wt") as g:
        json.dump(K, g, separators=(",", ":"))
    res["runs"] = []                                                # the six forecasts before this one, on this one's hours: the app draws them thin behind it
    for r in [r for r in K["runs"] if r["at"] < now - 3 * 3600][-6:]:
        res["runs"].append(dict(at=r["at"], fc={i: [v if t > max(now, r["at"]) - 3600 else None for t, v in zip(T, map(dict(zip(r["t"], f)).get, T))] for i, f in r["fc"].items()}))
    res["after"] = last_flood(K, res)
    src = {n["id"]: n["src"] for n in res["nodes"]}; fl = {n["id"]: n["flood"]["minor"] for n in res["nodes"]}; E = {}; pk = []
    for r in K["runs"]:
        for i, fc in r["fc"].items():
            o = K["obs"].get(i, {})
            for t, v in zip(r["t"], fc):
                h = (t - r["at"]) / 3600; q = o.get(str(t))
                if v is None or q is None or h <= 0:
                    continue
                for j, (a, b) in enumerate(LEADS):
                    if a < h <= b:
                        E.setdefault((src.get(i, "model"), j), []).append(v - q)
                        if (r.get("ours") or {}).get(i): x = r["ours"][i][r["t"].index(t)]; x is not None and (E.setdefault(("ours", j), []).append(x - q), E.setdefault(("same", j), []).append(v - q))
                        if (r.get("use") or {}).get(i): x = r["use"][i][r["t"].index(t)]; x is not None and (E.setdefault(("moved", j), []).append(x - q), E.setdefault(("stood", j), []).append(v - q))
                        if (r.get("one") or {}).get(i): x = r["one"][i][r["t"].index(t)]; x is not None and (E.setdefault(("one", j), []).append(x - q), E.setdefault(("many", j), []).append(v - q))
    for i, o in K["obs"].items():                                  # flood tides: a reading at or above the minor stage that is the highest within 5 h
        ts = sorted(map(int, o)); v = {t: o[str(t)] for t in ts}
        for t in ts:
            if v[t] >= fl[i] and sum(t + 3600 * d in v for d in range(1, 6)) >= 3 and all(v.get(t + 3600 * d, -999) <= v[t] for d in range(-5, 6)) and v.get(t - 3600, -999) < v[t]:      # the water has to have fallen again: until 24 Dec 2026 the newest reading of a rising tide counted as its crest
                for r in K["runs"]:
                    if 12 * 3600 <= t - r["at"] <= 48 * 3600:
                        w = [x for u, x in zip(r["t"], r["fc"].get(i, [])) if x is not None and abs(u - t) <= 5 * 3600]
                        if w:
                            pk.append((src.get(i, "model"), max(w) - v[t], i, t))
    out = dict(since=min((r["at"] for r in K["runs"]), default=int(now)), runs=len(K["runs"]), leads=[list(x) for x in LEADS], miss={}, bias={}, n={}, tides={})
    for k in ("model", "NWS"):
        L = [np.array(E.get((k, j), [])) for j in range(len(LEADS))]; out["miss"][k] = [None if len(x) < 24 else round(float(np.abs(x).mean()), 1) for x in L]; out["bias"][k] = [None if len(x) < 24 else round(float(x.mean()), 1) for x in L]; out["n"][k] = [len(x) for x in L]
        q = [p for p in pk if p[0] == k]; out["tides"][k] = None if not q else dict(tides=len({(p[2], p[3]) for p in q}), miss=round(float(np.mean([abs(p[1]) for p in q])), 1), bias=round(float(np.mean([p[1] for p in q])), 1))
    if any(E.get(("one", j)) for j in range(len(LEADS))): out["chain"] = dict(n=[len(E.get(("one", j), [])) for j in range(len(LEADS))], one=[round(float(np.abs(E[("one", j)]).mean()), 1) if E.get(("one", j)) else None for j in range(len(LEADS))], many=[round(float(np.abs(E[("many", j)]).mean()), 1) if E.get(("many", j)) else None for j in range(len(LEADS))]); log("the same hours by one chain and by many sources (cm):", out["chain"])
    if any(E.get(("ours", j)) for j in range(len(LEADS))): f1 = lambda k, j: round(float(np.abs(E[(k, j)]).mean()), 1) if E.get((k, j)) else None; out["head"] = dict(n=[len(E.get(("ours", j), [])) for j in range(len(LEADS))], ours=[f1("ours", j) for j in range(len(LEADS))], nws=[f1("same", j) for j in range(len(LEADS))], moved=[f1("moved", j) for j in range(len(LEADS))], stood=[f1("stood", j) for j in range(len(LEADS))]); log("at the NWS gauges, the same hours, ours and theirs (cm):", out["head"])
    log(f"surge score since {dt.datetime.fromtimestamp(out['since'], UTC):%b %d}: {out['runs']} runs, average miss (cm) by lead", out["miss"], "flood tides", out["tides"]); return out


BEFORE = (48, 24, 12)


def last_flood(K, res, days=6, drop=0):
    """The newest flood that has come and gone, gauge by gauge: the highest reading, and what the forecasts of two days, one day and half a
    day before had for it. None until a gauge has passed its minor stage in the last days and the water is falling again."""
    N = res["nodes"]; now = time.time(); top = None
    for n in N:                                                      # the moment it stood highest over a flood stage
        for t, v in K["obs"].get(n["id"], {}).items():
            over = v - (n["flood"]["minor"] - drop)
            if now - int(t) < days * 86400 and over >= 0 and (top is None or over > top[0]):
                top = (over, int(t))
    if top is None or now - top[1] < 4 * 3600:
        return None
    rows = []
    for n in N:
        o = {int(t): v for t, v in K["obs"].get(n["id"], {}).items() if abs(int(t) - top[1]) <= 15 * 3600}
        if len(o) < 12:
            rows.append(dict(id=n["id"], obs=None, t=None, fc=[None] * len(BEFORE))); continue
        t = max(o, key=lambda k: (o[k], -k)); fc = []
        for h in BEFORE:
            R = [r for r in K["runs"] if abs((t - r["at"]) / 3600 - h) <= 7]; r = min(R, key=lambda r: abs((t - r["at"]) / 3600 - h)) if R else None
            v = [x for u, x in zip(r["t"], r["fc"].get(n["id"], [])) if x is not None and abs(u - t) <= 6 * 3600] if r else []
            fc.append(max(v) if v else None)
        us = []
        for h in BEFORE if n.get("ours") else ():                     # at the NWS gauges: what ours had, next to theirs
            R = [r for r in K["runs"] if (r.get("ours") or {}).get(n["id"]) and abs((t - r["at"]) / 3600 - h) <= 7]; r = min(R, key=lambda r: abs((t - r["at"]) / 3600 - h)) if R else None; v = [x for u, x in zip(r["t"], r["ours"][n["id"]]) if x is not None and abs(u - t) <= 6 * 3600] if r else []; us.append(max(v) if v else None)
        rows.append(dict(id=n["id"], obs=o[t], t=t, fc=fc, **({"us": us} if any(x is not None for x in us) else {})))
    return dict(t=top[1], before=list(BEFORE), rows=rows) if any(v is not None for r in rows for v in r["fc"]) else None


RAIN_AT = [("Ship Bottom", 39.6542, -74.1858), ("Seaside", 39.9440, -74.0730), ("Bay Head", 40.0720, -74.0480)]
ALERT_ZONES = "NJZ014,NJZ020,NJZ022,NJZ025,NJZ026,NJC001,NJC025,NJC029"           # Eastern Monmouth, Ocean, Atlantic, Coastal Atlantic, Coastal Ocean; and the counties Atlantic, Monmouth, Ocean: rain flood warnings go out by county (the app missed one on 24 Dec 2026)
NWS_H = {"User-Agent": "mab-surf/1.0 (interactive coastal map)", "Accept": "application/geo+json"}


def _iso_hours(s):
    import re
    a, d = s.split("/"); t = dt.datetime.fromisoformat(a).astimezone(UTC).replace(tzinfo=None); m = re.match(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?)?", d); return t, max(1, int(m.group(1) or 0) * 24 + int(m.group(2) or 0))


def _nws_grid(lat, lon):
    """Hourly rain (mm) and gusts (kt) from the local NWS forecast grid at a point."""
    p = get(f"https://api.weather.gov/points/{lat},{lon}", 60, NWS_H).json()["properties"]; j = get(p["forecastGridData"], 60, NWS_H).json()["properties"]; rain, gust = {}, {}
    for v in (j.get("quantitativePrecipitation") or {}).get("values", []):
        t, n = _iso_hours(v["validTime"])
        for h in range(n):
            rain[pd.Timestamp(t) + pd.Timedelta(hours=h)] = (v["value"] or 0) / n
    for v in (j.get("windGust") or {}).get("values", []):
        t, n = _iso_hours(v["validTime"])
        for h in range(n):
            gust[pd.Timestamp(t) + pd.Timedelta(hours=h)] = (v["value"] or 0) / 1.852
    return pd.Series(rain, dtype=float), pd.Series(gust, dtype=float), j.get("updateTime")


def _alerts():
    j = get("https://api.weather.gov/alerts/active?zone=" + ALERT_ZONES, 60, NWS_H).json(); out = []
    for f in j.get("features", []):
        q = f["properties"]; names = [a.strip().removesuffix(", NJ") for a in (q.get("areaDesc") or "").split(";")]; mine = [a for a in ("Coastal Ocean", "Ocean", "Eastern Monmouth", "Monmouth", "Coastal Atlantic", "Atlantic", "Atlantic Coastal Cape May") if a in names]; more = len(names) - len(mine)     # our shore first: a long list used to be cut before it got there
        area = ", ".join(mine) + (f" and {more} other areas" if more else "") if mine else "; ".join(names)[:160]
        out.append(dict(event=q.get("event"), headline=q.get("headline"), starts=q.get("onset") or q.get("effective"), ends=q.get("ends") or q.get("expires"), area=area, text=(q.get("description") or "")[:1500]))
    return out


def _try(f, log, what):
    try:
        return f()
    except Exception as e:  # noqa: BLE001
        log(what, "unavailable:", repr(e)[:120]); return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--train", action="store_true"); ap.add_argument("--more", action="store_true"); a = ap.parse_args(); lg = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    if a.train:
        train(log=lg)
    if a.train or a.more:
        train_more(log=lg)
    build(lg)
