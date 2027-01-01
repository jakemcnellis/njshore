"""Where the sandbars are now, mile by mile, and how far the last storms moved them: a tracker fed by every satellite pass since 2017.

One pass says little: waves break farther out in bigger seas, and a single picture misses by 50 to 60 ft. So
  1  on every clear Sentinel-2 pass with waves of 2 to 8 ft the middle of the white water is taken for each kilometre of beach (the foam profiles of
     surfrecord.py), and what wave height, period and tide explain is taken out (a robust fit over all passes);
  2  between passes a wave-driven model moves the bars: toward a place that lies farther out the bigger the waves, and the faster the bigger they are
     (after Plant, Holman and others 1999), run hourly on buoy 44091; its three numbers were learnt on 2017-2023;
  3  a Kalman filter joins the two: a part shared by the whole coast and a part of each kilometre with its own memory, both learnt on 2017-2023.
Tried on the passes of 2024-2026, which it had not seen: the next pass is told with a correlation of 0.66 and a miss of 24 m where "the usual place" misses by 33 m
(5,823 kilometre-passes). Distances are of the middle of the breaking, which lies over the bar, not of a surveyed crest.
Contains modified Copernicus Sentinel data.

  python -m mab_data.sandtrack           adds new passes to cache/sandtrack.npz and prints where the bars are (sandsim.py writes them into web/data/beach.json)
"""
from __future__ import annotations

import json, time, warnings

import numpy as np
import pandas as pd

from .config import PATHS

AZ, BLK, LO, HI = 105., 10, 20., 420.                              # the way the beaches face; transects a block (1 km); the surf looked at, m
K, N_, A = .0004603, 3.2956, 6.7838                                  # wave-driven part: rate an hour at mean waves, its power, metres seaward per metre of breaking height
TH = (10.235, 14.004, 27.345, 248.7, 2.722, 2.834, 17.546, 2.0)      # shared part: size m, memory d; each kilometre's: size, memory, reach km; a pass's miss: shared, own, its reach km
CUT = "20240101"                                                     # passes before this day set the usual place
ROOT = PATHS.cache / "replay"


def _hb(hs, tp, dr):
    return .39 * 9.81 ** .2 * (tp * hs ** 2 * np.maximum(np.cos(np.radians(np.clip((dr - AZ + 180) % 360 - 180, -85, 85))), .05)) ** .4


def _centre(F, D):
    """Middle of the white water of each block on one pass (m off the line's zero), NaN where nothing broke or too little was seen."""
    nB = F.shape[0] // BLK; X = F[:nB * BLK].reshape(nB, BLK, -1); n = np.isfinite(X).sum(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); X = np.where(n >= .5 * BLK, np.nanmean(X, 1), np.nan); w = (D >= LO) & (D <= HI); Y = X[:, w]; top = np.nanmax(Y, 1)
    Y = np.where(Y > .5 * top[:, None], Y, 0); s = np.nansum(Y, 1)
    with np.errstate(all="ignore"): c = np.nansum(Y * D[w], 1) / s
    c[(top < 120) | ~np.isfinite(top) | (s <= 0)] = np.nan; return c


def record(log=print):
    """Every pass in short form, kept in cache/sandtrack.npz; new foam days join it."""
    from .sandbar import D
    f = PATHS.cache / "sandtrack.npz"; R = {k: v for k, v in np.load(f).items()} if f.exists() else dict(day=np.zeros(0, "U8"), t=np.zeros(0), w=np.zeros((0, 3)), c=np.zeros((0, 0)))
    have = set(R["day"].tolist()); new = [p for p in sorted((ROOT / "foam").glob("????????.npz")) if p.stem not in have]
    if new:
        r = []
        for p in new:
            z = np.load(p); r.append((p.stem, pd.Timestamp(str(z["date"])).tz_localize(None).value / 3.6e12 if pd.Timestamp(str(z["date"])).tzinfo is None else pd.Timestamp(str(z["date"])).tz_convert(None).value / 3.6e12, [float(z["hs"]), float(z["tp"]), float(z["mwd"])], _centre(z["F"].astype(float), np.asarray(D, float))))
        q = dict(day=np.array([x[0] for x in r]), t=np.array([x[1] for x in r]), w=np.array([x[2] for x in r]), c=np.array([x[3] for x in r])); R = q if not len(R["day"]) else {k: np.concatenate([R[k], q[k]]) for k in q}; o = np.argsort(R["t"]); R = {k: v[o] for k, v in R.items()}; np.savez_compressed(f, **R)
    log(f"bar record: {len(new)} passes added, {len(R['day'])} in all, newest {R['day'][-1]}"); return R


def waves(log=print):
    """Hourly waves at 44091 since June 2016, gaps filled from 44025 scaled by how the two compare, then held."""
    from . import replay as RP
    f = lambda s: (lambda o: o[~o.index.duplicated()][["WVHT", "DPD", "MWD"]].resample("1h").mean())(RP.load_obs(s)); h = f("44091")["2016-06-01":]
    try: o = f("44025").reindex(h.index); r = float(np.nanmedian(h.WVHT / o.WVHT)); h = h.fillna(pd.DataFrame(dict(WVHT=o.WVHT * r, DPD=o.DPD, MWD=o.MWD)))
    except Exception as e: log("44025 not there to fill gaps:", repr(e)[:80])           # noqa: BLE001
    return h.interpolate(limit=48).ffill()


def _tide(t):
    """Ocean level at the hour of each pass (m over mean sea level, Atlantic City), from the yearly files erosion.py keeps."""
    from . import erosion as E
    s = E.level(int(pd.Timestamp(t.min() * 3.6e12).year), log=lambda *a: None); x = np.asarray(s.index.as_unit("ns").asi8 / 3.6e12, float); g = np.isfinite(s.values); return np.interp(t, x[g], s.values[g])


def _free(c, X):
    """What the sea state does not explain of each block's series (robust straight-line fit)."""
    X = (X - np.nanmean(X, 0)) / np.nanstd(X, 0); R = np.full_like(c, np.nan); use = np.isfinite(X).all(1)
    for j in range(c.shape[1]):
        m = np.isfinite(c[:, j]) & use
        if m.sum() < 60: continue
        G = np.c_[np.ones(m.sum()), X[m]]; w = np.ones(m.sum())
        for _ in range(5): b = np.linalg.lstsq(G * w[:, None], c[m, j] * w, rcond=None)[0]; r = c[m, j] - G @ b; s = 1.4826 * np.median(np.abs(r)) + 1; w = np.sqrt(1 / np.maximum(1, np.abs(r) / (1.5 * s)))
        R[m, j] = np.clip(r, -4 * s, 4 * s)
    return R


def track(R, H, at=None, upto=None):
    """Bar place (m, seaward of the usual) of every block at the hours `at`, with its error; only passes up to `upto` are used."""
    t, (hs, tp, dr) = R["t"], R["w"].T; HB = _hb(hs, tp, dr); eta = _tide(t); c = R["c"].copy(); c[~((hs >= .6) & (hs <= 2.5))] = np.nan; Y = _free(c, np.c_[HB, HB ** 2, eta, tp]); old = R["day"] < CUT; good = np.isfinite(Y).sum(0) >= 60; pos = np.flatnonzero(good).astype(float); Y = Y[:, good]; Y = Y - np.nanmedian(np.where(old[:, None], Y, np.nan), 0)
    th = np.asarray(H.index.tz_convert(None).as_unit("ns").asi8 / 3.6e12, float) if H.index.tz is not None else np.asarray(H.index.as_unit("ns").asi8 / 3.6e12, float); hb = _hb(H.WVHT.values, H.DPD.values, H.MWD.values); hm = float(np.nanmean(hb[th < pd.Timestamp("2026-12-01").value / 3.6e12])); x = np.empty(len(hb)); v = 0.
    for i in range(len(hb)): v += min(K * (hb[i] / hm) ** N_, .5) * (A * (hb[i] - hm) - v) if np.isfinite(hb[i]) else 0.; x[i] = v
    mod = lambda s: x[np.clip(np.searchsorted(th, s) - 1, 0, len(x) - 1)]; base = float(np.median(mod(t[old]))); at = np.atleast_1d(np.asarray([th[-1]] if at is None else at, float)); sc, tc, sl, tl, Ls, sec, se, Le = TH; B = len(pos); DS = np.abs(pos[:, None] - pos[None]); S0 = np.zeros((B + 1, B + 1)); S0[0, 0] = sc * sc; S0[1:, 1:] = sl * sl * np.exp(-DS / Ls); Re = se * se * (.5 * np.eye(B) + .5 * np.exp(-DS / Le)) + sec * sec; Hm = np.c_[np.ones(B), np.eye(B)]; m = np.zeros(B + 1); P = S0.copy(); last = t[0]; out = np.full((len(at), B), np.nan); err = out.copy(); nx = np.full(Y.shape, np.nan)
    def go(dt):
        fd = np.ones(B + 1); fd[0] = np.exp(-dt / 24 / tc); fd[1:] = np.exp(-dt / 24 / tl); F = np.outer(fd, fd); return m * fd, P * F + S0 * (1 - F)
    ev = sorted([(s, 0, i) for i, s in enumerate(t) if upto is None or s <= upto] + [(s, 1, i) for i, s in enumerate(at)])
    for s, kind, i in ev:
        m, P = go(max(0., s - last)); last = max(last, s); b = mod(s) - base
        if kind: out[i] = b + m[0] + m[1:]; err[i] = np.sqrt(np.maximum(P[0, 0] + np.diag(P)[1:] + 2 * P[0, 1:], 0)); continue
        nx[i] = b + m[0] + m[1:]; k = np.flatnonzero(np.isfinite(Y[i]))
        if len(k) >= 5: h = Hm[k]; e = Y[i, k] - b - h @ m; HP = h @ P; S = HP @ h.T + Re[np.ix_(k, k)]; G = np.linalg.solve(S, HP).T; m = m + G @ e; P = P - G @ HP
    with warnings.catch_warnings(): warnings.simplefilter("ignore"); usual = np.nanmedian(np.where((old & (hs > .8) & (hs < 1.4))[:, None], c[:, good], np.nan), 0)
    return dict(pos=pos.astype(int), x=out, e=err, next=nx, Y=Y, usual=usual, mod=mod(at) - base)


if __name__ == "__main__":
    lg = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True); R = record(lg); H = waves(lg); T = track(R, H); print(T["x"][-1].round(0), T["e"][-1].round(0))
