"""Phase 2: each street's predicted break position against where Sentinel-2 sees the waves breaking (no look-ahead).

Observed: every clear Sentinel-2 pass with waves breaking (buoy 44091 Hs 0.6-2.5 m from the open-sea sector 30-190 deg,
as in sandbar.py) gives a foam profile on each shoreline transect (sandbar._profiles / _foam: near-infrared above the
open-water background, smoothed over 20 m, from 30 m seaward of that pass's own waterline). The outer edge of the
breaking is the seaward end of the most seaward run of foam (at least 3 samples = 15 m above EDGE_DN, with a peak above
PEAK_DN), in metres along the transect from its mean-high-water baseline. Foam forms where waves break and drifts
shoreward, so the outer edge marks where breaking starts; good to about a pixel (10 m) plus the 5 m sampling.

Forecasts of that edge, from each 00z / 12z cycle issued (start + 5 h) before the pass, up to 120 h ahead:
  ours    the surf model (surf.py) as it runs since 2026-12-17, replayed: GFS-Wave partitions on the offshore line, the
          44091 spectral correction from the 13 h before issue, ray transfer to the 10 m point, Thornton-Guza breaking
          over the street's own profile, with the waves of the nearest 3-hourly step and the predicted tide at the pass
          time. Break = the peak of dissipation (as surf.py), placed on the transect. NWPS nest off (no archive).
  ours_hpeak  the same with the break at the peak of Hs, as surf.py placed it before 2026-12-17
  ours_onset  the same at the start of breaking (dissipation first reaching 10% of its peak)
  rec_like    the satellite record (surfrecord.py): the street's median foam edge on the 20 passes of 2017-2025 whose buoy
              waves and tide were most like the forecast for the pass time (that cycle's forecast at 44091)
  rec_usual   the satellite record's plain median at the street, 2017-2025 (no conditions)
  rec_like_roll  days like this from every pass before the pass day (the library grows as the app's does)
  rec_live    rec_like_roll + the street's live shift: the median of (foam edge - days like this) over the passes of
              the 365 days before, shrunk by n / (n + 5) (livebars.py)
  ours_live   the surf model + its live shift: the same over 730 days for the model's break with each past pass's
              buoy waves (livebars.py)
  naive   GFS-Wave's total Hs at the same offshore point, breaking where the depth (with the tide) first falls to
          Hs / 0.78 coming in from the 10 m point: the textbook breaker index, no rays, no correction.
  usual   the street's median observed edge on the other passes: no forecast at all.
Scores: bias (forecast - observed), MAE and RMSE in metres, by forecast day and by town.

  python -m mab_data.breakscore --start 2026-09-16 --end 2026-12-17
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import math
import time

import numpy as np
import pandas as pd

from . import replay as R
from . import score as SC
from . import spec
from .config import PATHS

UTC = dt.timezone.utc
EDGE_DN, PEAK_DN, RUN = 200.0, 300.0, 3
MHW = 0.55
DX = 4.0
LONB = -73.833
BINS = SC.BINS


# ------------------------------------------------------------------ transects and breaks
def load_transects() -> list[dict]:
    p = R.ROOT / "transects.json"
    if p.exists():
        return json.load(open(p))
    from .shoreline import transects
    T = [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in t.items()} for t in transects()]
    json.dump(T, open(p, "w"))
    return T


def statics():
    from .surf import degroin
    sd = R.STATIC
    BR = json.load(open(sd / "surf_breaks.json")); PZ = degroin(np.load(sd / "surf_profiles.npy")); RT = np.load(sd / "ray_transfer.npz")
    return BR, PZ, RT


def break_geometry(BR, PZ, trans):
    """Per break: the matching transect (by its id k, checked by distance) and where profile index i lands on it.
    Returns (tid array, origin offset a, cosine c): D = a - c * i * DX for profile index i (i counts from the 10 m point
    toward shore)."""
    from .shoreline import utm2ll
    from pyproj import Transformer
    ll2utm = Transformer.from_crs(4326, 32618, always_xy=True)
    byid = {t["id"]: t for t in trans}; tid = np.full(len(BR), -1); a = np.full(len(BR), np.nan); c = np.full(len(BR), np.nan); dist = np.full(len(BR), np.nan)
    for n, b in enumerate(BR):
        t = byid.get(int(b["k"]))
        if t is None:
            continue
        e10, n10 = ll2utm.transform(*b["p10"]); nE, nN = float(b["nE"]), float(b["nN"]); nn = math.hypot(nE, nN); nE /= nn; nN /= nn
        # the 10 m point projected on the transect, and the angle between the two lines
        a[n] = (e10 - t["bx"]) * t["nx"] + (n10 - t["by"]) * t["ny"]; c[n] = nE * t["nx"] + nN * t["ny"]
        dist[n] = abs((e10 - t["bx"]) * -t["ny"] + (n10 - t["by"]) * t["nx"])     # how far the 10 m point sits off the transect line
        tid[n] = t["id"]
    return tid, a, c, dist


# ------------------------------------------------------------------ observed: the outer edge of the foam
def outer_edge(f) -> float:
    """Seaward end of the most seaward run of foam (>= RUN samples above EDGE_DN, run peak above PEAK_DN), in metres
    along the transect; NaN when there is none."""
    from .sandbar import D
    if f is None:
        return np.nan
    f = np.asarray(f, float); ok = np.isfinite(f) & (f >= EDGE_DN) & (D <= 600)
    best = np.nan; i = 0; n = len(f)
    while i < n:
        if ok[i]:
            j = i
            while j < n and ok[j]:
                j += 1
            if j - i >= RUN and np.nanmax(f[i:j]) >= PEAK_DN:
                best = float(D[j - 1])
            i = j
        else:
            i += 1
    return best


def wave_44091():
    o = R.load_obs("44091")
    return o[["WVHT", "DPD", "MWD"]] if not o.empty else pd.DataFrame()


def s2_passes(start: dt.date, end: dt.date, trans, log=print) -> list:
    """Sentinel-2 items over the coast between start and end with waves breaking from the open sea at the buoy."""
    from pystac_client import Client
    from .shoreline import STAC, utm2ll
    lon_b, lat_b = utm2ll.transform([t["bx"] for t in trans], [t["by"] for t in trans])
    items = list(Client.open(STAC).search(collections=["sentinel-2-l2a"], bbox=[min(lon_b) - .02, min(lat_b) - .02, max(lon_b) + .03, max(lat_b) + .02],
                                          datetime=f"{start:%Y-%m-%d}T00:00:00Z/{end:%Y-%m-%d}T23:59:59Z", query={"eo:cloud_cover": {"lt": 50}}, max_items=3000).items())
    W = wave_44091(); keep = []
    for it in items:
        t = pd.Timestamp(it.datetime); s = W[(W.index >= t - pd.Timedelta(hours=2)) & (W.index <= t + pd.Timedelta(hours=2))]
        h, p, d = s["WVHT"].dropna(), s["DPD"].dropna(), s["MWD"].dropna()
        hs = float(h.median()) if len(h) else None; mwd = float(d.median()) if len(d) else None
        if hs is not None and .6 <= hs <= 2.5 and (mwd is None or 30 <= mwd <= 190):
            keep.append((it, hs, float(p.median()) if len(p) else None, mwd))
    log(f"Sentinel-2: {len(items)} items with < 50% cloud, {len(keep)} with waves breaking from the open sea")
    return keep


def foam_day(day: str, its: list, trans, groups) -> dict | None:
    """Foam profiles of one day's passes (cached in cache/replay/foam/<day>.npz)."""
    from .sandbar import D, _foam, _profiles
    p = R.ROOT / "foam" / f"{day}.npz"
    if p.exists():
        z = np.load(p, allow_pickle=False)
        return dict(date=str(z["date"]), hs=float(z["hs"]), tp=float(z["tp"]), mwd=float(z["mwd"]), F=z["F"].astype(np.float32))
    F = np.full((len(trans), len(D)), np.nan, np.float32); date = None
    for it, hs, tp, mwd in its:
        try:
            r = _profiles(it, groups)
        except Exception:  # noqa: BLE001 - a broken tile loses that tile only
            continue
        date = date or r["date"]
        for tid, (nir, wet) in r["prof"].items():
            if not np.isfinite(F[tid]).any():
                f = _foam(nir, wet)
                if f is not None:
                    F[tid] = f
    if date is None:
        return None
    hs, tp, mwd = its[0][1], its[0][2] or np.nan, its[0][3] or np.nan
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, date=date, hs=hs, tp=tp, mwd=mwd, F=F.astype(np.float16))
    return dict(date=date, hs=hs, tp=tp, mwd=mwd, F=F)


# ------------------------------------------------------------------ the surf model, replayed at one time
def surf_at(gw, gws, corr, T: float, BR, PZ, RT, nw=None, nws=None, eta=None):
    """surf.forecast's chain for one time T (epoch s): returns (break index from the 10 m point, Hb, waterline index,
    HE10, naive break index) per break. Waves from the step nearest T (within 1.6 h); tide eta (per break) at T."""
    from .surf import disp, model_at, surf_zone
    TT = gw["tms"]; i = int(np.argmin(np.abs(TT - T)))
    if abs(TT[i] - T) > 1.6 * 3600:
        return None
    RS, RD, RR, FR, AN = RT["RS"], RT["RD"], RT["RR"], RT["FR"].astype(float), RT["AN"].astype(float)
    nb = len(BR); TH = np.arange(0, 360, 1.0)
    lat10 = np.array([b["p10"][1] for b in BR]); lonB = np.full(nb, LONB)
    P = {k: model_at(gw, gws, k, lonB, lat10, i) for k in ["wwh", "wwt", "wwd", "sw1h", "sw1t", "sw1d", "sw2h", "sw2t", "sw2d", "hs"]}
    if nw is not None:
        NH = np.array([model_at(nw, nws, "hs", lonB, lat10, j) for j in range(len(nw["tms"]))]); NS = np.array([model_at(nw, nws, "sw", lonB, lat10, j) for j in range(len(nw["tms"]))])
        NHt = np.array([np.interp(TT[i], nw["tms"], NH[:, n], left=np.nan, right=np.nan) for n in range(nb)])
        NSt = np.array([np.interp(TT[i], nw["tms"], NS[:, n], left=np.nan, right=np.nan) for n in range(nb)])
    else:
        NHt = NSt = np.full(nb, np.nan)
    CG = spec.correction_grid(corr, FR, TH, (TT[i] - corr["t_obs"]) / 3600)
    okray = np.isin(RS, [0, 1]); dirIdx = np.round(RD).astype(int) % 360; dA, dF = AN[1] - AN[0], FR[1] - FR[0]
    cg10 = disp(1 / FR, np.full(len(FR), 10.0))[1]; cosA, sinA = np.cos(AN), np.sin(AN)
    HE10 = np.zeros(nb); TM10 = np.full(nb, np.nan); AM10 = np.zeros(nb)
    for n in range(nb):
        src = n if RS[n, 0, 0] != 9 else (n + 1 if n + 1 < nb else n - 1)
        parts = [(k, H, Tt, Dd) for k, H, Tt, Dd in [("ww", P["wwh"][n], P["wwt"][n], P["wwd"][n]), ("sw", P["sw1h"][n], P["sw1t"][n], P["sw1d"][n]),
                 ("sw", P["sw2h"][n], P["sw2t"][n], P["sw2d"][n])] if np.isfinite(H) and np.isfinite(Tt) and np.isfinite(Dd) and H >= .02]
        fs, fw = spec.nest_factors(parts, NHt[n], NSt[n])
        E = spec.spectrum(parts, FR, TH, fs, fw) * CG; En = np.take_along_axis(E, dirIdx[src], axis=1) * RR[src] * okray[src]
        Ef = En.sum(1) * dA; m0 = Ef.sum() * dF
        if m0 > 0:
            Fk = En * cg10[:, None] * cosA[None, :]; Ff = Fk.sum(1) * dA; Ft = Ff.sum() * dF
            if Ft > 1e-9:
                tm = float((Ff / FR).sum() / Ff.sum()); th = math.atan2((Fk * sinA).sum(), (Fk * cosA).sum())
                cgm = float(disp(np.array([tm]), np.array([10.0]))[1][0])
                HE10[n] = 4 * np.sqrt(Ft / (cgm * max(math.cos(th), 0.05))); TM10[n] = tm; AM10[n] = th
    Z = PZ; L = Z.shape[1]
    tmf = np.maximum(np.nan_to_num(TM10, nan=8.0), 3)
    HSx, DSx = surf_zone(Z, DX, eta, np.maximum(HE10, 0.01), tmf, AM10)
    ih = np.argmax(np.nan_to_num(HSx, nan=0), axis=1); Hb = np.nanmax(np.nan_to_num(HSx, nan=0), axis=1)
    h = eta[:, None] - Z; wl = np.argmax(~(h > 0.05) & np.isfinite(h), axis=1)
    hb = np.nan_to_num(P["hs"], nan=0) / 0.78; shallow = (h <= hb[:, None]) & np.isfinite(h)
    ibn = np.where(shallow.any(1), np.argmax(shallow, axis=1), wl)
    # the break as surf.py places it since 2026-12-17: the peak of dissipation; also the height peak it used before,
    # and the start of breaking (dissipation first reaching 10% of its peak)
    dmax = DSx.max(1); ib = np.where(dmax > 0, np.argmax(DSx, axis=1), ih)
    ion = np.where(dmax > 0, np.argmax(DSx >= 0.1 * dmax[:, None], axis=1), ih)
    return ib, Hb, wl, HE10, ibn, ih, ion


def tide_eta(BR, T: float, cache: dict) -> np.ndarray:
    """Predicted tide (NAVD88, m) at T for every break: Atlantic City and Sandy Hook blended by latitude, as surf.py."""
    from .surf import tide_predictions
    day = dt.datetime.fromtimestamp(T, UTC).strftime("%Y%m%d")
    if day not in cache:
        t0 = dt.datetime.strptime(day, "%Y%m%d").replace(tzinfo=UTC) - dt.timedelta(hours=2)
        cache[day] = (tide_predictions("8534720", t0, 28), tide_predictions("8531680", t0, 28))
    (tA, vA), (tS, vS) = cache[day]
    lat10 = np.array([b["p10"][1] for b in BR]); w = np.clip((lat10 - 39.355) / (40.467 - 39.355), 0, 1)
    return np.interp(T, tA, vA) * (1 - w) + np.interp(T, tS, vS) * w


# ------------------------------------------------------------------ pairs and scores
def run(start: dt.date, end: dt.date, log=print, workers: int = 4, foam_only: bool = False, tag: str | None = None) -> pd.DataFrame:
    from .sandbar import D
    trans = load_transects(); groups = [trans[i:i + 40] for i in range(0, len(trans), 40)]
    BR, PZ, RT = statics(); tid, a, c, off = break_geometry(BR, PZ, trans)
    log(f"breaks matched to transects: {int((tid >= 0).sum())} of {len(BR)}; 10 m point off its transect: median {np.nanmedian(off):.0f} m, max {np.nanmax(off):.0f} m")
    passes = s2_passes(start, end, trans, log)
    by_day = {}
    for k in passes:
        by_day.setdefault(k[0].datetime.strftime("%Y%m%d"), []).append(k)
    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        days = dict(zip(by_day, ex.map(lambda d: foam_day(d, by_day[d], trans, groups), by_day)))
    days = {d: v for d, v in days.items() if v is not None}
    log(f"foam: {len(days)} days with breaking seen ({time.time() - t0:.0f} s)")
    if foam_only:
        return pd.DataFrame()
    edges = {d: np.array([outer_edge(v["F"][j]) if np.isfinite(v["F"][j]).any() else np.nan for j in range(len(trans))]) for d, v in days.items()}
    # forecasts: every replayed cycle issued before the pass, within 120 h
    sp = R.cdip209_spectra(dt.datetime.combine(start, dt.time(), UTC) - dt.timedelta(days=6), dt.datetime.now(UTC)); nd = R.load_ndbc_spec()
    have = sorted(p.stem for p in (R.ROOT / "gfswave").glob("??????????.npz"))
    rows, tides, corr_cache = [], {}, {}
    for d, v in sorted(days.items()):
        T = pd.Timestamp(v["date"]).timestamp(); E = edges[d]; eta = tide_eta(BR, T, tides)
        for cyc in have:
            t0c = dt.datetime.strptime(cyc, "%Y%m%d%H").replace(tzinfo=UTC); iss = R.issue_time(t0c).timestamp()
            if not (iss < T <= t0c.timestamp() + 120 * 3600):
                continue
            z = R.load_grid(cyc); gw, gws = SC.model_from_npz(z, cyc)
            if cyc not in corr_cache:
                lo_s, hi_s = iss - 13 * 3600, iss
                Sn = {e: {t: q for t, q in nd[e].items() if lo_s <= t <= hi_s} for e in nd}
                S = Sn if len(Sn["data_spec"]) >= 6 else SC.cdip_rows(sp, lo_s, hi_s)
                try:
                    corr_cache[cyc] = spec.buoy_correction(gw, gws, None, None, log=lambda *x: None, S=S, now=iss) if S["data_spec"] else None
                except Exception:  # noqa: BLE001
                    corr_cache[cyc] = None
            corr = corr_cache[cyc] or dict(r_in=[1.0] * len(spec.BANDS), r_out=1.0, r_tot=1.0, t_obs=iss, station="44091", bands_hz=spec.BANDS, fade_h=spec.FADE_H)
            r = surf_at(gw, gws, corr, T, BR, PZ, RT, eta=eta)
            if r is None:
                continue
            ib, Hb, wl, HE10, ibn, ih, ion = r; lead = (T - iss) / 3600
            for n in range(len(BR)):
                j = tid[n]
                if j < 0 or not np.isfinite(E[j]):
                    continue
                at = lambda k: float(a[n] - c[n] * k * DX)
                rows.append(dict(day=d, cycle=cyc, lead=round(lead, 2), brk=n, tid=int(j), town=BR[n]["town"], obs=float(E[j]),
                                 ours=at(ib[n]), ours_hpeak=at(ih[n]), ours_onset=at(ion[n]), naive=at(ibn[n]), hb=float(Hb[n]),
                                 he10=float(HE10[n]), wl=at(wl[n]), hs_buoy=v["hs"]))
        log(f"{d}: {int(np.isfinite(E).sum())} transects with an edge; {len(rows)} pairs so far")
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # usual: the street's median edge on the other days (leave this day out)
    med = {}
    for j, g in df.drop_duplicates(["day", "tid"]).groupby("tid"):
        for d in g["day"]:
            o = g[g["day"] != d]["obs"]; med[(j, d)] = float(o.median()) if len(o) >= 3 else np.nan
    df["usual"] = [med.get((j, d), np.nan) for j, d in zip(df["tid"], df["day"])]
    df.to_csv(R.ROOT / (f"break_pairs_{tag}.csv.gz" if tag else "break_pairs.csv.gz"), index=False)
    return df


def table(df: pd.DataFrame) -> dict:
    out = {}
    for name, lo, hi in BINS:
        d = df[(df["lead"] >= lo) & (df["lead"] <= hi)]
        out[name] = {m: SC.stats(d[m], d["obs"], d["usual"]) for m in ["ours", "ours_hpeak", "ours_onset", "ours_live", "naive", "usual", "rec_usual", "rec_like",
                                                                        "rec_like_roll", "rec_live"] if m in d}
    return out


def scores(df: pd.DataFrame, log=print, split: str | None = None) -> dict:
    """split (YYYYMMDD): also score the days before it and from it on apart (a test window vs the window where a fix
    was found)."""
    rc = [k for k in ("rec_like", "rec_usual", "rec_like_roll", "rec_live", "ours_live") if k in df]
    if rc:                                               # the record's and the live forecasts: score every method on the same rows
        n0 = len(df); df = df.dropna(subset=rc)
        log(f"scoring the {len(df)} of {n0} pairs where the satellite record and the live shifts have a forecast too")
    S = dict(built=dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), experimental=True, days=sorted(df["day"].unique().tolist()),
             n_streets=int(df["brk"].nunique()), all=table(df), towns={},
             method=" ".join(__doc__.split("Observed:")[1].split("python -m")[0].split()))
    if split:
        a, b = df[df["day"].astype(str) < split], df[df["day"].astype(str) >= split]
        S["windows"] = {f"before {split}": dict(days=int(a["day"].nunique()), scores=table(a)), f"from {split}": dict(days=int(b["day"].nunique()), scores=table(b))}
    for town, g in df.groupby("town"):
        if g["brk"].nunique() >= 3:
            S["towns"][town] = dict(streets=int(g["brk"].nunique()), scores=table(g))
    return S


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--start", required=True); ap.add_argument("--end", required=True)
    ap.add_argument("--foam-only", action="store_true", help="only find the passes and their foam (cached), no forecasts")
    ap.add_argument("--split", help="YYYYMMDD: score the days before and from this date apart")
    ap.add_argument("--reuse", action="store_true", help="scores from the saved break_pairs.csv.gz")
    ap.add_argument("--tag", help="side study (e.g. a training year): break_pairs_<tag>, break_scores_<tag>.json; the app's scoreboard is untouched")
    a = ap.parse_args(); lg = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    if a.reuse:
        df = pd.read_csv(R.ROOT / (f"break_pairs_{a.tag}.csv.gz" if a.tag else "break_pairs.csv.gz"), dtype={"day": str, "cycle": str})
    else:
        df = run(dt.date.fromisoformat(a.start), dt.date.fromisoformat(a.end), lg, foam_only=a.foam_only, tag=a.tag)
    if a.foam_only:
        raise SystemExit(0)
    s = scores(df, lg, a.split); json.dump(s, open(R.ROOT / (f"break_scores_{a.tag}.json" if a.tag else "break_scores.json"), "w"), separators=(",", ":"))
    for w, blk in ([("all", dict(scores=s["all"]))] + list(s.get("windows", {}).items())):
        lg("==", w, blk.get("days", ""), "days")
        for name, b in blk["scores"].items():
            lg(name, {m: (b[m].get("n"), b[m].get("bias"), b[m].get("mae"), b[m].get("rmse")) for m in b})
