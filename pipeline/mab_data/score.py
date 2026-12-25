"""Phase 2 scores: replayed forecasts against what the buoys measured, with no look-ahead (see replay.py).

From each 00z / 12z cycle (issued ISSUE_LAG_H = 5 h after it starts), every 3 h from 6 to 120 h after the start, that
is 1-115 h after issue, at each scoring buoy:
  gfswave   NOAA's GFS-Wave point forecast for that buoy (the bulletin NOAA writes; Tp and direction of its biggest
            wave system)
  map       GFS-Wave as the app maps it (1/6 degree, quantized as the app stores it), bilinear at the buoy
  ours      that map corrected as assim.correct_models does it at issue time: every wave buoy's latest Hs in the 3 h
            before issue, log ratios by optimal interpolation (90 km, noise 0.35), fading over 18 h
  ours_no_own  the same without the scored buoy's own reading: what a beach with no buoy gets
  hr_input  (44091 only) the offshore spectrum the app feeds MAB-HR: the map's partitions corrected by band and direction
            with 44091's spectra from the 13 h before issue (spec.buoy_correction / correction_grid; NWPS nest off,
            NWPS has no archive). Reads NDBC's realtime rows where the archive holds them (what the live app read),
            CDIP's files before that (hrin_src)
  persist   the last reading before issue (up to 3 h old), held
  wind      GFS's 10 m wind (the wind that drove GFS-Wave, nearest app grid point) against the buoy's wind raised from
            anemometer height (4.1 m on NDBC 3 m buoys) to 10 m with a log profile (z0 = 0.2 mm): x 1.09
Observed values are the buoy reading nearest the valid time, within 30 min.
Metrics per lead bin: n, bias (forecast - observed), RMSE, MAE, scatter index (RMSE / mean observed), correlation,
skill vs persistence (1 - RMSE / RMSE persistence). Directions: circular, only when Hs >= 0.3 m or wind >= 3 m/s.

  python -m mab_data.score        writes cache/replay/pairs.csv.gz and web/data/scores.json (cycles from 2026 on)
  python -m mab_data.score --start 2025-01-01 --end 2025-06-30 --tag 2025h1   a side study: pairs_2025h1, scores_2025h1.json
"""
from __future__ import annotations

import datetime as dt
import json
import math

import numpy as np
import pandas as pd

from . import replay as R
from . import spec
from .config import PATHS
from .models import Q, grid, qbytes

UTC = dt.timezone.utc
SCOREBOARD_FROM = "2026-01-01"   # the app's scoreboard scores 2026 on: the test years; 2024-25 train per-street corrections
NJ = ["44065", "44025", "44091", "44066", "44009"]          # the buoys around the New Jersey coast, pooled for the summary
BINS = [("Day 1", 1, 24), ("Day 2", 25, 48), ("Day 3", 49, 72), ("Day 4", 73, 96), ("Day 5", 97, 115)]
WIND10 = math.log(10 / 2e-4) / math.log(4.1 / 2e-4)        # 1.09
FR2 = np.round(np.arange(0.035, 0.3001, 0.0025), 5); TH5 = np.arange(0, 360, 5.0)


def model_from_npz(z: dict, cyc: str):
    """The replayed cycle in the form surf.load_model returns (uint8 steps with the app's offsets and scales)."""
    G, _, _ = grid(1 / 6); keys = ["hs", "tp", "dir", "sw1h", "sw1t", "sw1d", "sw2h", "sw2t", "sw2d", "wwh", "wwt", "wwd", "u", "v"]
    meta = dict(id="gfswave", name="GFS-Wave (replay)", cycle=cyc, grid=G, vars=[dict(key=k, offset=Q[k][0], scale=Q[k][1]) for k in keys],
                tms=z["times"].astype(float), times=[dt.datetime.fromtimestamp(t, UTC).strftime("%Y-%m-%dT%H:%MZ") for t in z["times"]])
    steps = [np.stack([qbytes(k, z[k][i].astype(np.float32)) for k in keys]) for i in range(len(z["times"]))]
    return meta, steps


def cdip_rows(sp: dict, t_lo: float, t_hi: float) -> dict:
    """CDIP spectra between t_lo and t_hi in the shape spec.buoy_correction reads (NDBC realtime2 rows)."""
    out = {e: {} for e in ["data_spec", "swdir", "swdir2", "swr1", "swr2"]}
    for sg in sp.get("segs", [sp] if "e" in sp else []):
        k = np.where((sg["t"] >= t_lo) & (sg["t"] <= t_hi))[0]; f = sg["f"]
        for i in k:
            t = float(sg["t"][i])
            if not np.isfinite(sg["e"][i]).all():
                continue
            for e, key in [("data_spec", "e"), ("swdir", "alpha1"), ("swdir2", "alpha2"), ("swr1", "r1"), ("swr2", "r2")]:
                out[e][t] = (np.asarray(sg[key][i], float), f)
    return out


def at_grid(z: dict, key: str, lon: float, lat: float) -> np.ndarray:
    G, _, _ = grid(1 / 6)
    i = int(round((G["lat1"] - lat) / G["dlat"])); j = int(round((lon - G["lon0"]) / G["dlon"]))
    return z[key][:, i, j].astype(np.float64)


_SER: dict = {}


def _series(df: pd.DataFrame, col: str) -> pd.Series:
    key = (id(df), col)
    if key not in _SER:
        _SER[key] = df[col].dropna() if (not df.empty and col in df) else pd.Series(dtype=float)
    return _SER[key]


def nearest(df: pd.DataFrame, col: str, t: pd.Timestamp, tol_min: float = 30):
    s = _series(df, col)
    if s.empty:
        return np.nan
    k = s.index.get_indexer([t], method="nearest")[0]
    return float(s.iloc[k]) if abs((s.index[k] - t).total_seconds()) <= tol_min * 60 else np.nan


def last_before(df: pd.DataFrame, col: str, t: pd.Timestamp, max_age_h: float = 3):
    s = _series(df, col)
    if s.empty:
        return np.nan
    s = s[(s.index <= t) & (s.index >= t - pd.Timedelta(hours=max_age_h))]
    return float(s.iloc[-1]) if len(s) else np.nan


def map_correction(frames_hs: list, tms: np.ndarray, issue_s: float, obs: dict, G: dict) -> tuple:
    """assim.correct_models as it would have run at issue_s: the latest Hs (>= 0.2 m, within 3 h before issue) at every
    wave buoy against the map at the nearest step (within 1.6 h), log ratios clipped, optimal interpolation with
    L = 90 km and noise 0.35. Returns (resid list, t_obs, c0(lon, lat, leave_out=None))."""
    from .assim import CLIP, L_KM, NOISE, _bilinear
    resid = []
    for sid, (la, lo) in R.WAVE_BUOYS.items():
        s = _series(obs.get(sid, pd.DataFrame()), "WVHT")
        if s.empty:
            continue
        s = s[(s.index <= pd.Timestamp(issue_s, unit="s", tz="UTC")) & (s.index >= pd.Timestamp(issue_s - 3 * 3600, unit="s", tz="UTC"))]
        if s.empty or s.iloc[-1] < 0.2:
            continue
        t = s.index[-1].timestamp(); i = int(np.argmin(np.abs(tms - t)))
        if abs(tms[i] - t) > 1.6 * 3600:
            continue
        m = _bilinear(frames_hs[i], G, lo, la)
        if np.isfinite(m) and m > 0.1:
            resid.append(dict(id=sid, lon=lo, lat=la, t=t, r=float(np.clip(math.log(float(s.iloc[-1]) / m), -CLIP, CLIP))))
    t_obs = float(np.median([r["t"] for r in resid])) if resid else issue_s

    def c0(lon, lat, leave_out=None):
        num, den = 0.0, NOISE
        for r in resid:
            if r["id"] == leave_out:
                continue
            dx = (lon - r["lon"]) * 111.32 * math.cos(math.radians(r["lat"])); dy = (lat - r["lat"]) * 111.32
            w = math.exp(-(dx * dx + dy * dy) / (2 * L_KM ** 2)); num += w * r["r"]; den += w
        return num / den
    return resid, t_obs, c0


def _window(start: str | None, end: str | None):
    """(YYYYMMDD from, YYYYMMDD to) for cycle names; None = open."""
    f = lambda d: d.replace("-", "") if d else None
    return f(start), f(end)


def pairs(log=print, start: str | None = SCOREBOARD_FROM, end: str | None = None, tag: str | None = None) -> pd.DataFrame:
    """start / end (YYYY-MM-DD): only cycles that start in that span. tag: save as pairs_<tag>.csv.gz (a side study,
    e.g. a training year) instead of the scoreboard's pairs.csv.gz."""
    from .assim import TAU_H, _bilinear
    a, b = _window(start, end)
    cyc = sorted(p.stem for p in (R.ROOT / "gfswave").glob("??????????.npz") if (R.ROOT / "bull" / f"{p.stem}.json.gz").exists()
                 and (a is None or p.stem[:8] >= a) and (b is None or p.stem[:8] <= b))
    obs = {s: R.load_obs(s) for s in set(R.STATIONS) | set(R.WAVE_BUOYS)}
    start = dt.datetime.strptime(cyc[0], "%Y%m%d%H").replace(tzinfo=UTC) - dt.timedelta(hours=14)
    t_last = dt.datetime.strptime(cyc[-1], "%Y%m%d%H").replace(tzinfo=UTC) + dt.timedelta(hours=126)   # last cycle's last lead
    sp = R.cdip209_spectra(start, min(t_last, dt.datetime.now(UTC))); nd = R.load_ndbc_spec()
    log(f"scoring {len(cyc)} cycles {cyc[0]}-{cyc[-1]}; CDIP 209 spectra: {len(sp['t'])}; NDBC 44091 rows: {len(nd['data_spec'])}")
    rows = []

    def correction(S, issue_s, gw, gws, c):
        if not S["data_spec"]:
            return None
        try:
            return spec.buoy_correction(gw, gws, None, None, log=lambda *a: None, S=S, now=issue_s)
        except Exception as e:      # noqa: BLE001 - a cycle without usable spectra scores ours as missing
            log(c, "correction failed", repr(e)[:100]); return None

    for c in cyc:
        t0 = dt.datetime.strptime(c, "%Y%m%d%H").replace(tzinfo=UTC); issue = R.issue_time(t0); ti = pd.Timestamp(issue)
        z = R.load_grid(c); bulls = R.load_bulls(c)
        # ours at 44091: the app's correction from the 13 h of spectra before issue, nothing after. The rows the live app
        # read (NDBC realtime2) where the archive still holds them; CDIP's own files before that (ours_src says which)
        gw, gws = model_from_npz(z, c); lon91, lat91 = -73.769, 39.772; lo_s, hi_s = issue.timestamp() - 13 * 3600, issue.timestamp()
        Sn = {e: {t: v for t, v in nd[e].items() if lo_s <= t <= hi_s} for e in nd}
        corr_c = correction(cdip_rows(sp, lo_s, hi_s), hi_s, gw, gws, c)
        corr_n = correction(Sn, hi_s, gw, gws, c) if len(Sn["data_spec"]) >= 6 else None
        corr, src = (corr_n, "ndbc") if corr_n is not None else (corr_c, "cdip")
        # the app's map correction at issue time, on the map as the app stores it (quantized)
        vi = [v["key"] for v in gw["vars"]].index("hs"); off, sc = gw["vars"][vi]["offset"], gw["vars"][vi]["scale"]
        frames_hs = [np.where(s[vi] == 255, np.nan, off + s[vi].astype(np.float32) * sc) for s in gws]
        resid, t_obs, c0 = map_correction(frames_hs, gw["tms"], hi_s, obs, gw["grid"])
        for sta in R.STATIONS:
            if sta not in bulls:
                continue
            b = R.parse_bull(bulls[sta], t0); o = obs[sta]
            head = bulls[sta].splitlines()[0]                                    # "  Location : 44091      (39.77N  73.77W)"
            la, lo = head.split("(")[1].split(")")[0].split()
            lat = float(la[:-1]) * (1 if la.endswith("N") else -1); lon = float(lo[:-1]) * (-1 if lo.endswith("W") else 1)
            u, v = at_grid(z, "u", lon, lat), at_grid(z, "v", lon, lat)
            per = {k: last_before(o, k, ti) for k in ["WVHT", "DPD", "MWD", "WSPD", "WDIR"]}
            ca, cl = (c0(lon, lat), c0(lon, lat, leave_out=sta)) if resid else (0.0, 0.0)
            own = any(rr["id"] == sta for rr in resid)
            for i, h in enumerate(R.STEPS):
                if h < R.ISSUE_LAG_H + 1:
                    continue
                tv = pd.Timestamp(t0 + dt.timedelta(hours=h))
                r = dict(cycle=c, station=sta, h=h, lead=h - R.ISSUE_LAG_H, valid=tv,
                         obs_hs=nearest(o, "WVHT", tv), obs_tp=nearest(o, "DPD", tv), obs_dir=nearest(o, "MWD", tv),
                         obs_ws=nearest(o, "WSPD", tv) * WIND10, obs_wd=nearest(o, "WDIR", tv),
                         per_hs=per["WVHT"], per_tp=per["DPD"], per_dir=per["MWD"], per_ws=per["WSPD"] * WIND10, per_wd=per["WDIR"],
                         gfs_ws=float(np.hypot(u[i], v[i])), gfs_wd=float((np.degrees(np.arctan2(-u[i], -v[i])) + 360) % 360))
                if tv in b.index:
                    r.update(gfs_hs=float(b.loc[tv, "hs"]), gfs_tp=float(b.loc[tv, "tp"]), gfs_dir=float(b.loc[tv, "dir"]))
                # the app's GFS-Wave map at the buoy: raw, corrected as the app does, and corrected without this buoy
                m = _bilinear(frames_hs[i], gw["grid"], lon, lat); fade = math.exp(-abs(tv.timestamp() - t_obs) / 3600 / TAU_H)
                r.update(map_hs=m, ours_hs=m * math.exp(ca * fade), loo_hs=m * math.exp(cl * fade), n_assim=len(resid), own_in_assim=own)
                if sta == "44091":     # MAB-HR's offshore spectrum (its own directional correction from 44091's spectra)
                    parts = spec.partitions(gw, gws, lon91, lat91, i)
                    E = spec.spectrum(parts, FR2, TH5); wf = spec.bin_widths(FR2); dth = np.radians(5)
                    r["hrin_raw_hs"] = 4 * math.sqrt(max((E * wf[:, None]).sum() * dth, 0))
                    if corr is not None:
                        Ec = E * spec.correction_grid(corr, FR2, TH5, (tv.timestamp() - corr["t_obs"]) / 3600)
                        r["hrin_hs"] = 4 * math.sqrt(max((Ec * wf[:, None]).sum() * dth, 0)); r["hrin_src"] = src
                        f1 = Ec.sum(1) * dth; r["hrin_tp"] = float(1 / spec.peak_freq(f1[None], FR2)[0]) if f1.max() > 0 else np.nan
                    if corr_c is not None:      # the same from CDIP's files, to measure what the source changes
                        Ecc = E * spec.correction_grid(corr_c, FR2, TH5, (tv.timestamp() - corr_c["t_obs"]) / 3600)
                        r["hrin_cdip_hs"] = 4 * math.sqrt(max((Ecc * wf[:, None]).sum() * dth, 0))
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(R.ROOT / (f"pairs_{tag}.csv.gz" if tag else "pairs.csv.gz"), index=False)
    log(f"pairs: {len(df)} rows; with observed Hs: {int(df['obs_hs'].notna().sum())}")
    return df


def circ(d):
    return (np.asarray(d) + 180) % 360 - 180


def stats(f, o, p=None, angle=False):
    f, o = np.asarray(f, float), np.asarray(o, float); ok = np.isfinite(f) & np.isfinite(o)
    if p is not None:
        p = np.asarray(p, float); ok &= np.isfinite(p)
    n = int(ok.sum())
    if n < 10:
        return dict(n=n)
    d = circ(f[ok] - o[ok]) if angle else f[ok] - o[ok]
    out = dict(n=n, bias=round(float(d.mean()), 3), rmse=round(float(np.sqrt((d ** 2).mean())), 3), mae=round(float(np.abs(d).mean()), 3))
    if not angle:
        out["si"] = round(out["rmse"] / max(float(o[ok].mean()), 1e-6), 3)
        out["r"] = round(float(np.corrcoef(f[ok], o[ok])[0, 1]), 3) if f[ok].std() > 0 and o[ok].std() > 0 else None
    if p is not None:
        dp = circ(p[ok] - o[ok]) if angle else p[ok] - o[ok]; rp = float(np.sqrt((dp ** 2).mean()))
        out["skill_vs_persist"] = round(1 - out["rmse"] / rp, 3) if rp > 0 else None
    return out


def table(df: pd.DataFrame) -> dict:
    """Scores by lead bin for one buoy (or a pooled group)."""
    out = {}
    for name, lo, hi in BINS:
        d = df[(df["lead"] >= lo) & (df["lead"] <= hi)]
        hsok = d["obs_hs"] >= 0.3; wsok = d["obs_ws"] >= 3
        b = dict(hs=dict(gfswave=stats(d["gfs_hs"], d["obs_hs"], d["per_hs"]), map=stats(d["map_hs"], d["obs_hs"], d["per_hs"]),
                         ours=stats(d["ours_hs"], d["obs_hs"], d["per_hs"]), ours_no_own=stats(d["loo_hs"], d["obs_hs"], d["per_hs"]),
                         persist=stats(d["per_hs"], d["obs_hs"])),
                 tp=dict(gfswave=stats(d["gfs_tp"], d["obs_tp"], d["per_tp"]), persist=stats(d["per_tp"], d["obs_tp"])),
                 dir=dict(gfswave=stats(d["gfs_dir"][hsok], d["obs_dir"][hsok], d["per_dir"][hsok], angle=True)),
                 wind=dict(gfs=stats(d["gfs_ws"], d["obs_ws"], d["per_ws"]), persist=stats(d["per_ws"], d["obs_ws"])),
                 wdir=dict(gfs=stats(d["gfs_wd"][wsok], d["obs_wd"][wsok], d["per_wd"][wsok], angle=True)))
        if "hrin_hs" in d and d["hrin_hs"].notna().any():
            b["hs"]["hr_input"] = stats(d["hrin_hs"], d["obs_hs"], d["per_hs"])
            b["hs"]["hr_input_raw"] = stats(d["hrin_raw_hs"], d["obs_hs"], d["per_hs"])
            b["tp"]["hr_input"] = stats(d["hrin_tp"], d["obs_tp"], d["per_tp"])
        out[name] = b
    return out


YEAR_TAGS = [("2024", "2024"), ("2025h1", "2025 Jan-Jun"), ("2025h2", "2025 Jul-Dec")]


def other_years() -> list:
    """Day-1 headline numbers of the side studies (training years, same no-look-ahead replay), for the app's
    "other years" table: NJ pooled wave height RMSE (ours, GFS-Wave) and the break position's average miss."""
    out = []
    for tag, label in YEAR_TAGS:
        fs, fb = R.ROOT / f"scores_{tag}.json", R.ROOT / f"break_scores_{tag}.json"
        if not fs.exists():
            continue
        s = json.load(open(fs)); d1 = (s.get("nj") or {}).get("Day 1", {}).get("hs", {})
        row = dict(tag=tag, label=label, cycles=s.get("cycles"), waves={k: d1[k]["rmse"] for k in ("ours", "gfswave", "persist") if k in d1},
                   n_waves=(d1.get("ours") or {}).get("n"))
        if fb.exists():
            b = json.load(open(fb)); b1 = b["all"].get("Day 1", {})
            row["breaks"] = {k: b1[k]["mae"] for k in ("rec_live", "rec_like_roll", "ours_live", "ours", "naive") if k in b1}
            row["pass_days"] = len(b.get("days", [])); row["n_breaks"] = (b1.get("ours") or {}).get("n")
        out.append(row)
    return out


def scores(df: pd.DataFrame | None = None, log=print, start: str | None = SCOREBOARD_FROM, end: str | None = None, tag: str | None = None) -> dict:
    """Without tag: the app's scoreboard (web/data/scores.json, with the break scores). With tag: a side study written to
    cache/replay/scores_<tag>.json only."""
    df = pairs(log, start, end, tag) if df is None else df
    scored = df[df[["obs_hs", "obs_ws"]].notna().any(axis=1)]
    S = dict(built=dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), experimental=True,
             window=[scored["valid"].min().strftime("%Y-%m-%d"), scored["valid"].max().strftime("%Y-%m-%d")],
             cycles=int(df["cycle"].nunique()), issue_lag_h=R.ISSUE_LAG_H, bins=[dict(name=n, lo=lo, hi=hi) for n, lo, hi in BINS],
             method=("Replayed with no look-ahead: each forecast is a past 00z or 12z GFS-Wave cycle, counted as issued 5 h after it "
                     "started, and uses only what existed then. Observed: the buoy reading nearest the valid time (within 30 min); "
                     "buoy wind raised to 10 m (x1.09). Ours: the app's GFS-Wave map corrected as the app does it, with every wave "
                     "buoy's latest reading in the 3 h before issue (optimal interpolation, 90 km, fading over 18 h). 'Without this "
                     "buoy' leaves the scored buoy's own reading out, as for a beach with no buoy. Persistence: the last reading "
                     "before issue, held. At 44091 also MAB-HR's offshore input: GFS-Wave corrected by band and direction with "
                     "44091's spectra from the 13 h before issue (NWPS nest off: NWPS has no archive)."),
             models=dict(gfswave="NOAA GFS-Wave point forecast (NOAA's bulletin for the buoy)", map="GFS-Wave as the app maps it, uncorrected",
                         ours="This app: GFS-Wave map corrected with the buoys", ours_no_own="This app, without this buoy's own reading",
                         hr_input="MAB-HR offshore input (44091 spectral correction)", hr_input_raw="MAB-HR offshore input, uncorrected",
                         persist="Persistence (last reading held)", gfs="NOAA GFS 10 m wind (as forcing GFS-Wave)"),
             sources=["NOAA NCEP GFS-Wave and GFS (NOAA Open Data Dissemination, AWS)", "NOAA NDBC buoys",
                      "CDIP (Scripps Institution of Oceanography), buoy 209 / NDBC 44091"],
             buoys={}, nj=table(df[df["station"].isin(NJ)]),
             nj_waves=[s for s in NJ if df[df["station"] == s]["obs_hs"].notna().any()],
             nj_wind=[s for s in NJ if df[df["station"] == s]["obs_ws"].notna().any()],
             silent=[s for s in R.STATIONS if not df[df["station"] == s][["obs_hs", "obs_ws"]].notna().any().any()])
    for sta, name in R.STATIONS.items():
        d = df[df["station"] == sta]
        if d.empty or sta in S["silent"]:
            continue
        S["buoys"][sta] = dict(name=name, n_cycles=int(d["cycle"].nunique()), waves=bool(d["obs_hs"].notna().any()),
                               wind=bool(d["obs_ws"].notna().any()), scores=table(d))
    bp = R.ROOT / "break_scores.json"            # breakscore.py: each street's break position vs Sentinel-2 foam
    if bp.exists() and not tag:
        S["breaks"] = json.load(open(bp))
    if not tag:
        S["years"] = other_years()
    # display order (JavaScript sorts numeric keys): New Jersey's buoys first, north to south, then the rest
    S["order"] = [s for s in ["44065", "44025", "44091", "44066", "44009"] + list(R.STATIONS) if s in S["buoys"]]
    S["order"] = list(dict.fromkeys(S["order"]))
    if tag:
        (R.ROOT / f"scores_{tag}.json").write_text(json.dumps(S, separators=(",", ":")))
    else:
        (PATHS.web_data / "scores.json").write_text(json.dumps(S, separators=(",", ":")))
    return S


def load_pairs(tag: str | None = None) -> pd.DataFrame:
    return pd.read_csv(R.ROOT / (f"pairs_{tag}.csv.gz" if tag else "pairs.csv.gz"), dtype={"station": str, "cycle": str, "hrin_src": str}, parse_dates=["valid"])


if __name__ == "__main__":
    import sys
    import time
    lg = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--reuse", action="store_true", help="tables from the saved pairs")
    ap.add_argument("--start", default=SCOREBOARD_FROM, help="YYYY-MM-DD: first cycle day (default: the scoreboard's)")
    ap.add_argument("--end", help="YYYY-MM-DD: last cycle day"); ap.add_argument("--tag", help="side study: pairs_<tag> and scores_<tag>.json, not the app")
    a = ap.parse_args()
    s = scores(load_pairs(a.tag) if a.reuse else None, log=lg, start=a.start, end=a.end, tag=a.tag)
    for name, b in s["nj"].items():
        lg(name, "Hs RMSE gfswave", b["hs"]["gfswave"].get("rmse"), "persist", b["hs"]["persist"].get("rmse"), "| wind RMSE", b["wind"]["gfs"].get("rmse"))
