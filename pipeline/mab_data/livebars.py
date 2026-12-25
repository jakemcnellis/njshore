"""Phase 3: live sandbars in the surf forecast (experimental).

Sandbars move and beaches are filled and eroded, so neither the 2017 lidar profiles nor a decade of satellite analogs
knows exactly where waves break this season. The street surf record (surfrecord.py: every clear Sentinel-2 pass since
2017 with waves breaking from the open sea, kept current here as new passes come in) does. From the passes before the
forecast only:

  record shift   per street, the median of (observed foam edge - "days like this") over the passes of the last
                 W_REC days, shrunk toward zero by n / (n + K0) (n = passes with an edge there); added to days like
                 this. "Days like this" for each past pass is worked out from the passes before it only.
  model shift    the same for the surf model's break over the last W_MOD days: the street's own profile, each pass's
                 buoy-44091 waves and tide carried to the 10 m point exactly as surf.forecast does, Thornton-Guza
                 breaking; the break at the peak of dissipation. In effect the street's profile is moved until its
                 breaking sits where the foam has been.
  water's edge   the same for where each pass saw the water's edge (the foam detector's 30 m of open water) against
                 where the street's survey profile puts it at that pass's tide, over the last W_SHORE days: distances
                 in the app are measured from this live water's edge.
  bars now       bright bands in the time exposure of the passes of the last BARS_DAYS days that at least two passes
                 agree on (sandbar.py's rule), with their dates; usual foam lines = peaks of the decade's foam
                 frequency (where breaking is most often seen).

Tested with no look-ahead (each test pass predicted from the passes before it; buoy waves at the pass, so no forecast
error), average miss of the foam edge on the passes of 2024 / 2025 / 2026 (39,452 street-passes): see TESTS. The
scoreboard (breakscore.py pairs) repeats the test with the real forecasts, days 1-5.

  python -m mab_data.livebars [--refresh] [--force]   (--refresh: first add new Sentinel-2 passes to the record)
"""
from __future__ import annotations

import datetime as dt
import json
import math
import time
import warnings

import numpy as np

from . import replay as R
from .config import PATHS

UTC = dt.timezone.utc
GAMMA, FRAC = 0.42, 1.0           # Thornton-Guza gamma as surf.py; 1.0 = the break at the peak of dissipation
W_REC, W_MOD, K0 = 365, 730, 5.0  # look-back windows (days) for the record and model shifts; shrinkage passes
W_SHORE = 730                     # look-back for the water's edge shift
BARS_DAYS = 90
MIN_SUPPORT = 2
TESTS: dict = {}                  # filled in from the test run (see PLAN.md Phase 3)


def _lv_path():
    return R.ROOT / "livebars.npz"


# ------------------------------------------------------------------ the surf model at a past pass (buoy waves)
class Hind:
    """surf.forecast's chain from a buoy-like spectrum to each street's break, for passes in the past."""

    def __init__(self):
        from .breakscore import statics
        from .surf import disp
        BR, PZ, RT = statics()
        self.BR, self.PZ = BR, np.asarray(PZ, float); nb = len(BR); self.nb = nb
        RS, RD, RR, FR, AN = RT["RS"], RT["RD"], RT["RR"], RT["FR"].astype(float), RT["AN"].astype(float)
        self.FR, self.AN, self.RR = FR, AN, RR; self.TH = np.arange(0, 360, 1.0)
        self.okray = np.isin(RS, [0, 1]); self.dirIdx = np.round(RD).astype(int) % 360
        self.src = np.array([n if RS[n, 0, 0] != 9 else (n + 1 if n + 1 < nb else n - 1) for n in range(nb)])
        self.dA, self.dF = AN[1] - AN[0], FR[1] - FR[0]
        self.cg10 = disp(1 / FR, np.full(len(FR), 10.0))[1]; self.cosA, self.sinA = np.cos(AN), np.sin(AN)
        self.fi = np.arange(len(FR))[None, :, None]

    def ten_m(self, h, t, m):
        """Shoreward-flux height, flux-weighted mean period and angle at every street's 10 m point for one partition
        built from the buoy's height, peak period and mean direction."""
        from . import spec
        from .surf import disp
        nb = self.nb
        if not np.isfinite(h) or h < 0.05:
            return np.zeros(nb), np.full(nb, np.nan), np.zeros(nb)
        tt = t if np.isfinite(t) else 8.0
        Esp = spec.spectrum([("sw" if tt >= 8 else "ww", h, tt / spec.CAL["tp_over_tm"], m if np.isfinite(m) else 100.0)], self.FR, self.TH)
        src = self.src
        En = Esp[self.fi, self.dirIdx[src]] * self.RR[src] * self.okray[src]
        m0 = (En.sum(2) * self.dA).sum(1) * self.dF
        Fk = En * self.cg10[None, :, None] * self.cosA[None, None, :]; Ff = Fk.sum(2) * self.dA; Ft = Ff.sum(1) * self.dF
        tm = (Ff / self.FR[None, :]).sum(1) / np.maximum(Ff.sum(1), 1e-12)
        th = np.arctan2((Fk * self.sinA).sum((1, 2)), (Fk * self.cosA).sum((1, 2)))
        cgm = disp(np.maximum(tm, 1.0), np.full(nb, 10.0))[1]
        good = (m0 > 0) & (Ft > 1e-9)
        HE = np.where(good, 4 * np.sqrt(np.maximum(Ft, 0) / (cgm * np.maximum(np.cos(th), 0.05))), 0.0)
        return HE, np.where(good, tm, np.nan), np.where(good, th, 0.0)

    def edge_index(self, eta, HE, TM, AM, gamma=GAMMA, frac=FRAC):
        """Profile index (from the 10 m point) of the predicted outer edge of breaking, by the stretch's own rule (surf.RULE)."""
        from .breakscore import DX
        from .surf import break_index, rule_of, surf_zone
        tmf = np.maximum(np.nan_to_num(TM, nan=8.0), 3); eta = np.asarray(eta, float); rule = rule_of(R.ROOT)
        HSx, DSx = surf_zone(self.PZ, DX, eta, np.maximum(HE, 0.01), tmf, AM, gamma=gamma)
        if rule != "peak": return break_index(HSx, DSx, eta[:, None] - self.PZ, rule)[0]
        ih = np.argmax(np.nan_to_num(HSx, nan=0), axis=1); dmax = DSx.max(1)
        return np.where(dmax > 0, np.argmax(DSx >= frac * dmax[:, None] - 1e-12, axis=1), ih)


# ------------------------------------------------------------------ per-pass forecasts, kept with the record
def _edges_by_break(rec):
    col = rec["col"]; E = rec["E"]; ok = col >= 0
    Eb = np.full((len(rec["days"]), len(col)), np.nan, np.float32); Eb[:, ok] = E[:, col[ok]]
    return Eb


def build(log=print, force=False) -> dict:
    """For every pass in the record: days like this from the passes before it, and the surf model's break with that
    pass's buoy waves and tide (transect metres from MHW). Cached in cache/replay/livebars.npz; only new passes are
    computed when the record grew at its end."""
    from . import surfrecord as SR
    from .breakscore import DX
    rec = SR.load(); days = rec["days"].astype(str); nd = len(days); nb = len(rec["col"])
    LIKE = np.full((nd, nb), np.nan, np.float32); PK = np.full((nd, nb), np.nan, np.float32); start = 0
    if _lv_path().exists() and not force:
        o = np.load(_lv_path(), allow_pickle=False); od = o["days"].astype(str)
        if (len(od) <= nd and (od == days[:len(od)]).all() and float(o["gamma"]) == GAMMA and float(o["frac"]) == FRAC
                and o["LIKE"].shape[1] == nb):
            start = len(od); LIKE[:start] = o["LIKE"]; PK[:start] = o["PK"]
    if start < nd:
        t0 = time.time(); H = Hind(); T = rec["T"]
        for p in range(start, nd):
            med, _, _ = SR.like(rec, np.array([[rec["hs"][p], rec["tp"][p], rec["mwd"][p]]]), rec["eta"][p][None, :], T < T[p])
            LIKE[p] = med[0]
            HE, TM, AM = H.ten_m(float(rec["hs"][p]), float(rec["tp"][p]), float(rec["mwd"][p]))
            k = H.edge_index(rec["eta"][p], HE, TM, AM)
            PK[p] = rec["a"] - rec["c"] * k * DX
        np.savez_compressed(_lv_path(), days=days, LIKE=LIKE, PK=PK, gamma=GAMMA, frac=FRAC)
        log(f"live bars: {nd - start} passes worked out ({time.time() - t0:.0f} s)")
    return dict(days=days, LIKE=LIKE, PK=PK)


def _by_break(rec, X):
    col = rec["col"]; ok = col >= 0
    out = np.full((X.shape[0], len(col)), np.nan, np.float32); out[:, ok] = X[:, col[ok]]
    return out


def shifts(rec, lv, t_now: float):
    """Record, model and water's-edge shifts per street from the passes before t_now (epoch s):
    (A, nA, O, nO, S, nS), transect metres, + = seaward."""
    Eb = _edges_by_break(rec); T = rec["T"]

    def sh(resid, W):
        m = (T < t_now) & (T >= t_now - W * 86400)
        if not m.any():
            z = np.zeros(resid.shape[1], np.float32); return z, z.astype(int)
        r = resid[m]; n = np.isfinite(r).sum(0)
        with warnings.catch_warnings():          # streets with no edge in the window: NaN, then 0 below
            warnings.simplefilter("ignore", RuntimeWarning); med = np.nanmedian(r, 0)
        return np.where(n > 0, n / (n + K0) * np.nan_to_num(med), 0.0).astype(np.float32), n
    A, nA = sh(Eb - lv["LIKE"], W_REC); O, nO = sh(Eb - lv["PK"], W_MOD)
    S, nS = sh(_by_break(rec, rec["OWL"]) - rec["WL"], W_SHORE)
    return A, nA, O, nO, S, nS


def live_shifts(t_now: float | None = None, log=print) -> dict | None:
    """For surf.forecast: record shift A and model shift O per street (transect metres, + = seaward) as of t_now,
    with the cosines c that turn them into metres along each street's profile; None without a record."""
    from . import surfrecord as SR
    if not (R.ROOT / "surfrecord.npz").exists():
        return None
    rec = SR.load(); lv = build(log)                       # incremental: only passes the cache lacks are worked out
    t_now = t_now or time.time()
    A, nA, O, nO, S, nS = shifts(rec, lv, t_now)
    return dict(A=A, nA=nA, O=O, nO=nO, S=S, nS=nS, c=rec["c"], last=str(rec["days"][int(np.argmax(rec["T"]))]),
                as_of=dt.datetime.fromtimestamp(t_now, UTC).strftime("%Y-%m-%dT%H:%MZ"))


# ------------------------------------------------------------------ bars: now and usual
def _usual_bars(freq, D, lo=0.12, drop=0.04):
    """Peaks of a foam-frequency profile (share of clear passes with foam), up to two, D <= 600 m."""
    f = np.convolve(np.nan_to_num(freq), np.ones(3) / 3, "same"); out = []
    for i in range(2, len(D) - 2):
        if f[i] < lo or D[i] > 600 or not (f[i] >= f[i - 1] and f[i] >= f[i + 1] and f[i] >= f[i - 2] and f[i] >= f[i + 2]):
            continue
        land = f[:i]
        if len(land) < 3 or f[i] - land.min() < drop:
            continue
        out.append((float(D[i]), float(f[i])))
    keep = []
    for d, a in out:
        if keep and d - keep[-1][0] < 40:
            if a > keep[-1][1]:
                keep[-1] = (d, a)
        else:
            keep.append((d, a))
    return sorted(sorted(keep, key=lambda p: -p[1])[:2])


def bars_now(rec, t_now: float, days: int = BARS_DAYS):
    """Bars in the time exposure of the passes in the last `days` days before t_now: per transect a list of
    (D, support), the passes used and how many of them saw each transect."""
    from .sandbar import D, _bars
    T = rec["T"]; nT = rec["FQ"].shape[0]
    sel = [i for i in np.where((T < t_now) & (T >= t_now - days * 86400))[0] if (R.ROOT / "foam" / f"{rec['days'][i]}.npz").exists()]
    if not len(sel):
        return [[] for _ in range(nT)], [], np.zeros(nT, int)
    F = np.stack([np.load(R.ROOT / "foam" / f"{d}.npz")["F"].astype(np.float32) for d in rec["days"][sel].astype(str)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning); comp = np.nanmean(F, 0)
    ncov = np.isfinite(F[:, :, len(D) // 2]).sum(0)
    per = [[_bars(F[a, j]) if np.isfinite(F[a, j]).any() else None for j in range(nT)] for a in range(len(sel))]
    out = []
    for j in range(nT):
        keep = []
        for d in (_bars(comp[j]) if ncov[j] >= MIN_SUPPORT else []):
            n = sum(1 for a in range(len(sel)) if per[a][j] and any(abs(d - x) <= 30 for x in per[a][j]))
            if n >= MIN_SUPPORT and n >= .4 * ncov[j]:
                keep.append((d, n))
        out.append(keep)
    return out, [str(rec["days"][i]) for i in sel], ncov


# ------------------------------------------------------------------ web
def export_web(rec, lv, t_now: float | None = None, log=print) -> dict:
    from .breakscore import DX
    from .sandbar import D
    t_now = t_now or time.time()
    A, nA, O, nO, S, nS = shifts(rec, lv, t_now)
    bars, used, ncov = bars_now(rec, t_now)
    freq = rec["FQ"] / np.maximum(rec["NI"], 1)
    from .breakscore import statics
    _, PZ, _ = statics(); PZ = np.asarray(PZ, float)
    m = np.isfinite(PZ) & (PZ >= 0.55); d10 = np.argmax(m, axis=1) * DX                        # as surf.forecast's d10
    a, c, col = rec["a"], rec["c"], rec["col"]
    px = lambda n, Dv: int(round(d10[n] - (a[n] - Dv) / c[n]))                                 # transect -> the viewer's profile frame
    out_b = []
    for n, j in enumerate(col):
        if j < 0:
            out_b.append(None); continue
        ub = _usual_bars(freq[j], D)
        out_b.append(dict(a=int(round(float(A[n] / c[n]))), na=int(nA[n]), o=int(round(float(O[n] / c[n]))), no=int(nO[n]),
                          s=int(round(float(S[n] / c[n]))), ns=int(nS[n]),
                          bars=[[px(n, d), int(s)] for d, s in bars[j] if px(n, d) >= 20], bn=int(ncov[j]),
                          ub=[px(n, d) for d, _ in ub if px(n, d) >= 20]))          # seaward of the beach only
    T = rec["T"]; lastp = str(rec["days"][int(np.argmax(T))])
    hsd = {str(d): round(float(h), 2) for d, h in zip(rec["days"], rec["hs"])}
    out = dict(meta=dict(built=dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), as_of=dt.datetime.fromtimestamp(t_now, UTC).strftime("%Y-%m-%dT%H:%MZ"),
                         windows=dict(record=W_REC, model=W_MOD, shore=W_SHORE, bars=BARS_DAYS), k0=K0, gamma=GAMMA, frac=FRAC,
                         last_pass=lastp, bars_passes=[[d, hsd[d]] for d in used], passes=int(len(rec["days"])), tests=TESTS,
                         method=" ".join(__doc__.split("forecast only:")[1].split("Tested with")[0].split())),
               b=out_b)
    from .surfrecord import write_web
    write_web("livebars", out)
    log(f"live bars: record shift median {np.median(A):+.0f} m (|shift| > 20 m on {int((np.abs(A) > 20).sum())} streets), "
        f"model shift median {np.median(O):+.0f} m, water's edge median {np.median(S):+.0f} m (|shift| > 50 m on {int((np.abs(S) > 50).sum())}); "
        f"bars now on {sum(1 for b in bars if b)} transects from {len(used)} passes")
    return out


# ------------------------------------------------------------------ keep the record current
def refresh_record(log=print, days: int = 21) -> int:
    """Add the last `days` days' clear Sentinel-2 passes with waves breaking to the foam cache and rebuild the record
    when any were new. Returns the number of new pass days."""
    from . import breakscore as BS
    from . import surfrecord as SR
    end = dt.datetime.now(UTC); start = end - dt.timedelta(days=days)
    df = R.ndbc_obs("44091", start - dt.timedelta(days=2), end); old = R.load_obs("44091")       # the buoy readings that pick the passes
    if not df.empty:
        import pandas as pd
        df = pd.concat([old, df]) if not old.empty else df
        df = df[~df.index.duplicated(keep="last")].sort_index(); df.to_csv(R.ROOT / "obs" / "44091.csv.gz")
    trans = BS.load_transects(); groups = [trans[i:i + 40] for i in range(0, len(trans), 40)]
    passes = BS.s2_passes(start.date(), end.date(), trans, log)
    by_day = {}
    for k in passes:
        by_day.setdefault(k[0].datetime.strftime("%Y%m%d"), []).append(k)
    new = [d for d in sorted(by_day) if not (R.ROOT / "foam" / f"{d}.npz").exists()]
    for d in new:
        BS.foam_day(d, by_day[d], trans, groups)
    added = SR.append(log)        # every cached foam day the record lacks (new ones, and any an older record missed)
    log(f"record: {len(added)} pass days added" + (f" ({', '.join(added)})" if added else "") + f"; {len(new)} new in the last {days} days")
    return len(added)


def _tests(rec, lv, log=print) -> dict:
    """The back-test, cached with the passes it was run on (rerun when the record grows)."""
    p = R.ROOT / "livebars_tests.json"
    if p.exists():
        t = json.load(open(p))
        if t.get("passes") == int(len(rec["days"])):
            return t["tests"]
    t = backtest(rec, lv, log=log); json.dump(dict(passes=int(len(rec["days"])), tests=t), open(p, "w"))
    return t


def run(log=print, refresh=True, force=False) -> dict:
    """Every stretch of coast that has a record, the first one first."""
    out = _run(log, refresh, force)
    for r in ("ac",):
        if (PATHS.cache / f"replay_{r}" / "surfrecord.npz").exists():
            with R.stretch(r):
                try: _run(lambda *a: log(f"{r}:", *a), refresh, force)
                except Exception as e: log("live bars of", r, "FAILED", repr(e)[:200])      # noqa: BLE001 - the first stretch stands without it
    return out


def _run(log=print, refresh=True, force=False) -> dict:
    """Keep the record current (refresh), work out the new passes, write data/livebars.json; when passes were added,
    also rewrite data/surfrecord.json (keeping its 2026 test numbers)."""
    from . import surfrecord as SR
    added = refresh_record(log) if refresh else 0
    rec = SR.load(); lv = build(log, force=force)
    p = R.ROOT / "web_surfrecord.json"
    if not p.exists() and R.ROOT.name == "replay" and (PATHS.web_data / "surfrecord.json").exists(): p = PATHS.web_data / "surfrecord.json"      # before Dec 24 2026
    if added or not p.exists():
        old = json.load(open(p)) if p.exists() else {}
        SR.export_web(rec, (old.get("meta") or {}).get("test"), log)
    TESTS.update(_tests(rec, lv, log))
    return export_web(rec, lv, log=log)


if __name__ == "__main__":
    import sys
    lg = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    run(lg, refresh="--refresh" in sys.argv, force="--force" in sys.argv)


# ------------------------------------------------------------------ back-test: every pass of 2024-2026 from the passes before it
def backtest(rec, lv, years=(2024, 2025, 2026), log=print) -> dict:
    """Buoy waves at each pass (no forecast error): average miss (m) per test year of the foam edge (days like this,
    + live shift; model, + live shift), of the water's edge (survey at that tide, + live shift) and of the break's
    distance from the water's edge (what someone on the beach sees)."""
    Eb = _edges_by_break(rec); OW = _by_break(rec, rec["OWL"]); WL = rec["WL"]; T = rec["T"]
    yr = np.array([int(str(d)[:4]) for d in rec["days"]])
    A = np.full(Eb.shape, np.nan, np.float32); O = A.copy(); S = A.copy()
    for d in np.where(np.isin(yr, years))[0]:
        A[d], _, O[d], _, S[d], _ = shifts(rec, lv, float(T[d]))
    LIKE, PK = lv["LIKE"], lv["PK"]; Wobs = Eb - OW
    out = {}
    for y in years:
        m = (yr == y)[:, None] & np.isfinite(Eb) & np.isfinite(LIKE) & np.isfinite(PK)
        mw = (yr == y)[:, None] & np.isfinite(OW) & np.isfinite(WL)
        md = m & np.isfinite(OW)
        f = lambda F, msk, obs: round(float(np.mean(np.abs((F - obs)[msk]))), 1)
        out[str(y)] = dict(n=int(m.sum()), passes=int((yr == y).sum()),
                           edge=dict(like=f(LIKE, m, Eb), like_live=f(LIKE + A, m, Eb), model=f(PK, m, Eb), model_live=f(PK + O, m, Eb)),
                           water_edge=dict(n=int(mw.sum()), survey=f(WL, mw, OW), live=f(WL + S, mw, OW)),
                           from_edge=dict(n=int(md.sum()), like_survey=f(LIKE - WL, md, Wobs), like_live=f(LIKE + A - (WL + S), md, Wobs)))
    log("back-test: " + "; ".join(f"{y}: edge {v['edge']['like']}->{v['edge']['like_live']} m, model {v['edge']['model']}->{v['edge']['model_live']} m, "
                                  f"water's edge {v['water_edge']['survey']}->{v['water_edge']['live']} m, from the edge {v['from_edge']['like_survey']}->{v['from_edge']['like_live']} m"
                                  for y, v in out.items()))
    return out


# ------------------------------------------------------------------ the scoreboard: live forecasts on the break pairs
def score_pairs(tag: str | None = None, log=print) -> None:
    """Adds rec_like_roll, rec_live and ours_live to a break-pairs file (the app's 2026 board, or a tagged side study),
    each from the passes before the pass day only; days like this from that cycle's own forecast at buoy 44091."""
    import pandas as pd
    from . import surfrecord as SR
    rec = SR.load(); lv = build(log)
    fb = R.ROOT / (f"break_pairs_{tag}.csv.gz" if tag else "break_pairs.csv.gz")
    fp = R.ROOT / (f"pairs_{tag}.csv.gz" if tag else "pairs.csv.gz")
    bp = pd.read_csv(fb, dtype={"day": str, "cycle": str})
    P = pd.read_csv(fp, dtype={"cycle": str, "station": str}); P = P[P["station"] == "44091"].copy()
    P["vt"] = (pd.to_datetime(P["valid"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")
    dmap = {str(d): i for i, d in enumerate(rec["days"])}; T = rec["T"]
    bp["rec_like_roll"] = np.nan; bp["rec_live"] = np.nan; bp["ours_live"] = np.nan
    for day, g in bp.groupby("day"):
        d = dmap.get(day)
        if d is None:
            continue
        A, _, O, _, _, _ = shifts(rec, lv, float(T[d])); br = g["brk"].to_numpy()
        bp.loc[g.index, "ours_live"] = g["ours"].to_numpy() + O[br]
        for cyc, gc in g.groupby("cycle"):
            q = P[(P["cycle"] == cyc) & (np.abs(P["vt"] - T[d]) <= 7200)]
            if not len(q):
                continue
            q = q.iloc[(q["vt"] - T[d]).abs().argsort().iloc[0]]
            med, _, _ = SR.like(rec, np.array([[q["ours_hs"], q["gfs_tp"], q["gfs_dir"]]]), rec["eta"][d][None, :], T < T[d])
            b2 = gc["brk"].to_numpy()
            bp.loc[gc.index, "rec_like_roll"] = med[0][b2]; bp.loc[gc.index, "rec_live"] = med[0][b2] + A[b2]
    bp.to_csv(fb, index=False)
    log(f"{fb.name}: live forecasts added to {int(bp['rec_live'].notna().sum())} of {len(bp)} rows")
