"""Sand and bar watch: what the newest satellite passes say changed on each beach, with how sure that is.

Shoreline   Sentinel-2 water's edge, tide-corrected to mean high water, on transects 100 m apart (shoreline.py: every clear
            pass, about one each 5 days), here also corrected for the water level NOAA really measured at Atlantic City and
            for the swash of that day's waves. For the last 10, 30 and 90 days: the mean of the passes in the window, minus
            that spot's usual place (median of the year around it, the window left out).
            One pass is off by about 15 m on a single street, so a raw difference is mostly noise. How much of it is real
            was measured by splitting the passes of 2025-26 windows in two halves and comparing them; every change below is
            shrunk by that share and carries its error (reliability()). A street is called wider or narrower only when the
            change beats its error twice over.
Beach width today = that shoreline minus the dune toe of the newest lidar (survey.py), after taking off how far seaward of the lidar's
            waterline the satellites draw theirs: 3 to 36 m by stretch, 26 m in the middle, from five lidar surveys (static_shoreoffset.json,
            2026-12-22). Until then widths were shown about 80 ft too wide.
Bars        Where the foam's outer edge sat on the last few passes with waves, street by street (surfrecord.py), against the
            street's days with the same waves and tide. Halves agree only weakly here (r 0.1-0.2), so foam lines are shown
            as seen, by date, and never turned into a "bar moved" number.

Tried and left out: a wave-driven (Yates 2009) forecast of the shoreline for the coming days. Fitted on the first 60% of the
passes it had no skill on the rest (correlation 0.0), so none is shown.

  python -m mab_data.weekly        writes web/data/sandwatch.json
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import survey
from .config import PATHS

WINDOWS = (10, 30, 90)
OFFSET = Path(__file__).with_name("static_shoreoffset.json")
MHW = 0.43


def _load(path, log=print):
    S = json.load(open(path)); t = pd.to_datetime([d.replace("Z", "") for d in S["dates"]]); x = np.array([[np.nan if v is None else v for v in r] for r in S["x"]], float)
    f = lambda k: np.array([np.nan if v is None else v for v in S[k]], float); o = np.argsort(t.values); return S, t[o], x[o], f("eta")[o], f("hs")[o], f("tp")[o]


def _water(t, log=print):
    """Water level measured at Atlantic City at each pass (m NAVD88), cached by day."""
    from .net import get
    p = PATHS.cache / "surge" / "ac_at_pass.json"; C = json.loads(p.read_text()) if p.exists() else {}; days = sorted({d.strftime("%Y%m%d") for d in t} - set(C)); u = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=hourly_height&application=mab_surf&datum=NAVD&units=metric&time_zone=gmt&format=json&station=8534720"
    i = 0
    while i < len(days):                                          # up to a month per request
        j = i
        while j + 1 < len(days) and (pd.Timestamp(days[j + 1]) - pd.Timestamp(days[i])).days < 30:
            j += 1
        try:
            r = get(f"{u}&begin_date={days[i]}&end_date={days[j]}", 60).json().get("data", []); H = {q["t"]: float(q["v"]) for q in r if q["v"] != ""}
        except Exception as e:  # noqa: BLE001
            log("measured water level unavailable:", repr(e)[:80]); H = {}
        for d in days[i:j + 1]:
            v = [H.get(f"{d[:4]}-{d[4:6]}-{d[6:]} {h:02d}:00") for h in (15, 16, 17)]
            if v[0] is not None and v[1] is not None:
                C[d] = v
        i = j + 1
    p.write_text(json.dumps(C)); out = np.full(len(t), np.nan)
    for k, d in enumerate(t):
        v = C.get(d.strftime("%Y%m%d")); h = d.hour + d.minute / 60
        if v and v[1] is not None:
            out[k] = np.interp(h, [15, 16, 17], [v[0], v[1], v[2] if v[2] is not None else v[1]])
    return out


def correct(t, x, eta, hs, tp, log=print):
    """Take out what the water level and swash of each pass add to every beach at once."""
    ob = _water(t, log); r = x - np.nanmedian(x, 0); few = min(150, .3 * x.shape[1]); S = np.array([np.nanmedian(v) if np.isfinite(v).sum() > few else np.nan for v in r]); run = np.sqrt(np.maximum(hs, .1) * 1.56 * tp ** 2); d = ob - eta; ok = np.isfinite(S) & np.isfinite(run) & np.isfinite(d)
    d = d if np.nanstd(d[ok]) > .05 else 0 * d; A = np.c_[np.ones(ok.sum()), d[ok], run[ok] - np.nanmean(run)]; b, *_ = np.linalg.lstsq(A, S[ok], rcond=None); adj = np.nan_to_num(b[1] * d) + np.nan_to_num(b[2] * (run - np.nanmean(run))); log(f"pass correction: {b[1]:.1f} m per m of extra water, {b[2]:.2f} m per m of sqrt(HL); {ok.sum()} passes"); return x - adj[:, None]


def anomaly(t, x, c0, c1):
    """Window mean minus the median of the year around it (window and 15 days either side left out), passes used."""
    T = (t - t[0]) / pd.Timedelta(days=1); T = np.asarray(T); a, b = c0, c1; I = (T > a) & (T <= b); Y = (np.abs(T - (a + b) / 2) <= 365) & ~((T > a - 15) & (T <= b + 15))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); return np.nanmean(x[I], 0) - np.nanmedian(x[Y], 0), np.isfinite(x[I]).sum(0)


def reliability(t, x, win, seed=3, reps=6):
    """Real change (sd, m) and the noise of one pass (sd, m) for a window, from split halves."""
    T = np.asarray((t - t[0]) / pd.Timedelta(days=1)); rng = np.random.default_rng(seed); A, B, N = [], [], []
    for c in np.arange(T[0] + 180, T[-1] - win + 1, max(win, 14)):
        I = np.nonzero((T >= c) & (T < c + win))[0]
        if len(I) < 4:
            continue
        Y = (np.abs(T - c) <= 365) & ~((T >= c - 15) & (T < c + win + 15))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); base = np.nanmedian(x[Y], 0)
            for _ in range(reps):
                p = rng.permutation(I); h1, h2 = p[:len(p) // 2], p[len(p) // 2:]; u, v = np.nanmean(x[h1], 0) - base, np.nanmean(x[h2], 0) - base; n1, n2 = np.isfinite(x[h1]).sum(0), np.isfinite(x[h2]).sum(0); q = np.isfinite(u) & np.isfinite(v); A.append(u[q]); B.append(v[q]); N.append(1 / n1[q] + 1 / n2[q])
    a, b, n = map(np.concatenate, (A, B, N)); real = max(1.0, np.cov(a, b)[0, 1]) ** .5; one = (np.mean((a - b) ** 2) / np.mean(n)) ** .5; return float(real), float(one), round(float(np.corrcoef(a, b)[0, 1]), 2)


def on_streets(S, x, B):
    """Each street sits on one satellite transect: the satellite line in the street's own metres (seaward of its survey shoreline)."""
    tc = np.array([q["c"] for q in S["transects"]]); col, sx, s0 = [], [], []
    for b in B:
        lo, la = b["shore"]; k = 111320 * np.cos(np.radians(la)); d = ((tc[:, 0] - lo) * k) ** 2 + ((tc[:, 1] - la) * 111320) ** 2; j = int(np.argmin(d)); q = S["transects"][j]
        u = np.array([(q["b"][0] - q["a"][0]) * k, (q["b"][1] - q["a"][1]) * 111320]) / 600; c = np.array([(q["c"][0] - lo) * k, (q["c"][1] - la) * 111320]); n = np.array([b["nE"], b["nN"]]) / (np.hypot(b["nE"], b["nN"]) or 1.0); col.append(j); sx.append(float(u @ n)); s0.append(float(c @ n))
    return x[:, col] * np.array(sx) + np.array(s0)


def build(log=print):
    """sandwatch.json for every stretch that has a satellite shoreline: the streets one stretch after the other, as in breaks.json."""
    from . import replay as R, shoreline
    SV = json.load(open(PATHS.web_data / "survey.json")) if (PATHS.web_data / "survey.json").exists() else None; off = json.loads(OFFSET.read_text())["off"] if OFFSET.exists() else []; B = survey.streets(); n0 = len(B)
    part = lambda a, b: None if SV is None or len(SV["dune"]) < b else dict(dune=SV["dune"][a:b], width=SV["m"]["width"][a:b]); out = stretch(PATHS.web_data / "sat_shorelines.json", B, part(0, n0), off[:n0], log)
    for r, nm in (("ac", "Longport to Brigantine"),):
        T, p = shoreline.second(r)
        if not p.exists(): continue
        try:
            with R.stretch(r): B = survey.streets(r); m = stretch(p, B, part(n0, n0 + len(B)), off[n0:n0 + len(B)], lambda *a: log(f"{r}:", *a))
        except Exception as e: log("sand watch of", r, "FAILED", repr(e)[:200]); continue      # noqa: BLE001 - the first stretch stands without it
        for w in out["chg"]: out["chg"][w] += m["chg"][w]
        out["width"] += m["width"]; out["towns"] += m["towns"]; out["meta"].setdefault("more", []).append(dict(name=nm, streets=len(B), test=m["test"], npass=m["npass"], last=m["passes"][-1] if m["passes"] else None)); F = {f["day"]: f for f in out["foam"]}; G = {f["day"]: f for f in m["foam"]}; J = []
        for d in sorted(set(F) | set(G))[-5:]:
            f, g = F.get(d), G.get(d); q = f or g; J.append(dict(day=d, hs=q["hs"], tp=q["tp"], **{k: (f[k] if f else [None] * n0) + (g[k] if g else [None] * len(B)) for k in ("e", "like")}))
        out["foam"] = J; n0 += len(B)
    (PATHS.web_data / "sandwatch.json").write_text(json.dumps(out, separators=(",", ":"))); return out


def stretch(path, B, SV, off, log=print):
    """One stretch: its satellite record, its streets, their part of survey.json (dune, width) and of the satellite-to-lidar offsets."""
    S, t, x, eta, hs, tp = _load(path, log); x = correct(t, x, eta, hs, tp, log); T = np.asarray((t - t[0]) / pd.Timedelta(days=1)); end = T[-1] + .5;
    X = on_streets(S, x, B); out = dict(windows=list(WINDOWS), test={}, chg={}); now = None
    for w in WINDOWS:
        real, one, r = reliability(t, X, w); a, n = anomaly(t, X, end - w, end); v = one ** 2 / np.maximum(n, 1); sh = real ** 2 / (real ** 2 + v); est, err = a * sh, np.sqrt(real ** 2 * v / (real ** 2 + v)); ok = (n > 0) & np.isfinite(a)
        out["test"][str(w)] = dict(real_sd=round(real, 1), one_pass=round(one, 1), halves_r=r); out["chg"][str(w)] = [[int(round(e)), int(round(q)), int(m)] if o else None for e, q, m, o in zip(est, err, n, ok)]
        log(f"last {w} days: real change sd {real:.1f} m, one pass off by {one:.1f} m, halves agree r {r}; {ok.sum()} streets, {int((np.abs(est[ok]) > 2 * err[ok]).sum())} with a change beyond twice its error, median {np.median(est[ok]):+.1f} m")
        if w == 30:
            Y = (np.abs(T - end) <= 365)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore"); now = (np.nanmedian(X[Y & (T <= end - 45)], 0) + est, err)
    toe = [None if not SV or SV["dune"][n] is None else SV["dune"][n][3] for n in range(len(B))]
    # a dry beach that has all but gone since the last lidar right by an inlet is the satellite line caught on a pond or the jetty, not sand lost
    lid = [None if not SV else next((w for w in reversed(SV["width"][n]) if w is not None), None) for n in range(len(B))]; odd = lambda n, w: lid[n] is not None and lid[n] - w > 55 and w < .35 * lid[n]
    toe = [None if p is not None and np.isfinite(now[0][n]) and odd(n, now[0][n] - p) else p for n, p in enumerate(toe)]
    sea = np.array(off, float) if len(off) == len(B) else np.zeros(len(B))      # satellite line to lidar line
    out["width"] = [None if (p is None or not np.isfinite(v) or v - o - p < 3) else [int(round(v - o - p)), int(round(np.hypot(e, 7)))] for v, e, p, o in zip(now[0], now[1], toe, sea)]
    # towns: the mean over their streets; the part of the noise all streets share in a pass does not average out
    towns = {}
    for n, b in enumerate(B):
        towns.setdefault(b["town"], []).append(n)
    tw = []; share = 6.0
    for nm, ix in towns.items():
        if len(ix) < 5:
            continue
        row = [nm, len(ix)]
        for w in WINDOWS:
            q = [out["chg"][str(w)][i] for i in ix if out["chg"][str(w)][i]]
            if len(q) < 4:
                row.append(None); continue
            e = np.array(q, float); row.append([round(float(e[:, 0].mean()), 1), round(float(np.hypot(np.sqrt((e[:, 1] ** 2).mean() / max(1, len(e) / 3)), share / np.sqrt(e[:, 2].mean()))), 1), int((np.abs(e[:, 0]) > 2 * e[:, 1]).sum())])
        ws = [out["width"][i][0] for i in ix if out["width"][i]]; row.append(int(np.median(ws)) if len(ws) >= 4 else None); tw.append(row)
    out["towns"] = tw; out["passes"] = [d.strftime("%Y-%m-%dT%H:%MZ") for d in t[T > end - 90]]; out["npass"] = [int(((T > end - w) & (T <= end)).sum()) for w in WINDOWS]
    # foam lines of the last passes with waves
    try:
        from . import replay as R
        z = np.load(R.ROOT / "surfrecord.npz", allow_pickle=True); E = z["E"][:, z["col"]]; L = np.load(R.ROOT / "livebars.npz", allow_pickle=True)["LIKE"]; k = [i for i in range(len(z["days"])) if np.isfinite(E[i]).sum() >= min(60, .08 * len(B))][-4:]
        out["foam"] = [dict(day=str(z["days"][i]), hs=round(float(z["hs"][i]), 2), tp=round(float(z["tp"][i]), 1), e=[None if not np.isfinite(v) else int(round(v)) for v in E[i]], like=[None if not np.isfinite(v) else int(round(v)) for v in L[i]]) for i in k]; log("foam lines:", [(f["day"], f["hs"], sum(v is not None for v in f["e"])) for f in out["foam"]])
    except Exception as e:  # noqa: BLE001
        out["foam"] = []; log("foam lines unavailable:", repr(e)[:100])
    out["meta"] = dict(built=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), last=out["passes"][-1], method=" ".join(__doc__.split("  python -m")[0].split())); return out


if __name__ == "__main__":
    build(lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True))
