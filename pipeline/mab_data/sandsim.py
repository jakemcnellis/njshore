"""The beach of today on every street, and what the next storm would do to it: beach, dune and sandbars, hour by hour.

Beach and dune   stormsand.c planes the beach down where the waves run while the sea stands higher than the beach is used to, and cuts the dune foot. Its numbers were learnt on one half of
                 New Jersey's beaches in Hurricane Sandy (USGS lidar of 26 October and of 1 to 5 November 2012, Data Series 767) and held to the size of eight later storms as the state's
                 inspectors reported them. On the 374 streets of the other half, which it had not seen, it missed the ground by 0.93 m where "nothing changes" misses by 1.47 m and was nearer on
                 93 %; the dune's loss by 6.1 yd3 a foot where a flat guess misses by 9.7 (the last choice, among seven sets of numbers 0.02 m apart, was made with these scores in view). It calls the front dune cut down somewhat too often (76 streets, 61 were). In ordinary storms it puts eight
                 storms in roughly the right order (rank r 0.55) but tells towns apart only weakly (r 0.37). Test bench: training/sandy/bench.py.
Sandbars         in a storm they slide seaward by 0.16 m for every hour and metre of waves over 2.5 m at buoy 44091: learnt from satellite passes around 34 storms of 2017-2023; on 10
                 storms since, it missed the coast's mean move by 5.9 m where "they stay" misses by 8.8 m. The same for the whole coast; one street can differ by much more.
                 (A model of the whole surf learnt from the Army Corps' surveys at Duck, North Carolina, beat "nothing changes" on 16 of 21 storms it had not seen there, but moved New
                 Jersey's bars the wrong way when held against the satellites, so it is not used here.)

Today's line of a street   dry part from the newest laser survey (beachfront.py); the beach as wide as satellites saw it last summer; the storms since then run over it; then the
                           water's edge and the sandbar moved to where satellites see them now (beachnow.py, sandtrack.py). Between storms the beach below the dune foot is given back two
                           thirds of its loss in 60 quiet days (assumed). How high a bar stands is a typical height, not measured.
How exposed a street is    its dune foot, dune top and beach of today against the waves and water of every storm since May 1991 (erosion.py): how many would have reached the
                           dune, hit it hard (as hard as where Sandy took 27 m3 a metre or more), or gone over it.

  python -m mab_data.sandsim     writes web/data/beach.json
"""
from __future__ import annotations

import base64, ctypes, json, math, subprocess, time, warnings, zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PATHS

HERE = Path(__file__).parent; DX = 2.5; X = np.arange(-340., 620., DX); NW = 141; MHW = .43      # the model's line; the page gets NW points, 5 m apart, from 45 m behind the dune's top
# storm slope (share of the slope it has), rate, level the beach is used to, steepest dry and wet sand, runup factor, steps an hour, hours it goes on giving way, its slope in quiet times (each street's own), height a run loses per metre beyond the
# beach face (not learnt: friction of a sheet of water 0.3 m deep at 2 m/s; it changes nothing in the Sandy tests and spares dunes behind wide beaches in ordinary storms), how
# much weaker the run is near its end (power; with it the front dunes come down about as often as they did, and the later storms fall in the best order)
P = np.array([.2354, 25.4372, 1.1608, .3, .25, 1.0078, 2., 17.4552, 0., .02, 2.]); BARLAW = (.159, 2.5)      # metres seaward per hour and metre of waves over 2.5 m
SINCE = ("sep26", "nov26", "dec24", "dec28")                       # the storms since last summer, in order
PLAY = ("dec28", "nov26", "sep26", "jonas", "sandy")                # storms of the past offered for play, each on today's beach
_L = None


def lib():
    global _L
    if _L is None:
        so, c = PATHS.cache / "stormsand.so", HERE / "stormsand.c"
        if not so.exists() or so.stat().st_mtime < c.stat().st_mtime: subprocess.run(["gcc", "-O3", "-march=x86-64-v3", "-shared", "-fPIC", "-o", str(so), str(c), "-lm"], check=True)
        _L = ctypes.CDLL(str(so)); v = ctypes.c_void_p; _L.ss_run.restype = ctypes.c_int; _L.ss_run.argtypes = [ctypes.c_int, ctypes.c_double, v, ctypes.c_int] + [v] * 7 + [ctypes.c_int, v]
    return _L


def run(z, F, bar=None, every=0, p=P):
    """One storm over one line (F: waves at 10 m, period, angle, sea level by the hour; bar: metres the bar has moved by each hour): the bed after it,
    [hour: reach, waterline cell, sea, breaking height, runup, depth over the top], and the bed every so many hours."""
    c = lambda a: np.ascontiguousarray(np.array(a, float)); z = c(z).copy(); hs, tp, off, eta = (c(a) for a in F); p = c(p); b = c(bar) if bar is not None else None; n, nt = len(z), len(hs); h = np.zeros((nt, 6)); fr = np.zeros((nt // max(every, 1) + 2, n)) if every else None
    k = lib().ss_run(n, DX, z.ctypes.data, nt, hs.ctypes.data, tp.ctypes.data, off.ctypes.data, eta.ctypes.data, b.ctypes.data if b is not None else None, p.ctypes.data, fr.ctypes.data if every else None, max(every, 1), h.ctypes.data); return z, h, (fr[:k] if every else None)


def start(xc): return 5. * math.floor((xc - 45) / 5)               # where the storm model and the page begin: 45 m behind the top of the front dune; what lies behind stays as it is


def storm(z, xw, F, bar, sl):
    """run() on the stretch of a street's line that the page has too."""
    i = int(round((xw - X[0]) / DX)); j = i + 2 * (NW - 1) + 1; y, h, _ = run(z[i:j], F, bar, p=own(sl)); return np.r_[z[:i], y, z[j:]], h


def quiet(z):
    """Slope of the beach between 0.3 and 1.8 m on a line no storm has just planed."""
    b = np.flatnonzero(z > .3); a = np.flatnonzero(z > 1.8); return float(np.clip((z[a[-1]] - z[b[-1]]) / max((b[-1] - a[-1]) * DX, DX), .03, .12)) if len(a) and len(b) and b[-1] > a[-1] else .07


def own(s): return np.r_[P[:8], s, P[9:]]


def foot(z, xc, xe):
    """Dune foot of a line: the ground farthest under the straight line from the dune's top to high water, as in the Sandy test."""
    i = np.flatnonzero((X >= xc) & (X <= xe))
    if len(i) < 6: return np.nan, np.nan
    a, b = i[0], i[-1]; d = z[a] + (z[b] - z[a]) * (X[i] - X[a]) / (X[b] - X[a]) - z[i]; t = i[int(np.argmax(d))]; return (float(X[t]), float(z[t])) if d.max() > .3 and z[a] - z[t] > .8 else (np.nan, np.nan)


BACK = 60.                                                          # days in which a quiet beach wins back two thirds of what a storm took below the dune foot (assumed, as beaches commonly do in weeks to months)


def regain(z, z0, zt, days):
    """The quiet weeks between two storms: beach and surf drift back toward the line they had, the dune does not."""
    return np.where(z0 <= max(zt, 1.7), z + (z0 - z) * (1 - math.exp(-max(days, 0) / BACK)), z)


def stand(z, z0, xc, zc, zt):
    """Today's dune keeps its top: no inspector or paper told of a dune lost in an ordinary storm this autumn, only of cliffs, and the model takes front dunes down somewhat too often. Its face
    may be cut back to a steep cliff right under the top."""
    keep = np.where(X <= xc, z0, np.minimum(z0, zc - (X - xc))); return np.where(keep > zt, np.maximum(z, keep), z)


def barmove(hs): return BARLAW[0] * np.cumsum(np.clip(np.nan_to_num(np.asarray(hs, float)) - BARLAW[1], 0, None))


# ---------------- the sea of a storm at each street
def force(W, az, lat):
    """Waves at 10 m of water, period, angle there, ocean level, for a beach facing az: W holds hs tp dir ac sh depth by the hour (erosion.past)."""
    from . import erosion as E
    off = (W["dir"].values - az + 180) % 360 - 180; off = np.where(np.isfinite(off), off, 0.); tp = W.tp.values; w = 2 * np.pi / tp; d0 = float(W.depth.iloc[0]); a1 = np.degrees(np.arcsin(np.clip(np.sin(np.radians(np.clip(off, -80, 80))) * E._k(w, d0) / E._k(w, 10.), -.97, .97)))
    H = np.where(np.abs(off) < 90, E.carry(W.hs.values, tp, off, d0), .05); q = np.clip((lat - 39.355) / (40.467 - 39.355), 0, 1); e = W.ac.values * (1 - q) + W.sh.values * q; g = np.isfinite(H) & np.isfinite(e) & np.isfinite(tp); return (H[g], tp[g], a1[g], e[g]), barmove(W.hs.values)[g]


def ahead(log=print):
    """The five days to come, hourly, in the form of a storm on record: height at buoy 44091 as the app forecasts it (ensemble.py: 31 runs, corrected, the middle one), where the storms on record
    and the sandbars' law have theirs too; period and direction the mean of GFS-Wave and ECMWF offshore, the ocean level the app's own (erosion.ahead)."""
    from . import erosion as E
    now, D = E.ahead(log); D = D[D.index >= now].dropna(subset=["hs", "tp", "s"]); hs, dep = D.hs.values, 40.
    try:
        e = json.loads((PATHS.web_data / "ensemble.json").read_text())["b"]["44091"]; t = np.array(e["t"], float); m = np.array([np.nan if v is None else v for v in e["mid"]], float) / 100; g = np.isfinite(m); x = E._sec(D.index) + 946684800.
        if t[g].min() <= x[0] + 6 * 3600 and t[g].max() >= x[-1] - 12 * 3600: hs, dep = np.interp(x, t[g], m[g]), 25.
    except Exception as x: log("waves ahead at 44091 not read, the models' mean offshore instead:", repr(x)[:120])           # noqa: BLE001
    return pd.DataFrame(dict(t=D.index, hs=hs, tp=D.tp.values, dir=D["dir"].values, ac=D.s.values + E.AC_MSL, sh=D.s.values + E.AC_MSL + .05, depth=dep))


# ---------------- the lines
def barfree(x, z):
    """The same sea floor without its bars: falling all the way out (pool adjacent rises), then smoothed."""
    v, w = [], []
    for q in z:
        v.append(float(q)); w.append(1)
        while len(v) > 1 and v[-2] < v[-1]: a = (v[-2] * w[-2] + v[-1] * w[-1]) / (w[-2] + w[-1]); w[-2] += w[-1]; v[-2] = a; v.pop(); w.pop()
    y = np.repeat(v, w); n = int(25 / DX); k = np.hanning(2 * n + 1); return np.convolve(np.pad(y, n, mode="edge"), k / k.sum(), "valid")


def bar(x, base, xe, xb):
    """A bar of the usual size with its crest at xb: crest depth by distance from the water as the lasers found New Jersey's bars, a trough inside it."""
    d = xb - xe
    if not np.isfinite(d) or d < 35: return base
    zc = -1.37 - .0073 * d; w = 12 + .13 * d; a = float(np.clip(zc - np.interp(xb, x, base), .25, 1.3)); g = lambda c, s: np.exp(-((x - c) / s) ** 2); t = np.maximum(xb - 1.7 * w, xe + 14); return base + a * (g(xb, w) - .55 * g(t, .8 * w)) * (x > xe)


def strips():
    """Seat of every street on the beachfront strips, the surveyed dune there, and the satellite rows of beachnow.py."""
    from . import beachfront as F, beachnow as N
    R = json.load(open(F.D / "seats.json")); J = json.loads((PATHS.web_data / "front_now.json").read_text()); L = {l.name: l for l in F.lines()}; U = {n: N.dune(n) for n in L}; return R, J, L, U


def offshore():
    """Each street's sea floor from the water's edge out (x from the 0.43 m crossing, z), all stretches in the app's order."""
    from .survey import _dir
    from .surf import degroin
    out = []
    for r in (None, "ac"):
        d = _dir(r) if r else _dir("")
        if not (d / "surf_profiles.npy").exists(): continue
        for z in degroin(np.load(d / "surf_profiles.npy")):
            g = np.isfinite(z); i = np.flatnonzero(g & (z >= MHW)); i0 = i[0] if len(i) else np.flatnonzero(g)[-1]; x = (i0 - np.arange(i0 + 1)) * 4.; o = np.argsort(x); q = np.isfinite(z[:i0 + 1][o]); out.append((x[o][q], z[:i0 + 1][o][q]))
    return out


def compose(zd, nd, toe, x0, sea, xe, xb):
    """One line on X: surveyed dune and beach up to x0 (its waterline), the beach between dune foot and water squeezed or stretched to end at xe, the sea floor from there, a bar at xb."""
    t = min(toe + 3 if np.isfinite(toe) else x0 - 30, x0 - 8); w0, w1 = x0 - t, max(xe - t, 6.); xe = t + w1; u = np.where(X <= t, X, np.where(X <= xe, t + (X - t) * w0 / w1, X - xe + x0)); dry = np.interp(u, nd, zd); xs, zs = sea; fl = np.interp(X - xe, xs, np.minimum(zs, MHW)); fl = bar(X, np.where(X > xe, barfree(X, fl), fl), xe, xb); z = np.where(X <= xe, dry, fl)
    k = np.abs(X - xe) < 7.5; z[k] = np.interp(X[k], X[~k], z[~k]); return z, xe


def today(log=print):
    """Lines of last summer and of today for every street with a seat on a strip."""
    from . import sandtrack as T, erosion as E
    from .shoreline import utm2ll
    R, J, L, U = strips(); B = json.loads((PATHS.web_data / "breaks.json").read_text())["b"]; sea = offshore(); hh = lambda s: pd.Timestamp(s).value / 3.6e12; out = [None] * len(B)
    rec = T.record(log); H = T.waves(log); now = float(hh(pd.Timestamp.now("UTC").tz_localize(None))); when = [hh("2026-09-20"), hh("2026-12-22"), now]; K = T.track(rec, H, when); tr = json.load(open(T.ROOT / "transects.json")); mid = [tr[min(int(p) * T.BLK + T.BLK // 2, len(tr) - 1)] for p in K["pos"]]; lat = np.array([utm2ll.transform(q["bx"], q["by"])[1] for q in mid]); o = np.argsort(lat); dmhw = np.array([np.median([tr[j].get("dem_mhw") or 0. for j in range(int(p) * T.BLK, min(int(p) * T.BLK + T.BLK, len(tr)))]) for p in K["pos"]])
    TL = np.array([utm2ll.transform(q["bx"], q["by"]) for q in tr]); C = {"s": [], "k": []}
    row = lambda S, k, s, q: float(np.interp(s, np.arange(len(S[k])) * 10. + 5., np.array([np.nan if v is None else v for v in S[k]], float) / q))
    Wp = [E.past(s, log) for s in SINCE]; bad = 0
    for k, b in enumerate(B):
        g = R.get(str(k))
        if not g or k >= len(sea): continue
        sg, s = g[0], float(g[1]); u = U[sg]; r = int(np.clip(s // 10, 0, len(u["toe"]) - 1)); S = J["seg"][sg]; near = slice(max(r - 1, 0), r + 2)
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); zd = np.nanmean(u["Z"][near], 0); toe, zt, xc, zc, x0 = (float(np.nanmedian(u[q][near])) for q in ("toe", "zt", "crest", "zc", "x0"))
        ok = np.isfinite(zd)
        if not np.isfinite(x0) or ok.sum() < 60: continue
        x1, su = row(S, "x1", s, 10), row(S, "su", s, 1); 
        if not np.isfinite(x1): continue
        if not np.isfinite(su): su = x1
        # the bar: the tracker where it reaches (Manasquan to Little Egg Inlet), the satellites' white water of this autumn elsewhere
        if sg in ("lbi", "bar", "man"):
            la = b["s"][1]; i = int(np.argmin(np.hypot((TL[:, 0] - b["s"][0]) * math.cos(math.radians(la)), TL[:, 1] - la))); q = tr[i]; pt = lambda d: L[sg].sn(*utm2ll.transform(q["bx"] + d * q["nx"], q["by"] + d * q["ny"]))[1]; f = lambda v: float(np.interp(la, lat[o], v[o])); us = f(K["usual"]); xb = [float(pt(us + f(K["x"][j]))) + 8 for j in range(3)]; eb = f(K["e"][2]); usual = float(pt(us)) + 8
        else: v = row(S, "b1", s, 1); xb, eb, usual = [v, v, v], 18., np.nan
        if x1 < (xc if np.isfinite(xc) else toe) + 12 or su < (toe if np.isfinite(toe) else x0 - 40) - 5: bad += 1; continue        # the satellites' edge lies in or behind the dune: an inlet's pool or a pier, not this beach
        nd = u["n"][ok]; z0, e0 = compose(zd[ok], nd, toe, x0, sea[k], su, xb[0]); z = z0; sl = quiet(z0); i = int(np.argmax(np.where((X > xc - 15) & (X < e0 - 10), z0, -99))) if np.isfinite(xc) else int(np.argmax(np.where((X > e0 - 150) & (X < e0 - 10), z0, -99))); xc, zc = float(X[i]), float(z0[i]); xw = start(xc); ft = foot(z0, xc, e0); toe, zt = ft if np.isfinite(ft[0]) else (toe, zt)
        for j, W in enumerate(Wp): F_, mv = force(W, float(b["az"]), b["s"][1]); z = stand(storm(z, xw, F_, mv, sl)[0], z0, xc, zc, zt if np.isfinite(zt) else 2.5); z = regain(z, z0, zt if np.isfinite(zt) else 2.5, ((Wp[j + 1].t.iloc[0] if j + 1 < len(Wp) else pd.Timestamp.now("UTC").tz_localize(None)) - W.t.iloc[-1]).total_seconds() / 86400)
        # the water's edge and the bar go to where satellites see them; the dune and the upper beach stay as the storms left them
        i = np.flatnonzero(z >= MHW); xs = X[i[-1]] if len(i) else e0; zt0 = zt if np.isfinite(zt) else 2.5; up = np.flatnonzero(z >= max(zt0 - .2, 1.6)); xf = X[up[-1]] if len(up) else xs - 20; z1, e1 = compose(z, X, xf, max(xs, xf + 10), sea[k], x1, xb[2])
        out[k] = dict(z0=z0, z1=z1, e0=e0, e1=e1, sim=xs, xw=xw, toe=toe, zt=zt, xc=xc, zc=zc, xb=xb, eb=eb, usual=usual, sl=sl, low=not (np.isfinite(zt) and zc >= 4.2 and zc - zt >= 1.2), n0=float(L[sg].sn(b["s"][0], b["s"][1])[1]))
    n = sum(q is not None for q in out); top = np.array([q["z0"][(X >= q["xw"]) & (X < q["e0"])].max() - q["z1"][(X >= q["xw"]) & (X < q["e0"])].max() for q in out if q is not None]); log(f"lines of today: {n} of {len(B)} streets, {bad} left out (water's edge behind the dune); dune top down by over 1 ft on {int((top > .3).sum())}, over 5 ft on {int((top > 1.5).sum())}"); return B, out, K


def measure(z0, z1, zt, xw=X[0]):
    """What a storm did between two lines: sand over high water (m3/m), sand of the dune (over its foot), how far the dune face, the water's edge and the beach at 1.5 m went back (m)."""
    v = lambda z, lo: float(np.clip(z - lo, 0, None).sum() * DX); zt = zt if np.isfinite(zt) else 2.5
    def last(z, lo): i = np.flatnonzero(z >= lo); return X[i[-1]] if len(i) and X[i[-1]] >= xw else xw if (z0 >= lo).any() else np.nan       # nothing that high is left: gone all the way back
    return v(z0, MHW) - v(z1, MHW), v(z0, zt) - v(z1, zt), last(z0, zt + 1) - last(z1, zt + 1), last(z0, MHW) - last(z1, MHW), last(z0, 1.5) - last(z1, 1.5)


# ---------------- how exposed each street is
def exposure(L, log=print):
    """Every storm since May 1991 against the dunes as last surveyed and the beach in front of them: how many would reach the foot, hit it hard, go over the top. Twice: with today's
    beach (this month's width, the dune face as far back as this autumn's storms cut it by the model) and with last summer's."""
    from . import erosion as E
    D = E.series(log); C = json.loads((E.DIR / "climate.json").read_text()); B = json.loads((PATHS.web_data / "breaks.json").read_text())["b"]; n = len(B); raw = lambda f: np.array([f(q) if q is not None else np.nan for q in L], float)
    def g(f): a = raw(f); p = np.pad(a, 1, constant_values=np.nan); return np.where(np.isfinite(a), np.nanmedian(np.stack([p[:-2], a, p[2:]]), 0), np.nan)      # the middle of a street and its neighbours: one pier or ramp does not make a weak spot
    toe, crest = g(lambda q: q["zt"]), g(lambda q: q["zc"]); cut = np.nan_to_num(g(lambda q: measure(q["z0"], q["z1"], q["zt"], q["xw"])[2])); w0 = np.maximum(g(lambda q: q["e0"] - q["toe"]), 5.); w1 = np.maximum(g(lambda q: q["e1"] - q["toe"]) + np.clip(cut, 0, 30), 5.)
    az = np.array([b["az"] for b in B], float); hard = E.SANDY["edges"][2]; cnt = np.zeros((2, 3, n), int); ns = 0; yrs = (pd.Timestamp(C["until"]) - pd.Timestamp("1991-05-01")).days / 365.25; s0, s1 = E._slope(toe, w0), E._slope(toe, w1)
    for s in C["storms"]:
        W = D[pd.Timestamp(s[0]) - pd.Timedelta(hours=3):pd.Timestamp(s[1]) + pd.Timedelta(hours=3)].dropna(subset=["hs", "tp", "s"])
        if len(W) < 3: continue
        ns += 1; d = W["dir"].interpolate(limit_direction="both").fillna(E.AZ).values; off = (d[:, None] - az[None] + 180) % 360 - 180; tp = np.repeat(W.tp.values[:, None], n, 1); H = np.where(np.abs(off) < 90, E.carry(W.hs.values[:, None], tp, off, 40.), .05); eta = np.repeat((W.s.values + E.AC_MSL)[:, None], n, 1)
        for j, b_ in enumerate((s1, s0)):
            I, _, z = E.attack(eta, H, tp, toe, b_); cnt[j, 0] += np.nan_to_num(I) > 0; cnt[j, 1] += np.nan_to_num(I) >= hard; cnt[j, 2] += np.nan_to_num(z - crest, nan=-9) >= 0
    ok = np.isfinite(toe) & np.isfinite(crest) & np.isfinite(w1); log(f"exposure: {ns} storms in {yrs:.1f} years; streets hit hard at least once a year {int((cnt[0, 1][ok] >= yrs).sum())}, never {int((cnt[0, 1][ok] == 0).sum())}, gone over at least once {int((cnt[0, 2][ok] > 0).sum())}"); return cnt, ns, yrs, ok


CLS = ("Little", "Some", "High", "Very high")                       # exposure: never hit hard since 1991; at least once; at least every five years; every year, or gone over the top


def classes(cnt, yrs, ok, low):
    h, o = cnt[0, 1] / yrs, np.where(low, 0, cnt[0, 2]); c = np.where((h >= 1) | (o > 0), 3, np.where(h >= .2, 2, np.where(cnt[0, 1] > 0, 1, 0))); return np.where(ok, c, -1)


def b64(a): return base64.b64encode(zlib.compress(np.ascontiguousarray(a).tobytes(), 9)).decode()


def build(log=print):
    """web/data/beach.json: lines, bars, storms and exposure for the Beach tab and the 3-D beach."""
    from . import erosion as E, sandtrack as T
    t0 = time.time(); warnings.filterwarnings("ignore", "All-NaN|Mean of empty"); B, L, K = today(log); ks = [k for k, q in enumerate(L) if q is not None]; I = lambda v, m=1.: [None if v_ is None or not np.isfinite(v_) else int(round(float(v_) * m)) for v_ in v]; G = lambda f: [f(L[k]) for k in ks]
    C = json.loads((E.DIR / "climate.json").read_text()); cnt, ns, yrs, ok = exposure(L, log); cls = classes(cnt, yrs, ok, np.array([q is None or q["low"] for q in L])); sims, Fw = {}, {}
    def one(name, title, W):
        M = []
        for k in ks:
            q = L[k]; F_, mv = force(W, float(B[k]["az"]), B[k]["s"][1]); z, h = storm(q["z1"], q["xw"], F_, mv, q["sl"]); M.append([*measure(q["z1"], z, q["zt"], q["xw"]), h[:, 0].max(), float(not q["low"] and h[:, 5].max() > .05)])
        M = np.array(M, float); mv = barmove(W.hs.values); pk = int(np.argmax(W.hs.values)); sims[name] = dict(name=title, t=[str(W.t.iloc[0]), str(W.t.iloc[-1]), str(W.t.iloc[pk])], hs=round(float(W.hs.max()), 2), sea=round(float(W.ac.max()), 2), bar=round(float(mv[-1]), 1), vol=I(M[:, 0], .3987 * 10), dune=I(M[:, 1], .3987 * 10), cut=I(M[:, 2], 3.28084), edge=I(M[:, 3], 3.28084), low=I(M[:, 4], 3.28084), reach=I(M[:, 5], 3.28084 * 10), over=I(M[:, 6]))
        Fw[name] = dict(t0=str(W.t.iloc[0]), depth=float(W.depth.iloc[0]), hs=I(W.hs, 100), tp=I(W.tp, 10), dir=I(W["dir"], 1), ac=I(W.ac, 100), sh=I(W.sh, 100))
        log(f"{title}: sand over high water lost, yd3/ft p50 {np.nanmedian(M[:, 0]) * .3987:.1f} p90 {np.nanpercentile(M[:, 0], 90) * .3987:.1f}; dune face back over 3 ft on {int((M[:, 2] > .9).sum())} streets; over the top on {int(M[:, 6].sum())}; bars out {mv[-1] * 3.28:.0f} ft")
    try: one("next", "Next five days", ahead(log))
    except Exception as e: log("the coming days not run:", repr(e)[:160])           # noqa: BLE001
    TT = dict(sandy="Sandy, October 2012", jonas="Jonas, January 2016", sep26="Late September 2026", nov26="Thanksgiving 2026", dec24="Christmas Eve 2026", dec28="December 28, 2026")
    for s in PLAY: one(s, TT[s], E.past(s, log))
    # what this autumn's storms took, by the model, and what the satellites measured of the water's edge
    M = np.array([measure(L[k]["z0"], L[k]["z1"], L[k]["zt"], L[k]["xw"]) for k in ks], float); W5 = lambda q, z: np.round(np.interp(q["xw"] + 5. * np.arange(NW), X, q[z]) * 100)
    rec = T.record(log=lambda *a: None); H = T.waves(log=lambda *a: None); grid = pd.date_range("2017-04-01", pd.Timestamp.now("UTC").tz_localize(None), freq="15D"); HT = T.track(rec, H, [g.value / 3.6e12 for g in grid]); from .shoreline import utm2ll; tr = json.load(open(T.ROOT / "transects.json")); la = [round(float(utm2ll.transform(*(lambda q: (q["bx"], q["by"]))(tr[min(int(p) * T.BLK + 5, len(tr) - 1)]))[1]), 4) for p in HT["pos"]]
    wid = lambda z, zt: (lambda i, j: X[i[-1]] - X[j[-1]] if len(i) and len(j) else np.nan)(np.flatnonzero(z >= MHW), np.flatnonzero(z >= max(zt if np.isfinite(zt) else 2.5, 1.7)))
    out = dict(meta=dict(built=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), dx=5, nx=NW, passes=int(len(rec["day"])), last=str(rec["day"][-1]), since=[[s, TT[s]] for s in SINCE], years=round(yrs, 1), storms=ns, until=C["until"][:10], cls=CLS, p=[float(v) for v in P], npass=int(json.loads((PATHS.web_data / "front_now.json").read_text()).get("n", 0) or 0),
                         test=dict(sandy=dict(streets=374, miss=.93, none=1.47, better=93, dune=6.1, guess=9.7), bars=dict(n=5823, r=.66, miss=24, none=33, years="2024-2026"), barstorm=dict(storms=10, miss=5.9, none=8.8), state=dict(storms=8, rank=.55, towns=.37), duck=dict(storms=21, better=16)), barlaw=list(BARLAW), method=" ".join(__doc__.split("Today's line")[0].split())),
               k=ks, z=b64(np.diff(np.array([W5(L[k], "z1") for k in ks]), prepend=0, axis=1).astype("<i2")), s=b64(np.diff(np.array([W5(L[k], "z0") for k in ks]), prepend=0, axis=1).astype("<i2")),
               x0=I(G(lambda q: q["xw"])), toe=I(G(lambda q: q["toe"])), zt=I(G(lambda q: q["zt"]), 100), xc=I(G(lambda q: q["xc"])), zc=I(G(lambda q: q["zc"]), 100), e0=I(G(lambda q: q["e0"]), 10), e1=I(G(lambda q: q["e1"]), 10), wid=I(G(lambda q: wid(q["z1"], q["zt"])), 3.28084), xb=I(G(lambda q: q["xb"][2])), xd=I(G(lambda q: q["xb"][1])), xs=I(G(lambda q: q["xb"][0])), eb=I(G(lambda q: q["eb"])), ub=I(G(lambda q: q["usual"])), n0=I(G(lambda q: q["n0"]), 10), sl=I(G(lambda q: q["sl"]), 1000),
               low=[int(L[k]["low"]) for k in ks], lost=I(M[:, 0], .3987 * 10), cut=I(M[:, 2], 3.28084), cls=[int(v) for v in cls[ks]], exp=dict(reach=[int(v) for v in cnt[0, 0][ks]], hard=[int(v) for v in cnt[0, 1][ks]], over=[int(v) for v in cnt[0, 2][ks]], reach0=[int(v) for v in cnt[1, 0][ks]], hard0=[int(v) for v in cnt[1, 1][ks]]), sim=sims, F=Fw,
               hist=dict(t0=str(grid[0].date()), step=15, n=len(grid), lat=la, v=b64(np.clip(np.round(HT["x"]), -127, 127).astype(np.int8)), e=int(round(float(HT["e"][-1].mean()))), mean=I(HT["x"].mean(1))))
    try:                                                                       # ten years of the water's edge
        from . import longrun as LR
        g = LR.streets(ks, B, log); g["v"] = b64(g["v"]); g["npass"] = LR.npass(); g["test"] = LR.TEST; out["long"] = g
    except Exception as e: log("the ten years FAILED:", repr(e)[:200])              # noqa: BLE001 - the tab stands without them
    from .beachnow import NEWS, REPORTS
    out["rep"] = [list(q) for q in REPORTS if q[3]]; out["news"] = [list(q) for q in NEWS]
    f = PATHS.web_data / "beach.json"; f.write_text(json.dumps(out, separators=(",", ":"))); log(f"beach.json {f.stat().st_size / 1e3:.0f} KB, {len(ks)} streets, {time.time() - t0:.0f} s; exposure {np.bincount(np.clip(cls[ks], 0, 3), minlength=4).tolist()}"); return out


if __name__ == "__main__":
    build(lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True))
