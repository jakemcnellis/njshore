"""Fits the river model of rivers.py and tests it on years it has not seen. Run by hand when the record has grown (an hour or two on two cores):

  python -m mab_data.rivers_fit fetch      USGS flow and stage since 2010, NOAA's hourly 1 km rain (AORC, public domain, AWS), the basins (USGS NLDI)
  python -m mab_data.rivers_fit fit        five fits per river, each with a block of years left out
  python -m mab_data.rivers_fit test       every storm forecast from many hours in it by the fit that has not seen its year; writes static_rivers.json

Needs numba and zstandard on top of what the pipeline needs. Files go to cache/rivers_fit.
"""
from __future__ import annotations

import io, json, pickle, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

from .config import PATHS
from .net import SESSION, get
from . import rivers as RV

DIR = PATHS.cache / "rivers_fit"; Y0, Y1 = 2010, 2025; AORC = "https://noaa-nws-aorc-v1-1-1km.s3.amazonaws.com"; C18, C26 = 18, 26           # the chunk of AORC's grid that holds our whole coast (39.2-40.26 N, 74.53-72.41 W)
NAMES = "Smax b kp beta alpha kf km kg fi cP gl eps lag".split()
LO = np.array([30, .05, .001, 1, 0, 1, 8, 150, 0, .7, 0., 0, 0]); HI = np.array([900, 4, 1.2, 15, 1, 90, 250, 8000, .15, 1.4, .8, .12, 24.]); LG = np.array([1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0], bool)
BLOCKS = {1: (2010, 2013), 2: (2013, 2018), 3: (2018, 2021), 4: (2021, 2024), 5: (2024, 2026)}; SOFT = dict(toms=.02, mete=.02, sqnk=.02, allen=.05)       # mm an hour: keeps quiet days (and Allenwood's pumped low flow) from ruling
AHEAD = 96; OFF = np.array([0, 6, 12, 18, 24, 36, 48])


def theta(z): l = np.maximum(LO, 1e-9); return np.where(LG, np.exp(np.log(l) + z * (np.log(HI) - np.log(l))), LO + z * (HI - LO))


# ---- the model of rivers.run once more, compiled
@nb.njit(fastmath=True, nogil=True)
def step(S, x1, x2, x3, m1, m2, g, Pt, Et, Smax, b, kp, beta, al, of, om, og, fi, cP, gl, eps):
    b1 = 1 + b; top = Smax * b1; p = Pt * cP; qi = fi * p; p1 = p - qi; e = Et * min(1., S / (.6 * Smax)); r = 0.
    if p1 > e:
        pn = p1 - e; i0 = top * (1 - max(1 - S / Smax, 0.) ** (1 / b1))
        if i0 + pn >= top: r = pn - (Smax - S)
        else: r = pn - (Smax - S) + Smax * (1 - (i0 + pn) / top) ** b1
        r = max(min(r, pn), 0.); S = min(S + pn - r, Smax)
    else: S = max(S - (e - p1), 0.)
    pc = min(kp * (S / Smax) ** beta, S); S -= pc
    x1 += al * r + qi; o = x1 * min(of * (1 + eps * x1), .95); x1 -= o; x2 += o; o = x2 * min(of * (1 + eps * x2), .95); x2 -= o; x3 += o; qf = x3 * min(of * (1 + eps * x3), .95); x3 -= qf
    m1 += (1 - al) * r; o = m1 * om; m1 -= o; m2 += o; qm = m2 * om; m2 -= qm
    g += pc * (1 - gl); qg = g * og; g -= qg
    return S, x1, x2, x3, m1, m2, g, qf + qm + qg


@nb.njit(fastmath=True, nogil=True)
def long(P, E, th, K, q):
    Smax, b, kp, beta, al, kf, km, kg, fi, cP, gl, eps, lag = th; of = 1 - np.exp(-1 / kf); om = 1 - np.exp(-1 / km); og = 1 - np.exp(-1 / kg); S = .5 * Smax; x1 = x2 = x3 = m1 = m2 = 0.; g = 20.
    for t in range(len(P)):
        K[t, 0] = S; K[t, 1] = x1; K[t, 2] = x2; K[t, 3] = x3; K[t, 4] = m1; K[t, 5] = m2; K[t, 6] = g
        S, x1, x2, x3, m1, m2, g, q[t] = step(S, x1, x2, x3, m1, m2, g, P[t], E[t], Smax, b, kp, beta, al, of, om, og, fi, cP, gl, eps)


@nb.njit(fastmath=True, nogil=True)
def ahead(P, E, th, K, T, H, lam, o, cut):
    """Flow at the gauge over the H hours from T on: from the stores of the long run lag+1 hours before T, the flow stores times lam; no rain from hour `cut` on."""
    Smax, b, kp, beta, al, kf, km, kg, fi, cP, gl, eps, lag = th; of = 1 - np.exp(-1 / kf); om = 1 - np.exp(-1 / km); og = 1 - np.exp(-1 / kg); n = int(lag); f = lag - n; a = T - n - 1
    S = K[a, 0]; x1 = K[a, 1] * lam; x2 = K[a, 2] * lam; x3 = K[a, 3] * lam; m1 = K[a, 4] * lam; m2 = K[a, 5] * lam; g = K[a, 6] * lam; prev = 0.
    for h in range(H + n + 1):
        S, x1, x2, x3, m1, m2, g, v = step(S, x1, x2, x3, m1, m2, g, P[a + h] if a + h < cut else 0., E[a + h], Smax, b, kp, beta, al, of, om, og, fi, cP, gl, eps); j = h - 1
        if h >= 1 and j < H: o[j] = (1 - f) * v + f * prev
        prev = v


@nb.njit(fastmath=True, nogil=True)
def cost(P, E, th, qo, ok, x0, x1, es, er, off, c, H, K, q, o):
    """How far the forecasts of all storms outside the years x0 to x1 are off (logarithms): hour by hour, the crest, and the long run in the storms."""
    long(P, E, th, K, q); lag = th[12]; n = int(lag); f = lag - n; J1 = 0.; W1 = 1e-9; J2 = 0.; W2 = 1e-9; J3 = 0.; W3 = 1e-9
    for i in range(len(es)):
        s = es[i]
        if (s >= x0 and s < x1) or s + 170 >= len(qo): continue
        m = 0.; cnt = 0
        for u in range(s - 6, s + 168):
            if ok[u]: cnt += 1; m = max(m, qo[u])
        if cnt < 160: continue
        w = er[i]
        for u in range(s - 6, s + 120, 2):
            if ok[u]: d = np.log(((1 - f) * q[u - n] + f * q[u - n - 1] + c) / (qo[u] + c)); J3 += w * d * d; W3 += w
        for d_ in off:
            T = s + d_; z = 0.; y = 0
            for u in (T - 1, T - 2):
                if ok[u]: z += qo[u]; y += 1
            if y == 0: continue
            z /= y; qs = (1 - f) * q[T - 1 - n] + f * q[T - 2 - n]; lam = min(max(z / max(qs, 1e-6), .2), 5.); ahead(P, E, th, K, T, H, lam, o, len(P)); far = 0.
            for u in range(s - 6, T):
                if ok[u]: far = max(far, qo[u])
            for h in range(0, H, 3):
                far = max(far, o[h])
                if ok[T + h]: d = np.log((o[h] + c) / (qo[T + h] + c)); J1 += w * d * d; W1 += w
            d = np.log((far + c) / (m + c)); J2 += w * d * d; W2 += w
    return J1 / W1 + 2. * J2 / W2 + .5 * J3 / W3


# ---- the record
def fetch(log=print):
    DIR.mkdir(parents=True, exist_ok=True); import zstandard
    from shapely.geometry import shape
    from shapely import contains_xy
    for k, v in RV.R.items():
        f = DIR / f"land_{k}.json"
        if not f.exists(): f.write_text(get(f"https://api.water.usgs.gov/nldi/linked-data/nwissite/USGS-{v['usgs']}/basin?f=json", 60).text)

    def flow(a):
        k, y = a; f = DIR / f"flow_{k}_{y}.pkl"
        if f.exists(): return
        r = SESSION.get(f"https://waterservices.usgs.gov/nwis/iv/?format=rdb&sites={RV.R[k]['usgs']}&parameterCd=00060,00065&startDT={y}-01-01&endDT={y}-12-31&siteStatus=all", timeout=240); r.raise_for_status(); L = [l for l in r.text.splitlines() if l and not l.startswith("#")]; q = pd.read_csv(io.StringIO("\n".join([L[0]] + L[2:])), sep="\t", low_memory=False)
        t = pd.to_datetime(q.datetime) + pd.to_timedelta(q.tz_cd.map({"EST": 5, "EDT": 4}).fillna(5), unit="h"); x = pd.DataFrame({n: pd.concat([pd.to_numeric(q[c], errors="coerce") for c in q.columns if c.endswith(p)], axis=1).bfill(axis=1).iloc[:, 0].values for p, n in (("_00060", "q"), ("_00065", "h"))}, index=t); x = x[~x.index.duplicated()].sort_index(); x.where(x > -900).resample("30min").mean().to_pickle(f)
    with ThreadPoolExecutor(4) as ex: list(ex.map(flow, [(k, y) for y in range(Y0, Y1 + 1) for k in RV.R]))
    un = zstandard.ZstdDecompressor(); lon = -130 + np.arange(C26 * 256, C26 * 256 + 256) / 120; lat = np.frombuffer(un.decompress(get(f"{AORC}/2020.zarr/latitude/{C18}", 60).content, max_output_size=10 ** 6), "<f8"); X, Y = np.meshgrid(lon, lat); M = {k: contains_xy(shape(json.loads((DIR / f"land_{k}.json").read_text())["features"][0]["geometry"]), X, Y) for k in RV.R}; out = []
    from .rain import AT
    pts = [(int(np.argmin(abs(lat - a[1]))), int(np.argmin(abs(lon - a[2])))) for a in AT]
    for y in range(Y0 - 1, Y1 + 1):
        n = 8784 if y % 4 == 0 else 8760
        with ThreadPoolExecutor(12) as ex: B = list(ex.map(lambda i: get(f"{AORC}/{y}.zarr/APCP_surface/{i}.{C18}.{C26}", 60, tries=4).content, range(-(-n // 144))))
        L = []
        for b in B: x = np.frombuffer(un.decompress(b, max_output_size=144 * 128 * 256 * 2), "<i2").reshape(144, 128, 256).astype(np.float32); x[x < -1000] = np.nan; x *= .1; L.append(np.column_stack([np.nanmean(x[:, m], 1) for m in M.values()] + [x[:, a, b_] for a, b_ in pts]))
        out.append(pd.DataFrame(np.concatenate(L)[:n], index=pd.date_range(f"{y}-01-01", periods=n, freq="h"), columns=list(M) + [a[0] for a in AT])); log("rain", y, "mm", out[-1].sum().round().tolist()[:4])
    pd.concat(out).to_pickle(DIR / "rain.pkl")


class Record:
    """Rain (the hour that ends at each mark), dry_air, flow (the hour that begins there) and the storms of one river."""
    def __init__(s, k):
        s.k = k; D = pd.read_pickle(DIR / "rain.pkl")[k]; s.idx = pd.date_range(D.index[0], f"{Y1}-12-31 23:00", freq="h"); s.P = D.reindex(s.idx).fillna(0).values.astype(float); s.E = RV.dry_air(s.idx.values.astype("datetime64[s]").astype(float)); s.km2 = land(k)[1]; s.mm = .0283168 * 3.6 / s.km2
        x = pd.concat([pd.read_pickle(DIR / f"flow_{k}_{y}.pkl") for y in range(Y0, Y1 + 1)]).sort_index(); x = x[~x.index.duplicated()].resample("h").mean(); s.q = (x.q.reindex(s.idx) * s.mm).values; s.h = x.h.reindex(s.idx).values; s.ok = np.isfinite(s.q); s.raw = x; s.yr = s.idx.year.values
        r = pd.Series(s.P).rolling(48, min_periods=1).sum().values.copy(); s.ev = []
        while r.max() >= 22.9:                                    # 0.9 in or more in two days, three days apart
            t = int(r.argmax()); c = np.flatnonzero(s.P[max(t - 47, 0):t + 1] >= .5); a = max(t - 47, 0) + (int(c[0]) if len(c) else 0)
            if len(c) and a > 8960 and a + 200 < len(s.idx): s.ev.append((a, float(r[t])))
            r[max(0, t - 72):t + 72] = 0
        s.ev.sort()

    def at(s, y): return int(np.flatnonzero(s.yr == y)[0]) if y <= Y1 else len(s.idx)


def land(k):
    from shapely.geometry import shape
    g = shape(json.loads((DIR / f"land_{k}.json").read_text())["features"][0]["geometry"]); p = g.simplify(.0015); p = max(p.geoms, key=lambda a: a.area) if hasattr(p, "geoms") else p; return [[round(a, 4), round(b, 4)] for a, b in p.exterior.coords], round(g.area * 111.32 ** 2 * float(np.cos(np.radians(g.centroid.y))), 1)


def fit(k, b, pop=48, gens=120, seed=3, log=print):
    """Differential evolution on cost(), the years of block b left out."""
    D = Record(k); rng = np.random.default_rng(seed + b); x0, x1 = (D.at(y) for y in BLOCKS[b]); es = np.array([a for a, _ in D.ev]); er = np.array([(r / 25) ** 1.5 for _, r in D.ev]); n = len(D.idx); K, q, o = np.zeros((n, 7)), np.zeros(n), np.zeros(AHEAD); qz = np.nan_to_num(D.q); J = lambda z: cost(D.P, D.E, theta(z), qz, D.ok, x0, x1, es, er, OFF, SOFT[k], AHEAD, K, q, o); Z = rng.random((pop, 13)); f = np.array([J(z) for z in Z])
    for _ in range(gens):
        B = Z[np.argsort(f)[:6]]
        for i in range(pop):
            r = rng.choice(pop, 2, replace=False); F = rng.uniform(.4, .9); v = Z[i] + F * (B[rng.integers(6)] - Z[i]) * rng.uniform(.3, 1) + F * (Z[r[0]] - Z[r[1]]); x = np.where(rng.random(13) < .85, v, Z[i]); x = np.where(x < 0, Z[i] * .5, np.where(x > 1, (1 + Z[i]) * .5, x)); y = J(x)
            if y < f[i]: Z[i], f[i] = x, y
    i = np.argsort(f); pickle.dump((Z[i], f[i]), open(DIR / f"fit_{k}_{b}.pkl", "wb")); log(k, BLOCKS[b], "left out: cost", round(f.min(), 4), dict(zip(NAMES, theta(Z[i[0]]).round(3).tolist()))); return Z[i], f[i]


# ---- the test: every storm from many hours in it, by the fit that has not seen its year
HOURS = (0, 3, 6, 9, 12, 18, 24, 30, 36, 48, 60, 72)


def replay(k, D, sets, H=108, seen=6, gam=1.):
    """[(storm's first hour, rain mm, hours since then, stores' factor, flow ahead, the same without the rain the river has not answered to)]"""
    n = len(D.idx); R_ = []; LRUN = {}; lq = np.log(np.where(D.q > 0, D.q, np.nan)); hh = np.arange(1, H + 1)
    for b, th in sets.items(): K, q = np.zeros((n, 7)), np.zeros(n); long(D.P, D.E, th, K, q); LRUN[b] = (K, q)
    for a, r in D.ev:
        b = next(b for b, (y0, y1) in BLOCKS.items() if y0 <= D.yr[a] < y1); th = sets[b]; K, q = LRUN[b]; L = int(th[12]); f = th[12] - L
        for d in HOURS:
            T = a + d; z = D.q[T - 2:T]
            if not np.isfinite(z).any() or T + H >= n: continue
            qs = .5 * ((1 - f) * (q[T - 1 - L] + q[T - 2 - L]) + f * (q[T - 2 - L] + q[T - 3 - L])); lam = float(np.clip(np.nanmean(z) / max(qs, 1e-6), .2, 5)) ** gam; o, o0 = np.empty(H), np.empty(H); ahead(D.P, D.E, th, K, T, H, lam, o, len(D.P)); ahead(D.P, D.E, th, K, T, H, lam, o0, T - seen); g = lambda u: np.log(max((1 - f) * q[u - L] + f * q[u - L - 1], 1e-9)); t3 = RV.trend((lq[T - 1] - lq[T - 4]) / 3, (g(T - 1) - g(T - 4)) / 3, _down(D, a, d), hh); R_.append((a, r, d, lam, o * t3, o0 * t3))
    return R_


def crests(k, D, S, R_, big=63.5):
    """{hours since the first rain: [our crest minus the gauge's, ft]} for the storms of `big` mm or more."""
    E = {}
    for a, r, d, _, o, _ in R_:
        w = D.q[a - 6:a + 168]
        if r < big or np.isfinite(w).mean() < .9: continue
        far = np.nanmax(D.q[a - 6:a + d]) if np.isfinite(D.q[a - 6:a + d]).any() else 0.; E.setdefault(d, []).append(float(RV._stage(S, max(far, o.max()) / D.mm) - RV._stage(S, np.nanmax(w) / D.mm)))
    return E


def _sd(e, h, u, v): return np.sqrt(e["a"] ** 2 * (1 - np.exp(-h / e["tau"])) + (e["b"] * u) ** 2 + (e["c"] * np.minimum(v, 1.5)) ** 2)


def _down(D, a, d): return d > 4 and np.isfinite(D.q[a - 6:a + d]).any() and np.nanmean(D.q[a + d - 2:a + d]) < .97 * np.nanmax(D.q[a - 6:a + d]) and int(np.nanargmax(D.q[a - 6:a + d])) - 6 < d - 2          # the river has turned: two hours or more past its highest reading and 3 % under it


def spread(k, D, R_, log=print):
    """The error of ln(flow) hour by hour, for a river still rising ("up") and one that has turned ("down"): a part that grows with time, one with the share
    of water from rain the river has not answered to yet, and one with how far the forecast moves from the flow of now (a river that hardly changes is easy)."""
    from scipy.optimize import minimize
    e, h, u, v, w, g = [], [], [], [], [], []; j = np.r_[np.arange(0, 12), np.arange(12, 96, 3)]; W = np.r_[np.full(12, .5), np.ones(28)]
    for a, r, d, _, o, o0 in R_:
        q = D.q[a + d:a + d + 96][j]; z = np.nanmean(D.q[a + d - 2:a + d]); m = np.isfinite(q) & (q > np.nanmedian(D.q)); e.append(np.log(o[j][m] / q[m])); h.append(j[m] + 1); u.append(np.clip(1 - o0[j][m] / o[j][m], 0, 1)); v.append(np.abs(np.log(o[j][m] / z))); w.append(W[m] * min(r / 25, 4)); g.append(np.full(m.sum(), _down(D, a, d)))
    e, h, u, v, w, g = map(np.concatenate, (e, h, u, v, w, g)); e = np.clip(e, -1.5, 1.5); P = lambda p: dict(zip(("a", "tau", "b", "c"), np.exp(p))); out = {}
    for n, m in (("up", ~g), ("down", g)):
        J = lambda p: (lambda s2: float((w[m] * (np.log(s2) + e[m] ** 2 / s2)).sum() / w[m].sum()))(_sd(P(p), h[m], u[m], v[m]) ** 2 + 4e-4); p = P(min((minimize(J, np.log(x0), method="Nelder-Mead", options=dict(maxiter=2500, xatol=1e-3, fatol=1e-7)) for x0 in ([.1, 24, .3, .25], [.3, 60, .3, .1])), key=lambda r: r.fun).x); z = np.abs(e / np.sqrt(_sd(p, h, u, v) ** 2 + 4e-4)) < 1.28; out[n] = {a: round(min(float(b), 500), 3) for a, b in p.items()}
        log(k, n, out[n], "inside the band that should hold 80 in 100", {x: round(100 * float(np.average(z[m & (h >= a) & (h < b)], weights=w[m & (h >= a) & (h < b)]))) for x, a, b in (("1-6 h", 1, 7), ("7-24", 7, 25), ("25-96", 25, 97))}, f"mean {np.average(e[m], weights=w[m]):+.3f}")
    return out


def covered(k, D, S, R_, e, seed=1):
    """How often the crest came inside the band that holds eight in ten (storms of 0.9 in or more), and for a river that has turned how often it still came
    higher within four days than its highest reading, against the chance given for it: all cases, and those with hardly any rain to come."""
    rng = np.random.default_rng(seed); C, F = {}, []
    for a, r, d, _, o, o0 in R_:
        w = D.q[a - 6:a + 168]
        if np.isfinite(w).mean() < .9: continue
        dn = _down(D, a, d); h = np.arange(1, len(o) + 1); z = np.nanmean(D.q[a + d - 2:a + d]); X = o[:, None] * np.exp(np.sqrt(_sd(e["down" if dn else "up"], h, np.clip(1 - o0 / np.maximum(o, 1e-9), 0, 1), np.abs(np.log(o / z))) ** 2 + 4e-4)[:, None] * rng.standard_normal(300)); far = np.nanmax(D.q[a - 6:a + d]) if d and np.isfinite(D.q[a - 6:a + d]).any() else 0.; c = np.maximum(X.max(0), far); t = np.nanmax(w); lo, hi = np.quantile(c, (.1, .9)); C.setdefault(d, []).append((t >= lo * .995) & (t <= hi * 1.005))
        if dn: F.append((float((X[:96].max(0) > far * 1.01).mean()), float(np.nanmax(D.q[a + d:a + d + 96]) > far * 1.01), float(D.P[a + d - 6:a + d + 84].sum() < 6)))
    F = np.array(F); g = lambda x, y, f: (lambda m: [int(m.sum()), round(100 * float(F[m, 0].mean())), round(100 * float(F[m, 1].mean()))] if m.any() else None)((F[:, 0] >= x) & (F[:, 0] < y) & f); B = ((0, .05), (.05, .2), (.2, .5), (.5, 1.01)); return {d: round(100 * float(np.mean(v))) for d, v in sorted(C.items())}, "turned: [cases, chance given, came higher]", {f"{int(100 * x)}-{int(100 * y)} %": g(x, y, F[:, 0] >= 0) for x, y in B}, "with under a quarter inch to come", {f"{int(100 * x)}-{int(100 * y)} %": g(x, y, F[:, 2] > 0) for x, y in B}


def rule(D, but=None):
    """The plain rule of rivers.formula: crest flow from two-day rain, the flow before and the season; least squares on all storms but those of block `but`."""
    X, y, B = [], [], []
    for a, r in D.ev:
        w = D.q[a - 6:a + 168]; q0 = np.nanmedian(D.q[a - 12:a + 1]) if np.isfinite(D.q[a - 12:a + 1]).any() else 0
        if np.isfinite(w).mean() < .9 or q0 <= 0: continue
        l = np.log(r / 25.4); X.append([1, l, l * l, np.log(q0), float(D.idx[a].month in (11, 12, 1, 2, 3, 4))]); y.append(np.log(np.nanmax(w))); B.append(next(b for b, (p, q) in BLOCKS.items() if p <= D.yr[a] < q))
    m = np.array(B) != but; return np.linalg.lstsq(np.array(X)[m], np.array(y)[m], rcond=None)[0].round(4).tolist()


class _Middle:                                                   # in place of random numbers: the middle of the spread
    def standard_normal(s, n): return np.zeros(n)


def whole(k, D, S, sets, hours=(0, 6, 12, 18, 24, 36, 48), big=63.5, back=2000):
    """The program that runs every day (rivers.ahead) on the storms of the past, by the fit and the rule that have not seen their year, the rain itself
    known. {hours since the first rain: [our crest minus the gauge's, ft]}"""
    E = {}; Sb = {b: dict(S, m=[list(sets[b])], c=rule(D, b)) for b in BLOCKS}; st = lambda q: float(RV._stage(S, q / D.mm))
    for a, r in D.ev:
        w = D.q[a - 6:a + 168]
        if r < big or np.isfinite(w).mean() < .9: continue
        b = next(b for b, (y0, y1) in BLOCKS.items() if y0 <= D.yr[a] < y1)
        for d in hours:
            T = a + d
            if T - back < 0 or T + 108 > len(D.P) or not np.isfinite(D.q[T - 2:T]).any(): continue
            past, mem = D.P[T - back:T], D.P[T:T + 108][:, None]; ob = D.q[T - back:T].copy(); ob[:-60] = np.where(np.isfinite(ob[:-60]), ob[:-60], np.nan); t, y, _, _ = RV.ahead(Sb[b], past, mem, D.E[T - back:T + 108], ob, *RV.talk(RV.storms(past, mem, np.ones(1)), len(mem)), D.idx[a].month in (11, 12, 1, 2, 3, 4), _Middle(), 1)
            far = np.nanmax(D.q[a - 6:T]) if d and np.isfinite(D.q[a - 6:T]).any() else 0.; E.setdefault(d, []).append(st(max(far, float(y.max()))) - st(np.nanmax(w)))
    return E


def same(k, D, S, sets, back=2000):
    """The daily program without rule and trend against the compiled model from the same stores, hour by hour: the largest difference in ln(flow)."""
    out = []; n = len(D.idx); H = 108
    for b, th in sets.items():
        for a, r in D.ev[b::40]:
            T = a + 18; past, mem = D.P[T - back:T], D.P[T:T + H][:, None]; ob = np.where(np.isfinite(D.q[T - back:T]), D.q[T - back:T], np.nan)
            if not np.isfinite(ob[-2:]).all(): continue
            ob[-40:] = np.linspace(.5, 1, 40) * ob[-1]; K, q, o = np.zeros((back, 7)), np.zeros(back), np.zeros(H); long(D.P[T - back:T], D.E[T - back:T], th, K, q); L = int(th[12]); f = th[12] - L; g = lambda u: (1 - f) * q[u - L] + f * q[u - L - 1]; lam = float(np.clip(ob[-2:].mean() / max(.5 * (g(back - 1) + g(back - 2)), 1e-6), .2, 5))
            P2 = np.r_[past, mem[:, 0]]; K2 = np.vstack([K, np.zeros((H, 7))]); ahead(P2, D.E[T - back:T + H], th, K2, back, H, lam, o, len(P2)); _, y, _, _ = RV.ahead(dict(S, m=[list(th)], rule=0.), past, mem, D.E[T - back:T + H], ob, 18, H, False, _Middle(), 1); out.append(float(np.abs(np.log(y[:H, 0] / o)).max()))
    return max(out), len(out)


def test(log=print):
    S = json.loads(RV.STATIC.read_text())
    from scipy.optimize import nnls
    from .rain import AT
    rain = pd.read_pickle(DIR / "rain.pkl").fillna(0).rolling(3, min_periods=1).sum()

    def one(k):
        D = Record(k); sets = {b: theta(pickle.load(open(DIR / f"fit_{k}_{b}.pkl", "rb"))[0][0]) for b in BLOCKS}; R_ = replay(k, D, sets); f = lambda X, d: round(float(np.mean(np.abs(X[d]))), 2); C = crests(k, D, S[k], R_); e = dict(spread(k, D, R_, log), seen=6); w = nnls(rain[[a[0] for a in AT]].values, rain[k].values)[0]; pts, km2 = land(k)
        N = dict(rating=S[k]["rating"], km2=km2, land=pts, at={a[0]: round(float(x), 3) for a, x in zip(AT, w) if x > .02}, m=[[float(f"{x:.5g}") for x in sets[b]] for b in BLOCKS], c=rule(D), rule=.85 if k == "toms" else .5, err=e); log(k, "daily program against compiled model: largest difference in ln(flow), cases", *same(k, D, N, sets)); W = whole(k, D, N, sets); A = whole(k, D, N, sets, (0, 12, 24), 0)
        log(k, "crest off by (ft), hours since the first rain: model alone", {d: f(C, d) for d in (0, 6, 12, 18, 24, 36, 48)}, "as it runs", {d: f(W, d) for d in W}, "bias", {d: round(float(np.mean(W[d])), 2) for d in W}, "storms", len(W[0]), "| all", {d: f(A, d) for d in A}, len(A[0])); log(k, "crest inside the band:", *covered(k, D, S[k], R_, e)); N["miss"] = dict(n=len(W[0]), by=[f(W, 0), f(W, 12), f(W, 24)]); return k, N
    with ThreadPoolExecutor(2) as ex: return dict(ex.map(one, RV.R))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "fetch": fetch()
    elif what == "fit":
        with ThreadPoolExecutor(2) as ex: list(ex.map(lambda a: fit(*a), [(k, b) for b in BLOCKS for k in RV.R]))
    elif what == "test": S = test(); RV.STATIC.write_text(json.dumps(S, separators=(",", ":")))
    else: print(__doc__)
