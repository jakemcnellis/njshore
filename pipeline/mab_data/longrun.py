"""Ten years of every beach: where the water's edge has been since January 2017, when sand was pumped, how fast the beach has gone since, and how today's beach compares.

Record      every clear Sentinel-2 pass since January 2017 (shoreline.py: tide taken off, lines 100 m apart), calm days only (waves to 2.2 m), the middle of each month.
            2017 to November 2024 was read once on 2027-01-01 (static_edges.npz); the months after come from the app's own record, which grows twice a day.
Pumped sand the jobs the papers and the state's coastal survey report (JOBS); when it reached a beach and how much was still there over the year after is read from
            the satellites: the month in the job's time when the edge went out most, then the year after against the same months of the year before. Under 8 m: not counted.
Rate        straight line with a yearly swing through the months since the last pumping (from the fourth month on) or since 2017, heavy outliers weighted down; only where
            two years or more stand. The range is two standard errors, months leaning on each other counted as fewer.
Today       the live water's edge (twin.py) against all months of the record and against the same time of the other years.
Contains modified Copernicus Sentinel data.

  python -m mab_data.longrun make     reads cache/erosion/shore*_YYYY.json and writes static_edges.npz
"""
from __future__ import annotations

import datetime as dt, json, warnings
from pathlib import Path

import numpy as np

from .config import PATHS

STATIC = Path(__file__).with_name("static_edges.npz"); Y0 = 2017; CALM = 2.2; SYS = 4.; UTC = dt.timezone.utc
# Sand pumped since 2017, as the papers and the state's coastal survey report it: south and north end (latitude), first and last month, who and what, where it was read
JOBS = [(39.303, 39.378, "2017-04", "2018-06", "Army Corps, 2017 to spring 2018", "https://www.stockton.edu/coastal-research-center/njbpn/documents/reports/Atlantic2018.pdf"),
        (39.525, 39.565, "2018-01", "2018-04", "the state, 700,000 cubic yards out of Little Egg Inlet, done by April 2018", "https://whyy.org/articles/n-j-completes-lbi-beach-replenishment-inlet-dredging"),
        (39.395, 39.422, "2018-01", "2018-06", "Army Corps, 754,000 cubic yards, early 2018", "https://www.stockton.edu/coastal-research-center/njbpn/documents/reports/Atlantic2018.pdf"),
        (39.615, 39.640, "2018-03", "2018-06", "Army Corps, done end of May 2018", "https://offshore-energy.biz/2018/10/11/harvey-cedars-dredging-operations-completed"),
        (39.652, 39.680, "2018-05", "2018-09", "Army Corps, done early August 2018", "https://offshore-energy.biz/2018/10/11/harvey-cedars-dredging-operations-completed"),
        (39.680, 39.717, "2018-06", "2018-11", "Army Corps, done October 2, 2018", "https://offshore-energy.biz/2018/10/11/harvey-cedars-dredging-operations-completed"),
        (39.900, 40.101, "2017-04", "2019-08", "Army Corps, 2017 to July 2019", "https://stockton.edu/coastal-research-center/njbpn/documents/reports/OceanCo2019.pdf"),
        (39.303, 39.378, "2020-10", "2021-05", "Army Corps, winter 2020 to 2021", "https://dredgewire.com/popular-jersey-shore-beaches-ready-for-summer-after-sand-replenishment-by-great-lakes-dredge-dock/"),
        (39.395, 39.422, "2023-07", "2023-11", "Army Corps, 850,000 cubic yards, July to October 2023", "https://dredgingtoday.com/2023/08/23/brigantine-beach-replenishment-photo"),
        (39.525, 39.585, "2024-10", "2025-02", "Army Corps, 684,000 cubic yards, October 2024 to January 12, 2025", "https://dredgewire.com/gldd-returning-to-lbi-ny-for-beach-fill-project-after-finishing-beach-haven-holgate-replenishment/"),
        (39.680, 39.735, "2025-01", "2025-05", "Army Corps, 1.1 million cubic yards planned, early 2025", "https://dredgewire.com/lbi-beachfill-work-on-south-end-wraps-up"),
        (39.325, 39.378, "2024-11", "2025-04", "Army Corps, 1.2 million cubic yards, done February 2025", "https://dredgewire.com/popular-jersey-shore-beaches-ready-for-summer-after-sand-replenishment-by-great-lakes-dredge-dock/"),
        (39.930, 40.090, "2025-01", "2025-08", "Army Corps, 2.1 million cubic yards along northern Ocean County, 2025", "https://dredgewire.com/ortley-beach-replenishment-project-making-great-progress-mayor-says")]
# looked for without knowing of any job (unaided(), 2027-01-01): 26 jumps of 20 m or more on 600 m or more of beach up to February 2026
TEST = "looked for blindly, this record finds 12 of the 13 pumping jobs reported since 2017, and only 1 of its 26 finds belongs to no job we know of"
REC = {"": PATHS.web_data / "sat_shorelines.json", "ac": PATHS.cache / "replay_ac/sat_shorelines.json"}
month = lambda q: (int(q[:4]) - Y0) * 12 + int(q[5:7]) - 1; name = lambda k: f"{Y0 + int(k) // 12}-{int(k) % 12 + 1:02d}"


def months(d, n=None):
    """Middle of the calm passes of each month: months x lines (m, seaward of the line's base), and how many passes."""
    X = np.array([[np.nan if v is None else v for v in r] for r in d["x"]], float); ok = np.array([h is not None and h <= CALM for h in d["hs"]]); k = np.array([month(q) for q in d["dates"]]); n = n or k.max() + 1; P = np.full((n, X.shape[1]), np.nan); N = np.zeros((n, X.shape[1]), np.uint8)
    for i in np.unique(k):
        q = X[(k == i) & ok]
        if len(q): P[i] = np.nanmedian(q, 0); N[i] = np.isfinite(q).sum(0)
    return P, N


def make(log=print):
    """The years before the app's own record, once."""
    O = PATHS.cache / "erosion"; out = {}; warnings.filterwarnings("ignore", "All-NaN|Mean of empty")
    for r in REC:
        ds = [json.loads(p.read_text()) for p in sorted(O.glob(f"shore{r}_20??.json"))]; d = dict(x=sum((q["x"] for q in ds), []), hs=sum((q["hs"] for q in ds), []), dates=sum((q["dates"] for q in ds), [])); last = json.load(open(REC[r])); assert len(last["transects"]) == len(ds[0]["transects"]), "other lines"
        first = month(min(last["dates"])); P, N = months(d, first + 1); out["P" + r], out["N" + r] = np.where(np.isfinite(P), np.round(P * 10), -32768).clip(-32768, 32767).astype(np.int16), N; log(r or "main", len(d["dates"]), "passes", min(d["dates"])[:10], "to", max(d["dates"])[:10], P.shape, "seen", round(float(np.isfinite(P).mean()), 2))
    np.savez_compressed(STATIC, **out); log("static_edges.npz", STATIC.stat().st_size // 1000, "KB")


def record(r):
    """All months from January 2017 to now: months x lines, and the file they end with."""
    z = np.load(STATIC); A = np.where(z["P" + r] == -32768, np.nan, z["P" + r] / 10.); Na = z["N" + r].astype(int); d = json.load(open(REC[r])); B, Nb = months(d); n = max(len(A), len(B)); P = np.full((n, A.shape[1]), np.nan); P[:len(A)] = A; N = np.zeros((n, A.shape[1]), int); N[:len(A)] = Na
    for k in range(len(B)):                                                    # a month both hold: by the number of passes
        a, b = (N[k] if k < len(A) else 0) * 1., Nb[k] * 1.; w = a + b; P[k] = np.where(w > 0, (np.nan_to_num(P[k]) * a + np.nan_to_num(B[k]) * b) / np.maximum(w, 1), np.nan); N[k] = w
    return P, N, d


def npass(r=""):
    """Calm passes that went into the record (the line that saw most, month by month)."""
    return int(record(r)[1].max(1).sum())


def along(P, h):
    """Middle of the h lines on either side."""
    Q = np.pad(P, ((0, 0), (h, h)), constant_values=np.nan); return np.nanmedian(np.lib.stride_tricks.sliding_window_view(Q, 2 * h + 1, axis=1), -1)


def jumps(S):
    """For every month and line: the edge of the four months from then against the four before the last one (m), and the year after against the same months of the year before."""
    n, m = S.shape; J = np.full((n, m), np.nan); Y = np.full((n, m), np.nan); md = lambda a, b: np.nanmedian(S[max(a, 0):max(b, 0)], 0) if min(b, n) - max(a, 0) >= 2 else np.full(m, np.nan)
    for k in range(3, n - 2): J[k] = md(k, k + 4) - md(k - 5, k - 1)
    for k in range(4, n - 2):
        ok = [(u, u - 12 if u - 12 < k - 1 else u - 24) for u in range(k + 1, min(k + 13, n))]; ok = [q for q in ok if q[1] >= 0]
        if len(ok) >= 3: Y[k] = np.nanmedian(S[[q[0] for q in ok]] - S[[q[1] for q in ok]], 0)
    return J, Y


def pumped(P, lat, least=8.0):
    """What every line gained from the jobs of JOBS: (first month with the new sand, metres that were still there over the year after, which job)."""
    S = along(P, 2); J, Y = jumps(S); n, m = S.shape; out = [[] for _ in range(m)]
    for i, (a, b, t0, t1, _, _) in enumerate(JOBS):
        for j in np.flatnonzero((lat >= a) & (lat <= b)):
            w = np.arange(max(month(t0), 3), min(month(t1) + 2, n)); v = J[w, j]
            if not np.isfinite(v).any(): continue
            k = int(w[np.nanargmax(v)]); g = Y[k, j] if np.isfinite(Y[k, j]) else J[k, j]
            if J[k, j] >= least and g >= least: out[j].append((k, float(g), i))
    return [sorted(q) for q in out]


def unaided(P, least=20.0):
    """The same jumps looked for without knowing of any job, as a test: runs of six lines or more that go out by 20 m or more at once and stay."""
    S = along(P, 2); J, Y = jumps(S); n, m = S.shape; use = J - np.stack([np.nanmedian(J[k % 12::12], 0) for k in range(n)]); hits = []
    for j in range(m):
        v = np.where((J[:, j] >= least) & (use[:, j] >= .8 * least) & (np.nan_to_num(Y[:, j], nan=-9) >= .8 * least) & (np.arange(n) < n - 11), J[:, j] + use[:, j], -np.inf)
        while np.isfinite(v).any(): k = int(np.argmax(v)); hits.append((j, k, float(Y[k, j]))); v[max(k - 9, 0):k + 10] = -np.inf
    G = []
    for j, k, g in sorted(hits):
        for e in G:
            if j - e[-1][0] <= 3 and abs(k - np.median([q[1] for q in e[-5:]])) <= 3: e.append((j, k, g)); break
        else: G.append([(j, k, g)])
    return [e for e in G if len({q[0] for q in e}) >= 6]


def rate(y, a):
    """Metres a year from month a on, and its range (two standard errors)."""
    k = np.arange(len(y)); m = np.isfinite(y) & (k >= a)
    if m.sum() < 16 or k[m][-1] - k[m][0] < 24: return np.nan, np.nan
    t = k[m] / 12.; A = np.c_[np.ones(m.sum()), t - t.mean(), np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)]; w = np.ones(m.sum())
    for _ in range(10): c = np.linalg.lstsq(A * w[:, None], y[m] * w, rcond=None)[0]; e = y[m] - A @ c; s = 1.4826 * np.median(np.abs(e)) + 1e-6; w = np.sqrt(1 / np.maximum(np.abs(e) / (1.345 * s), 1))
    r1 = np.clip(np.corrcoef(e[1:], e[:-1])[0, 1], 0, .9); se = np.sqrt((w ** 2 * e ** 2).sum() / max((w ** 2).sum() - 4, 1) * np.linalg.inv((A * (w ** 2)[:, None]).T @ A)[1, 1] * (1 + r1) / (1 - r1)); return float(c[1]), float(2 * se)


def now(d, r="", window=36, tau=12.0):
    """The edge of today on every line, as beachnow.edge takes it: the live state (twin.py); where that is missing the last five weeks, the newer the heavier, no pass more than 30 m from the
    middle of the last ten weeks."""
    try:
        from . import twin
        q = twin.live(r, lambda *a: None)["x"][-1]
        if len(q) == len(d["transects"]) and np.isfinite(q).mean() > .95: return q
    except Exception: pass                                           # noqa: BLE001
    T = np.array([dt.datetime.fromisoformat(q.replace("Z", "+00:00")).timestamp() / 86400 for q in d["dates"]]); X = np.array([[np.nan if v is None else v for v in r] for r in d["x"]], float); t = T.max(); mid = np.nanmedian(X[T >= t - 75], 0); m = T >= t - window; l = np.clip(X[m], mid - 30, mid + 30); w = np.exp(-(t - T[m]) / tau)[:, None] * np.isfinite(l); return np.where(w.sum(0) > .25, np.nansum(np.nan_to_num(l) * w, 0) / np.maximum(w.sum(0), 1e-6), mid)


def streets(ks, B, log=print):
    """For beach.json: ten years of the edge at every street against today's, pumped sand, rate, usual for the season. Feet unless it says metres."""
    warnings.filterwarnings("ignore", "All-NaN|Mean of empty"); D = {}
    for r in REC:
        P, _, d = record(r); S = along(P, 2); D[r] = dict(S=S, now=along(now(d, r)[None], 2)[0], pu=pumped(P, np.array([t["c"][1] for t in d["transects"]])), c=np.array([t["c"] for t in d["transects"]]))
    n = max(len(q["S"]) for q in D.values()); V = np.full((len(ks), n), -128, np.int8); out = dict(pump=[], left=[], rate=[], err=[], usual=[], low=[], rank=[]); last = n - 1; cal = last % 12
    for i, k in enumerate(ks):
        lo, la = B[k]["s"]; best = min(((np.hypot((q["c"][:, 0] - lo) * np.cos(np.radians(la)), q["c"][:, 1] - la) * 111320).min(), r) for r, q in D.items()); q = D[best[1]]; j = int(np.argmin(np.hypot((q["c"][:, 0] - lo) * np.cos(np.radians(la)), q["c"][:, 1] - la))); y = np.full(n, np.nan); y[:len(q["S"])] = q["S"][:, j]; z = q["now"][j]
        if best[0] > 250 or not np.isfinite(z) or np.isfinite(y).sum() < 24: [out[c].append(None if c != "pump" else []) for c in out]; continue
        v = y - z; m = np.isfinite(v); V[i, m] = np.clip(np.round(v[m]), -127, 127); pu = q["pu"][j]; a = pu[-1][0] if pu else 0; out["pump"].append([[int(p), int(round(g * 3.28084)), i_] for p, g, i_ in pu]); rt, e = rate(y[:last], a + 4 if pu else 0)
        out["rate"].append(None if not np.isfinite(rt) else int(round(rt * 3.28084))); out["err"].append(None if not np.isfinite(rt) else int(round(np.hypot(e * 3.28084, SYS))))
        # (only where the jump was 15 m or more: today's edge is good to about 6 m)
        # what is left of the last job: today against the same season of the year before it, as a share of the jump (the four months with the new sand against that same year)
        lf = None
        if pu:
            be = [u for u in range(max(a - 14, 0), a - 1) if m[u]]; sb = [u for u in be if min((u - cal) % 12, (cal - u) % 12) <= 1]; af = [u for u in range(a, min(a + 4, n)) if m[u]]; sa = [u for u in be if min(min((u - c) % 12, (c - u) % 12) for c in af) <= 1] if af else []
            if len(sb) >= 2 and len(sa) >= 2 and len(af) >= 2 and np.median(v[af]) - np.median(v[sa]) >= 15: lf = int(round(100 * float(np.clip(-np.median(v[sb]) / (np.median(v[af]) - np.median(v[sa])), 0, 1.5))))
        out["left"].append(lf)
        # the same time of all other years, a month either side
        s = [u for u in range(n - 11) if min((u - cal) % 12, (cal - u) % 12) <= 1 and m[u]]; out["usual"].append(None if len(s) < 4 else int(round(-float(np.median(v[s])) * 3.28084)))
        old = np.arange(n) < n - 4; f = m & old; out["rank"].append(int(round(100 * float((v[f] < 0).mean())))); h = np.flatnonzero(f & (v <= 0)); out["low"].append(-1 if not len(h) else int(h[-1]))
    R = np.array([np.nan if v is None else v for v in out["rank"]], float); LF = np.array([v for v in out["left"] if v is not None], float); Q = np.array([np.nan if v is None else v for v in out["rate"]], float); E = np.array([np.nan if v is None else v for v in out["err"]], float)
    log(f"ten years: {n} months, {int(np.isfinite(R).sum())} streets; narrower than in any month since 2017 {int((R == 0).sum())}, in their narrowest tenth {int((R < 10).sum())}; losing beyond doubt {int((Q + E < 0).sum())}, growing {int((Q - E > 0).sum())}; sand pumped on {sum(bool(q) for q in out['pump'])}, left of the last job p10/50/90 {np.percentile(LF, (10, 50, 90)).round().tolist() if len(LF) else None} %"); return dict(t0=f"{Y0}-01", n=n, v=V, jobs=[list(q[4:]) for q in JOBS], **out)


if __name__ == "__main__":
    import sys
    make() if "make" in sys.argv[1:] else None
