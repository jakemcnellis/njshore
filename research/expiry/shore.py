"""How many days a GFS map holds at the Jersey Shore, by season: the day its miss is half of its ceiling.

The ceiling is the miss of a map from a random day of the same season. Both are squared, and the season's usual value is taken off first at every place
and lead. Runs: 00 UTC of every second day since March 2021 (December 2026 is in winter). Wind: 10 m, both directions together, at Sandy Hook, JFK,
Atlantic City and Cape May airports, 1 to 10 days ahead at 7 PM EST; the readings end in August 2025. Rain: the amount from 1 AM to 1 AM EST, cube root so
that a few downpours do not decide, at the gauges of Atlantic City and JFK airports. Ranges: 1,000 draws of whole runs.

  python shore.py        writes dates.csv. Reads about 20,000 small pieces of old forecasts; 5 to 10 minutes.
"""
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parents[1] / "pipeline")]
os.environ.setdefault("MAB_DATA", str(HERE / ".work"))
from mab_data import trust  # noqa: E402  the site's own reader of the airports' records
from noaa import get, gfs, grab, hours, pmap, total  # noqa: E402

CUT = pd.Timestamp("2024-05-01")           # the first seasons end here; the dates are measured again on what came after
every2 = lambda a, b: list(pd.date_range(a, b, freq="2D"))
RUNS = dict(winter=[d for y in range(2021, 2026) for d in every2(f"{y}-12-01", f"{y + 1}-02-28")] + every2("2026-12-01", "2026-12-21"), spring=[d for y in range(2021, 2027) for d in every2("2021-03-23" if y == 2021 else f"{y}-03-01", f"{y}-05-30")],
            summer=[d for y in range(2021, 2027) for d in every2(f"{y}-06-01", f"{y}-08-30")], fall=[d for y in range(2021, 2027) for d in every2(f"{y}-09-01", f"{y}-11-29")])
DAYS = np.arange(24, 241, 24); RAIN = [6 + 24 * k for k in range(11)]; MID = 18 + 24 * np.arange(10)          # MID: the middle of the local day, hours after the start
GAUGES = {"USW00093730": ("Atlantic City airport", 39.4519, -74.5669), "USW00094789": ("JFK airport", 40.6392, -73.7639)}
R, C = slice(47, 55), slice(282, 291)       # 43..36 N, 78..70 W out of the 1-degree map


def at(f, la, lo):
    """The value of the 1-degree maps at a place, straight lines between the four points round it."""
    y, x = 43 - la, lo + 78; j, i = int(y), int(x); u, w = y - j, x - i; return (1 - u) * ((1 - w) * f[..., j, i] + w * f[..., j, i + 1]) + u * ((1 - w) * f[..., j + 1, i] + w * f[..., j + 1, i + 1])


def wind(p): q = grab(gfs(*p), [":UGRD:10 m above ground:", ":VGRD:10 m above ground:"]); return np.full((2, 8, 9), np.nan) if q is None else np.array([x[R, C] for x in q])
def rain(p): q = grab(gfs(*p), [total(p[1])]); return np.full((8, 9), np.nan) if q is None else q[0][R, C]


def gauge(i):
    d = pd.read_csv(io.BytesIO(get(f"https://noaa-ghcn-pds.s3.amazonaws.com/csv/by_station/{i}.csv")), dtype=str, low_memory=False); d = d[(d.ELEMENT == "PRCP") & (d.DATE >= "20210301") & d.Q_FLAG.isna()]
    s = pd.Series(d.DATA_VALUE.astype(float).values / 10, index=pd.to_datetime(d.DATE)); return s[~s.index.duplicated()]


def parts(f, o):
    """[run, day, (miss, map, truth)] squared, summed over places and directions, the usual value of each lead taken off; f and o [run, day, ...]"""
    g = np.isfinite(f) & np.isfinite(o); f, o = np.where(g, f, np.nan), np.where(g, o, np.nan); f, o = f - np.nanmean(f, 0), o - np.nanmean(o, 0); ax = tuple(range(2, f.ndim)); P = np.stack([np.nansum(x ** 2, ax) for x in (f - o, f, o)], -1); P[~g.any(ax)] = np.nan; return P


def share(P): m = np.nanmean(P, 0); return m[:, 0] / (m[:, 1] + m[:, 2])


def half(e, L):
    """First hour at which the miss reaches half of its ceiling; nothing missed at hour 0, straight lines between."""
    L, e = np.r_[0, L], np.r_[0, e]
    for i in range(1, len(L)):
        if e[i] >= .5: return L[i - 1] + (.5 - e[i - 1]) * (L[i] - L[i - 1]) / (e[i] - e[i - 1])
    return np.inf


if __name__ == "__main__":
    O = trust._seen(range(2021, 2026)); G = {i: gauge(i) for i in GAUGES}; out = []
    for s, T in RUNS.items():
        W = np.array(pmap(wind, [(t, int(l)) for t in T for l in DAYS], 28)).reshape(len(T), 10, 2, 8, 9); A = np.array(pmap(rain, [(t, l) for t in T for l in RAIN], 28)).reshape(len(T), 11, 8, 9)
        f = np.stack([at(W, la, lo) for _, la, lo in trust.STATIONS.values()], -1); o = np.array([[np.stack([O[k].loc[t + hours(l)].values if t + hours(l) in O[k].index else (np.nan, np.nan) for k in trust.STATIONS], -1) for l in DAYS] for t in T])
        both = np.isfinite(f).all(2, keepdims=True) & np.isfinite(o).all(2, keepdims=True); w = parts(np.where(both, f, np.nan), np.where(both, o, np.nan))
        D = np.maximum(np.diff(A, axis=1), 0); r = parts(np.cbrt(np.stack([at(D, la, lo) for _, la, lo in GAUGES.values()], -1)), np.cbrt(np.array([[[G[i].get(t + pd.Timedelta(days=d), np.nan) for i in GAUGES] for d in range(10)] for t in T])))
        first = np.array([t < CUT for t in T])
        for name, P, L in (("wind", w, DAYS), ("rain", r, MID)):
            z = np.random.default_rng(0); q = np.quantile([half(share(P[z.integers(0, len(P), len(P))]), L) / 24 for _ in range(1000)], [.025, .975])
            out.append(dict(map=name, season=s, days=half(share(P), L) / 24, low=q[0], high=q[1], first_seasons=half(share(P[first]), L) / 24, later=half(share(P[~first]), L) / 24, runs=int(np.isfinite(P[:, 0, 0]).sum()), **{f"d{k + 1}": x for k, x in enumerate(share(P))})); print({k: round(v, 2) if isinstance(v, float) else v for k, v in out[-1].items()}, flush=True)
    pd.DataFrame(out).sort_values(["map", "season"]).round(2).to_csv(HERE / "dates.csv", index=False)
