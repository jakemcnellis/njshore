"""How far ahead the GFS has a nor'easter: every coastal low of November to March since 2021, 1 to 10 days ahead, judged by the GFS's own analysis.

A storm is a low of 1000 hPa or less between 36 and 43 N and 76 and 66 W. Maps (00 and 12 UTC) up to 24 hours apart are one storm, taken at its deepest. It counts as
shown when the map for that hour has a low of 1005 hPa or less within 200 miles. The other way round: a low of 1000 hPa or less that a map shows in the
box counts as come when the analysis has one of 1005 or less within 300 miles at that hour; some storms are counted in many maps.

  python storms.py        writes storms.csv. Reads the first field of some 20,000 forecasts; about 5 minutes.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter

from noaa import decode, get, gfs, hours, pmap

LA, LO = 55 - np.arange(31.), -100 + np.arange(61.); DAYS = np.arange(0, 241, 24)
V = [v for y in range(2021, 2027) for v in pd.date_range(f"{y}-11-01", min(pd.Timestamp(f"{y + 1}-03-31 12:00"), pd.Timestamp("2027-01-01 12:00")), freq="12h")]


def pressure(p):
    """Sea-level pressure, hPa: the first field of a GFS file."""
    u = gfs(*p); b = get(u, 0, 119999)
    if b is None: return np.full((31, 61), np.nan)
    n = int.from_bytes(b[8:16], "big"); b = b if n <= len(b) else b + get(u, len(b), n - 1); return decode(b[:n])[0][35:66, 260:321] / 100


def miles(a1, o1, a2, o2): a1, o1, a2, o2 = map(np.radians, (a1, o1, a2, o2)); return 3958.8 * 2 * np.arcsin(np.sqrt(np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2))


def lows(x, top):
    """Places and depths of the lows: the lowest point for 2 degrees all round, no more than top hPa, not at the map's edge."""
    c = (x == minimum_filter(x, size=5)) & (x <= top); c[:2] = c[-2:] = False; c[:, :2] = c[:, -2:] = False; j, i = np.nonzero(c); return LA[j], LO[i], x[j, i]


box = lambda a, o: (a >= 36) & (a <= 43) & (o >= -76) & (o <= -66)
near = lambda a, o, q, r: bool(len(q[0]) and (miles(a, o, q[0], q[1]) <= r).any())


def under(y, x=np.arange(11.)):
    """First day on which a falling share goes under one half."""
    for i in range(1, len(x)):
        if y[i] < .5: return x[i - 1] + (y[i - 1] - .5) / (y[i - 1] - y[i]) * (x[i] - x[i - 1])
    return np.inf


if __name__ == "__main__":
    M = np.array(pmap(pressure, [(v - hours(l), int(l)) for v in V for l in DAYS], 32)).reshape(len(V), 11, 31, 61); E = []
    for k in range(len(V)):
        a, o, p = lows(M[k, 0], 1000.); b = box(a, o)
        if b.any(): q = np.argmin(np.where(b, p, 9e9)); e = (k, a[q], o[q], p[q]); E[-1].append(e) if E and V[k] - V[E[-1][-1][0]] <= hours(24) else E.append([e])
    St = [min(s, key=lambda e: e[3]) for s in E]; r = np.random.default_rng(3)
    c = np.array([[near(s[1], s[2], lows(M[s[0], j], 1005.), 200) for j in range(11)] for s in St], float); B = [under(c[r.integers(0, len(c), len(c))].mean(0)) for _ in range(2000)]
    print(len(St), "storms; shown within 200 miles, by day ahead", (100 * c.mean(0)).round(0), "| under half after %.1f days (%.1f to %.1f)" % (under(c.mean(0)), *np.quantile(B, [.025, .975])))
    AN = [lows(M[k, 0], 1005.) for k in range(len(V))]; week = np.array([(v - V[0]).days // 7 for v in V]); H = []
    for j in range(11): H.append(np.array([(week[k], near(x, y, AN[k], 300)) for k in range(len(V)) for a, o, _ in [lows(M[k, j], 1000.)] for x, y in zip(a[box(a, o)], o[box(a, o)])], float))
    rate = lambda w: np.array([(w[h[:, 0].astype(int)] * h[:, 1]).sum() / max(w[h[:, 0].astype(int)].sum(), 1e-9) for h in H]); one = np.ones(week.max() + 1); u = np.unique(week); B = [under(rate(np.bincount(r.choice(u, len(u)), minlength=len(one)).astype(float))) for _ in range(1000)]      # whole weeks are drawn
    print("of the lows shown off Jersey, came, by day ahead", (100 * rate(one)).round(0), "| under half after %.1f days (%.1f to %.1f)" % (under(rate(one)), *np.quantile(B, [.025, .975])))
    pd.DataFrame(dict(day=range(11), storms=len(St), shown_within_200_miles=c.mean(0).round(3), lows_shown=[len(h) for h in H], came_within_300_miles=rate(one).round(3))).to_csv(Path(__file__).with_name("storms.csv"), index=False)
