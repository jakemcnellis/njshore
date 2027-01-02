"""How far to trust the wind forecast for the shore: how much the 31 runs of NOAA's GEFS part, turned into a chance that has been tested.

NCEP runs its global model 31 times from slightly different starts, four times a day. Where the runs stay together the forecast tends to come true, where
they part it often does not. Every second 00Z forecast from March 2021 to August 2025 was held against the wind measured at four places (calibrate()):
Sandy Hook, JFK, Atlantic City airport and Cape May airport. From the spread, the hours ahead and the hour of the day that gives the chance that the
forecast misses by more than 8 mph, speed and direction taken together. The wind shown is the GFS, whose misses were counted.

The page shows the early afternoon (18Z, 1 PM in winter), when misses are most common. Learnt on 2021 to 2023 alone and tried on the 302 forecasts after
that, its afternoons called steady (15 % or less) missed 14 % of the time where it said 13, the fair ones 26 % where it said 23, the shaky ones (over 30 %)
47 % where it said 43; over all hours 7, 25 and 45 % where it said 6, 22 and 42. On 120 morning runs (12Z), which it never learns from, 9, 25 and 44 % in
the afternoon where it said 12, 22 and 42. Much of that is how far ahead the day is. At the same hour and as many days ahead, the third of the forecasts
whose runs parted most still missed about twice as often as the third whose runs stayed closest (45 and 23 %). It says how often a forecast like this one
misses, not which way. Experimental.

  python -m mab_data.trust               data/trust.json from the newest run
  python -m mab_data.trust --calibrate   learn the chances again (reads some 30,000 pieces of old forecasts, about 2 GB, 15 minutes)
Sources: NOAA/NCEP GEFS and GFS on AWS Open Data; wind readings from NOAA's Integrated Surface Database, also on AWS (open data; NOAA asks to be named).
"""
from __future__ import annotations

import datetime as dt
import io
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PATHS
from .net import get, grib_idx

STATIC = Path(__file__).with_name("static_trust.json"); MPH = 2.23694; MISS = 8.0; LEADS = tuple(range(6, 121, 6)); LEVEL = "10 m above ground"; CUT = (.15, .30)      # chances up to 15 %: steady, up to 30 %: fair, above: shaky
BOX = (38, 42, -76, -71); SHORE = ((40., -74.), (39., -74.), (39., -75.))                       # where the runs are compared; the three GFS points the wind shown is the mean of
# Places with a steady record. Left out: Tuckerton, whose readings change their character at the end of 2023, and Brandywine Shoal, silent for most of 2023.
STATIONS = {"99728999999": ("Sandy Hook", 40.467, -74.009), "74486094789": ("JFK airport", 40.639, -73.764), "72407093730": ("Atlantic City airport", 39.452, -74.567), "74596603726": ("Cape May airport", 39.008, -74.908)}
gefs = lambda r, l: f"https://noaa-gefs-pds.s3.amazonaws.com/gefs.{r:%Y%m%d}/{r:%H}/atmos/pgrb2ap5/gespr.t{r:%H}z.pgrb2a.0p50.f{l:03d}"
gfs = lambda r, l: f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{r:%Y%m%d}/{r:%H}/atmos/gfs.t{r:%H}z.pgrb2.1p00.f{l:03d}"


def wind(url):
    """u and v at 10 m from a global file, m/s; row 0 is 90 N, column 0 is 0 E. None when the file is not there."""
    import eccodes as ec
    ix = grib_idx(url)
    if ix is None: return None
    out = []
    for v in ("UGRD", "VGRD"):
        q = next(r for r in ix if r["var"] == v and r["lev"] == LEVEL); h = ec.codes_new_from_message(get(url, 60, headers={"Range": f"bytes={q['off']}-{q['end']}"}).content)
        out.append(ec.codes_get_values(h).reshape(ec.codes_get(h, "Nj"), ec.codes_get(h, "Ni"))); ec.codes_release(h)
    return np.array(out)


def spread(r, l):
    """How far the runs part over the shore's waters, mph (both wind directions together, root mean square over the box)."""
    a = wind(gefs(r, l))
    if a is None: return np.nan
    la = np.arange(BOX[1], BOX[0] - 1, -1); i = ((90 - la) * 2).astype(int); j = ((360 + np.arange(BOX[2], BOX[3] + 1)) * 2).astype(int); w = np.cos(np.radians(la))[:, None] * np.ones(len(j)); return float(np.sqrt(((a[:, i][:, :, j] ** 2).sum(0) * w).sum() / w.sum())) * MPH


def at(a, la, lo):
    """A 1-degree field at a place, straight between its four neighbours."""
    y, x = 90 - la, (360 + lo) % 360; j, i = int(y), int(x); f, g = y - j, x - i; return (1 - f) * ((1 - g) * a[..., j, i] + g * a[..., j, i + 1]) + f * ((1 - g) * a[..., j + 1, i] + g * a[..., j + 1, i + 1])


def terms(spr, lead, hour):
    """What the chance is worked out from: spread, hours ahead, and the hour of the day (UTC) the forecast is for, which also sets how much the spread counts."""
    s, l, h = (np.atleast_1d(np.asarray(v, float)) for v in (spr, lead, hour)); z, d = np.log(s / 5), l / 24 - 2.5; return np.c_[np.ones(len(s)), z, d, z * d, h == 6, h == 12, h == 18, z * (h == 6), z * (h == 12), z * (h == 18)]


chance = lambda b, *a: 1 / (1 + np.exp(-terms(*a) @ np.asarray(b)))


def newest(now=None):
    now = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None); r = now.replace(minute=0, second=0, microsecond=0) - dt.timedelta(hours=now.hour % 6)
    for _ in range(7):
        if grib_idx(gefs(r, LEADS[-1])) and grib_idx(gfs(r, LEADS[-1])): return r
        r -= dt.timedelta(hours=6)
    raise RuntimeError("no GEFS run found")


def build(log=print):
    C = json.loads(STATIC.read_text()); r = newest()
    with ThreadPoolExecutor(8) as ex: S = np.array(list(ex.map(lambda l: spread(r, l), LEADS))); W = list(ex.map(lambda l: wind(gfs(r, l)), LEADS))
    if not np.isfinite(S).all() or any(w is None for w in W): raise RuntimeError(f"run {r:%d %HZ} is not complete")
    T = [r + dt.timedelta(hours=l) for l in LEADS]; p = chance(C["b"], S, LEADS, [t.hour for t in T]); u, v = np.array([np.mean([at(w, *q) for q in SHORE], axis=0) for w in W]).T * MPH
    d = dict(meta=dict(built=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), run=r.strftime("%Y-%m-%dT%H:%MZ"), members=31, miss=MISS, cut=[int(100 * c) for c in CUT], runs=C["runs"], since=C["since"], until=C["until"], places=[q[0] for q in STATIONS.values()], test=C["test"]),
             t=[int(t.replace(tzinfo=dt.timezone.utc).timestamp()) for t in T], p=[int(round(100 * x)) for x in p], spr=[round(float(x), 1) for x in S], v=[int(round(x)) for x in np.hypot(u, v)], dir=[int(round(x)) % 360 for x in np.degrees(np.arctan2(-u, -v)) % 360])
    f = PATHS.web_data / "trust.json"; f.write_text(json.dumps(d, separators=(",", ":"))); k = int(np.argmax(p)); log(f"trust.json {f.stat().st_size / 1e3:.1f} KB, run {r:%d %HZ}: chance of a miss over {MISS:.0f} mph {100 * p.min():.0f} to {100 * p.max():.0f} %, highest {T[k]:%a %d %HZ}"); return d


# ---------- learning the chances ----------
def _old(log, until="2025-08-25"):
    """Spread and GFS wind at the places for every second 00Z run since the GFS of March 2021, kept in cache/trust/old.npz."""
    f = PATHS.cache / "trust" / "old.npz"; f.parent.mkdir(parents=True, exist_ok=True); R = pd.date_range("2021-03-23", until, freq="2D"); P = list(STATIONS.values()); S = np.full((len(R), len(LEADS)), np.nan); W = np.full((len(R), len(LEADS), len(P), 2), np.nan)
    if f.exists(): z = np.load(f); n = min(len(R), len(z["S"])); S[:n], W[:n] = z["S"][:n], z["W"][:n]
    todo = [(i, j) for i in range(len(R)) for j in range(len(LEADS)) if not np.isfinite(S[i, j]) or not np.isfinite(W[i, j]).all()]

    def one(q):
        i, j = q
        try: a = wind(gfs(R[i], LEADS[j])); return spread(R[i], LEADS[j]), None if a is None else np.array([at(a, p[1], p[2]) for p in P])
        except Exception: return np.nan, None                      # noqa: BLE001 - a gap in the archive is left out
    with ThreadPoolExecutor(24) as ex:
        for n, ((i, j), (s, w)) in enumerate(zip(todo, ex.map(one, todo))):
            S[i, j] = s; W[i, j] = np.nan if w is None else w
            if n % 2000 == 1999: log(n + 1, "of", len(todo), "old forecasts"); np.savez(f, S=S, W=W)
    np.savez(f, S=S, W=W); return R, S, W


def _seen(years):
    """Measured wind at the places by the hour, m/s, as u and v (readings that failed the archive's own checks left out)."""
    out = {}
    for k in STATIONS:
        D = []
        for y in years:
            q = get(f"https://noaa-global-hourly-pds.s3.amazonaws.com/{y}/{k}.csv", 120)
            if q is not None: D.append(pd.read_csv(io.BytesIO(q.content), usecols=["DATE", "WND"], dtype=str))
        D = pd.concat(D); w = D.WND.str.split(",", expand=True); a, v = w[0].astype(float), w[3].astype(float) / 10; ok = ((v < 60) & ((a <= 360) | (w[2] == "C")) & w[4].isin(list("01459"))).values; a = np.radians(a.where(a <= 360, 0)); t = pd.to_datetime(D.DATE).dt.round("1h")
        out[k] = pd.DataFrame(dict(u=(-v * np.sin(a)).values[ok], v=(-v * np.cos(a)).values[ok]), index=t[ok].values).groupby(level=0).mean()
    return out


def _fit(X, y, n=40):
    """Logistic regression by Newton's steps, a touch of ridge."""
    b = np.zeros(X.shape[1])
    for _ in range(n): p = 1 / (1 + np.exp(-X @ b)); b = b + np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + 1e-3 * np.eye(len(b)), X.T @ (y - p) - 1e-3 * b)
    return b


def misses(R, W, O, learn):
    """Miss at each run and hour ahead, mph: root mean square over the places, after a straight line for each place and hour ahead (learnt on the runs in `learn`) has taken off what shelter and height do."""
    E = np.full((len(R), len(LEADS), len(STATIONS)), np.nan)
    for s, k in enumerate(STATIONS):
        for j, l in enumerate(LEADS):
            o = O[k].reindex(R + pd.Timedelta(hours=l)).values; f = W[:, j, s]; g = np.isfinite(o).all(1) & np.isfinite(f).all(1); q = np.zeros((len(R), 2))
            for c in (0, 1): m = np.polyfit(f[g & learn, c], o[g & learn, c], 1); q[:, c] = o[:, c] - np.polyval(m, f[:, c])
            E[g, j, s] = np.hypot(*q[g].T) * MPH
    return np.where(np.isfinite(E).sum(2) >= 3, np.sqrt(np.nanmean(np.where(np.isfinite(E), E, np.nan) ** 2, axis=2)), np.nan)


def calibrate(log=print):
    import warnings; warnings.simplefilter("ignore", RuntimeWarning)
    R, S, W = _old(log); O = _seen(range(R[0].year, R[-1].year + 1)); L = np.tile(LEADS, (len(R), 1)); H = np.array([[(r + pd.Timedelta(hours=l)).hour for l in LEADS] for r in R]); early = np.asarray(R < "2024-01-01")

    def table(M, on): g = np.isfinite(M) & np.isfinite(S) & on[:, None]; return S[g], L[g], H[g], (M[g] > MISS).astype(float)
    plain = lambda *a: np.delete(terms(*a), [1, 3, 7, 8, 9], axis=1)                                                                                          # without the spread: how far ahead and what hour, nothing else
    M = misses(R, W, O, early); s, l, h, y = table(M, early); b = _fit(terms(s, l, h), y); base = _fit(plain(s, l, h), y)                                       # learnt on 2021 to 2023 ...
    s, l, h, y = table(M, ~early); p = chance(b, s, l, h); q = 1 / (1 + np.exp(-plain(s, l, h) @ base)); k = np.digitize(p, CUT)                                # ... and tried on the forecasts since

    def did(g): return dict(said=[int(round(100 * p[g & (k == c)].mean())) for c in range(3)], was=[int(round(100 * y[g & (k == c)].mean())) for c in range(3)], share=[int(round(100 * (k[g] == c).mean())) for c in range(3)], better=int(round(100 * (1 - ((p - y)[g] ** 2).mean() / ((q - y)[g] ** 2).mean()))))
    test = dict(fit="00Z runs of March 2021 to December 2023", on="00Z runs of January 2024 to August 2025", through=2023, runs=int((~early).sum()), hour=18, **did(h == 18), all=did(h >= 0)); log("test:", test)        # the page shows 18Z, 1 PM in winter
    for d in range(1, 6): g = (l > 24 * (d - 1)) & (l <= 24 * d); log(f"  day {d}: said {100 * p[g].mean():.0f} %, was {100 * y[g].mean():.0f} %; steady {100 * y[g & (k == 0)].mean():.0f}, fair {100 * y[g & (k == 1)].mean():.0f}, shaky {100 * y[g & (k == 2)].mean():.0f}")
    M = misses(R, W, O, np.ones(len(R), bool)); s, l, h, y = table(M, np.ones(len(R), bool)); b = _fit(terms(s, l, h), y)                                       # the one in use knows all of them
    STATIC.write_text(json.dumps(dict(b=[round(float(x), 4) for x in b], runs=int(np.isfinite(M).any(1).sum()), since=f"{R[0]:%Y-%m-%d}", until=f"{R[-1]:%Y-%m-%d}", test=test))); return b, test


if __name__ == "__main__":
    lg = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
    calibrate(lg) if "--calibrate" in sys.argv else build(lg)
