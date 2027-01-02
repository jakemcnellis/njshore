"""Chances of rain out of one run of the storm model (HRRR): the share of its map round a spot that has the rain, as far round as its detail is past its date.

1. Size. Maps of 6-hour rain from Nebraska to New Jersey, cube root of the amount, are taken apart into cosine patterns. At every hour ahead there is a
   size under which the forecast's patterns miss by more than half of their ceiling against radar and gauges (MRMS). Learnt on winter and summer before June 2024.
2. Chance. On the grid of the Models tab (0.04 degrees), yes or no for 0.1 inch in 6 hours, blurred by a round blur as wide as that size. The blur is the one in
   the page: three running means each way, edges mirrored. Widths of a quarter, a half and three quarters of the size did worse on the seasons before June 2024.
3. Test. Every run since June 2024, 6 to 48 hours ahead, where a radar is within 180 km. The score is the Brier score, the squared gap between the chance
   and what happened (1 or 0), against the plain map read as yes or no and against saying the average every time.

Runs: 22 in every season, every fourth day, 00 and 12 UTC in turn; winter and fall since 2022, spring and summer since 2023.

  python chance.py --maps     reads the maps of 352 runs out of NOAA's archives into .work/ (7 GB read, 2 GB kept; about 15 minutes)
  python chance.py            the size, the chances and the test; writes chance.csv
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.fft import dctn
from scipy.ndimage import uniform_filter1d

from noaa import grab, hours, hrrr, pmap, radar, total

WORK = Path(__file__).resolve().parent / ".work"; LEAD = np.arange(6, 49, 6); CUT = pd.Timestamp("2024-06-01"); TENTH, INCH = 2.54, 25.4
YEARS = dict(winter=((2022, 2023, 2024, 2025), "12-01"), spring=((2023, 2024, 2025, 2026), "03-01"), summer=((2023, 2024, 2025, 2026), "06-01"), fall=((2022, 2023, 2024, 2025), "09-01"))
RUNS = {s: pd.DatetimeIndex([d + hours(12 * (i % 2)) for i, d in enumerate(d for y in ys for d in pd.date_range(f"{y}-{md}", periods=22, freq="4D"))]) for s, (ys, md) in YEARS.items()}

# ---- grids. The HRRR's own: 3 km, Lambert, true at 38.5 N, 97.5 W. WIDE is a box of it, Nebraska to New Jersey, 2,280 by 1,100 km
A, P1 = 6371229., np.radians(38.5); N = np.sin(P1); F0 = np.cos(P1) * np.tan(np.pi / 4 + P1 / 2) ** N / N; RH0 = A * F0 / np.tan(np.pi / 4 + P1 / 2) ** N
def xy(la, lo): rh = A * F0 / np.tan(np.pi / 4 + np.radians(la) / 2) ** N; th = N * np.radians(lo + 97.5); return rh * np.sin(th) / 1e3, (RH0 - rh * np.cos(th)) / 1e3
X0, Y0 = xy(21.138123, -122.719528); WIDE = slice(462, 829), slice(799, 1559); NY, NX = 367, 760
LA, LO = 43.5 - .04 * np.arange(226), -80.5 + .04 * np.arange(301); gy, gx = np.meshgrid(LA, LO, indexing="ij")          # the Models tab's grid
x, y = xy(gy, gx); ci, cj = (x - X0) / 3, (y - Y0) / 3; i0, j0 = np.floor(ci).astype(int), np.floor(cj).astype(int); wx, wy = (ci - i0).astype(np.float32), (cj - j0).astype(np.float32)
# weather radars of the area: a spot counts when one is within 180 km
SITES = np.array([(39.947, -74.411), (38.826, -75.440), (40.866, -72.864), (41.956, -71.137), (36.984, -77.007), (34.776, -76.876), (38.975, -77.478), (40.923, -78.004), (42.200, -75.985), (42.586, -74.064), (40.532, -80.218), (37.024, -80.274), (35.665, -78.490), (43.891, -70.256), (42.949, -78.737), (38.311, -81.723), (43.756, -75.680)])
SEEN = np.min([np.hypot((gy - a) * 111.2, (gx - b) * 111.2 * np.cos(np.radians(gy))) for a, b in SITES], 0) < 180; NJ = SEEN & (gy >= 38.9) & (gy <= 41) & (gx >= -75.6) & (gx <= -73.4)


def to_site(f): return (f[j0, i0] * (1 - wx) + f[j0, i0 + 1] * wx) * (1 - wy) + (f[j0 + 1, i0] * (1 - wx) + f[j0 + 1, i0 + 1] * wx) * wy
def radar_site(a): r, c = int(round((54.995 - 43.515) / .01)), int(round((-80.515 + 129.995) / .01)); z = a[r:r + 904, c:c + 1204].reshape(226, 4, 301, 4); g = z >= 0; n = g.sum((1, 3)); return np.where(n >= 8, np.where(g, z, 0).sum((1, 3)) / np.maximum(n, 1), np.nan)


def maps():
    """Forecast (F) and radar (R) rain of 6 hours for every run and hour ahead: on the site's grid, and for winter and summer on the wide one too."""
    la, lo = np.meshgrid(54.995 - .01 * np.arange(3500), -129.995 + .01 * np.arange(7000), indexing="ij"); x, y = xy(la, lo); i, j = np.rint((x - X0) / 3).astype(int) - WIDE[1].start, np.rint((y - Y0) / 3).astype(int) - WIDE[0].start
    m = (i >= 0) & (i < NX) & (j >= 0) & (j < NY); cell, here = (j[m] * NX + i[m]).astype(np.int32), np.flatnonzero(m.ravel()); del la, lo, x, y, i, j, m; WORK.mkdir(exist_ok=True); t0 = time.time()
    def radar_wide(a): v = a.ravel()[here]; g = v >= 0; n = np.bincount(cell, g, NX * NY); return np.where(n >= 3, np.bincount(cell, np.where(g, v, 0), NX * NY) / np.maximum(n, 1), 0).reshape(NY, NX)
    for s, T in RUNS.items():
        big = s in ("winter", "summer"); new = lambda k, *d: np.lib.format.open_memmap(WORK / f"{k}_{s}.npy", "w+", np.float16, (len(T), 8, *d)); F, R = new("F", 226, 301), new("R", 226, 301); FW, RW = (new("FW", NY, NX), new("RW", NY, NX)) if big else (None, None)

        def run(k):
            q = [grab(hrrr(T[k], int(l)), [total(int(l))]) for l in LEAD]
            for n in range(8):
                a, b = q[n], q[n - 1] if n else [0.]; ok = a is not None and b is not None; d = np.maximum(a[0] - b[0], 0) if ok else None; F[k, n] = np.nan if not ok else np.maximum(to_site(a[0]) - (to_site(b[0]) if n else 0), 0)
                if big: FW[k, n] = np.nan if not ok else d[WIDE]

        def fell(p):
            k, n = p; a = radar(T[k] + hours(LEAD[n])); R[k, n] = np.nan if a is None else radar_site(a)
            if big: RW[k, n] = np.nan if a is None else radar_wide(a)
        pmap(run, range(len(T)), 10); pmap(fell, [(k, n) for k in range(len(T)) for n in range(8)], 5); print(s, "forecasts", int(np.isfinite(F[:, :, 100, 100]).sum()), "radar", int(np.isfinite(R[:, :, 100, 150]).sum()), "of", len(T) * 8, round(time.time() - t0), "s", flush=True)


def law():
    """a and b of: size past its date, km = a x hours ahead ^ b"""
    E = np.array([20, 40, 80, 160, 320, 640, 1280, 2560.]); k = np.hypot(*np.meshgrid(np.arange(NX) / (2 * NX * 3.), np.arange(NY) / (2 * NY * 3.))); band = np.digitize(1 / np.maximum(k, 1e-12), E) - 1; mid = np.log2(np.sqrt(E[:-1] * E[1:])); out = []
    for s in ("winter", "summer"):
        F, R, T = np.load(WORK / f"FW_{s}.npy", mmap_mode="r"), np.load(WORK / f"RW_{s}.npy", mmap_mode="r"), RUNS[s]; size = []
        for n in range(8):
            f, r = (np.cbrt(np.maximum(q[:, n].astype(np.float32), 0)) for q in (F, R)); ok = np.isfinite(f).all((1, 2)) & np.isfinite(r).all((1, 2)); P = np.zeros((3, 7))
            for h in (0, 12):                                                                                       # the usual pattern of the hour, of all the season's runs, is taken off
                g = ok & (T.hour == h); a, b = f[g] - f[g].mean(0), r[g] - r[g].mean(0); first = T[g] < CUT
                for q, z in enumerate((a - b, a, b)): c = (dctn(z[first], norm="ortho", axes=(1, 2)) ** 2).sum(0); P[q] += [c[band == w].sum() for w in range(7)]
            e = P[0] / (P[1] + P[2]); w = [i for i in range(6) if e[i] >= .5 > e[i + 1]][-1]; size.append(2 ** (mid[w] + (e[w] - .5) / (e[w] - e[w + 1]) * (mid[w + 1] - mid[w])))
        b, a = np.polyfit(np.log(LEAD), np.log(size), 1); out.append((a, b)); print(s, "half wrong under, km, by hours ahead", dict(zip(LEAD.tolist(), np.round(size).astype(int).tolist())))
    a, b = np.mean(out, 0); return np.exp(a), b


def blur(c, km):
    half = lambda q: int(round((np.sqrt(4 * q * q + 1) - 1) / 2)); sg = .18739 * km; ry, rx = half(sg / 4.448), half(sg / (4.448 * np.cos(np.radians(39)))); c = c.astype(np.float32)
    for _ in range(3): c = uniform_filter1d(c, 2 * rx + 1, axis=1, mode="reflect")
    for _ in range(3): c = uniform_filter1d(c, 2 * ry + 1, axis=0, mode="reflect")
    return np.clip(c, 0, 1)


def test(s, top, later, ab, width=1., cut=1.):
    """Every run of a season: [run, hour, (score of the chance, score of the plain map, share that had the rain)], and in steps of 5 points how much of the map was said what, and what came, for all of it and for New Jersey and its waters"""
    F, R, T = np.load(WORK / f"F_{s}.npy", mmap_mode="r"), np.load(WORK / f"R_{s}.npy", mmap_mode="r"), RUNS[s]; I = np.flatnonzero((T >= CUT) == later); Z = np.full((len(I), 8, 3), np.nan); C = np.zeros((2, 21, 3))
    for q, i in enumerate(I):
        for n, l in enumerate(LEAD):
            f, r = F[i, n].astype(np.float32), R[i, n].astype(np.float32)
            if not np.isfinite(f).all(): continue
            p = cut * blur(f >= top, ab[0] * l ** ab[1] * width); fell = r >= top
            for w, m in enumerate((SEEN, NJ)): g = m & np.isfinite(r); k = np.minimum((p[g] * 20 + .5).astype(int), 20); C[w] += np.stack([np.bincount(k, minlength=21), np.bincount(k, p[g], 21), np.bincount(k, fell[g], 21)], 1)
            g = SEEN & np.isfinite(r); Z[q, n] = ((p[g] - fell[g]) ** 2).mean(), ((f[g] >= top) != fell[g]).mean(), fell[g].mean()
    return Z, C


def tens(C): return np.array([C[max(0, 2 * k - 1):2 * k + 1].sum(0) if k else C[0] for k in range(11)])
def better(Z): return 100 * (Z[..., 0].mean() / Z[..., 1].mean() - 1)


if __name__ == "__main__":
    if "--maps" in sys.argv: maps()
    ab = law(); print("size past its date, km = %.1f x hours ^ %.3f:" % ab, {int(l): int(round(ab[0] * l ** ab[1])) for l in LEAD})
    for w in (.25, .5, .75, 1.): print(f"before June 2024, blur {w:g} of that size: score against the plain map {better(np.concatenate([test(s, TENTH, False, ab, w)[0] for s in RUNS])):+.1f}%")
    c = sum(test(s, INCH, False, ab)[1][0] for s in RUNS)[1:].sum(0); K = round(c[2] / c[1], 2); print("an inch or more, before June 2024: it fell", K, "times as often as said"); out = []; z = np.random.default_rng(11)
    for top, k, name in ((TENTH, 1., "0.1 inch"), (INCH, K, "1 inch")):
        S = {s: test(s, top, True, ab, cut=k) for s in RUNS}
        for s, (Z, _) in S.items(): q = np.quantile([better(Z[z.integers(0, len(Z), len(Z))]) for _ in range(1000)], [.025, .975]); o = Z[..., 2].mean(0); print(f"since June 2024, {name}, {s}: {len(Z)} runs, fell on {100 * o.mean():.1f}%; score against the plain map {better(Z):+.0f}% ({q[0]:.0f} to {q[1]:.0f}), against the average every time {100 * (Z[..., 0].mean() / (o * (1 - o)).mean() - 1):+.0f}%")
        print(f"   all: {better(np.concatenate([Z for Z, _ in S.values()])):+.0f}%, {sum(len(Z) for Z, _ in S.values())} runs")
        for w, where in enumerate(("all of the map", "New Jersey and its waters")):
            t = tens(sum(C[w] for _, C in S.values())); print("   said -> was,", where, " ".join(f"{100 * a / n:.0f}->{100 * b / n:.0f}" for n, a, b in t if n > 0)); out += [dict(rain=name, where=where, said=round(100 * a / n, 1), was=round(100 * b / n, 1), share_of_map=round(100 * n / t[:, 0].sum(), 2)) for n, a, b in t if n > 0]
    pd.DataFrame(out).to_csv(Path(__file__).with_name("chance.csv"), index=False)
