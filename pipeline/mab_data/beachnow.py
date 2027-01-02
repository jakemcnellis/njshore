"""The beach of today on the beachfront strip (beachfront.py): where the water's edge is, where the sandbars are, and how high the dune stands as a cliff.

Water's edge   the live state of twin.py: a filter that every clear Sentinel-2 pass puts right (shoreline.py, moved to mean high water for tide, wave setup and the last
               high tide) and the measured waves carry on in between. Where it fails, the mean of the last five weeks' passes as before.
Sandbars       measured: where the same satellite sees waves break, averaged over the passes since the last big storm (10 m cells): the crest of the bar lies
               under the white water. How high a bar stands is not seen; that comes from the laser surveys' usual bar.
Dune cliffs    reported and estimated: the state's inspectors give the highest cliff of a town after a storm (REPORTS, with where it was read). Where in the town it
               stands how high is worked out here from how wide the beach still is; the cut is put into the surveyed dune where the drop fits.
Contains modified Copernicus Sentinel data.

  python -m mab_data.beachnow [passes] [build]     passes: read new satellite passes; build: write web/data/front_now.json
"""
from __future__ import annotations

import datetime as dt, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import beachfront as F
from .config import PATHS

UTC = dt.timezone.utc; N = np.arange(-60, 461, 5.0); ROW = 10.0; MHW = .43
# what the state found after a storm: line, first and last street, highest cliff (ft), what was said, when, link. None: nothing published that we found, the height is a guess from the beach's width
_P = "https://patch.com/new-jersey/barnegat-manahawkin/lbi-beaches-saw-major-erosion-after-thanksgiving-storm-state-says"; _N = "https://nj1015.com/nj-beach-erosion-thanksgiving-storm/"; _S = "https://dep.nj.gov/wp-content/uploads/wlm/coastal-engineering/2026-10-2-late-september-nor_easter-survey-assessment.pdf"
REPORTS = [(38, 100, 20, "Holgate: major erosion, dune cliffs up to 20 ft, waves over the dune in places", "2026-11-30", _P), (101, 131, 20, "Beach Haven: major erosion, dune cliffs up to 20 ft, waves over the dune in places", "2026-11-30", _P),
           (132, 214, 20, "North Beach Haven to Brant Beach: major erosion, dune cliffs up to 20 ft, waves over the dune in several stretches", "2026-11-30", _P), (215, 235, 3, "Ship Bottom: not inspected after Thanksgiving, no major damage reported; minor in September", None, _P),
           (236, 258, 3, "Surf City: minor to moderate erosion, no significant beach loss", None, _P), (259, 278, 3, "North Beach: not inspected after Thanksgiving, no major damage reported; minor in September", None, _P),
           (279, 310, 15, "Harvey Cedars: minor to moderate erosion of the beach, dune cliffs up to 15 ft", "2026-11-30", _P), (311, 343, 10, "Loveladies: cliffs up to 10 ft in September, up to 5 ft more after Thanksgiving", "2026-11-30", _P),
           (344, 378, 0, "Barnegat Light: not inspected after Thanksgiving, no major damage reported; minor in September", None, _P), (379, 545, 4, None, None, None), (546, 573, 4, "Seaside Park: moderate erosion after Thanksgiving, no cliff height published that we found", None, "https://www.yahoo.com/news/weather-news/articles/report-reveals-where-thanksgiving-storm-214807290.html"),
           (574, 585, 3, None, None, None), (586, 598, 6, "Ortley Beach: dune cliffs up to 6 ft from 4th Avenue on, after the September storm", "2026-09-30", _S), (599, 687, 3, None, None, None), (688, 709, 4, "Mantoloking: dune cliffs at Downer Avenue after the September storm, height not known here", None, _S),
           (710, 729, 8, "Bay Head: major erosion in September, dune cliffs up to 8 ft", "2026-09-30", _S), (730, 763, 2, None, None, None), (764, 788, 3, None, None, None), (789, 849, 2, None, None, None), (850, 880, 3, None, None, None),
           (881, 888, 15, "Atlantic City, inlet to Steel Pier: major erosion, dunes cut into cliffs up to 15 ft", "2026-11-30", _N), (889, 954, 20, "Brigantine: dune cliffs up to 20 ft in September, up to 15 ft of dune lost again at Thanksgiving", "2026-09-30", _N)]

# what newspapers reported later: first and last street, what, when, link
_A = "https://pressofatlanticcity.com/news/local/news/local/weather/article_6fd716c0-6df7-432b-9bf1-a757e7b90c1d.html"
NEWS = [(38, 100, "Holgate was hit hard again on December 28, in the fourth storm since late September", "2026-12-29", _A), (889, 954, "the damaged promenade in Brigantine lost more on December 28", "2026-12-29", _A)]


def rows(L): return np.arange(0, L.nt * F.TL, ROW) + ROW / 2


# ---------------- satellite
def passes(log=print, days=100):
    """Red, near infrared and the cloud classes of new passes along the strip, 60 m landward to 460 m seaward."""
    import requests, rasterio
    from pyproj import Transformer
    from rasterio.windows import Window
    O = F.D / "s2n"; O.mkdir(exist_ok=True); now = dt.datetime.now(UTC)
    for f in O.glob("*.npz"):
        if f.stem < f"{now - dt.timedelta(days=170):%Y-%m-%d}": f.unlink()                            # half a year is enough for the bars
    a = now - dt.timedelta(days=days); R = [(L, rows(L)) for L in F.lines()]
    q = dict(collections=["sentinel-2-l2a"], bbox=[-74.45, 39.30, -74.02, 40.14], datetime=f"{a:%Y-%m-%d}T00:00:00Z/{now:%Y-%m-%d}T23:59:59Z", limit=200, query={"eo:cloud_cover": {"lt": 75}}); r = requests.post("https://earth-search.aws.element84.com/v1/search", json=q, timeout=90); r.raise_for_status(); I = {}
    for it in r.json()["features"]: I.setdefault(it["properties"]["datetime"][:10], []).append(it)
    def read(it, band):
        out = []
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", VSI_CACHE="TRUE"), rasterio.open(it["assets"][band]["href"]) as ds:
            tr = Transformer.from_crs(4326, ds.crs, always_xy=True); T = ~ds.transform
            for L, S in R:
                z = np.full((len(S), len(N)), np.nan, np.float32)
                for i in range(0, len(S), 300):
                    lo, la = L.ll(S[i:i + 300, None], N[None]); x, y = tr.transform(lo, la); c = T.a * np.asarray(x) + T.c - .5; w = T.e * np.asarray(y) + T.f - .5; r0, r1, c0, c1 = max(int(np.floor(w.min())), 0), min(int(np.floor(w.max())) + 2, ds.height), max(int(np.floor(c.min())), 0), min(int(np.floor(c.max())) + 2, ds.width)
                    if r1 - r0 < 2 or c1 - c0 < 2: continue
                    a_ = ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32); a_[a_ == 0] = np.nan; ri, ci = np.floor(w).astype(int) - r0, np.floor(c).astype(int) - c0; ok = (ri >= 0) & (ci >= 0) & (ri + 1 < a_.shape[0]) & (ci + 1 < a_.shape[1]); ri, ci = np.where(ok, ri, 0), np.where(ok, ci, 0); fr, fc = w - np.floor(w), c - np.floor(c)
                    v = (a_[ri, ci] * (1 - fc) + a_[ri, ci + 1] * fc) * (1 - fr) + (a_[ri + 1, ci] * (1 - fc) + a_[ri + 1, ci + 1] * fc) * fr if band != "scl" else a_[np.where(fr > .5, ri + 1, ri), np.where(fc > .5, ci + 1, ci)]; z[i:i + 300] = np.where(ok, v, np.nan)
                out.append(z)
        return np.concatenate(out)
    n = 0
    for d, v in sorted(I.items()):
        f = O / f"{d}.npz"
        if f.exists() and np.load(f)["files"] >= len(v): continue
        try:
            with ThreadPoolExecutor(8) as P: J = [(b, P.submit(read, it, b)) for it in v for b in ("red", "nir", "scl")]; G = {}
            for b, j in J: z = j.result(); G[b] = np.where(np.isfinite(G[b]), G[b], z) if b in G else z
            np.savez_compressed(f, files=len(v), **{b: np.nan_to_num(G[b], nan=0).clip(0, 20000).astype(np.uint16) for b in G}); n += 1
        except Exception as e: log("beach pass", d, "not read:", repr(e)[:120])               # noqa: BLE001 - the others carry on
    log(f"beach passes: {n} new of {len(I)} days"); return n


def foam(since, log=print):
    """Mean brightness of the surf (near infrared over open water) since a day, weighted by nothing but clearness: rows x N, and how many passes saw each spot."""
    import glob, os
    A = []; D = []
    for f in sorted(glob.glob(str(F.D / "s2n" / "*.npz"))):
        d = os.path.basename(f)[:10]
        if d < since: continue
        z = np.load(f); scl, nir, red = z["scl"], z["nir"].astype(np.float32) / 1e4, z["red"].astype(np.float32) / 1e4; have = nir > 0; cl = np.isin(scl, [3, 8, 9, 10]) & have
        # the cloud classes also catch white water: a row is cloudy only where the open sea beyond the surf is, over 600 m of coast
        far = cl[:, N > 260].mean(1); far = np.convolve(far, np.ones(61) / 61, "same"); ok = have & (far < .25)[:, None]; bg = np.where(ok.any(1), np.median(np.where(have, nir, np.nan)[:, -20:], 1), np.nan); a = np.where(ok, nir - bg[:, None], np.nan); a[(bg > .09) | ~np.isfinite(bg)] = np.nan
        if np.isfinite(a).mean() > .15: A.append(np.clip(a, 0, .35)); D.append(d)
    A = np.stack(A); return np.nanmean(A, 0), np.isfinite(A).sum(0), D


def lean(name, s):
    """How far seaward of the lasers' mean high water the satellites draw theirs along a strip, metres (static_shoreoffset.json, as weekly.py takes it off: 22 m in the middle).
    Until 2027-01-01 it was not taken off here, and the 3-D beaches stood that much too wide."""
    off = json.loads(Path(__file__).with_name("static_shoreoffset.json").read_text())["off"]; R = json.load(open(F.D / "seats.json")); q = sorted((float(v[1]), float(off[int(k)])) for k, v in R.items() if v[0] == name and int(k) < len(off)); return np.interp(s, *zip(*q)) if q else np.zeros(len(s))


def edge(log=print, tau=12.0, window=36):
    """The water's edge now (mean high water, m from the strip's line) at the satellite's own lines, and how it stood in the last summer that is over (or, from July on, this one)."""
    from . import twin
    out = {}
    for f, segs in ((PATHS.web_data / "sat_shorelines.json", ("lbi", "bar", "man")), (PATHS.cache / "replay_ac/sat_shorelines.json", ("abs", "bri"))):
        try: q_ = twin.live("ac" if segs[0] == "abs" else "", log); now_, su_ = q_["x"][-1], q_["summer"]                              # the live state of the edge (twin.py): on passes it had not seen it missed by 11.4 m where the five-week mean missed by 13.5 (15.4 and 22.9 around Atlantic City)
        except Exception as e: now_ = su_ = None; log("live edge not there, the five-week mean instead:", repr(e)[:160])          # noqa: BLE001
        d = json.load(open(f)); a, b, c = (np.array([t[k] for t in d["transects"]]) for k in "abc"); k = F.kx(c[:, 1]); u = np.c_[(b[:, 0] - a[:, 0]) * k, (b[:, 1] - a[:, 1]) * F.KY]; u /= np.hypot(*u.T)[:, None]; X = np.array([[np.nan if v is None else v for v in r] for r in d["x"]], float); T = np.array([dt.datetime.fromisoformat(q.replace("Z", "+00:00")).timestamp() / 86400 for q in d["dates"]]); now = T.max()
        for n in segs:
            L = F.Line(n); s0, n0 = L.sn(c[:, 0], c[:, 1]); s1, n1 = L.sn(c[:, 0] + u[:, 0] * 50 / k, c[:, 1] + u[:, 1] * 50 / F.KY); i = np.flatnonzero((np.abs(n0) < 260) & (s0 > 5) & (s0 < L.len - 5) & (n1 - n0 > 35)); i = i[np.argsort(s0[i])]; P = n0[i] + (n1 - n0)[i] / 50 * X[:, i]
            m = T >= now - window; last = P[m]; mid = np.nanmedian(P[T >= now - 75], 0); last = np.clip(last, mid - 30, mid + 30); w = np.exp(-(now - T[m]) / tau)[:, None] * np.isfinite(last); x = np.where(w.sum(0) > .25, np.nansum(np.nan_to_num(last) * w, 0) / np.maximum(w.sum(0), 1e-6), mid); eff = w.sum(0) ** 2 / np.maximum((w ** 2).sum(0), 1e-9)
            if now_ is not None and len(now_) == X.shape[1]: q = n0[i] + (n1 - n0)[i] / 50 * now_[i]; x = np.where(np.isfinite(q), q, x)
            y = dt.datetime.fromtimestamp(now * 86400, UTC); y = y.year - (y.month < 7); day = lambda q: dt.datetime.fromisoformat(q).replace(tzinfo=UTC).timestamp() / 86400; su = np.nanmedian(P[(T >= day(f"{y}-06-15")) & (T < day(f"{y}-09-22"))], 0); sp = np.nanmedian(P[(T >= day("2025-01-15")) & (T < day("2025-04-20"))], 0); le = lean(n, s0[i]); su = n0[i] + (n1 - n0)[i] / 50 * su_[i] if su_ is not None and len(su_) == X.shape[1] else su; out[n] = dict(s=s0[i], x=x - le, eff=eff, summer=su - le, y25=sp - le, last=dt.datetime.fromtimestamp(now * 86400, UTC).strftime("%Y-%m-%dT%H:%MZ"), n=int(m.sum()))
    return out


# ---------------- the surveyed dune of every row
def dune(name, log=print):
    """Rows of 10 m: crest place and height, foot place, waterline of the survey, from the mosaic (kept in cache)."""
    f = F.D / f"dune_{name}.npz"
    if f.exists(): return {k: v for k, v in np.load(f).items()}
    L = F.Line(name); T = [t for l, t in F.tiles() if l.name == name]; m = int(F.TL / ROW * 1.0); S = rows(L); O = {k: np.full(len(S), np.nan) for k in ("crest", "zc", "toe", "zt", "x0", "berm")}; Z = np.full((len(S), F.N1 - F.N0), np.nan, np.float32)
    for t in T:
        M = F.mosaic(name, t); z = M["z"]; s = t * F.TL + np.arange(F.TL) + .5; i = np.floor(s / ROW).astype(int)
        for r in np.unique(i):
            if r < len(S): Z[r] = np.nanmean(np.stack([Z[r], np.nanmean(z[i == r], 0)]), 0)
    n = F.N0 + np.arange(F.N1 - F.N0) + .5; O["x0"] = F.edge(Z, n)
    for r, z in enumerate(Z):
        x = O["x0"][r]
        if not np.isfinite(x): continue
        b = (n < x - 8) & (n > x - 60) & np.isfinite(z); O["berm"][r] = np.median(z[b]) if b.sum() > 10 else np.nan; lev = max(3.0, min(O["berm"][r] + .7, 4.2)) if np.isfinite(O["berm"][r]) else 3.0
        up = np.flatnonzero((n < x - 6) & (n > x - 230) & (z > lev))
        if len(up) < 3: continue
        k = up.max(); c = slice(max(k - 45, 0), k + 1); j = c.start + int(np.nanargmax(z[c])); O["toe"][r], O["zt"][r], O["crest"][r], O["zc"][r] = n[k], z[k], n[j], z[j]
    np.savez(f, Z=Z.astype(np.float32), n=n, **O); return dict(Z=Z, n=n, **O)


def smooth(v, w, sig):
    """Weighted Gaussian mean along the beach, holes bridged."""
    from scipy.ndimage import gaussian_filter1d
    w = np.where(np.isfinite(v), w, 0); a = gaussian_filter1d(np.nan_to_num(v) * w, sig, mode="nearest"); b = gaussian_filter1d(w.astype(float), sig, mode="nearest"); return np.where(b > 1e-4, a / np.maximum(b, 1e-9), np.nan)


def bars(Fm, n_, x1, S):
    """The two strongest bands of breaking off the beach of every row: place (m from the strip's line) and strength 0 to 1."""
    from scipy.ndimage import gaussian_filter
    A = gaussian_filter(np.nan_to_num(np.where(n_ > 0, Fm, 0)), (1.6, 1.2)); P = np.full((len(S), 2), np.nan); W = np.zeros((len(S), 2))
    for r in range(len(S)):
        if not np.isfinite(x1[r]): continue
        a = A[r]; i = np.flatnonzero((N > x1[r] + 44) & (N < x1[r] + 350)); pk = [k for k in i[1:-1] if a[k] >= a[k - 1] and a[k] > a[k + 1] and a[k] > .012]; got = []
        for k in sorted(pk, key=lambda k: -a[k]):
            lo = min(a[min(k, g):max(k, g) + 1].min() for g in got) if got else 0
            if not got or (a[k] - lo > .008 and all(abs(N[k] - N[g]) > 45 for g in got)): got.append(k)
            if len(got) == 2: break
        for q, k in enumerate(sorted(got)):
            w = slice(max(k - 3, 0), k + 4); P[r, q] = (N[w] * a[w]).sum() / a[w].sum(); W[r, q] = a[k]
    return P, W, A


def calm_since(log=print):
    """The day after the last big storm (waves of 4 m or more at buoy 44091 off Barnegat Light): bars seen before that do not count. A storm less than three clear passes ago is left for later."""
    import glob, os, requests
    S = {"2026-09-26", "2026-11-26"}
    try:
        for ln in requests.get("https://www.ndbc.noaa.gov/data/realtime2/44091.txt", timeout=40, headers={"User-Agent": "mab-bathymetry-viewer/1.0"}).text.split("\n")[2:]:
            q = ln.split()
            if len(q) > 8 and q[8] != "MM" and float(q[8]) >= 4.0: S.add(f"{q[0]}-{q[1]}-{q[2]}")
    except Exception as e: log("buoy 44091 not read for the last storm:", repr(e)[:100])               # noqa: BLE001 - the known ones do
    P = sorted(os.path.basename(f)[:10] for f in glob.glob(str(F.D / "s2n" / "*.npz")))
    for d in sorted(S, reverse=True):
        a = (dt.date.fromisoformat(d) + dt.timedelta(days=1)).isoformat()
        if sum(p >= a for p in P) >= 5: return a
    return P[0] if P else "2026-11-27"


def build(log=print):
    t0 = time.time(); E = edge(log); last_big = calm_since(log); Fm, n_, D = foam(last_big, log); B = F.streets(); R = json.load(open(F.D / "seats.json")); out = dict(built=dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), row=ROW, passes=D, seg={}, reports=[]); off = 0
    for a, b, h, txt, when, link in REPORTS: out["reports"].append([a, b, h, txt, when, link])
    for L in F.lines():
        S = rows(L); k = slice(off, off + len(S)); off += len(S); e = E[L.name]; x1 = smooth(np.interp(S, e["s"], np.where(np.isfinite(e["x"]), e["x"], np.nan)), np.ones(len(S)), 9); su = smooth(np.interp(S, e["s"], e["summer"]), np.ones(len(S)), 9); y25 = smooth(np.interp(S, e["s"], e["y25"]), np.ones(len(S)), 9)
        U = dune(L.name, log); x0 = smooth(U["x0"], np.ones(len(S)), 3)
        # the small bends of the survey's own waterline stay, the satellite moves it as a whole
        fine = np.nan_to_num(smooth(U["x0"], np.ones(len(S)), 1.5) - smooth(U["x0"], np.ones(len(S)), 12)); x1 = x1 + np.clip(fine, -8, 8) * .6
        P, W, A = bars(Fm[k], n_[k], x1, S); p1 = smooth(P[:, 0], W[:, 0], 3.0); a1 = smooth(W[:, 0], np.ones(len(S)), 2.0); p2 = smooth(np.where(W[:, 1] > 0, P[:, 1], np.nan), W[:, 1], 4.0); a2 = smooth(W[:, 1], np.ones(len(S)), 3.0); ref = np.nanpercentile(a1, 85)
        # cliffs: the town's highest, scaled by how narrow the beach is, no higher than the dune allows
        H = np.zeros(len(S)); kind = np.zeros(len(S), int); seat = {int(q): v for q, v in R.items() if v[0] == L.name}
        for i, (a, b, h, txt, when, link) in enumerate(REPORTS):
            v = [seat[q][1] for q in range(a, b + 1) if q in seat]
            if v: m = (S >= min(v) - 50) & (S <= max(v) + 50); H[m] = h * .3048; kind[m] = i
        H = smooth(H, np.ones(len(S)), 4); wid = smooth(x1 - U["toe"], np.ones(len(S)), 6); full = 1 / (1 + np.exp((wid - 20) / 7)); rng = np.random.default_rng(5); wob = smooth(rng.standard_normal(len(S)), np.ones(len(S)), 4) * 3.2; h = H * np.clip(.12 + .88 * full + .10 * wob, 0, 1); nc = np.full(len(S), np.nan); zb = np.full(len(S), np.nan); hh = np.zeros(len(S)); n = U["n"]
        for r in range(len(S)):
            if not (np.isfinite(U["toe"][r]) and np.isfinite(x1[r]) and h[r] > .35): continue
            z = U["Z"][r]; cand = np.flatnonzero((n <= U["toe"][r] + 6) & (n >= U["crest"][r] - 6)); foot = np.minimum(MHW + .052 * np.maximum(x1[r] - n[cand], 6), 2.7); drop = z[cand] - foot; ok = np.flatnonzero(drop >= h[r])
            j = ok.max() if len(ok) else int(np.nanargmax(drop)); nc[r], zb[r], hh[r] = n[cand[j]], foot[j], max(drop[j], 0)
        g = hh > .35; ns = smooth(np.where(g, nc, np.nan), np.ones(len(S)), 1.2); nc = np.where(g, ns, np.nan); zb = np.where(g, smooth(zb, np.ones(len(S)), 1.5), np.nan); q = lambda v, k=10: [None if not np.isfinite(x) else int(round(float(x) * k)) for x in v]
        out["seg"][L.name] = dict(x1=q(x1), x0=q(x0), toe=q(smooth(U["toe"], np.ones(len(S)), 1.0)), su=q(su, 1), y25=q(y25, 1), b1=q(p1, 1), a1=q(np.clip(a1 / ref, 0, 1.3), 100), b2=q(p2, 1), a2=q(np.clip(a2 / ref, 0, 1.3), 100), nc=q(nc), zb=q(zb, 100), h=q(hh, 100), rp=[int(v) for v in kind]); out["last"] = e["last"]
        log(L.name, "rows", len(S), "| now against the survey (m) p10 p50 p90", np.nanpercentile(x1 - x0, [10, 50, 90]).round(0), "| since summer", np.nanpercentile(x1 - su, [10, 50, 90]).round(0), "| bar off the water's edge", np.nanpercentile(p1 - x1, [10, 50, 90]).round(0), "second bar on", round(float((a2 / ref > .25).mean()), 2), "| cliffs over 1 m on", round(float((hh > 1).mean()), 2), "highest", round(float(hh.max()), 1), "m; passes", e["n"])
    (PATHS.web_data / "front_now.json").write_text(json.dumps(out, separators=(",", ":"))); log(f"beach of today: {len(D)} passes since {last_big} ({D[-1] if D else '-'}), {time.time() - t0:.0f} s, {(PATHS.web_data / 'front_now.json').stat().st_size / 1e3:.0f} KB"); return out


if __name__ == "__main__":
    import sys
    for w in sys.argv[1:] or ["passes", "build"]: globals()[w]()
