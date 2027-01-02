"""The south end: Stone Harbor Point's spit, its overwash and the gap behind it, and the water's edge of the Wildwoods, from every clear Sentinel-2 pass.

What is over is kept as it was worked out on January 2, 2027 (static_south.npz): outlines of about 1930 to autumn 2026, half years of beach edge, laser surveys, overwash, and what the storm of
November 26, 2026 did. This program adds the passes since and works out how it stands now: the passes of the last 120 days, but none from before that storm, which changed the point.

Wet      MNDWI (bands 3 and 11) with the scene's own Otsu threshold; clouds from the scene classes, without the cells that count as cloud on clear days.
Height   of a cell: the level of the Atlantic City gauge at which it goes under, from all passes of a window. The outline is the 0 m NAVD88 line, near mean sea level.
Edge     of the Wildwoods on 102 lines, each pass put at 0 m with the line's own slope, middle value of the window.
Gap      between the point and the marsh island behind it: the least water there is to cross, in band 8 (10 m), pixels that are part water counted in part. Against the laser surveys of 2017, 2020
         and 2022 at the same level it reads about 30 ft narrow, 40 ft to either side.
Checked against laser surveys: edges usually within 30 ft, the tip within 130 ft (2017) and 25 ft (2020, 2022).
Contains modified Copernicus Sentinel data. Photos: NJ Office of Information Technology, Office of GIS. Free files, no key.

  python -m mab_data.southend      writes web/data/south.json when there is a new pass
"""
from __future__ import annotations

import concurrent.futures as cf, datetime as dt, json, os, re, warnings
from pathlib import Path

import numpy as np

from .config import PATHS

HERE = Path(__file__).parent; DIR = PATHS.cache / "southend"; OUT = PATHS.web_data / "south.json"; VER = 1
BX = {"sh": (516280, 4316800, 521460, 4323020), "ww": (509100, 4309560, 518880, 4318800)}; B = "https://sentinel-cogs.s3.us-west-2.amazonaws.com/"; TILE = "sentinel-s2-l2a-cogs/18/S/WJ/"
STORM = "2026-11-27"; LAST = 120; FT = 3.28084; CH = np.s_[290:402, 140:260]
day = lambda s, n=0: (dt.date.fromisoformat(s[:10]) + dt.timedelta(days=n)).isoformat()
words = lambda s: (lambda d: f"{d:%B} {d.day}, {d.year}")(dt.date.fromisoformat(s[:10]))
_ST = None


def static():
    global _ST
    if _ST is None: z = np.load(HERE / "static_south.npz"); _ST = {k: z[k] for k in z.files}; _ST["rec"] = json.loads(bytes(_ST["rec"]).decode())
    return _ST


# ---------------- passes
def _find(since, log):
    from .net import get
    a = dt.date.fromisoformat(since); now = dt.datetime.now(dt.timezone.utc).date(); M = []; y, m = a.year, a.month
    while (y, m) <= (now.year, now.month): M.append((y, m)); y, m = (y + m // 12, m % 12 + 1)
    P = [q for y, m in M for q in re.findall(r"<Prefix>(" + re.escape(f"{TILE}{y}/{m}/") + r"[^<]+)</Prefix>", get(f"{B}?list-type=2&delimiter=/&prefix={TILE}{y}/{m}/", 60).text)]

    def item(p):
        i = p.rstrip("/").split("/")[-1]; r = get(f"{B}{p}{i}.json", 60); q = r.json()["properties"] if r is not None else None
        return None if q is None else dict(id=i, p=p, t=q["datetime"][:16], cc=q.get("eo:cloud_cover"), nd=q.get("s2:nodata_pixel_percentage") or 0)
    done = json.loads((DIR / "seen.json").read_text()) if (DIR / "seen.json").exists() else {}; P = [p for p in P if p.rstrip("/").split("/")[-1] not in done]
    with cf.ThreadPoolExecutor(12) as ex: R = [r for r in ex.map(item, P) if r and r["t"] >= since]
    best = {}
    for r in R: best.setdefault((r["t"][:10], r["id"][:3]), []).append(r)
    return [sorted(v, key=lambda r: (r["nd"], -int(r["id"].split("_")[3])))[0] for v in best.values() if min((q["cc"] if q["cc"] is not None else 100) for q in v) <= 70], done, [r["id"] for r in R]


def _read(r):
    """One pass: wet and hidden cells of the two places, and band 8 round the gap. None: clouds over both."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import from_bounds
    from scipy.ndimage import gaussian_filter, zoom
    from skimage.filters import threshold_otsu
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2", GDAL_HTTP_TIMEOUT="40"); S = static(); o = {}; C = {}
    with rasterio.Env(**env):
        rd = lambda b, n, k, rs=Resampling.nearest: (lambda ds, q: ds.read(1, window=from_bounds(*q, ds.transform), out_shape=((q[3] - q[1]) // k, (q[2] - q[0]) // k), resampling=rs))(D[b], BX[n])
        D = {"SCL": rasterio.open(f"/vsicurl/{B}{r['p']}SCL.tif")}
        for n in BX:
            s = rd("SCL", n, 20)
            if np.isin(s, [0, 1, 3, 8, 9]).mean() < .45: C[n] = np.isin(s, [3, 8, 9, 10])
        if not C: return None
        for b in ("B03", "B11", "B08"): D[b] = rasterio.open(f"/vsicurl/{B}{r['p']}{b}.tif")
        for n, c in C.items():
            g = rd("B03", n, 10).astype("f4"); w = rd("B11", n, 10, Resampling.bilinear).astype("f4"); ok = (g > 0) & (w > 0); f = S[f"false_{n}"]
            cl = gaussian_filter(c.astype("f4") * ~f, 5) / np.maximum(gaussian_filter((~f).astype("f4"), 5), .05); cl = zoom(cl, 2, order=1)[:g.shape[0], :g.shape[1]]; bad = (cl > .12) | ~ok
            m = (g - w) / (g + w + 1e-3); th = float(np.clip(threshold_otsu(m[~bad][::7]), -.25, .35)) if (~bad).mean() > .1 else 0.
            o[f"wet_{n}"] = np.packbits(m > th); o[f"bad_{n}"] = np.packbits(bad)
            if n == "sh": o["nir"] = rd("B08", n, 10)[CH]
        for d in D.values(): d.close()
    return o


def passes(log=print, since=None):
    """New passes into the cache, each with the level of the minute it was taken; how many came. Those of the last eight months are kept."""
    from .shoreline import at, coops_water_level
    import pandas as pd
    DIR.mkdir(parents=True, exist_ok=True); since = since or max("2026-07-01", day(dt.datetime.now(dt.timezone.utc).date().isoformat(), -245)); J, done, ids = _find(since, log); n = 0

    def one(r):
        try: return r, _read(r)
        except Exception as e: return r, repr(e)[:120]                                                                   # noqa: BLE001 - asked for again next time
    with cf.ThreadPoolExecutor(8) as ex:
        for r, o in ex.map(one, J):
            if isinstance(o, str): log("south end, pass", r["id"], "not read:", o); ids = [q for q in ids if not q.startswith(f"{r['id'][:3]}_18SWJ_{r['t'][:10].replace('-', '')}")]; continue
            if o: np.savez_compressed(DIR / f"{r['t'].replace(':', '')}_{r['id'][:3]}.npz", t=r["t"], **o); n += 1
    done.update({q: 1 for q in ids}); (DIR / "seen.json").write_text(json.dumps({k: v for k, v in done.items() if k.split("_")[2] >= since.replace("-", "")}))
    for f in DIR.glob("*.npz"):
        if f.name[:10] < since: f.unlink()
    L = json.loads((DIR / "level.json").read_text()) if (DIR / "level.json").exists() else {}; T = sorted({str(np.load(f)["t"]) for f in DIR.glob("*.npz")} - set(L))
    if T:
        t = [pd.Timestamp(q, tz="UTC") for q in T]
        try: s = coops_water_level("8534720", t[0] - pd.Timedelta(days=1), min(t[-1] + pd.Timedelta(days=1), pd.Timestamp.now(tz="UTC")), "NAVD", "water_level")
        except Exception as e: s = pd.Series(dtype=float); log("south end: no gauge, its passes wait:", repr(e)[:120])    # noqa: BLE001
        got = {q: v for q, k in zip(T, t) if len(s) and (v := at(s, k, 1)) is not None}; L.update({k: round(v, 3) for k, v in got.items()}); (DIR / "level.json").write_text(json.dumps(L)); n += len(got)
    return n


def stack():
    L = json.loads((DIR / "level.json").read_text()); O = []
    for f in sorted(DIR.glob("*.npz")):
        z = np.load(f); t = str(z["t"])
        if t not in L: continue
        q = dict(t=t, sat=f.stem[-3:], eta=L[t])
        for n, b in BX.items():
            h, w = (b[3] - b[1]) // 10, (b[2] - b[0]) // 10
            if f"wet_{n}" in z: q[n] = [np.unpackbits(z[f"{k}_{n}"])[:h * w].reshape(h, w).astype(bool) for k in ("wet", "bad")]
        if "nir" in z: q["nir"] = z["nir"]
        O.append(q)
    return O


# ---------------- the point
def surf(P, H=np.arange(-1.0, 1.21, .05), sm=.8):
    """Height at which each cell goes under, m NAVD88."""
    from scipy.ndimage import gaussian_filter
    h = np.array([q["eta"] for q in P]); W = np.array([q["sh"][0] for q in P]); G = ~np.array([q["sh"][1] for q in P]); sh = W.shape[1:]; A = np.clip(H[:, None] - h[None], 0, .5).astype("f4"); D = np.clip(h[None] - H[:, None], 0, .5).astype("f4")
    C = (A @ ((W & G).reshape(len(h), -1).astype("f4")) + D @ ((~W & G).reshape(len(h), -1).astype("f4"))).reshape((len(H),) + sh); C = np.stack([gaussian_filter(c, sm) for c in C]); ok = C <= C.min(0) + 1e-3; Q = H[:, None, None]; n = G.sum(0)
    Z = (np.where(ok, Q, 9).min(0) + np.where(ok, Q, -9).max(0)) / 2; wet = (W & G).sum(0) / np.maximum(n, 1); return np.where(wet > .97, -1.2, np.where(wet < .03, 1.4, Z))


R0 = np.array([519795., 4320305.]); U = np.array([-1735., -1345.]); U /= np.hypot(*U); V = np.array([U[1], -U[0]])


def _axes():
    b = BX["sh"]; h, w = 622, 518; X, Y = np.meshgrid(b[0] + 10 * (np.arange(w) + .5), b[3] - 10 * (np.arange(h) + .5)); A = (X - R0[0]) * U[0] + (Y - R0[1]) * U[1]; C = (X - R0[0]) * V[0] + (Y - R0[1]) * V[1]; s = 1 if C[500, 500] > 0 else -1; return A, s * C, s * V


def tip(Z):
    """How far the sand reaches from the jetty at the end of Stone Harbor, m: its last eight cells. The marsh island behind may hang on it, it ends 900 ft sooner; North Wildwood does not count."""
    from scipy.ndimage import label
    A, sea, _ = _axes(); m = Z > 0; m[:180] = False; L, k = label(m & (A > -50) & (A < 3200) & (sea > -900)); c = np.bincount(L.ravel())[1:]; far = [j + 1 for j in range(k) if c[j] >= 300 and A[L == j + 1].mean() < 2600]
    return float(np.sort(A[np.isin(L, far)])[-8:].mean() + 3) if far else np.nan


def width(nir):
    """Least water between the point and the marsh island, ft."""
    from scipy.ndimage import zoom
    from skimage.graph import MCP_Geometric
    S = static(); a = nir.astype("f4"); spit = S["spit"].astype(bool); sea = np.percentile(a[:60, 15:28], 30); sd = np.percentile(a[spit], 70); W = zoom(np.clip((sea + (sd - sea) * .35 - a) / ((sd - sea) * .35 - 60), 0, 1), 4, order=1)
    m = MCP_Geometric(W + .02); D, _ = m.find_costs([tuple(p) for p in np.argwhere(zoom(S["core"].astype("f4"), 4, order=0) > .5)[::7]]); q = (zoom(spit.astype("f4"), 4, order=0) > .5) & (W < .05); p = np.unravel_index(np.where(q, D, 1e9).argmin(), W.shape)
    tr = np.array(m.traceback(p)); return float((W[tr[:, 0], tr[:, 1]] * np.r_[0, np.hypot(*np.diff(tr, axis=0).T)]).sum() * 2.5 * FT)


def outline(Z):
    """The sand above 0 m at the point and on North Wildwood's bulge, as polygons (UTM 18)."""
    from shapely.geometry import Polygon
    from skimage.measure import find_contours
    RG = static()["rec"]["regions"]; b = BX["sh"]; O = []
    for k in "ph":
        reg = Polygon(RG[k]); P = []
        for c in find_contours(np.pad(Z, 1, constant_values=-9), 0):
            if len(c) < 5: continue
            c = c - 1; q = Polygon(np.c_[b[0] + (c[:, 1] + .5) * 10, b[3] - (c[:, 0] + .5) * 10]).buffer(0)
            if not q.is_empty and q.area > 900 and q.intersects(reg): P.append(q)
        out = None
        for q in sorted(P, key=lambda q: -q.area): out = q if out is None else out.symmetric_difference(q)
        if out is None: O.append([]); continue
        o = out.intersection(reg); O.append([Polygon(g.exterior, [h for h in g.interiors if Polygon(h).area > 3000]).simplify(4) for g in getattr(o, "geoms", [o]) if g.geom_type == "Polygon" and g.area > 3000])
    return O


def _ll():
    from pyproj import Transformer
    T = Transformer.from_crs(32618, 4326, always_xy=True); return lambda r: [[round(x, 5), round(y, 5)] for x, y in zip(*T.transform(*np.array(r.coords).T))]


def _water(G, reg, ll):
    """Only the real water's edge of an outline: not the straight cuts of the area looked at."""
    from shapely.geometry import LineString
    from shapely.ops import linemerge
    o = []; inn = reg.buffer(-6)
    for g in G:
        m = LineString(g.exterior.coords).intersection(inn); m = [m] if m.geom_type == "LineString" else [x for x in getattr(m, "geoms", []) if x.geom_type == "LineString"]; m = linemerge(m) if len(m) > 1 else (m[0] if m else None)
        if m is not None: o += [ll(x) for x in ([m] if m.geom_type == "LineString" else m.geoms) if x.length > 120]
    return o


def compare(steps, now):
    """Every earlier outline against the one of now: lines, and what was lost and gained, with acres. steps: [(facts, [point, bulge])]."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    ll = _ll(); RG = {k: Polygon(v) for k, v in static()["rec"]["regions"].items()}; N = [unary_union(q) for q in now[1]]; out = []
    for s, G in [*steps, now]:
        s = dict(s); last = s is not None and G is now[1]; w = 11 if s["k"] == "sat" else 16; s["line"] = _water(G[0], RG["p"], ll) + (_water(G[1], RG["h"], ll) if G[1] else []); q = ([], [])
        for A, M in ((unary_union(G[0]), N[0]), *([(unary_union(G[1]), N[1])] if G[1] else [])):
            for o, d in zip(q, (A.difference(M), M.difference(A))):
                d = d.buffer(-w).buffer(w + 1).intersection(A.union(M)); o += [g for g in getattr(d, "geoms", [d]) if g.geom_type == "Polygon" and g.area > 2500]
        s["ac"] = [round(sum(g.area for g in o) / 4046.86) for o in q]; s["pt"] = [round(float(sum(g.area for g in o if g.intersects(RG["p"]))) / 4046.86) for o in q]; rings = lambda g: [ll(r) for r in (g.exterior, *g.interiors)]
        s["lost"], s["won"] = ([], []) if last else ([rings(g.simplify(5)) for g in o] for o in q); out.append(s)
    return out


# ---------------- the Wildwoods
def edges(P):
    """Water's edge of every pass on every line, m seaward of the line's base point at 0 m NAVD88."""
    from scipy.ndimage import map_coordinates
    S = static(); b = BX["ww"]; D = np.arange(450, -350, -2.5); q = S["ww_p0"][None, None] + S["ww_t"] * S["ww_s"][:, None, None] + S["ww_n"] * (S["ww_base"][:, None] + D[None])[..., None]; c = [(b[3] - q[..., 1]) / 10 - .5, (q[..., 0] - b[0]) / 10 - .5]; X = np.full((len(P), len(S["ww_s"])), np.nan)
    for i, p in enumerate(P):
        if "ww" not in p: continue
        w = map_coordinates(p["ww"][0].astype("f4"), c, order=1); bd = map_coordinates(p["ww"][1].astype("f4"), c, order=0)
        for j in np.flatnonzero(bd.mean(1) <= .1):
            dry = w[j] < .5
            for h in np.flatnonzero(dry[1:] & ~dry[:-1]):
                if dry[h + 1:h + 13].all(): X[i, j] = D[h] - 2.5 * (w[j, h] - .5) / (w[j, h] - w[j, h + 1] + 1e-9); break
        X[i] -= S["ww_k"] * p["eta"]
    return X


def middle(X, few=4):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); n = np.isfinite(X).sum(0); m = np.nanmedian(X, 0); m = np.where(n < few, np.nan, m); return [None if not np.isfinite(v) else int(round(float(v))) for v in m]


# ---------------- all of it
def build(log=print, force=False):
    n = passes(log)
    if not n and not force and OUT.exists() and json.loads(OUT.read_text()).get("v") == VER: log("south end: no new pass"); return False
    from shapely.geometry import Polygon
    S = static(); R = S["rec"]; P = stack(); new = max(p["t"] for p in P); sh = [p for p in P if "sh" in p and p["sh"][1].mean() < .35]; f = DIR / "more.json"; more = json.loads(f.read_text()) if f.exists() else dict(steps=[], half=[]); X = edges(P); T = np.array([p["t"] for p in P]); keep = np.array([int(j) for j in S["ww_keep"]])
    flat = lambda G: [[[list(map(list, r.coords)) for r in (g.exterior, *g.interiors)] for g in q] for q in G]; back = lambda G: [[Polygon(r[0], r[1:]) for r in q] for q in G]
    for y in range(2027, int(new[:4]) + 1):                      # a season that is over stays: autumns of the point, half years of the Wildwoods
        q = [p for p in sh if f"{y}-09-01" <= p["t"] < f"{y + 1}-01-01"]
        if new >= f"{y + 1}-01-05" and len(q) >= 6 and not any(s["y"] == y for s, _ in more["steps"]): Z = surf(q); more["steps"].append([dict(y=y, h=0, w=f"autumn {y}", k="sat", n=len(q), a=words(q[0]["t"]), b=words(q[-1]["t"]), tip=round(tip(Z) * FT, -1), e=80), flat(outline(Z))])
        for a, b, nm, t in ((f"{y}-01-01", f"{y}-07-01", f"Jan to Jun {y}", y + .25), (f"{y}-07-01", f"{y + 1}-01-01", f"Jul to Dec {y}", y + .75)):
            i = (T >= a) & (T < b)
            if new >= day(b, 4) and i.sum() >= 6 and not any(h[0] == nm for h in more["half"]): more["half"].append([nm, t, middle(X[i])])
    f.write_text(json.dumps(more)); H = [*zip(R["hn"], R["ht"]), *((a, b) for a, b, _ in more["half"])]
    for s, _ in more["steps"]: s["h"] = [h[0] for h in H].index(f"Jul to Dec {s['y']}") if f"Jul to Dec {s['y']}" in [h[0] for h in H] else len(H) - 1
    start = max(STORM, day(new, -LAST)); q = [p for p in sh if p["t"] >= start]; i = (T >= start) & (np.isfinite(X).sum(1) > 30)
    if len(q) < 5: raise RuntimeError(f"only {len(q)} clear passes since {start}")
    Z = surf(q); rng = np.random.default_rng(0); tp = [tip(surf([q[j] for j in rng.choice(len(q), len(q))], np.arange(-.6, .61, .1))) for _ in range(10)]; storm = start == STORM; w = "after the November 26 storm" if storm else "the last four months"
    now = (dict(y=int(new[:4]), h=len(H), w=w, k="sat", n=len(q), a=words(q[0]["t"]), b=words(q[-1]["t"]), tip=round(tip(Z) * FT, -1), e=int(max(80, round(2.97 * float(np.nanmedian(np.abs(np.array(tp) - np.nanmedian(tp)))) * FT, -1)))), outline(Z)); steps = compare([(s, back(G)) for s, G in [*R["steps"], *more["steps"]]], now)
    W = json.loads(json.dumps(R["ww"])); x = middle(X[i], 3); W["ht"] = [h[1] for h in H] + [round(float(np.mean([int(t[:4]) + (dt.date.fromisoformat(t[:10]).timetuple().tm_yday - 1) / 365 for t in T[i]])), 2)]; W["hn"] = [h[0] for h in H] + ["Since Nov 26, 2026" if storm else "Last four months"]; W["half"] = W["hn"]; W["now"] = [words(min(T[i])), words(max(T[i])), int(i.sum())]
    for k, l in enumerate(W["L"]): l["x"] = [*l["x"], *(m[2][keep[k]] for m in more["half"]), x[keep[k]]]
    G = json.loads(json.dumps(R["gap"])); G["p"] = [[p["t"][:10], round(p["eta"], 2), int(round(width(p["nir"])))] for p in P if p["t"] >= "2026-10-01" and "nir" in p and p["sh"][1][CH].mean() <= .15]
    end = steps[-1]["line"]; t = min((p for l in end for p in l if p[1] > 39.0165), key=lambda p: p[1] * .63 + p[0] * .79 * .777, default=R["tip"]); OUT.write_text(json.dumps(dict(v=VER, new=words(new), steps=steps, ev=R["ev"], ww=W, tip=t, gap=G, cut=R["cut"]), separators=(",", ":")))
    log(f"south end: {n} new, {len(P)} passes in hand, newest {new}; point from {len(q)}, tip {steps[-1]['tip']:.0f} ft, gap {G['p'][-1] if G['p'] else None}"); return True


if __name__ == "__main__":
    build(force=True)
