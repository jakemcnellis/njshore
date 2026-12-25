"""MAB-HR: our own high-resolution wave field for the New Jersey focus coast (Point Pleasant to Little Egg Inlet),
~128 m grid over the ocean, the inlets and the back bays, 16 days ahead (3-hourly for five days, then 6 and 12 h).

Physics
  * Swell and wind sea from offshore: backward spectral ray tracing (same as the surf model, CDIP MOP-style) from
    22,800 points over the 15 m bathymetry grid, rays launched in every direction (9 frequencies x 48 directions),
    with bottom friction (JONSWAP, Cf = 0.038) and a depth-limited cap for what crosses inlet shoals. Rays that end on
    land, inside the grid or within 60 km beyond it, carry nothing, so the bays only receive swell through the inlets, and it
    dies out within a few km.
  * Offshore spectrum: GFS-Wave partitions (JONSWAP x cos^2s) at the east edge, corrected by frequency band toward
    the incoming (shoreward) part of the NDBC 44091 directional spectrum; the correction fades over ~30 h.
  * Local wind sea: fetch-limited, finite-depth growth (Young & Verhagen 1996) from HRRR / RRFS / GFS 10 m wind,
    with the upwind fetch and mean depth measured over the real shoreline and bay floor (CEM radial averaging).
    Only fetches that end on land are grown locally; open-water fetches are already in the regional spectrum.
  * Depth-limited saturation Hs <= 0.55 (h + tide).

  python -m mab_data.hr --static   once (needs raygrid.bin / raygrid_depth.npy / focus_z14_meta.json in the cache)
  python -m mab_data.hr            each refresh, after gfswave / hrrr / rrfs / gfs
"""
from __future__ import annotations

import datetime as dt
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

from .config import PATHS
from .models import Q, wave_power, write_model
from .surf import jonswap, load_model, model_at, model_bil, tide_predictions

UTC = dt.timezone.utc
HERE = Path(__file__).resolve().parent
G = 9.81
GAMMA_CAP = 0.55
FR = np.round(np.arange(0.05, 0.2101, 0.02), 4)                   # ray frequencies
AN = np.arange(0, 360, 7.5)                                           # launch angles from east, clockwise (deg)
DISP = dict(lon0=-74.355, lat1=40.127, dlon=0.0015, dlat=0.00115, nx=263, ny=585)
INLETS = {"Manasquan": (-74.032, 40.1025), "Barnegat": (-74.103, 39.763), "Little Egg": (-74.290, 39.500)}
BANDS = [(0.0, 0.08), (0.08, 0.11), (0.11, 0.15), (0.15, 0.30)]      # buoy-correction frequency bands (Hz)
NDIR = 36                                                             # fetch directions (10 deg)


# ------------------------------------------------------------------ geometry of the 15 m ray grid
def _grid():
    c = PATHS.cache; fm = json.load(open(c / "focus_z14_meta.json")); h = np.load(c / "raygrid_depth.npy")
    return h, fm["x0"] * 256, fm["y0"] * 256


def ll2r(lon, lat, gx0, gy0, Z=14):
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    X = (lon + 180) / 360 * 2**Z * 256; Y = (1 - np.log(np.tan(np.radians(lat)) + 1 / np.cos(np.radians(lat))) / np.pi) / 2 * 2**Z * 256
    return ((X - gx0 - .5) - .5) / 2, ((Y - gy0 - .5) - .5) / 2


def _bil(a, x, y):
    x = np.clip(x, 0, a.shape[1] - 1.001); y = np.clip(y, 0, a.shape[0] - 1.001); j = x.astype(int); i = y.astype(int); fx = x - j; fy = y - i
    return (a[i, j] * (1 - fx) + a[i, j + 1] * fx) * (1 - fy) + (a[i + 1, j] * (1 - fx) + a[i + 1, j + 1] * fx) * fy


# ------------------------------------------------------------------ one-time static build
def build_static(log=print):
    from scipy.spatial import Delaunay, cKDTree
    c = PATHS.cache; h, gx0, gy0 = _grid(); NY, NX = h.shape
    land = h < 0.3
    le = np.flip(np.maximum.accumulate(np.flip(land, 1), axis=1), 1); landE = np.zeros_like(land); landE[:, :-1] = le[:, 1:]
    ocean = ~land & ~landE                                             # nothing but water to the east: open coast and inlet mouths
    yy, xx = np.mgrid[0:NY, 0:NX]; near = np.zeros_like(land)
    for lo, la in INLETS.values():
        x0, y0 = ll2r(lo, la, gx0, gy0); near |= ((xx - x0) ** 2 + (yy - y0) ** 2) * 14.7**2 < 4000**2
    pts = []
    def add(mask, s, cls):
        m = np.zeros_like(mask); m[::s, ::s] = True; m &= mask; iy, ix = np.nonzero(m); pts.extend(zip(ix, iy, [cls] * len(ix)))
    add(ocean & (h > .3) & (h <= 12), 8, 0); add(ocean & (h > 12) & (h <= 20), 16, 0); add(ocean & (h > 20), 32, 0)
    add(~ocean & ~land & near, 8, 1)
    pts = np.array(pts); np.save(c / "hr_points.npy", pts)
    exe = c / "raytrace3"
    subprocess.run(["gcc", "-O3", "-march=x86-64-v3", "-fopenmp", "-o", str(exe), str(HERE / "raytrace2.c"), "-lm"], check=True)
    ST = np.column_stack([pts[:, 0].astype(float), pts[:, 1].astype(float), np.zeros(len(pts))]); ST.tofile(c / "hr_st.bin")
    FR.astype(np.float32).tofile(c / "hr_fr.bin"); np.radians(AN).astype(np.float32).tofile(c / "hr_an.bin")
    ns, nf, na = len(pts), len(FR), len(AN)
    log("HR rays", ns * nf * na)
    subprocess.run([str(exe), str(c / "raygrid.bin"), str(NX), str(NY), str(c / "hr_st.bin"), str(ns), str(c / "hr_fr.bin"), str(nf), str(c / "hr_an.bin"), str(na), "1000", str(c / "hr_out.bin")], check=True)     # hoff 1000: a ray ends at land or at the edge of the grid, never at a depth
    pack_rays(c / "hr_out.bin", pts, log)
    finish_static(log)


SHADOW_M = 60000.0


def beyond(lon, lat, az, maxd=SHADOW_M):
    """Metres from each point along a compass direction to the next land on the regional coastline (-1: none within maxd)."""
    import base64
    import zlib
    c = PATHS.cache; m = json.load(open(PATHS.web_data / "oceanmask.json")); (c / "omask.bin").write_bytes(zlib.decompress(base64.b64decode((PATHS.web_data / "oceanmask.txt").read_text())))
    exe = c / "shadow"; subprocess.run(["gcc", "-O3", "-march=x86-64-v3", "-fopenmp", "-o", str(exe), str(HERE / "shadow.c"), "-lm"], check=True)
    np.column_stack([lon, lat, az]).astype(np.float32).tofile(c / "sh_in.bin"); n = len(lon)
    subprocess.run([str(exe), str(c / "omask.bin"), str(m["w"]), str(m["h"]), str(m["x0"]), str(m["y0"]), str(m["z"]), str(c / "sh_in.bin"), str(n), str(maxd), "150", str(c / "sh_out.bin")], check=True)
    out = np.fromfile(c / "sh_out.bin", np.float32); (c / "sh_in.bin").unlink(); (c / "sh_out.bin").unlink()
    return out


def pack_rays(path, pts, log=print):
    """The tracer's output as hr_transfer.npz. A ray that leaves the grid is followed on, straight, along the regional
    coast: with land within 60 km it carries no offshore sea (code 5). Until 2026-12-23 rays stopped counting land at 25 m depth and
    at the edge of the grid, which drew a block in the south-east corner and a slanted line in the north."""
    c = PATHS.cache; ns, nf, na = len(pts), len(FR), len(AN); nr = ns * nf * na; raw = np.memmap(path, np.uint8, "r"); _, gx0, gy0 = _grid()
    q = lambda k: np.frombuffer(raw[nr + 4 * nr * k:nr + 4 * nr * (k + 1)].tobytes(), np.float32)
    RS = np.array(raw[:nr]); RD, RK, RM, OX, OY = (q(k) for k in range(5)); go = np.flatnonzero(np.isin(RS, [0, 1, 3]))
    d = beyond((2 * OX[go].astype(float) + 1 + gx0) / (2**14 * 256) * 360 - 180, _r2lat(OY[go], gy0), RD[go]); RS[go[d >= 0]] = 5; sh = (ns, nf, na)
    ok = np.isin(RS, [0, 1, 3]); RD, RK, RM = (np.where(ok, x, 0) for x in (np.mod(RD, 360), RK, RM))      # what no ray uses is left out of the file
    np.savez_compressed(c / "hr_transfer.npz", RS=RS.reshape(sh), RD=(np.round(RD * 10) * 10).astype(np.uint16).reshape(sh), RK=np.round(RK, 3).astype(np.float16).reshape(sh), RM=(np.round(RM * 20) / 20).astype(np.float16).reshape(sh))
    log("rays to the open sea", round(float(np.isin(RS, [0, 1, 3]).mean()), 3), "; stopped by land beyond the grid", round(float((RS == 5).mean()), 3))


def finish_static(log=print):
    """Display grid, classes, depths, interpolation weights and fetch tables (after the rays)."""
    from scipy.sparse import csr_matrix
    from scipy.spatial import Delaunay, cKDTree
    c = PATHS.cache; h, gx0, gy0 = _grid(); NY, NX = h.shape
    land = h < 0.3
    le = np.flip(np.maximum.accumulate(np.flip(land, 1), axis=1), 1); landE = np.zeros_like(land); landE[:, :-1] = le[:, 1:]
    ocean = ~land & ~landE
    pts = np.load(c / "hr_points.npy")
    D = DISP; lons = D["lon0"] + np.arange(D["nx"]) * D["dlon"]; lats = D["lat1"] - np.arange(D["ny"]) * D["dlat"]
    LON, LAT = np.meshgrid(lons, lats); X, Y = ll2r(LON, LAT, gx0, gy0)
    inside = (X > 1) & (Y > 1) & (X < NX - 2) & (Y < NY - 2)
    Xi, Yi = np.clip(np.round(X).astype(int), 0, NX - 1), np.clip(np.round(Y).astype(int), 0, NY - 1)
    # a display cell is water if any of 9 probes across it is water (keeps narrow channels); class from the centre probe
    off = [(-3, -3), (0, -3), (3, -3), (-3, 0), (0, 0), (3, 0), (-3, 3), (0, 3), (3, 3)]
    wet = np.zeros(LON.shape, bool)
    for dx, dy in off:
        wet |= ~land[np.clip(Yi + dy, 0, NY - 1), np.clip(Xi + dx, 0, NX - 1)]
    wet &= inside
    cls = np.where(~wet, 0, np.where(ocean[Yi, Xi] | (land[Yi, Xi] & ocean[np.clip(Yi, 0, NY - 1), np.clip(Xi + 3, 0, NX - 1)]), 2, 1)).astype(np.uint8)
    depth = np.maximum(_bil(h, X, Y), 0.0).astype(np.float32)
    cells = np.flatnonzero(wet.ravel()); cx = X.ravel()[cells]; cy = Y.ravel()[cells]; ccls = cls.ravel()[cells]
    log("HR display cells", wet.sum(), "of", wet.size, "ocean", int((ccls == 2).sum()), "bay", int((ccls == 1).sum()))
    # interpolation from ray points, separately for open water and bays so nothing leaks across a barrier island;
    # bay areas far from the inlets get zero-swell anchor points
    far = np.zeros_like(land); far[::12, ::12] = True; far &= ~land & ~ocean
    yy, xx = np.nonzero(far); keep = np.ones(len(xx), bool)
    for lo, la in INLETS.values():
        x0, y0 = ll2r(lo, la, gx0, gy0); keep &= ((xx - x0) ** 2 + (yy - y0) ** 2) * 14.7**2 >= 4000**2
    anchors = np.column_stack([xx[keep], yy[keep]])
    rows, cols, vals = [], [], []
    npts = len(pts)
    for want, src_mask, extra in [(2, pts[:, 2] == 0, None), (1, pts[:, 2] == 1, anchors)]:
        sel = np.flatnonzero(src_mask); P = pts[sel, :2].astype(float); idx = sel
        if extra is not None and len(extra):
            P = np.vstack([P, extra]); idx = np.concatenate([sel, -1 - np.arange(len(extra))])   # negative: zero anchor
        ci = np.flatnonzero(ccls == want); Q2 = np.column_stack([cx[ci], cy[ci]])
        tri = Delaunay(P); simp = tri.find_simplex(Q2); kd = cKDTree(P)
        for k, (q, s) in enumerate(zip(Q2, simp)):
            if s >= 0:
                T_ = tri.transform[s]; b = T_[:2].dot(q - T_[2]); w = np.r_[b, 1 - b.sum()]; vv = tri.simplices[s]
                # a triangle may not reach across land: drop vertices more than 600 m away, renormalise
                dd = np.hypot(*(P[vv] - q).T) * 14.7; w = np.where(dd < 600, np.clip(w, 0, None), 0)
                if w.sum() < 1e-6:
                    s = -1
            if s < 0:
                d_, j = kd.query(q); vv = np.array([j]); w = np.array([1.0 if d_ * 14.7 < 900 else 0.0])
            for v_, w_ in zip(vv, w):
                if w_ > 0 and idx[v_] >= 0:
                    rows.append(ci[k]); cols.append(idx[v_]); vals.append(w_)
                elif w_ > 0:
                    rows.append(ci[k]); cols.append(npts); vals.append(w_)   # zero anchor -> column of zeros
    Wm = csr_matrix((vals, (rows, cols)), shape=(len(cells), npts + 1))
    rs = np.asarray(Wm.sum(1)).ravel(); rs[rs == 0] = 1; Wm = csr_matrix(Wm.multiply(1 / rs[:, None]))
    # fetch tables (36 wind directions)
    exe = c / "fetch"
    if not exe.exists():
        subprocess.run(["gcc", "-O3", "-march=x86-64-v3", "-fopenmp", "-o", str(exe), str(HERE / "fetch.c"), "-lm"], check=True)
    np.column_stack([cx, cy]).astype(np.float64).tofile(c / "hr_fetch_pts.bin")
    subprocess.run([str(exe), str(c / "raygrid.bin"), str(NX), str(NY), str(c / "hr_fetch_pts.bin"), str(len(cells)), str(NDIR), str(c / "hr_fetch.bin"), "40000"], check=True)
    raw = np.fromfile(c / "hr_fetch.bin", np.float32); FF = raw[:len(cells) * NDIR].reshape(-1, NDIR); FD = raw[len(cells) * NDIR:].reshape(-1, NDIR)
    FF = extend_fetch(FF, LON.ravel()[cells], LAT.ravel()[cells], log)
    from scipy.sparse import save_npz
    save_npz(c / "hr_interp.npz", Wm)
    np.savez(c / "hr_static.npz", cells=cells, ccls=ccls, cdepth=depth.ravel()[cells], clon=LON.ravel()[cells], clat=LAT.ravel()[cells], FF=FF.astype(np.float32), FD=FD.astype(np.float16),
             pts=pts, plat=_r2lat(pts[:, 1], gy0), cls=cls, depth=depth)
    log("HR static done: weights", Wm.nnz, "fetch table", FF.shape)


def small_tables(path):
    """hr_transfer.npz as one small file (6 MB) for a snapshot: whole degrees (all the forecast uses), transfer to 0.005, depth to 0.1 m."""
    import lzma
    T = np.load(PATHS.cache / "hr_transfer.npz"); RS = T["RS"]; ok = np.isin(RS, [0, 1, 3]); by = lambda a: np.concatenate([(a & 255).astype(np.uint8).ravel(), (a >> 8).astype(np.uint8).ravel()])
    q = lambda k, f: np.where(ok, np.round(T[k].astype(np.float32) * f), 0).astype(np.uint16)
    head = np.array(RS.shape, np.int32).tobytes(); body = np.where(ok | (RS == 5), RS, 2).astype(np.uint8).tobytes() + by(q("RD", .01) % 360).tobytes() + by(q("RK", 200)).tobytes() + by(q("RM", 10)).tobytes()
    open(path, "wb").write(lzma.compress(head + body, preset=6))


def restore_tables(path, log=print):
    """The other way round, on a new machine: writes hr_transfer.npz, and lets the fetch lines of an older hr_static.npz run on to the coast."""
    import lzma
    c = PATHS.cache; b = lzma.decompress(open(path, "rb").read()); sh = tuple(np.frombuffer(b[:12], np.int32)); n = int(np.prod(sh)); a = np.frombuffer(b[12:], np.uint8)
    q = lambda k: (a[n * (1 + 2 * k):n * (2 + 2 * k)].astype(np.uint16) | (a[n * (2 + 2 * k):n * (3 + 2 * k)].astype(np.uint16) << 8)).reshape(sh)
    np.savez_compressed(c / "hr_transfer.npz", RS=a[:n].reshape(sh), RD=(q(0) * 100).astype(np.uint16), RK=(q(1) / 200).astype(np.float16), RM=(q(2) / 10).astype(np.float16))
    S = dict(np.load(c / "hr_static.npz"))
    if (S["FF"] < 0).any() and float(S["FF"].min()) > -SHADOW_M + 100:
        S["FF"] = extend_fetch(S["FF"].astype(np.float32), S["clon"], S["clat"], log).astype(np.float16); np.savez_compressed(c / "hr_static.npz", **S)
    log("MAB-HR tables ready")


def extend_fetch(FF, clon, clat, log=print):
    """Fetch lines that left the grid over water (negative) go on along the regional coast; land within 60 km ends them."""
    FF = np.array(FF, np.float32); i, k = np.nonzero(FF < 0); L = -FF[i, k]; az = k * 360.0 / FF.shape[1]
    lat = clat[i] + L * np.cos(np.radians(az)) / 111200; lon = clon[i] + L * np.sin(np.radians(az)) / (111320 * np.cos(np.radians(clat[i])))
    d = beyond(lon, lat, az); hit = (d >= 0) & (L + np.maximum(d, 0) <= SHADOW_M); FF[i[hit], k[hit]] = L[hit] + d[hit]; FF[i[~hit], k[~hit]] = -SHADOW_M
    log("fetch lines to the open sea", round(float((FF < 0).mean()), 3), "; ended by land beyond the grid", round(float(hit.mean()), 3))
    return FF


def _r2lat(y, gy0, Z=14):
    Yp = 2 * np.asarray(y, float) + 1 + gy0; n = 2**Z * 256
    return np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * Yp / n))))


# ------------------------------------------------------------------ wind sea in finite depth (Young & Verhagen 1996)
def young_verhagen(U, F, d):
    U = np.maximum(U, 0.5); dl = G * np.maximum(d, 0.2) / U**2; ch = G * np.maximum(F, 1.0) / U**2
    A1 = 0.493 * dl**0.75; B1 = 3.13e-3 * ch**0.57; A2 = 0.331 * dl**1.01; B2 = 5.215e-4 * ch**0.73
    eps = 3.64e-3 * (np.tanh(A1) * np.tanh(B1 / np.tanh(A1))) ** 1.74
    nu = 0.133 * (np.tanh(A2) * np.tanh(B2 / np.tanh(A2))) ** -0.37
    return 4 * np.sqrt(eps * U**4 / G**2), U / (G * nu) * 1.0    # Hs (m), Tp (s) = 1/fp


# ------------------------------------------------------------------ buoy correction (incoming part of 44091, by band)
def buoy_band_correction(gw, gws, log=print, station="44091", lon=-73.769, lat=39.772, az=108.0):
    """Energy ratio obs/model per frequency band for the shoreward-travelling part of the spectrum, from the buoy's
    directional spectrum (r1, r2, alpha1, alpha2) over the last 12 h of this model run. Returns (ratios, detail)."""
    import re
    from .net import get
    TH = np.arange(0, 360, 5.0); w = np.clip(np.cos(np.radians(TH - az)), 0, None)
    def rows(ext):
        out = {}
        for line in get(f"https://www.ndbc.noaa.gov/data/realtime2/{station}.{ext}", 60).text.splitlines():
            if line.startswith("#"):
                continue
            p = line.split(); t = dt.datetime(int(p[0]), int(p[1]), int(p[2]), int(p[3]), int(p[4]), tzinfo=UTC).timestamp()
            pr = re.findall(r"([-\d.]+)\s+\(([\d.]+)\)", line); out[t] = (np.array([float(a) for a, b in pr]), np.array([float(b) for a, b in pr]))
        return out
    S = {e: rows(e) for e in ["data_spec", "swdir", "swdir2", "swr1", "swr2"]}
    now = dt.datetime.now(UTC).timestamp(); obs = {}
    for t, (e, f) in S["data_spec"].items():
        if t < now - 13 * 3600 or any(t not in S[k] for k in ["swdir", "swdir2", "swr1", "swr2"]):
            continue
        a1, a2, r1, r2 = (np.radians(S["swdir"][t][0]), np.radians(S["swdir2"][t][0]), S["swr1"][t][0], S["swr2"][t][0])
        Dd = np.clip((0.5 + r1[:, None] * np.cos(np.radians(TH)[None] - a1[:, None]) + r2[:, None] * np.cos(2 * (np.radians(TH)[None] - a2[:, None]))) / np.pi, 0, None)
        Dd /= np.maximum(Dd.sum(1, keepdims=True) * np.radians(5), 1e-9)
        ed = np.concatenate([[f[0] - (f[1] - f[0]) / 2], (f[1:] + f[:-1]) / 2, [f[-1] + (f[-1] - f[-2]) / 2]]); df = np.diff(ed)
        ein = (np.clip(e, 0, None)[:, None] * Dd * w[None]).sum(1) * np.radians(5) * df
        obs[t] = [float(ein[(f >= lo) & (f < hi)].sum()) for lo, hi in BANDS]
    fine = np.round(np.arange(0.035, 0.3001, 0.005), 4)
    mod = {}
    for i, t in enumerate(gw["tms"]):
        if t > now or t < now - 13 * 3600:
            continue
        g = lambda k: float(model_at(gw, gws, k, np.array([lon]), np.array([lat]), i)[0])
        E = np.zeros((len(fine), len(TH)))
        for hk, tk, dk, s in [("sw1h", "sw1t", "sw1d", 15), ("sw2h", "sw2t", "sw2d", 15), ("wwh", "wwt", "wwd", 4)]:
            H, Tm, Dg = g(hk), g(tk), g(dk)
            if not (np.isfinite(H) and np.isfinite(Tm) and np.isfinite(Dg)) or H < .02:
                continue
            ef = jonswap(fine, 1 / (1.2 * Tm)); dd = np.radians((TH - Dg + 180) % 360 - 180); Dd = np.cos(dd / 2) ** (2 * s); Dd /= Dd.sum() * np.radians(5)
            E += H**2 / 16 * ef[:, None] * Dd[None]
        ein = (E * w[None]).sum(1) * np.radians(5) * 0.005
        mod[t] = [float(ein[(fine >= lo) & (fine < hi)].sum()) for lo, hi in BANDS]
    # only bands where both the buoy and the model hold real energy (band Hs >= ~0.13 m): a ratio of two near-zeros
    # would wrongly damp (or blow up) a new swell that has not reached the buoy yet
    ratios = []
    for b in range(len(BANDS)):
        rr = []
        for t, mv in mod.items():
            near = [o[b] for to, o in obs.items() if abs(to - t) <= 2700]
            if near and mv[b] > 1e-3 and np.mean(near) > 1e-3:
                rr.append(np.mean(near) / mv[b])
        ratios.append(float(np.clip(np.median(rr), 0.35, 2.5)) if rr else 1.0)
    log("buoy", station, "incoming-energy ratio by band (obs/model):", [round(r, 2) for r in ratios], "from", len(mod), "model times")
    return ratios


def band_factor(freqs, ratios):
    out = np.ones(len(freqs))
    for (lo, hi), r in zip(BANDS, ratios):
        out[(freqs >= lo) & (freqs < hi)] = r
    return out


# ------------------------------------------------------------------ forecast
def forecast(log=print):
    from scipy.sparse import load_npz
    c = PATHS.cache; S_ = np.load(c / "hr_static.npz"); Wm = load_npz(c / "hr_interp.npz"); T = np.load(c / "hr_transfer.npz")
    RS, RK, RM = T["RS"], T["RK"].astype(np.float32), T["RM"].astype(np.float32)
    RD = T["RD"].astype(np.float32) / 100 if T["RD"].dtype == np.uint16 else T["RD"].astype(np.float32)   # compact files store centi-degrees
    pts = S_["pts"]; plat = S_["plat"]; ncell = len(S_["cells"]); npnt = len(pts)
    from . import spec
    gw, gws = load_model("gfswave", raw=True); TT = gw["tms"]; nt = len(TT); now = dt.datetime.now(UTC).timestamp()
    try:
        nw, nws = load_model("nwps", raw=True)
    except FileNotFoundError:
        nw = nws = None
    try:
        corr = spec.buoy_correction(gw, gws, nw, nws, log)
    except Exception as e:
        log("buoy correction skipped", repr(e)[:120]); corr = dict(r_in=[1.0] * len(spec.BANDS), r_out=1.0, r_tot=1.0, t_obs=now, station="44091", bands_hz=spec.BANDS, fade_h=spec.FADE_H)
    nest_log = []
    # offshore spectra on the GFS-Wave rows along the east edge
    rows_lat = np.unique(np.round((plat - 39.0) * 6) / 6 + 39.0); rows_lat = np.arange(rows_lat.min(), rows_lat.max() + 0.01, 1 / 6)
    # every point takes the spectrum of its own latitude, blended between the two rows around it (1/48 degree, 2.3 km):
    # with the nearest row alone the map stepped by up to 0.2 m half-way between two rows
    SUB = 8; nrow = (len(rows_lat) - 1) * SUB + 1; fr_ = np.arange(nrow) / SUB; r0_ = np.minimum(fr_.astype(int), max(len(rows_lat) - 2, 0)); r1_ = np.minimum(r0_ + 1, len(rows_lat) - 1); rw_ = (fr_ - r0_).astype(np.float32)
    mix = lambda a: a[r0_] * (1 - rw_).reshape((-1,) + (1,) * (a.ndim - 1)) + a[r1_] * rw_.reshape((-1,) + (1,) * (a.ndim - 1))
    prow = np.clip(np.round((plat - rows_lat[0]) * 6 * SUB).astype(int), 0, nrow - 1)
    TH = np.arange(360.0); fine = np.linspace(0.03, 0.3, 541)
    valid = np.isin(RS, [0, 1, 3]); thidx = np.round(RD).astype(np.int16) % 360
    launch = (90 + AN) % 360; lx, ly = np.sin(np.radians(launch)), np.cos(np.radians(launch))
    dA, dF = np.radians(AN[1] - AN[0]), FR[1] - FR[0]
    # tide (Atlantic City / Sandy Hook blend) for the depth caps
    t0 = dt.datetime.fromtimestamp(TT[0], UTC) - dt.timedelta(hours=1); hrs = int((TT[-1] - TT[0]) / 3600) + 3
    try:
        tA, vA = tide_predictions("8534720", t0, hrs); tS, vS = tide_predictions("8531680", t0, hrs)
        wl = np.clip((plat.mean() - 39.355) / (40.467 - 39.355), 0, 1); ETA = np.interp(TT, tA, vA) * (1 - wl) + np.interp(TT, tS, vS) * wl
    except Exception as e:
        log("tide skipped", repr(e)[:100]); ETA = np.zeros(nt)
    # winds at display cells
    clon, clat, cdep, FF, FD = S_["clon"], S_["clat"], S_["cdepth"].astype(np.float32), S_["FF"], S_["FD"].astype(np.float32)
    WU = np.full((nt, ncell), np.nan, np.float32); WV = np.full((nt, ncell), np.nan, np.float32); wsrc = [""] * nt
    for mid in ["gfs", "rrfs", "hrrr"]:
        try:
            mm, ms = load_model(mid)
        except FileNotFoundError:
            continue
        for i, t in enumerate(TT):
            j = int(np.argmin(np.abs(mm["tms"] - t)))
            if abs(mm["tms"][j] - t) <= 1.6 * 3600:
                u = model_bil(mm, ms, "u", clon, clat, j); v = model_bil(mm, ms, "v", clon, clat, j)
                ok = np.isfinite(u) & np.isfinite(v); WU[i, ok] = u[ok]; WV[i, ok] = v[ok]; wsrc[i] = mm["name"]
    ang = np.radians(np.arange(NDIR) * 360 / NDIR)
    out_hs = np.full((nt, ncell), np.nan, np.float32); out_tp = np.full((nt, ncell), np.nan, np.float32); out_dir = np.full((nt, ncell), np.nan, np.float32)
    out_ww = np.zeros((nt, ncell), np.float32); out_sw = np.zeros((nt, ncell), np.float32); out_pw = np.full((nt, ncell), np.nan, np.float32)
    gidx = (prow[:, None, None], np.arange(len(FR))[None, :, None], thidx)
    for i in range(nt):
        cgrid = spec.correction_grid(corr, FR, TH, (TT[i] - corr["t_obs"]) / 3600)
        # --- offshore spectra per GFS row: calibrated shape, nested in NWPS, buoy-corrected
        Eoff = np.zeros((len(rows_lat), len(FR), 360), np.float32); Esw = np.zeros_like(Eoff); Hoff = np.zeros(len(rows_lat)); ftail = np.full(len(rows_lat), np.nan); rT = np.ones(len(rows_lat))
        for r, la in enumerate(rows_lat):
            parts = spec.partitions(gw, gws, spec.LONB, la, i)
            wn = spec.nest_weight(nw, TT[i]); fs, fw = spec.nest_factors(parts, *spec.nwps_at(nw, nws, spec.LONB, la, TT[i]), wn); nest_log.append((fs, fw))
            E = spec.spectrum(parts, FR, TH, fs, fw) * cgrid; Eoff[r] = E
            Esw[r] = spec.spectrum([p for p in parts if p[0] == "sw"], FR, TH, fs, fw) * cgrid
            Hoff[r] = 4 * math.sqrt(max(E.sum() * np.radians(1) * dF, 0)); ftail[r] = spec.tail_fp(parts, FR, fs, fw)
            tp_off = 1 / float(spec.peak_freq(E.sum(1)[None], FR, ftail[r])[0]) if E.sum() > 0 else np.nan
            rT[r] = spec.period_factor(tp_off, spec.nwps_tp_at(nw, nws, spec.LONB, la, TT[i])) ** wn
        Eoff, Esw, rT = mix(Eoff), mix(Esw), mix(rT); Hoff = 4 * np.sqrt(np.maximum(Eoff.sum((1, 2)) * np.radians(1) * dF, 0)); ftail = ftail[np.round(fr_).astype(int)]
        # --- rays -> energy at the points
        cap = np.minimum(1.0, (GAMMA_CAP * np.maximum(RM + ETA[i], 0.05)) ** 2 / np.maximum(Hoff[prow], 0.05)[:, None, None] ** 2) * RK * valid
        En = Eoff[gidx] * cap; Ensw = Esw[gidx] * cap
        Ef = En.sum(2) * dA; m0 = Ef.sum(1) * dF; m0sw = Ensw.sum((1, 2)) * dA * dF
        Ex = (En * lx[None, None]).sum((1, 2)); Ey = (En * ly[None, None]).sum((1, 2))
        tpk = rT[prow] / spec.peak_freq(Ef, FR, ftail[prow])         # nested in NWPS's peak period as well
        # --- interpolate to display cells (energy linear; direction as energy-weighted vector; period energy-weighted)
        P0 = lambda a: Wm @ np.r_[a, 0.0]
        m0c = P0(m0); exc = P0(Ex); eyc = P0(Ey); tpc = P0(tpk * m0) / np.maximum(m0c, 1e-9); m0swc = P0(m0sw)
        # --- local wind sea, fetch-limited over land-bounded fetches
        u, v = WU[i], WV[i]; U = np.hypot(u, v); wfrom = (np.degrees(np.arctan2(-u, -v)) + 360) % 360
        k0 = np.round(wfrom / (360 / NDIR)).astype(int) % NDIR; ii = np.arange(ncell)
        num = np.zeros(ncell); den = np.zeros(ncell); dsum = np.zeros(ncell); po = np.zeros(ncell); ps = 0.0
        for dk in range(-9, 10):                                       # share of the wind sea's directions (cos^2s, as in the spectrum) that comes over open water
            wl_ = math.cos(math.radians(dk * 360 / NDIR) / 2) ** (2 * spec.CAL["s_ww"]); po += wl_ * (FF[ii, (k0 + dk) % NDIR] < 0); ps += wl_
        landp = 1 - po / ps
        for dk, wgt in [(-2, math.cos(math.radians(20))), (-1, math.cos(math.radians(10))), (0, 1.0), (1, math.cos(math.radians(10))), (2, math.cos(math.radians(20)))]:
            kk = (k0 + dk) % NDIR; F_ = np.abs(FF[ii, kk]); num += F_ * wgt**2; den += wgt; dsum += FD[ii, kk] * wgt
        Feff = num / den; dmean = dsum / den
        hw, tw = young_verhagen(np.nan_to_num(U, nan=0.0), Feff, dmean)
        # rays from land carry nothing, so wind sea running off the coast or along it over a land-bounded fetch is grown here, in any
        # depth, by the share of directions that land takes: going from nothing to all of it, not at a line where the wind clears a cape
        hw = np.where(np.isfinite(U) & (landp > .02), hw * np.sqrt(landp), 0.0); tw = np.where(hw > 0, tw, np.nan)
        # --- combine, depth cap with tide
        hs_r = 4 * np.sqrt(np.maximum(m0c, 0)); hs = np.sqrt(hs_r**2 + hw**2)
        hcap = GAMMA_CAP * np.maximum(cdep + ETA[i], 0.0); hs_c = hs / (1 + (hs / np.maximum(hcap, 1e-3)) ** 4) ** 0.25
        scale = np.where(hs > 1e-6, hs_c / np.maximum(hs, 1e-6), 0)
        dirr = (np.degrees(np.arctan2(exc, eyc)) + 360) % 360
        dmain = np.where(hw > hs_r, (wfrom + 0) % 360, dirr)               # FROM direction of the dominant part
        out_hs[i] = hs_c; out_ww[i] = hw * scale; out_sw[i] = 4 * np.sqrt(np.maximum(m0swc, 0)) * scale
        # wave power: energy flux at the local depth + tide, the same formula as the other maps (models.wave_power)
        tpp = np.where(hw > hs_r, tw, tpc)
        out_pw[i] = wave_power(hs_c, np.nan_to_num(tpp, nan=8.0), np.maximum(cdep + ETA[i], 0.3))
        out_tp[i] = np.where(hw > hs_r, tw, np.where(m0c > 1e-6, tpc, np.nan)); out_dir[i] = np.where(hs_c > 0.02, dmain, np.nan)
        out_hs[i, cdep + ETA[i] < 0.05] = np.nan
    # --- write as a viewer model (regular lat/lon grid; land is NaN; values bleed one cell onto land so the coast has no gap under the land layer)
    D = DISP; G_ = dict(lon0=D["lon0"], lat1=D["lat1"], dlon=D["dlon"], dlat=D["dlat"], nx=D["nx"], ny=D["ny"])
    cells = S_["cells"]; frames = []
    def grid_of(a):
        g = np.full(D["nx"] * D["ny"], np.nan, np.float32); g[cells] = a; g = g.reshape(D["ny"], D["nx"])
        for _ in range(2):   # dilate onto adjacent land cells
            m = ~np.isfinite(g); acc = np.zeros_like(g); cnt = np.zeros_like(g)
            for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                sh = np.roll(np.roll(g, dy, 0), dx, 1); ok = np.isfinite(sh); acc[ok] += sh[ok]; cnt[ok] += 1
            fill = m & (cnt > 0); g[fill] = acc[fill] / cnt[fill]
        return g
    for i in range(nt):
        d = np.full(D["nx"] * D["ny"], np.nan, np.float32); d[cells] = out_dir[i]; d = d.reshape(D["ny"], D["nx"])
        frames.append(dict(hs=grid_of(out_hs[i]), tp=grid_of(out_tp[i]), dir=d, sw=grid_of(out_sw[i]), wwh=grid_of(out_ww[i]), pw=grid_of(out_pw[i])))
    Q.setdefault("hs", (0.0, 0.05))
    meta = dict(id="hr", name="MAB-HR (ours)", org="This project", kind="wave", res="128 m (ray-traced, buoy-corrected)", cycle=gw["cycle"], grid=G_,
                times=gw["times"], vars=[dict(key="hs", name="Significant wave height", units="m"), dict(key="tp", name="Peak period", units="s"),
                                         dict(key="dir", name="Peak direction (from)", units="deg"), dict(key="sw", name="Combined swell height", units="m"),
                                         dict(key="wwh", name="Local wind chop", units="m"), dict(key="pw", name="Wave energy flux (power)", units="kW/m")],
                buoy_correction=dict(station=corr["station"], shoreward_energy_ratio_by_band=[round(r, 3) for r in corr["r_in"]], seaward_energy_ratio=round(corr["r_out"], 3), total_energy_ratio=round(corr.get("r_tot", 1.0), 3),
                                     bands_hz=corr["bands_hz"], fade_h=corr["fade_h"]),
                nesting=dict(model="NWPS", swell_factor_median=round(float(np.median([a for a, b in nest_log])), 3), windsea_factor_median=round(float(np.median([b for a, b in nest_log])), 3)),
                spectrum_shape=spec.CAL, wind=wsrc)
    write_model("hr", meta, frames, 1)
    log("MAB-HR", nt, "steps;", ncell, "water cells; nested in NWPS (median swell x%.2f, wind sea x%.2f)" % (np.median([a for a, b in nest_log]), np.median([b for a, b in nest_log])))
    return corr


if __name__ == "__main__":
    if "--tables" in sys.argv:                                    # python -m mab_data.hr --tables mab-hr-rays-2026-12-23.xz
        restore_tables(sys.argv[sys.argv.index("--tables") + 1])
    elif "--static" in sys.argv:
        build_static()
    else:
        forecast()
