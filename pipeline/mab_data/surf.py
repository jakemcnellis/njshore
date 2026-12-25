"""Street-by-street surf forecast for the New Jersey focus coast: Manasquan Inlet to Little Egg Inlet, and since 24 Dec
2026 Longport to Brigantine (statics from surf_region.py; no satellite record or live bars there yet).

Method
  1. Break points every ~100 m along the beach (the satellite shoreline transects). For each one, the real cross-shore
     profile from the dune to the 10 m isobath: newest USACE topobathy lidar (2017; 2020/2022 at Holgate) for the beach
     and inner surf zone, NOAA CUDEM 2018v2 beyond, translated to meet the lidar where beach fills moved the shoreface.
  2. Offshore directional spectrum from GFS-Wave partitions (wind sea + two swells: JONSWAP in frequency, integrated
     over each frequency bin so short wind sea keeps its energy, cos^2s in direction, shape calibrated against buoy
     44091), nested in NOAA NWPS (scaled to NWPS's height at the same spot), then corrected toward the NDBC 44091
     directional spectrum: shoreward energy band by band, seaward energy as one number, then a small factor on the total
     (last 12 h; the correction fades over 18 h). See spec.py.
  3. Backward spectral ray tracing (as in CDIP's MOP model, O'Reilly & Guza 1991): from each 10 m point, rays for 21
     frequencies x 71 arrival angles are traced seaward over the 15 m bathymetry grid to ~25 m depth. Energy density
     E(f,theta) * c * cg is conserved along a ray, so the 10 m spectrum is the offshore spectrum mapped through the rays;
     rays that end on land are sheltered (inlets, jetties, shoals).
  4. From 10 m to the waterline: 1-D energy-flux model over that street's own profile with Thornton & Guza (1983)
     breaking (B = 1, gamma = 0.42), Snell refraction and the predicted tide. It starts from the shoreward energy flux
     at 10 m (sum of E cg cos(theta)), with the flux-weighted period and angle, so chop running along the coast does not
     count as surf; the period shown is the peak of that flux. Breaking height = the largest Hs on the
     profile; the break zone is the peak of dissipation; break type from the Iribarren number at the break.
  5. Wind from HRRR (to 48 h), RRFS (to 60 h) and GFS (to 120 h) at the 10 m point, split into onshore/offshore and
     cross-shore parts relative to that beach's own orientation.
  6. Score 0-10 = size x period x wind x break type. Wind across the beach takes off a third at 15 kt, half at 20 and
     three quarters at 30; onshore wind more; offshore wind nothing until 15 kt, then a quarter at 25 and 40% at 30.
     Experimental: not validated against surf-zone measurements.
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import math
import re
import zlib

import numpy as np

from .config import PATHS
from .models import chunk_text
from .net import get

UTC = dt.timezone.utc
G, RHO = 9.81, 1025.0
FT = 3.28084
KT = 1.94384


# ------------------------------------------------------------------ model output written by models.py
def load_model(mid: str, raw=False):
    """raw=True: the model's own heights, before the buoys pulled them (assim.correct_models keeps that copy), so that a
    step run again later never nests in heights that were corrected once already."""
    root = PATHS.web_models; meta = json.load(open(root / f"{mid}.json")); r = PATHS.cache / "raw_models"
    if raw and meta.get("assim") and (r / f"{mid}.json").exists():
        m = json.load(open(r / f"{mid}.json"))
        if m["cycle"] == meta["cycle"] and m["times"] == meta["times"]:
            root, meta = r, m
    nv, g = len(meta["vars"]), meta["grid"]; npx = g["nx"] * g["ny"]; steps = []
    for f in meta["files"]:
        txt = chunk_text(f, root)
        q = np.frombuffer(zlib.decompress(base64.b64decode(txt)), np.uint8).reshape(f["n"], nv, g["ny"], g["nx"])
        steps.extend(list(q))
    meta["tms"] = np.array([dt.datetime.strptime(t, "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC).timestamp() for t in meta["times"]])
    return meta, steps


def model_at(meta, steps, key, lon, lat, i):
    g = meta["grid"]; vi = [v["key"] for v in meta["vars"]].index(key); v = meta["vars"][vi]
    gi = (g["lat1"] - np.asarray(lat)) / g["dlat"]; gj = (np.asarray(lon) - g["lon0"]) / g["dlon"]
    a = steps[i][vi]
    i0 = np.clip(np.round(gi).astype(int), 0, g["ny"] - 1); j0 = np.clip(np.round(gj).astype(int), 0, g["nx"] - 1)
    q = a[i0, j0].astype(float); out = v["offset"] + q * v["scale"]; out[q == 255] = np.nan
    return out


def model_bil(meta, steps, key, lon, lat, i):
    """model_at between the grid points (bilinear over the valid ones): for winds, whose 25 km cells showed as squares."""
    g = meta["grid"]; vi = [v["key"] for v in meta["vars"]].index(key); v = meta["vars"][vi]; a = steps[i][vi]
    gi = np.clip((g["lat1"] - np.asarray(lat, float)) / g["dlat"], 0, g["ny"] - 1.0001); gj = np.clip((np.asarray(lon, float) - g["lon0"]) / g["dlon"], 0, g["nx"] - 1.0001)
    i0, j0 = gi.astype(int), gj.astype(int); fi, fj = gi - i0, gj - j0; num = den = 0.0
    for di, dj, w in ((0, 0, (1 - fi) * (1 - fj)), (0, 1, (1 - fi) * fj), (1, 0, fi * (1 - fj)), (1, 1, fi * fj)):
        q = a[np.minimum(i0 + di, g["ny"] - 1), np.minimum(j0 + dj, g["nx"] - 1)]; ok = q != 255; num = num + w * ok * (v["offset"] + q.astype(float) * v["scale"]); den = den + w * ok
    return np.where(den > .25, num / np.maximum(den, 1e-9), np.nan)


# ------------------------------------------------------------------ offshore spectrum from partitions
def jonswap(f, fp, gamma=3.3):
    s = np.where(f <= fp, 0.07, 0.09)
    e = f**-5 * np.exp(-1.25 * (fp / f) ** 4) * gamma ** np.exp(-((f - fp) ** 2) / (2 * s**2 * fp**2))
    return e / max(np.trapezoid(e, f), 1e-12)


def spectrum(parts, FR, TH):
    """parts: list of (Hs m, mean period s, from-direction deg, spreading s). Returns E[f, theta] in m^2/Hz/rad."""
    fine = np.linspace(0.03, 0.3, 541); E = np.zeros((len(FR), len(TH)))
    for hs, tm, d, sp in parts:
        if not np.isfinite(hs) or hs < 0.02 or not np.isfinite(tm) or not np.isfinite(d):
            continue
        fp = 1 / (1.2 * tm)
        ef = jonswap(fine, fp); ef_b = np.interp(FR, fine, ef)
        dd = np.radians((TH - d + 180) % 360 - 180); D = np.cos(dd / 2) ** (2 * sp); D /= np.trapezoid(D, np.radians(TH))
        E += (hs**2 / 16) * ef_b[:, None] * D[None, :]
    return E


# ------------------------------------------------------------------ 1-D breaking (Thornton & Guza 1983)
def disp(T, h):
    w = 2 * np.pi / T; h = np.maximum(h, 0.05); x = w * np.sqrt(h / G)
    kh = w * w * h / G * (1 - np.exp(-x**2.5)) ** -0.4; k = kh / h; c = w / k
    n = 0.5 * (1 + 2 * kh / np.sinh(np.minimum(2 * kh, 50))); return c, n * c


def surf_zone(z, dx, eta, hs0, tp, th0, B=1.0, gamma=0.42):
    """z: (P, L) profile elevations (NAVD88, m) from the 10 m point toward shore, NaN-padded; eta: (P,) water level;
    hs0, tp, th0 (rad, relative to shore normal): (P,). Returns Hs (P,L) and dissipation (P,L)."""
    P, L = z.shape; h = eta[:, None] - z
    hr = hs0 / np.sqrt(2); c0, cg0 = disp(tp, h[:, 0]); s0 = np.sin(th0) / c0
    F = RHO * G * hr**2 / 8 * cg0 * np.cos(th0)
    HS = np.full((P, L), np.nan); DS = np.zeros((P, L)); HS[:, 0] = hs0; fp = 1 / tp
    alive = np.isfinite(h[:, 0]) & (h[:, 0] > 0.1)
    for i in range(1, L):
        hi = h[:, i]; alive &= np.isfinite(hi) & (hi > 0.1)
        if not alive.any():
            break
        hs_ = np.where(alive, hi, 1.0); c, cg = disp(tp, hs_); st = np.clip(s0 * c, -0.99, 0.99); ct = np.sqrt(1 - st**2)
        F = np.where(alive, np.maximum(F, 0), 0)
        for _ in range(2):   # two half steps
            Hr = np.minimum(np.sqrt(F * 8 / (RHO * G * cg * ct)), 2 * hs_)
            r = Hr / (gamma * hs_)
            eps = 3 * np.sqrt(np.pi) / 16 * RHO * G * B**3 * fp * Hr**5 / (gamma**2 * hs_**3) * (1 - (1 + r**2) ** -2.5)
            eps = np.minimum(eps, F / (dx / 2) * 0.9); F = F - eps * dx / 2
            DS[:, i] += np.where(alive, eps / 2, 0)
        Hr = np.minimum(np.sqrt(np.maximum(F, 0) * 8 / (RHO * G * cg * ct)), 2 * hs_)
        HS[:, i] = np.where(alive, Hr * np.sqrt(2), np.nan)
    return HS, DS


def degroin(PZ, mhw=0.55, max_run=30, wet_after=10):
    """Remove narrow dry features crossed by a profile before the real beach (groins, jetties, piers, an emergent bar):
    a run above MHW of at most max_run samples (120 m) with open water again behind it is bridged by interpolating
    between the wet points on either side. The 1-D surf model would otherwise end the surf zone at a groin tip."""
    Z = PZ.copy()
    for n in range(Z.shape[0]):
        z = Z[n]; L = int(np.isfinite(z).sum()); i = 0
        while i < L:
            if z[i] >= mhw:
                j = i
                while j < L and z[j] >= mhw:
                    j += 1
                behind = z[j:j + wet_after]
                if j - i <= max_run and j < L and len(behind) == wet_after and np.all(behind < mhw) and i > 0:
                    z[i:j] = np.interp(np.arange(i, j), [i - 1, j], [z[i - 1], z[j]])
                    i = j
                    continue
                break
            i += 1
    return Z


# ------------------------------------------------------------------ scoring
def score(face_ft, tp, w_on_kt, w_x_kt, btype):
    qs = np.interp(face_ft, [0, .7, 1, 2, 3, 4, 6, 8, 12], [0, 0, .25, .55, .8, 1, 1, .9, .6])
    qp = np.interp(tp, [4, 5, 7, 9, 11], [.3, .45, .65, .85, 1])
    off = np.clip(-w_on_kt, 0, None); on = np.clip(w_on_kt, 0, None)
    # until 24 Dec 2026 a cross wind never took off more than 35%, so a 31 kt gale along the beach still scored "good"
    qw = np.where(w_on_kt <= 0, np.interp(off, [0, 15, 20, 25, 30, 40], [1, 1, .9, .75, .6, .35]), np.clip(1 - on / 14, .15, 1))
    qw = np.where(np.isfinite(w_on_kt), qw * np.interp(np.abs(w_x_kt), [0, 5, 10, 15, 20, 25, 30, 40], [1, .95, .83, .67, .5, .36, .25, .12]), .75)
    qt = np.choose(np.clip(btype, 0, 3), [.8, 1.0, .6, .4])
    return 10 * qs * qp * qw * qt


TYPES = ["spilling", "plunging", "dumping", "shorebreak"]
SHORE_BY = "onset"   # see forecast(): what decides "shorebreak"
REC_MAX = 2.8          # m at buoy 44091: the satellite passes in the record end at 2.5 (cloud, wind and foam everywhere above that)
RULE = {"replay_ac": .5}  # stretches whose break is not the peak of dissipation: see break_index()


def tide_predictions(station: str, t0: dt.datetime, hours: int):
    u = ("https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=predictions&application=mab_surf&datum=NAVD&units=metric"
         f"&time_zone=gmt&interval=h&format=json&station={station}&begin_date={t0:%Y%m%d %H:%M}&end_date={(t0 + dt.timedelta(hours=hours)):%Y%m%d %H:%M}")
    js = get(u, 60).json()["predictions"]
    t = np.array([dt.datetime.strptime(p["t"], "%Y-%m-%d %H:%M").replace(tzinfo=UTC).timestamp() for p in js]); v = np.array([float(p["v"]) for p in js])
    return t, v


# ------------------------------------------------------------------ daily forecast
def forecast(log=print):
    """Needs the static inputs built once by surf_static.py (surf_breaks.json, surf_profiles.npy, ray_transfer.npz)
    in $MAB_DATA/cache, and this run's gfswave / hrrr / rrfs / gfs model files. Writes web/data/breaks.json: the first
    stretch, then the further ones in the order of meta.stretch (the index each one starts at)."""
    out = stretch(PATHS.cache, log); out["meta"]["stretch"] = [0]
    for r in ("ac",):
        sd = PATHS.cache / f"surf_{r}"
        if not (sd / "ray_transfer.npz").exists(): continue
        try:
            from . import replay
            with replay.stretch(r) as root: more = stretch(sd, log, record=(root / "surfrecord.npz").exists(), rule=rule_of(root))
        except Exception as e: log("surf forecast of", r, "FAILED", repr(e)[:200]); continue      # noqa: BLE001 - the first stretch stands without it
        n0 = len(out["b"]); out["meta"]["stretch"].append(n0)
        for b in more["b"]: b["id"] += n0
        out["b"] += more["b"]
    json.dump(out, open(PATHS.web_data / "breaks.json", "w"), separators=(",", ":")); return out


def _name(s):
    """Names as people say them, distances in miles."""
    return re.sub(r"\b(\d+(?:\.\d+)?) km ", lambda m: f"{float(m[1]) / 1.609344:.1f} mi ", s).replace("Mc Kinley", "McKinley")


def rule_of(root) -> str:
    """How the break is read off the profile for the stretch whose satellite record lives in this folder (replay.ROOT)."""
    return RULE.get(getattr(root, "name", str(root)), "peak")


def break_index(HSx, DSx, h, rule="peak"):
    """Where the waves break on each profile (rows, from the 10 m point in): the index of the break and of its start. h: water depth.
    peak: the peak of dissipation, looked for in water under 6.5 m first, and where a tenth of it is reached.
    a number q: where that share of all breaking under 6.5 m is done, and one tenth of it for the start. For long even slopes (Absecon
    Island), where the peak jumps to the foot of the beach; q was fitted to the foam on the satellite passes (surf_region.py)."""
    ih = np.argmax(np.nan_to_num(HSx, nan=0), axis=1); dmax = DSx.max(1); near = np.where(h <= 6.5, DSx, 0); near[~np.isfinite(near)] = 0
    ib = np.where(near.max(1) > 0, np.argmax(near, axis=1), np.where(dmax > 0, np.argmax(DSx, axis=1), ih)); io = np.where(dmax > 0, np.argmax(DSx >= 0.1 * dmax[:, None], axis=1), ih)
    if rule != "peak":
        cum = np.cumsum(near, axis=1); k = cum[:, -1] > 0; at = lambda q: np.argmax(cum >= q * cum[:, -1:], axis=1); ib = np.where(k, at(rule), ib); io = np.where(k, at(.1), io)
    return ib, io


def stretch(sd, log=print, record=True, rule="peak"):
    """The forecast of one stretch of coast from its static folder; record: with the satellite record and the live bars;
    rule: how the break is read off the profile (break_index)."""
    BR = json.load(open(sd / "surf_breaks.json")); PZ = degroin(np.load(sd / "surf_profiles.npy")); RT = np.load(sd / "ray_transfer.npz")
    RS, RD, RR, FR, AN = RT["RS"], RT["RD"], RT["RR"], RT["FR"].astype(float), RT["AN"].astype(float)
    nb = len(BR); gw, gws = load_model("gfswave", raw=True); TT = gw["tms"]; nt = len(TT); TH = np.arange(0, 360, 1.0)
    lat10 = np.array([b["p10"][1] for b in BR]); lon10 = np.array([b["p10"][0] for b in BR]); lonB = np.full(nb, -73.833)
    P = {k: np.array([model_at(gw, gws, k, lonB, lat10, i) for i in range(nt)]) for k in ["wwh", "wwt", "wwd", "sw1h", "sw1t", "sw1d", "sw2h", "sw2t", "sw2d"]}
    # the parts together may not hold more than the model's own total (see spec.partitions)
    tot = np.array([model_at(gw, gws, "hs", lonB, lat10, i) for i in range(nt)]); s_ = np.sqrt(sum(np.nan_to_num(P[k]) ** 2 for k in ("wwh", "sw1h", "sw2h"))); f_ = np.where(np.isfinite(tot) & (tot > .05) & (s_ > 1.05 * tot), tot / np.maximum(s_, 1e-6), 1.0)
    for k in ("wwh", "sw1h", "sw2h"): P[k] = P[k] * f_
    # offshore spectrum: calibrated shape, nested in NWPS, directional buoy correction (see spec.py)
    from . import spec
    now = dt.datetime.now(UTC).timestamp()
    try:
        nw, nws = load_model("nwps", raw=True)
        NH = np.array([model_at(nw, nws, "hs", lonB, lat10, j) for j in range(len(nw["tms"]))]); NS = np.array([model_at(nw, nws, "sw", lonB, lat10, j) for j in range(len(nw["tms"]))])
        NHt = np.array([[np.interp(t, nw["tms"], NH[:, n], left=np.nan, right=np.nan) for n in range(nb)] for t in TT])
        NSt = np.array([[np.interp(t, nw["tms"], NS[:, n], left=np.nan, right=np.nan) for n in range(nb)] for t in TT])
    except (FileNotFoundError, ValueError):
        nw = nws = None; NHt = NSt = np.full((nt, nb), np.nan)
    try:
        corr = spec.buoy_correction(gw, gws, nw, nws, log)
    except Exception as e:
        log("buoy correction skipped", repr(e)[:120]); corr = dict(r_in=[1.0] * len(spec.BANDS), r_out=1.0, r_tot=1.0, t_obs=now, station="44091", bands_hz=spec.BANDS, fade_h=spec.FADE_H)
    CG = [spec.correction_grid(corr, FR, TH, (t - corr["t_obs"]) / 3600) for t in TT]
    okray = np.isin(RS, [0, 1]); dirIdx = np.round(RD).astype(int) % 360; dA, dF = AN[1] - AN[0], FR[1] - FR[0]   # AN is already in radians
    HS10 = np.zeros((nt, nb)); TP10 = np.full((nt, nb), np.nan); AM10 = np.zeros((nt, nb)); HE10 = np.zeros((nt, nb)); TM10 = np.full((nt, nb), np.nan)
    cg10 = disp(1 / FR, np.full(len(FR), 10.0))[1]; cosA, sinA = np.cos(AN), np.sin(AN)
    for i in range(nt):
        for n in range(nb):
            src = n if RS[n, 0, 0] != 9 else (n + 1 if n + 1 < nb else n - 1)
            parts = [(k, H, T, D) for k, H, T, D in [("ww", P["wwh"][i, n], P["wwt"][i, n], P["wwd"][i, n]), ("sw", P["sw1h"][i, n], P["sw1t"][i, n], P["sw1d"][i, n]),
                     ("sw", P["sw2h"][i, n], P["sw2t"][i, n], P["sw2d"][i, n])] if np.isfinite(H) and np.isfinite(T) and np.isfinite(D) and H >= .02]
            fs, fw = spec.nest_factors(parts, NHt[i, n], NSt[i, n], spec.nest_weight(nw, TT[i]))
            E = spec.spectrum(parts, FR, TH, fs, fw) * CG[i]; ftl = spec.tail_fp(parts, FR, fs, fw); En = np.take_along_axis(E, dirIdx[src], axis=1) * RR[src] * okray[src]; Ef = En.sum(1) * dA; m0 = Ef.sum() * dF
            if m0 > 0:
                # The beach feels the energy flux heading for it, not the height of everything present: a 4 s chop running
                # along the coast adds to Hs at 10 m but carries little toward the sand. So the surf zone gets the
                # flux-weighted period and angle, and the height that carries the same shoreward flux; the period shown
                # is the peak of that flux (the swell surfers ride).
                Fk = En * cg10[:, None] * cosA[None, :]; Ff = Fk.sum(1) * dA; Ft = Ff.sum() * dF
                HS10[i, n] = 4 * np.sqrt(m0)
                if Ft > 1e-9:
                    tm = float((Ff / FR).sum() / Ff.sum()); th = math.atan2((Fk * sinA).sum(), (Fk * cosA).sum())
                    cgm = float(disp(np.array([tm]), np.array([10.0]))[1][0])
                    HE10[i, n] = 4 * np.sqrt(Ft / (cgm * max(math.cos(th), 0.05))); TM10[i, n] = tm; AM10[i, n] = th
                    TP10[i, n] = 1 / float(spec.peak_freq(Ff, FR, ftl))
    # tide: Atlantic City and Sandy Hook predictions, blended by latitude
    t0 = dt.datetime.fromtimestamp(TT[0], UTC) - dt.timedelta(hours=1); hrs = int((TT[-1] - TT[0]) / 3600) + 3
    tA, vA = tide_predictions("8534720", t0, hrs); tS, vS = tide_predictions("8531680", t0, hrs)
    w = np.clip((lat10 - 39.355) / (40.467 - 39.355), 0, 1); ETA = np.interp(TT, tA, vA)[:, None] * (1 - w) + np.interp(TT, tS, vS)[:, None] * w
    # wind: GFS, then RRFS, then HRRR where each is available (finest wins)
    WU = np.full((nt, nb), np.nan); WV = np.full((nt, nb), np.nan); src = [""] * nt
    for mid in ["gfs", "rrfs", "hrrr"]:
        try:
            mm, ms = load_model(mid)
        except FileNotFoundError:
            continue
        for i, t in enumerate(TT):
            j = int(np.argmin(np.abs(mm["tms"] - t)))
            if abs(mm["tms"][j] - t) <= 1.6 * 3600:
                WU[i] = model_bil(mm, ms, "u", lon10, lat10, j); WV[i] = model_bil(mm, ms, "v", lon10, lat10, j); src[i] = mm["name"]
    nE = np.array([b["nE"] for b in BR]); nN = np.array([b["nN"] for b in BR]); nn = np.hypot(nE, nN); nE /= nn; nN /= nn
    WON = -(WU * nE + WV * nN) * KT; WX = (WU * -nN + WV * nE) * KT; WS = np.hypot(WU, WV) * KT; WD = (np.degrees(np.arctan2(-WU, -WV)) + 360) % 360
    # surf zone over each profile
    dx = 4.0; L = PZ.shape[1]; Z = np.repeat(PZ[None], nt, 0).reshape(nt * nb, L); eta = ETA.reshape(-1)
    tp = np.maximum(np.nan_to_num(TP10.reshape(-1), nan=8.0), 3); tmf = np.maximum(np.nan_to_num(TM10.reshape(-1), nan=8.0), 3)
    HSx, DSx = surf_zone(Z, dx, eta, np.maximum(HE10.reshape(-1), 0.01), tmf, AM10.reshape(-1))
    Hb = np.nanmax(np.nan_to_num(HSx, nan=0), axis=1); ih = np.argmax(np.nan_to_num(HSx, nan=0), axis=1)
    # The break zone is the peak of dissipation, as the method above says. Until 2026-12-17 the code used the peak of Hs,
    # which on breaking days often sits far out where shoaling tops out before any breaking: against Sentinel-2 foam on
    # 43 untouched pass days (Jan-Sep 2026) that missed the break by 181 m on average on day 1, the dissipation peak by
    # 91 m (breakscore.py, PLAN.md Phase 2). The breaking height stays the largest Hs on the profile.
    # In storm seas (12 ft and more) the first breaking happens at the 10 m line itself, up to 3 km out, and its peak could land
    # there; what people see as the break is the bars and the beach, so the peak is looked for in water under 6.5 m first.
    ib, io = break_index(HSx, DSx, eta[:, None] - Z, rule)
    h = eta[:, None] - Z; wl = np.argmax(~(h > 0.05) & np.isfinite(h), axis=1); dist = np.maximum((wl - ib) * dx, 0)
    dist_on = np.maximum((wl - io) * dx, 0)
    ix = np.arange(len(ib)); a = np.clip(ib - 3, 0, L - 1); b_ = np.clip(ib + 3, 0, L - 1)
    slope = np.abs(Z[ix, b_] - Z[ix, a]) / ((b_ - a) * dx + 1e-6); xi = slope / np.sqrt(np.maximum(Hb, .05) / (G * tp**2 / (2 * np.pi)))
    # shorebreak: SHORE_BY "onset" = the waves only start breaking within 25 m of the waterline; "peak" = the hardest
    # breaking is there (which, with the dissipation peak's shoreward bias on the Sentinel-2 test, calls far more streets
    # shorebreak). Nothing observed checks either yet: the foam detector starts 30 m out.
    bt = np.where((dist_on if SHORE_BY == "onset" else dist) < 25, 3, np.where(xi < 0.4, 0, np.where(xi < 1.2, 1, 2)))
    lo = Hb * FT; hi = Hb * 1.3 * FT; sc = score(lo, tp, WON.reshape(-1), WX.reshape(-1), bt)
    R2 = lambda x: x.reshape(nt, nb)
    iv = lambda arr, s=1: [int(round(v * s)) if np.isfinite(v) else None for v in arr]
    # The satellite record (surfrecord.py): where the outer edge of the foam sat on the clear Sentinel-2 passes since
    # 2017 whose buoy waves and tide were most like each forecast hour, in metres from the waterline. On 2026's passes
    # (record trained on 2017-2025 only) it missed by about 40 m on average, the profile model by about 90 m.
    REC = None
    try:
        from . import surfrecord
        lib = surfrecord.library() if record else None
        if lib is not None and len(lib["col"]) == nb:
            la, lo_ = surfrecord.B44091
            conds = np.array([[float(model_at(gw, gws, k, np.array([lo_]), np.array([la]), i)[0]) for k in ("hs", "tp", "dir")] for i in range(nt)])
            med, q1, q3 = surfrecord.like(lib, conds, ETA)
            for x in (med, q1, q3): x[conds[:, 0] > REC_MAX] = np.nan      # no pass in the record had such seas: the 20 nearest days would all be smaller ones
            REC = [surfrecord.to_waterline(lib, x, R2(wl), dx) for x in (med, q1, q3)]
            REC_META = dict(passes=int(len(lib["days"])), first=str(lib["days"][0]), last=str(lib["days"][-1]), k=surfrecord.K_LIKE, buoy="44091", max_hs=REC_MAX)
    except Exception as e:  # noqa: BLE001 - the forecast stands without the record
        log("surf record skipped:", repr(e)[:160])
    # Live bars (livebars.py): each street's passes of the last year shift "days like this", and its last two years
    # shift the model's break, by how far the foam has sat from each (only passes before now; tested on 2024-2026).
    LIVE = None
    try:
        from . import livebars
        LIVE = livebars.live_shifts(log=log) if record else None
        if LIVE is not None and len(LIVE["A"]) != nb:
            LIVE = None
        elif LIVE is not None and REC is not None:      # from the live water's edge: the survey's at this tide + S
            REC = [surfrecord.to_waterline(lib, x + LIVE["A"][None, :] - LIVE["S"][None, :], R2(wl), dx) for x in (med, q1, q3)]
    except Exception as e:  # noqa: BLE001 - the forecast stands without them
        log("live bars skipped:", repr(e)[:160]); LIVE = None
    shiftO = np.nan_to_num(LIVE["O"] / LIVE["c"]) if LIVE is not None else np.zeros(nb)
    shiftA = np.nan_to_num(LIVE["A"] / LIVE["c"]) if LIVE is not None else np.zeros(nb)
    shiftS = np.nan_to_num(LIVE["S"] / LIVE["c"]) if LIVE is not None else np.zeros(nb)      # the water's edge, live
    out = dict(meta=dict(built=dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), wave_cycle=gw["cycle"], times=gw["times"], buoy_correction=dict(station=corr["station"], shoreward_energy_ratio_by_band=[round(r, 3) for r in corr["r_in"]], seaward_energy_ratio=round(corr["r_out"], 3), total_energy_ratio=round(corr.get("r_tot", 1.0), 3), bands_hz=corr["bands_hz"], fade_h=corr["fade_h"]), nested_in="NWPS", spectrum_shape=spec.CAL,
                         wind=src, prof_step_m=8, method=__doc__.split("Method")[1].strip()), b=[])
    # the map point and distances are measured from where the surf meets the beach: the first mean-high-water crossing
    # coming in from the 10 m point along this profile (the static shore point can sit on the bay side of a wide island)
    MHW = 0.55
    for n, b in enumerate(BR):
        m = np.isfinite(PZ[n]) & (PZ[n] >= MHW); pz = PZ[n][np.isfinite(PZ[n])]
        xs = float(np.argmax(m) * dx) if m.any() else float(b["d10"])
        nE_, nN_ = b["nE"], b["nN"]; nn_ = math.hypot(nE_, nN_) or 1.0; lon0, lat0 = b["p10"]
        shore = [round(lon0 - xs * nE_ / nn_ / (111320 * math.cos(math.radians(lat0))), 6), round(lat0 - xs * nN_ / nn_ / 111320, 6)]
        out["b"].append(dict(id=n, name=_name(b["name"]), town=b["town"], s=shore, p=b["p10"], az=b["az"], d10=int(round(xs)), yrs=b["yrs"], sh=b["shift"], prof=iv(pz[::2], 100),
                             lo=iv(R2(lo)[:, n], 10), hi=iv(R2(hi)[:, n], 10), tp=iv(TP10[:, n], 10), ad=iv(np.degrees(AM10[:, n])), ws=iv(WS[:, n]), wd=iv(WD[:, n]),
                             won=iv(WON[:, n]), tide=iv(ETA[:, n], 100), bx=iv(np.maximum(R2(dist)[:, n] + shiftO[n] - shiftS[n], 0)), ty=[int(v) for v in R2(bt)[:, n]],
                             q=iv(R2(sc)[:, n], 10), h10=iv(HS10[:, n], 100)))
        if LIVE is not None:
            # live shifts, metres along the profile: lm the model's, lr the record's, le the water's edge ("lo"/"hi" are the wave faces)
            out["b"][-1]["lm"] = int(round(float(shiftO[n]))); out["b"][-1]["lr"] = int(round(float(shiftA[n]))); out["b"][-1]["le"] = int(round(float(shiftS[n])))
    if LIVE is not None:
        out["meta"]["live"] = dict(as_of=LIVE["as_of"], last_pass=LIVE["last"], record_days=livebars.W_REC, model_days=livebars.W_MOD,
                                   shore_days=livebars.W_SHORE,
                                   note="bx (model) and rl/r1/r3 (record) include each street's live shift lm / lr and are measured from the live water's edge (the survey's at that tide + le), metres along the profile")
    if REC is not None:
        out["meta"]["record"] = REC_META
        for n, ob in enumerate(out["b"]):
            ob["rl"], ob["r1"], ob["r3"] = (iv(np.maximum(x[:, n], 0)) for x in REC)
    log("surf forecast", nb, "breaks x", nt, "times; buoy correction shoreward", [round(r, 2) for r in corr["r_in"]], "seaward", round(corr["r_out"], 2))
    return out
