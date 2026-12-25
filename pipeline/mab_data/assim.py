"""Buoy correction of the wave-model maps, and the edge weights the viewer uses to join models without seams.

correct_models()
    For NWPS, GFS-Wave and ECMWF: the latest significant wave height at every wave buoy in the domain (NDBC + CDIP,
    observed within the last 3 h) is compared with the model at the same place and time. The log ratios are spread
    over the model grid by optimal interpolation (Gaussian correlation, L = 90 km, observation-to-background error
    ratio 0.35, so a lone buoy pulls its own spot about three-quarters of the way and the pull fades with distance),
    then faded with time away from the observation (e-folding 18 h, as for the MAB-HR correction). All wave heights in the frame are multiplied by
    the correction, power by its square; periods and directions are untouched. The raw model is kept in meta.

last day (inside correct_models)
    NWPS ends after six days. Over its last 24 h its map goes over into GFS-Wave, as the nesting of MAB-HR and of the surf
    forecast does (spec.nest_weight), so the heights do not jump where one model follows the other.

join (inside correct_models)
    MAB-HR corrects its whole stretch of coast with the directional spectrum of buoy 44091; the regional maps take a mean
    over all buoys around, so where the two meet they differed by up to 20 %: a box on the map. The ratio of the two along
    the open-water edge of MAB-HR is carried out into the regional map and fades with distance (Gaussian, 40 km).

edge_weights()
    A static 0-255 weight per model grid: it ramps to 0 over the last cells before the edge of the model's own domain
    (NWPS: where its outer boundary meets open ocean, 10 cells ~12 km; MAB-HR: all four sides, 24 cells ~3 km), so
    the viewer blends into the next model down instead of drawing a line where two models disagree.
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import math
import shutil
import zlib

import numpy as np
from scipy import ndimage as ndi

from .config import PATHS
from .models import Q, chunk_text, write_model

UTC = dt.timezone.utc
HEIGHTS = {"hs", "sw", "sw1h", "sw2h", "wwh", "h1214", "h1417", "h1721"}
L_KM, NOISE, TAU_H, CLIP = 90.0, 0.35, 18.0, math.log(1.7)     # same fade as the MAB-HR buoy correction, so they agree where the maps meet


def _load(mid):
    meta = json.load(open(PATHS.web_models / f"{mid}.json")); g = meta["grid"]; keys = [v["key"] for v in meta["vars"]]
    frames = []
    for f in meta["files"]:
        raw = np.frombuffer(zlib.decompress(base64.b64decode(chunk_text(f))), np.uint8).reshape(f["n"], len(keys), g["ny"], g["nx"])
        for s in raw:
            fr = {}
            for k, v, a in zip(keys, meta["vars"], s):
                x = v["offset"] + a.astype(np.float32) * v["scale"]; x[a == 255] = np.nan; fr[k] = x
            frames.append(fr)
    tms = np.array([dt.datetime.strptime(t, "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC).timestamp() for t in meta["times"]])
    return meta, frames, tms


def _bilinear(a, g, lon, lat):
    gi = (g["lat1"] - lat) / g["dlat"]; gj = (lon - g["lon0"]) / g["dlon"]
    i0, j0 = int(math.floor(gi)), int(math.floor(gj)); fi, fj = gi - i0, gj - j0; acc = wsum = 0.0
    for di, dj, w in [(0, 0, (1 - fi) * (1 - fj)), (0, 1, (1 - fi) * fj), (1, 0, fi * (1 - fj)), (1, 1, fi * fj)]:
        i, j = i0 + di, j0 + dj
        if 0 <= i < g["ny"] and 0 <= j < g["nx"] and np.isfinite(a[i, j]) and w > 0:
            acc += w * a[i, j]; wsum += w
    return acc / wsum if wsum > 0.3 else np.nan


def latest_wave_obs(max_age_h=3.0):
    B = json.load(open(PATHS.web_data / "buoys_obs.json")); now = dt.datetime.now(UTC).timestamp(); out = []
    for b in B:
        o = b.get("obs") or {}; T = o.get("time") or []; H = o.get("WVHT") or []
        for t, h in zip(reversed(T), reversed(H)):
            if h is None:
                continue
            ts = dt.datetime.strptime(t, "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC).timestamp()
            if now - ts <= max_age_h * 3600 and h >= 0.2:
                out.append(dict(id=b["id"], lon=b["lon"], lat=b["lat"], t=ts, hs=float(h)))
            break
    return out


JOIN_KM, JOIN_IN = 40.0, 30


def _join_setup(g):
    """What joins a regional map (grid g) to MAB-HR: (hr times, log-free HR heights at the points along its edge, the
    points, weights from the points to the cells near them, the cells). None without a MAB-HR map."""
    if not (PATHS.web_models / "hr.json").exists():
        return None
    meta = json.load(open(PATHS.web_models / "hr.json")); h = meta["grid"]; ih = [v["key"] for v in meta["vars"]].index("hs"); v = meta["vars"][ih]
    oc = _ocean_mask_on(h); a = JOIN_IN
    if oc is None:
        return None
    deep = ndi.distance_transform_edt(oc) * h["dlat"] * 111.2      # km from the beach
    pts = [(i, h["nx"] - a) for i in range(a, h["ny"] - a, 9)] + [(i, j) for i in (a, h["ny"] - a) for j in range(a, h["nx"] - a, 9)]
    pts = [(i, j) for i, j in pts if oc[i, j] and deep[i, j] > 2.5]
    if len(pts) < 8:
        return None
    pi, pj = np.array(pts).T; plon, plat = h["lon0"] + pj * h["dlon"], h["lat1"] - pi * h["dlat"]; H = []
    for f in meta["files"]:
        raw = np.frombuffer(zlib.decompress(base64.b64decode(chunk_text(f))), np.uint8).reshape(f["n"], len(meta["vars"]), h["ny"], h["nx"])
        for s in raw:
            q = s[ih][pi, pj]; x = v["offset"] + q.astype(np.float32) * v["scale"]; x[q == 255] = np.nan; H.append(x)
    tms = np.array([dt.datetime.strptime(t, "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC).timestamp() for t in meta["times"]])
    lons = g["lon0"] + np.arange(g["nx"]) * g["dlon"]; lats = g["lat1"] - np.arange(g["ny"]) * g["dlat"]; LON, LAT = np.meshgrid(lons, lats); kx = 111.32 * math.cos(math.radians(float(plat.mean())))
    w0, e0, s0, n0 = h["lon0"], h["lon0"] + h["nx"] * h["dlon"], h["lat1"] - h["ny"] * h["dlat"], h["lat1"]
    d = np.hypot(np.maximum(np.maximum(w0 - LON, LON - e0), 0) * kx, np.maximum(np.maximum(s0 - LAT, LAT - n0), 0) * 111.2)      # km outside the box, 0 inside
    cell = np.flatnonzero(d.ravel() < 3.2 * JOIN_KM); r = np.hypot((LON.ravel()[cell, None] - plon) * kx, (LAT.ravel()[cell, None] - plat) * 111.2).astype(np.float32)
    s = 5 + .5 * r.min(1, keepdims=True); W = np.exp(-(r / s) ** 2 / 2); W /= W.sum(1, keepdims=True); W *= np.exp(-(d.ravel()[cell, None] / JOIN_KM) ** 2 / 2)
    return tms, np.array(H), plon, plat, W.astype(np.float32), cell


def _join(J, frames, tms, g, t_from=-1e18):
    """Multiplies the heights of the regional map by the ratio MAB-HR / map found along the edge. Returns the ratios used."""
    ht, H, plon, plat, W, cell = J; used = []
    gi = np.clip(np.round((g["lat1"] - plat) / g["dlat"]).astype(int), 0, g["ny"] - 1); gj = np.clip(np.round((plon - g["lon0"]) / g["dlon"]).astype(int), 0, g["nx"] - 1)
    for fr, t in zip(frames, tms):
        if t < max(t_from, ht[0] - 5400) or t > ht[-1] + 5400:
            continue
        k = int(np.clip(np.searchsorted(ht, t) - 1, 0, len(ht) - 2)); w = float(np.clip((t - ht[k]) / (ht[k + 1] - ht[k]), 0, 1)); a = (1 - w) * H[k] + w * H[k + 1]; m = fr["hs"][gi, gj]
        ok = np.isfinite(a) & np.isfinite(m) & (a > .15) & (m > .15)
        if ok.sum() < 6:
            continue
        r = np.zeros(len(a), np.float32); r[ok] = np.clip(np.log(a[ok] / m[ok]), -.45, .45); tw = W[:, ok].sum(1)
        c = (W[:, ok] @ r[ok]) / np.maximum(tw / np.maximum(W.sum(1), 1e-9), .2); f = np.ones(g["nx"] * g["ny"], np.float32); f[cell] = np.exp(c); f = f.reshape(g["ny"], g["nx"]); used.append(float(np.exp(np.median(r[ok]))))
        for key in list(fr):
            if key in HEIGHTS:
                fr[key] = fr[key] * f
            elif key == "pw":
                fr[key] = fr[key] * f * f
    return used


def _to_gfs(frames, tms, g):
    """Over its last day the NWPS map goes over into GFS-Wave, which carries on where NWPS ends: the ratio of the two on the
    open ocean, smoothed over about 40 km and spread to the coast, comes in step by step (spec.nest_weight). Returns the
    median ratio at the last step."""
    from .spec import nest_weight
    from .surf import load_model
    try:
        gw, gs = load_model("gfswave", raw=True)
    except FileNotFoundError:
        return None
    h = gw["grid"]; ih = [v["key"] for v in gw["vars"]].index("hs"); v = gw["vars"][ih]; oc = _ocean_mask_on(h); last = None
    if oc is None:
        return None
    lon, lat = h["lon0"] + np.arange(h["nx"]) * h["dlon"], h["lat1"] - np.arange(h["ny"]) * h["dlat"]
    gi, gj = np.meshgrid((g["lat1"] - lat) / g["dlat"], (lon - g["lon0"]) / g["dlon"], indexing="ij"); I, J = np.round(gi).astype(int), np.round(gj).astype(int); ins = (I >= 0) & (J >= 0) & (I < g["ny"]) & (J < g["nx"])
    fi, fj = np.meshgrid((h["lat1"] - (g["lat1"] - np.arange(g["ny"]) * g["dlat"])) / h["dlat"], (g["lon0"] + np.arange(g["nx"]) * g["dlon"] - h["lon0"]) / h["dlon"], indexing="ij")
    for fr, t in zip(frames, tms):
        w = nest_weight(dict(tms=tms), t)
        if w >= 1 or t > gw["tms"][-1]:
            continue
        k = int(np.clip(np.searchsorted(gw["tms"], t) - 1, 0, len(gw["tms"]) - 2)); x = float(np.clip((t - gw["tms"][k]) / (gw["tms"][k + 1] - gw["tms"][k]), 0, 1)); G = []
        for s in (gs[k], gs[k + 1]):
            q = s[ih].reshape(h["ny"], h["nx"]); a = v["offset"] + q.astype(np.float32) * v["scale"]; a[q == 255] = np.nan; G.append(a)
        a = (1 - x) * G[0] + x * G[1]; m = np.full(a.shape, np.nan, np.float32); m[ins] = fr["hs"][I[ins], J[ins]]; ok = np.isfinite(a) & np.isfinite(m) & (a > .2) & (m > .2) & oc
        if ok.sum() < 20:
            continue
        r = np.where(ok, np.clip(np.log(np.where(ok, a, 1) / np.where(ok, m, 1)), -1.1, 1.1), 0); n1, d1 = ndi.gaussian_filter(r, 1.5), ndi.gaussian_filter(ok.astype(float), 1.5); n2, d2 = ndi.gaussian_filter(r, 6), ndi.gaussian_filter(ok.astype(float), 6)
        s = (n1 + .02 * n2) / np.maximum(d1 + .02 * d2, 1e-6); f = np.exp((1 - w) * ndi.map_coordinates(s, [fi, fj], order=1, mode="nearest")).astype(np.float32); last = float(np.exp(np.median(r[ok])))
        for key in list(fr):
            if key in HEIGHTS:
                fr[key] = fr[key] * f
            elif key == "pw":
                fr[key] = fr[key] * f * f
    return last


def correct_models(model_ids=("nwps", "gfswave", "ecwam"), log=print):
    obs = latest_wave_obs()
    log("buoy correction:", len(obs), "buoys with a wave height in the last 3 h")
    if not obs:
        return {}
    summary = {}
    for mid in model_ids:
        p = PATHS.web_models / f"{mid}.json"
        if not p.exists():
            continue
        meta, frames, tms = _load(mid); g = meta["grid"]
        if meta.get("assim"):
            log(mid, "already corrected; skipped")
            if mid == "nwps":
                summary["_nwps_end"] = float(tms[-1])
            continue
        resid = []
        for o in obs:
            i = int(np.argmin(np.abs(tms - o["t"])))
            if abs(tms[i] - o["t"]) > 1.6 * 3600:
                continue
            m = _bilinear(frames[i]["hs"], g, o["lon"], o["lat"])
            if np.isfinite(m) and m > 0.1:
                resid.append(dict(o, model=round(float(m), 2), r=float(np.clip(math.log(o["hs"] / m), -CLIP, CLIP))))
        if not resid:
            continue
        lons = g["lon0"] + np.arange(g["nx"]) * g["dlon"]; lats = g["lat1"] - np.arange(g["ny"]) * g["dlat"]; LON, LAT = np.meshgrid(lons, lats)
        num = np.zeros(LON.shape); den = np.full(LON.shape, NOISE)
        for r in resid:
            dx = (LON - r["lon"]) * 111.32 * np.cos(np.radians(r["lat"])); dy = (LAT - r["lat"]) * 111.32
            w = np.exp(-(dx**2 + dy**2) / (2 * L_KM**2)); num += w * r["r"]; den += w
        c0 = (num / den).astype(np.float32); t_obs = float(np.median([r["t"] for r in resid]))
        rd = PATHS.cache / "raw_models"; (rd / mid).mkdir(parents=True, exist_ok=True)      # the model's own heights stay readable for a step run again
        for f in {x["file"] for x in meta["files"]}:
            shutil.copyfile(PATHS.web_models / f, rd / f)
        shutil.copyfile(p, rd / f"{mid}.json")
        for fr, t in zip(frames, tms):
            f = np.exp(c0 * math.exp(-abs(t - t_obs) / 3600 / TAU_H))
            for k in list(fr):
                if k in HEIGHTS:
                    fr[k] = fr[k] * f
                elif k == "pw":
                    fr[k] = fr[k] * f * f
        meta["assim"] = dict(method="optimal interpolation of log(obs/model) wave height", L_km=L_KM, noise_ratio=NOISE, fade_h=TAU_H,
                             obs_time=dt.datetime.fromtimestamp(t_obs, UTC).strftime("%Y-%m-%dT%H:%MZ"),
                             buoys=[dict(id=r["id"], obs=r["hs"], model=r["model"], factor=round(math.exp(r["r"]), 2)) for r in resid])
        if mid == "nwps":
            q = _to_gfs(frames, tms, g)
            if q:
                meta["to_gfs"] = dict(hours=24, ratio_at_end=round(q, 3)); log("nwps goes over into gfswave during its last day; gfswave / nwps at the end", round(q, 2))
        if mid in ("nwps", "gfswave") and tms[-1] > t_obs:
            J = _join_setup(g); t_from = summary.get("_nwps_end", -1e18) if mid == "gfswave" else -1e18      # GFS-Wave meets MAB-HR only after NWPS has ended
            u = _join(J, frames, tms, g, t_from) if J else []
            if u:
                meta["join"] = dict(to="hr", km=JOIN_KM, ratio_first=round(u[0], 3), ratio_median=round(float(np.median(u)), 3), steps=len(u)); log(mid, "joined to MAB-HR over", len(u), "steps; ratio at its edge first", round(u[0], 2), "median", round(float(np.median(u)), 2))
        if mid == "nwps":
            summary["_nwps_end"] = float(tms[-1])
        for k in ("files",):
            meta.pop(k, None)
        for v in meta["vars"]:
            v.pop("offset", None); v.pop("scale", None)
        per = 1 if len(meta.get("times", [])) > 45 or mid in ("nwps", "hr") else len(frames)
        write_model(mid, meta, frames, per)
        summary[mid] = meta["assim"]["buoys"]
        log(mid, "corrected with", len(resid), "buoys:", ", ".join(f"{b['id']} x{b['factor']}" for b in meta["assim"]["buoys"]))
    summary.pop("_nwps_end", None)
    return summary


def _ocean_mask_on(g):
    """Open-ocean flag on a model grid from the viewer's z9 ocean mask (0 land, 1 bays, 2 ocean); None if absent."""
    p = PATHS.web_data / "oceanmask.json"
    if not p.exists():
        return None
    m = json.load(open(p)); d = np.frombuffer(zlib.decompress(base64.b64decode((PATHS.web_data / "oceanmask.txt").read_text())), np.uint8).reshape(m["h"], m["w"])
    lons = g["lon0"] + np.arange(g["nx"]) * g["dlon"]; lats = g["lat1"] - np.arange(g["ny"]) * g["dlat"]; n = 2 ** m["z"] * 256
    x = np.floor((lons + 180) / 360 * n - m["x0"]).astype(int)
    y = np.floor((1 - np.log(np.tan(np.radians(lats)) + 1 / np.cos(np.radians(lats))) / np.pi) / 2 * n - m["y0"]).astype(int)
    X, Y = np.meshgrid(x, y); ok = (X >= 0) & (Y >= 0) & (X < m["w"]) & (Y < m["h"])
    out = np.ones(X.shape, bool); out[ok] = d[Y[ok], X[ok]] == 2
    return out


def edge_weights(log=print):
    for mid, ramp, sides in [("nwps", 10, False), ("hr", 24, True)]:
        p = PATHS.web_models / f"{mid}.json"
        if not p.exists():
            continue
        meta = json.load(open(p)); g = meta["grid"]
        if sides:
            yy, xx = np.mgrid[0:g["ny"], 0:g["nx"]]; d = np.minimum.reduce([yy + .5, xx + .5, g["ny"] - .5 - yy, g["nx"] - .5 - xx]).astype(np.float32)
        else:
            _, frames, _ = _load(mid); valid = np.zeros((g["ny"], g["nx"]), bool)
            for fr in frames[:6]:
                valid |= np.isfinite(fr["hs"])
            ocean = _ocean_mask_on(g); outer = ~valid & (ocean if ocean is not None else True)
            d = ndi.distance_transform_edt(~outer).astype(np.float32)
        t = np.clip(d / ramp, 0, 1); w = np.round(255 * t * t * (3 - 2 * t)).astype(np.uint8)
        fn = f"{mid}/edge.txt"; (PATHS.web_models / fn).write_text(base64.b64encode(zlib.compress(w.tobytes(), 9)).decode("ascii"))
        meta["edge"] = dict(file=fn, cells=ramp); json.dump(meta, open(p, "w"), separators=(",", ":"))
        log(mid, "edge weights:", ramp, "cells")
