"""Forecast model ingestion onto the viewer grids.

Waves:  NWPS (NOAA Nearshore Wave Prediction System, SWAN) for WFOs MHX, AKQ, PHI, OKX, BOX with the PHI CG2/CG3 nests,
        GFS-Wave (WAVEWATCH III, Atlantic 0.16 deg, swell partitions), ECMWF IFS WAM (open data, 0.25 deg, period bands).
Wind:   HRRR and RRFS (3 km, convection-allowing), 10 m wind and gusts.

Output per model: <id>.json (grid, times, variables, quantization) + zlib-compressed uint8 frames (255 = no data),
base64-encoded as .txt so artifact hosting serves them.
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import os
import re
import zlib

import eccodes as ec
import numpy as np
from pyproj import Proj
from scipy.ndimage import map_coordinates

from .config import DOMAIN, PATHS
from .net import fetch_grib_subset, get, grib_idx, listing

UTC = dt.timezone.utc
NOM = "https://nomads.ncep.noaa.gov/pub/data/nccf/com"
Q = {"hs": (0.0, 0.05), "tp": (0.0, 0.1), "dir": (0.0, 1.5), "zos": (-2.0, 0.02), "tm": (0.0, 0.1),
     "sw1h": (0.0, 0.05), "sw1t": (0.0, 0.1), "sw1d": (0.0, 1.5), "sw2h": (0.0, 0.05), "sw2t": (0.0, 0.1), "sw2d": (0.0, 1.5),
     "wwh": (0.0, 0.05), "wwt": (0.0, 0.1), "wwd": (0.0, 1.5), "h1214": (0.0, 0.05), "h1417": (0.0, 0.05), "h1721": (0.0, 0.05),
     "u": (-31.75, 0.25), "v": (-31.75, 0.25), "gust": (0.0, 0.25), "sw": (0.0, 0.05), "pw": (0.0, 1.0)}
DERIVED = {"sw": "Combined swell height", "pw": "Wave energy flux (power)"}


def cg_at(T, h):
    """Group velocity (m/s) for period T (s) in depth h (m); deep water where h is NaN or deep (Fenton/Guo explicit k)."""
    T = np.asarray(T, float); hh = np.where(np.isfinite(h) & (np.asarray(h, float) > 0), h, 4000.0); hh = np.maximum(hh, 0.5)
    w = 2 * np.pi / np.maximum(T, 0.5); x = w * np.sqrt(hh / 9.81)
    kh = w * w * hh / 9.81 * (1 - np.exp(-x ** 2.5)) ** -0.4; c = w / (kh / hh)
    return 0.5 * (1 + 2 * kh / np.sinh(np.minimum(2 * kh, 50))) * c


def wave_power(hs, tp, depth):
    """Energy flux toward the wave crest, kW per metre: P = rho g Hs^2 / 16 * cg(Te, h), Te = 0.9 Tp, local depth h.
    The same formula for every model, so the maps join; in deep water it equals rho g^2 Hs^2 Te / (64 pi)."""
    return (1025 * 9.81 * hs ** 2 / 16 * cg_at(0.9 * tp, depth) / 1000).astype(np.float32)


def add_derived(meta: dict, frames: list[dict]):
    """Combined swell (all swell partitions together) and wave power for any wave model that has the inputs.
    Power is the energy flux with the group velocity at the local depth (see wave_power); MAB-HR writes its own."""
    keys = {v["key"] for v in meta["vars"]}
    if "sw" not in keys and "sw1h" in keys:
        for fr in frames:
            fr["sw"] = np.sqrt(np.nan_to_num(fr["sw1h"]) ** 2 + np.nan_to_num(fr.get("sw2h", 0 * fr["sw1h"])) ** 2).astype(np.float32)
            fr["sw"][~np.isfinite(fr["sw1h"])] = np.nan
        meta["vars"].append(dict(key="sw", name=DERIVED["sw"], units="m"))
    if "pw" not in keys and "hs" in keys and "tp" in keys:
        g = meta["grid"]; lons = g["lon0"] + np.arange(g["nx"]) * g["dlon"]; lats = g["lat1"] - np.arange(g["ny"]) * g["dlat"]
        try:
            from .dem import depth_at
            depth = depth_at(*np.meshgrid(lons, lats), z=9 if g["dlon"] < 0.05 else 7)
        except Exception:
            depth = np.full((g["ny"], g["nx"]), np.nan)
        for fr in frames:
            fr["pw"] = wave_power(fr["hs"], fr["tp"], depth)
        meta["vars"].append(dict(key="pw", name=DERIVED["pw"], units="kW/m"))


STEPS = list(range(0, 25)) + list(range(27, 73, 3)) + list(range(78, 145, 6))


# the global models run to 15 or 16 days: every 3 hours to day 5, every 6 to day 10, every 12 to the end
FAR = lambda first, end: first + [h for h in range(first[-1] + 6, 241, 6)] + [h for h in range(252, end + 1, 12)]


def hours_of(there, run, hours, log, name):
    """Newest run as far as it has been posted, the run before it for the days after: [(run, hour)] on the newest run's own clock.
    there(run, hour) says whether that file exists. The tail is looked up from the end, so a finished run costs one question."""
    out = [(run, h) for h in hours]
    if there(run, hours[-1]): return out
    lo, hi = 0, len(hours) - 1                       # posted up to somewhere between: files come out in order
    while hi - lo > 1:
        m = (lo + hi) // 2
        if there(run, hours[m]): lo = m
        else: hi = m
    old = run - dt.timedelta(hours=6)
    if not there(old, hours[-1]): old = run - dt.timedelta(hours=12)
    out = out[:lo + 1] + [(old, h + int((run - old).total_seconds() // 3600)) for h in hours[lo + 1:] if h + int((run - old).total_seconds() // 3600) <= 384]
    log(f"{name}: run {run:%d %HZ} to {hours[lo]} h, then the run of {old:%d %HZ}"); return out


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%MZ")


def grid(d: float):
    nx = int(round((DOMAIN.lon1 - DOMAIN.lon0) / d)) + 1; ny = int(round((DOMAIN.lat1 - DOMAIN.lat0) / d)) + 1
    lons = DOMAIN.lon0 + np.arange(nx) * d; lats = DOMAIN.lat1 - np.arange(ny) * d
    return dict(lon0=DOMAIN.lon0, lat1=DOMAIN.lat1, dlon=d, dlat=d, nx=nx, ny=ny), lons, lats


def qbytes(key, a):
    off, sc = Q[key]; b = np.round((a - off) / sc)
    return np.where(np.isfinite(b), np.clip(b, 0, 254), 255).astype(np.uint8)


_PACK: dict = {}


def chunk_text(f: dict, root=None) -> str:
    """One frame group's base64 text: a slice of its model's pack file (meta files entries carry off/len), or a whole
    old-style per-group file. The viewer reads the same slice with an HTTP Range request."""
    p = (root or PATHS.web_models) / f["file"]
    if "off" not in f:
        return p.read_text()
    key = (str(p), p.stat().st_mtime_ns)
    if key not in _PACK:
        _PACK.clear(); _PACK[key] = p.read_text()        # one pack held at a time
    return _PACK[key][f["off"]:f["off"] + f["len"]]


def _write_pack(mid: str, texts: list[str], firsts: list[int], ns: list[int]) -> list[dict]:
    """All frame groups of a model in one file (base64 strings back to back): one artifact file per model, not one per
    step, so the app stays well under the host's file limit."""
    d = PATHS.web_models / mid; d.mkdir(exist_ok=True)
    for old in d.glob("s[0-9][0-9][0-9].txt"):
        old.unlink()
    files, off = [], 0
    for t, s0, n in zip(texts, firsts, ns):
        files.append(dict(file=f"{mid}/pack.txt", first=s0, n=n, off=off, len=len(t))); off += len(t)
    (d / "pack.txt").write_text("".join(texts))
    return files


def write_model(mid: str, meta: dict, frames: list[dict], per_file: int):
    if meta.get("kind") == "wave":
        add_derived(meta, frames)
    out = PATHS.web_models; (out / mid).mkdir(exist_ok=True); texts, firsts, ns = [], [], []
    keys = [v["key"] for v in meta["vars"]]
    for s0 in range(0, len(frames), per_file):
        chunk = frames[s0:s0 + per_file]
        raw = b"".join(qbytes(k, fr[k]).tobytes() for fr in chunk for k in keys)
        texts.append(base64.b64encode(zlib.compress(raw, 6)).decode("ascii")); firsts.append(s0); ns.append(len(chunk))
    meta["files"] = _write_pack(mid, texts, firsts, ns)
    for v in meta["vars"]:
        v["offset"], v["scale"] = Q[v["key"]]
    json.dump(meta, open(out / f"{mid}.json", "w"), separators=(",", ":"))
    return meta


def read_regular(path, want=None):
    """Iterate regular lat/lon GRIB2 messages: (shortName, valid time, values north-first, grid info, message number)."""
    with open(path, "rb") as f:
        k = 0
        while True:
            h = ec.codes_grib_new_from_file(f)
            if h is None:
                break
            k += 1
            try:
                sn = ec.codes_get(h, "shortName")
                if want and sn not in want:
                    continue
                ni, nj = ec.codes_get(h, "Ni"), ec.codes_get(h, "Nj")
                la1, lo1 = ec.codes_get(h, "latitudeOfFirstGridPointInDegrees"), ec.codes_get(h, "longitudeOfFirstGridPointInDegrees")
                la2, lo2 = ec.codes_get(h, "latitudeOfLastGridPointInDegrees"), ec.codes_get(h, "longitudeOfLastGridPointInDegrees")
                v = ec.codes_get_values(h).astype(np.float32); v[v == ec.codes_get(h, "missingValue")] = np.nan; v = v.reshape(nj, ni)
                if la1 < la2:
                    v = v[::-1]; la1, la2 = la2, la1
                lo1 = lo1 - 360 if lo1 >= 180 else lo1; lo2 = lo2 - 360 if lo2 > 180 else lo2
                vd, vt = ec.codes_get(h, "validityDate"), ec.codes_get(h, "validityTime")
                valid = dt.datetime.strptime(f"{vd}{vt:04d}", "%Y%m%d%H%M").replace(tzinfo=UTC)
                dlon = ec.codes_get(h, "iDirectionIncrementInDegrees")
                yield sn, valid, v, dict(la_n=la1, la_s=la2, lo_w=lo1, ni=ni, nj=nj, dlon=dlon, dlat=(la1 - la2) / (nj - 1)), k
            finally:
                ec.codes_release(h)


def sample_nearest(v, gi, lons, lats):
    jj = np.round(((lons - gi["lo_w"]) % 360) / gi["dlon"]).astype(int); ii = np.round((gi["la_n"] - lats) / gi["dlat"]).astype(int)
    out = np.full((len(lats), len(lons)), np.nan, np.float32)
    okx = (jj >= 0) & (jj < gi["ni"]); oky = (ii >= 0) & (ii < gi["nj"])
    out[np.ix_(np.where(oky)[0], np.where(okx)[0])] = v[np.ix_(ii[oky], jj[okx])]
    return out


# ------------------------------------------------------------------ NWPS
def latest_nwps(wfo: str, grid_name: str):
    today = dt.datetime.now(UTC).date()
    for back in range(3):
        d = (today - dt.timedelta(days=back)).strftime("%Y%m%d")
        for c in sorted([c.strip("/") for c in listing(f"{NOM}/nwps/prod/er.{d}/{wfo}/") if re.fullmatch(r"\d\d/", c)], reverse=True):
            g = [f for f in listing(f"{NOM}/nwps/prod/er.{d}/{wfo}/{c}/{grid_name}/") if f.endswith(".grib2") and f".{grid_name.lower()}." in f]
            if g:
                return d, c, f"{NOM}/nwps/prod/er.{d}/{wfo}/{c}/{grid_name}/{g[0]}"
    return None


def nwps(log=print):
    srcs = []
    for wfo, gname, prio in [("mhx", "CG1", 0), ("akq", "CG1", 0), ("phi", "CG1", 0), ("okx", "CG1", 0), ("box", "CG1", 0), ("phi", "CG2", 1.0), ("phi", "CG3", 1.0)]:
        r = latest_nwps(wfo, gname)
        if not r:
            continue
        d, c, url = r; path = PATHS.cache / f"nwps_{wfo}_{gname}_{d}{c}.grib2"
        if not path.exists():
            path.write_bytes(get(url, 900).content)
        srcs.append(dict(wfo=wfo, grid=gname, cycle=f"{d}{c}", path=path, prio=prio)); log("NWPS", wfo, gname, d, c)
    phi = next(s for s in srcs if s["wfo"] == "phi" and s["grid"] == "CG1")
    t0 = dt.datetime.strptime(phi["cycle"], "%Y%m%d%H").replace(tzinfo=UTC); vtimes = [t0 + dt.timedelta(hours=h) for h in STEPS]
    G, LONS, LATS = grid(0.0125); LON2, LAT2 = np.meshgrid(LONS, LATS); vindex = {t: i for i, t in enumerate(vtimes)}
    want = {"swh": "hs", "perpw": "tp", "dirpw": "dir", "zos": "zos", "shts": "sw"}
    frames = [{k: np.full((G["ny"], G["nx"]), np.nan, np.float32) for k in want.values()} for _ in vtimes]
    best = np.full((G["ny"], G["nx"]), -1e9, np.float32)
    for s in srcs:
        per_t, gi_ref = {}, None
        for sn, valid, v, gi, _ in read_regular(s["path"], set(want)):
            if valid in vindex:
                per_t.setdefault(valid, {})[want[sn]] = sample_nearest(v, gi, LONS, LATS); gi_ref = gi
        if gi_ref is None:
            continue
        lo_e = gi_ref["lo_w"] + gi_ref["dlon"] * (gi_ref["ni"] - 1)
        edge = np.minimum.reduce([LAT2 - gi_ref["la_s"], gi_ref["la_n"] - LAT2, LON2 - gi_ref["lo_w"], lo_e - LON2]) + s["prio"]
        first = per_t[min(per_t)]; win = np.isfinite(first.get("hs", np.full_like(best, np.nan))) & (edge > best)
        best = np.where(win, edge, best)
        for valid, dd in per_t.items():
            fr = frames[vindex[valid]]
            for key, arr in dd.items():
                fr[key] = np.where(win, arr, fr[key])
    meta = dict(id="nwps", name="NWPS nearshore waves", org="NOAA/NWS", kind="wave", res="1.0–1.8 km (SWAN; PHI nests ~1 km)", cycle=iso(t0),
                cycles={f"{s['wfo']}-{s['grid']}": s["cycle"] for s in srcs}, grid=G, times=[iso(t) for t in vtimes],
                vars=[dict(key="hs", name="Significant wave height", units="m"), dict(key="tp", name="Peak period", units="s"),
                      dict(key="dir", name="Peak direction (from)", units="deg"), dict(key="zos", name="Water level (tide + surge)", units="m"),
                      dict(key="sw", name="Combined swell height", units="m")])
    return write_model("nwps", meta, frames, 1)


# ------------------------------------------------------------------ GFS-Wave
def gfswave(log=print):
    now = dt.datetime.now(UTC); cyc = None
    for back in range(0, 30, 6):
        t = (now - dt.timedelta(hours=back)).replace(minute=0, second=0, microsecond=0); t = t.replace(hour=t.hour - t.hour % 6)
        base = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{t:%Y%m%d}/{t:%H}/wave/gridded/gfswave.t{t:%H}z.atlocn.0p16"
        if get(f"{base}.f120.grib2.idx", 30) is not None:
            cyc = (t, base); break
    t0, base = cyc; G, LONS, LATS = grid(1 / 6)
    keymap = {"HTSGW": "hs", "PERPW": "tp", "DIRPW": "dir", "SWELL1": "sw1h", "SWPER1": "sw1t", "SWDIR1": "sw1d", "SWELL2": "sw2h", "SWPER2": "sw2t",
              "SWDIR2": "sw2d", "WVHGT": "wwh", "WVPER": "wwt", "WVDIR": "wwd"}
    frames, times = [], []; B = lambda t, h: f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{t:%Y%m%d}/{t:%H}/wave/gridded/gfswave.t{t:%H}z.atlocn.0p16.f{h:03d}.grib2"
    for t1, h in hours_of(lambda t, h: get(B(t, h) + ".idx", 30) is not None, t0, FAR(list(range(0, 121, 3)), 384), log, "gfswave"):
        base = B(t1, h).rsplit(".f", 1)[0]; p = PATHS.cache / f"gfswave_{t1:%Y%m%d%H}_f{h:03d}.grib2"
        if not p.exists():
            p.write_bytes(get(f"{base}.f{h:03d}.grib2").content)
        order = []
        for line in get(f"{base}.f{h:03d}.grib2.idx", 60).text.strip().splitlines():
            q = line.split(":"); var = q[3] + (q[4].split()[0] if q[3] in ("SWELL", "SWPER", "SWDIR") else ""); order.append(var)
        fr = {}
        for sn, valid, v, gi, k in read_regular(p):
            if order[k - 1] in keymap:
                fr[keymap[order[k - 1]]] = sample_nearest(v, gi, LONS, LATS); vt = valid
        frames.append(fr); times.append(vt)
    names = {"hs": "Significant wave height", "tp": "Peak period", "dir": "Peak direction (from)", "sw1h": "Primary swell height", "sw1t": "Primary swell period",
             "sw1d": "Primary swell direction (from)", "sw2h": "Secondary swell height", "sw2t": "Secondary swell period", "sw2d": "Secondary swell direction (from)",
             "wwh": "Wind-sea height", "wwt": "Wind-sea period", "wwd": "Wind-sea direction (from)"}
    meta = dict(id="gfswave", name="GFS-Wave (WAVEWATCH III)", org="NOAA/NCEP", kind="wave", res="0.16° (~15 km)", cycle=iso(t0), grid=G,
                times=[iso(t) for t in times], vars=[dict(key=k, name=n, units="m" if k.endswith("h") or k == "hs" else "s" if k.endswith("t") or k == "tp" else "deg") for k, n in names.items()])
    return write_model("gfswave", meta, frames, len(frames))


# ------------------------------------------------------------------ ECMWF WAM
def ecmwf_wam(log=print):
    now = dt.datetime.now(UTC); found = None
    for back in range(0, 48, 12):
        t = now - dt.timedelta(hours=back); t = t.replace(hour=0 if t.hour < 12 else 12, minute=0, second=0, microsecond=0)
        base = f"https://data.ecmwf.int/forecasts/{t:%Y%m%d}/{t:%H}z/ifs/0p25/wave/{t:%Y%m%d%H}0000"
        if get(f"{base}-{360 if back < 24 else 144}h-wave-fc.index", 30) is not None:
            found = (t, base); break
    t0, base = found; G, LONS, LATS = grid(0.25)
    params = {"swh": "hs", "pp1d": "tp", "mwd": "dir", "mwp": "tm", "h1214": "h1214", "h1417": "h1417", "h1721": "h1721"}
    frames, times = [], []
    for h in FAR(list(range(0, 73, 3)), 360):
        if h > 144 and get(f"{base}-{h}h-wave-fc.index", 30) is None: continue
        p = PATHS.cache / f"ecwam_{t0:%Y%m%d%H}_f{h:03d}.grib2"
        if not p.exists():
            idx = [json.loads(l) for l in get(f"{base}-{h}h-wave-fc.index", 60).text.strip().splitlines()]
            with open(p, "wb") as f:
                for rec in idx:
                    if rec["param"] in params:
                        f.write(get(f"{base}-{h}h-wave-fc.grib2", headers={"Range": f"bytes={rec['_offset']}-{rec['_offset'] + rec['_length'] - 1}"}).content)
        fr = {}
        for sn, valid, v, gi, _ in read_regular(p, set(params)):
            fr[params[sn]] = sample_nearest(v, gi, LONS, LATS); vt = valid
        frames.append(fr); times.append(vt)
    meta = dict(id="ecwam", name="ECMWF IFS wave model (WAM)", org="ECMWF open data (CC BY 4.0)", kind="wave", res="0.25° (~25 km)", cycle=iso(t0), grid=G,
                times=[iso(t) for t in times], vars=[dict(key="hs", name="Significant wave height", units="m"), dict(key="tp", name="Peak period", units="s"),
                dict(key="dir", name="Mean direction (from)", units="deg"), dict(key="tm", name="Mean period", units="s"), dict(key="h1214", name="Wave height in 12–14 s band", units="m"),
                dict(key="h1417", name="Wave height in 14–17 s band", units="m"), dict(key="h1721", name="Wave height in 17–21 s band", units="m")])
    return write_model("ecwam", meta, frames, len(frames))


# ------------------------------------------------------------------ HRRR / RRFS (Lambert conformal, grid-relative winds)
PICKS = [("UGRD", "10 m above ground"), ("VGRD", "10 m above ground"), ("GUST", "surface")]


def _lcc_regrid(path, G, LON2, LAT2, cache):
    fields, info = {}, None
    with open(path, "rb") as f:
        while True:
            h = ec.codes_grib_new_from_file(f)
            if h is None:
                break
            sn = ec.codes_get(h, "shortName"); nx, ny = ec.codes_get(h, "Nx"), ec.codes_get(h, "Ny")
            fields[{"10u": "u", "10v": "v", "gust": "gust", "u": "u", "v": "v", "i10fg": "gust"}.get(sn, sn)] = ec.codes_get_values(h).reshape(ny, nx).astype(np.float32)
            if info is None:
                info = {k: ec.codes_get(h, k) for k in ["latitudeOfFirstGridPointInDegrees", "longitudeOfFirstGridPointInDegrees", "DxInMetres", "DyInMetres",
                                                       "LaDInDegrees", "LoVInDegrees", "Latin1InDegrees", "Latin2InDegrees", "validityDate", "validityTime"]}
                try:
                    info["uvRelativeToGrid"] = ec.codes_get(h, "uvRelativeToGrid")
                except Exception:
                    info["uvRelativeToGrid"] = 1
            ec.codes_release(h)
    key = (info["latitudeOfFirstGridPointInDegrees"], info["longitudeOfFirstGridPointInDegrees"])
    if key not in cache:
        lov = info["LoVInDegrees"] - 360 if info["LoVInDegrees"] > 180 else info["LoVInDegrees"]
        p = Proj(proj="lcc", lat_1=info["Latin1InDegrees"], lat_2=info["Latin2InDegrees"], lat_0=info["LaDInDegrees"], lon_0=lov, a=6371229, b=6371229)
        lo1 = info["longitudeOfFirstGridPointInDegrees"]; lo1 = lo1 - 360 if lo1 > 180 else lo1
        x0, y0 = p(lo1, info["latitudeOfFirstGridPointInDegrees"]); x, y = p(LON2, LAT2)
        cache[key] = ((y - y0) / info["DyInMetres"], (x - x0) / info["DxInMetres"], np.radians(np.sin(np.radians(info["Latin1InDegrees"])) * (LON2 - lov)))
    ii, jj, alpha = cache[key]
    o = {k: map_coordinates(v, [ii, jj], order=1, mode="nearest").astype(np.float32) for k, v in fields.items()}
    if info["uvRelativeToGrid"]:
        u, v = o["u"], o["v"]; o["u"] = np.cos(alpha) * u + np.sin(alpha) * v; o["v"] = -np.sin(alpha) * u + np.cos(alpha) * v
    valid = dt.datetime.strptime(f"{info['validityDate']}{info['validityTime']:04d}", "%Y%m%d%H%M").replace(tzinfo=UTC)
    return o, valid


def cam_winds(mid: str, name: str, org: str, url_fn, maxh: int, steps: list[int], log=print):
    now = dt.datetime.now(UTC); cyc = None
    for back in range(36):
        t = (now - dt.timedelta(hours=back)).replace(minute=0, second=0, microsecond=0)
        if t.hour % 6:
            continue
        try:
            ok = grib_idx(url_fn(t, maxh)) is not None
        except RuntimeError as e:      # NOMADS answers 403 while a run is still posting (or when busy): try the run before
            log(f"{mid} {t:%Y-%m-%d %HZ} not readable yet ({str(e)[-12:]}); trying the run before"); ok = False
        if ok:
            cyc = t; break
    if cyc is None:
        raise RuntimeError(f"no complete {name} run in the last 36 h")
    G, LONS, LATS = grid(0.03); LON2, LAT2 = np.meshgrid(LONS, LATS); cache = {}; frames, times = [], []
    for h in steps:
        p = PATHS.cache / f"{mid}_{cyc:%Y%m%d%H}_f{h:03d}.grib2"
        if not p.exists() and not fetch_grib_subset(url_fn(cyc, h), PICKS, p):
            continue
        o, valid = _lcc_regrid(p, G, LON2, LAT2, cache); frames.append(o); times.append(valid)
    meta = dict(id=mid, name=name, org=org, kind="wind", res="3 km", cycle=iso(cyc), grid=G, times=[iso(t) for t in times],
                vars=[dict(key="u", name="10 m wind, eastward", units="m/s"), dict(key="v", name="10 m wind, northward", units="m/s"), dict(key="gust", name="Surface wind gust", units="m/s")])
    return write_model(mid, meta, frames, len(frames))


def hrrr(log=print):
    return cam_winds("hrrr", "HRRR", "NOAA/NCEP (AWS Open Data)",
                     lambda t, h: f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfsfcf{h:02d}.grib2",
                     48, list(range(0, 25)) + list(range(27, 49, 3)), log)


def rrfs(log=print):
    return cam_winds("rrfs", "RRFS", "NOAA/NCEP (NOMADS)",
                     lambda t, h: f"{NOM}/rrfs/prod/rrfs.{t:%Y%m%d}/{t:%H}/rrfs.t{t:%H}z.2dfld.3km.f{h:03d}.conus.grib2",
                     60, list(range(0, 25)) + list(range(27, 61, 3)), log)


def gfs_winds(log=print):
    """GFS 0.25° 10 m wind and gust to 16 days: fills the surf forecast past the 2-2.5 day HRRR/RRFS range."""
    now = dt.datetime.now(UTC); cyc = None
    for back in range(0, 36, 6):
        t = (now - dt.timedelta(hours=back)).replace(minute=0, second=0, microsecond=0); t = t.replace(hour=t.hour - t.hour % 6)
        base = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{t:%Y%m%d}/{t:%H}/atmos/gfs.t{t:%H}z.pgrb2.0p25"
        if grib_idx(f"{base}.f120") is not None:
            cyc = (t, base); break
    t0, base = cyc; G, LONS, LATS = grid(0.25); frames, times = [], []; B = lambda t, h: f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{t:%Y%m%d}/{t:%H}/atmos/gfs.t{t:%H}z.pgrb2.0p25.f{h:03d}"
    for t1, h in hours_of(lambda t, h: grib_idx(B(t, h)) is not None, t0, list(range(0, 121, 3)) + list(range(126, 385, 6)), log, "gfs"):
        p = PATHS.cache / f"gfs_{t1:%Y%m%d%H}_f{h:03d}.grib2"
        if not p.exists() and not fetch_grib_subset(B(t1, h), PICKS, p):
            continue
        fr = {}
        for sn, valid, v, gi, k in read_regular(p):
            key = {"10u": "u", "10v": "v", "gust": "gust", "i10fg": "gust"}.get(sn)
            if key:
                fr[key] = sample_nearest(v, gi, LONS, LATS); vt = valid
        if "u" in fr and "v" in fr:
            fr.setdefault("gust", np.hypot(fr["u"], fr["v"]) * 1.4); frames.append(fr); times.append(vt)
    meta = dict(id="gfs", name="GFS", org="NOAA/NCEP (AWS Open Data)", kind="wind", res="0.25° (~25 km)", cycle=iso(t0), grid=G, times=[iso(t) for t in times],
                vars=[dict(key="u", name="10 m wind, eastward", units="m/s"), dict(key="v", name="10 m wind, northward", units="m/s"), dict(key="gust", name="Surface wind gust", units="m/s")])
    return write_model("gfs", meta, frames, len(frames))


ALL = dict(nwps=nwps, gfswave=gfswave, ecwam=ecmwf_wam, hrrr=hrrr, rrfs=rrfs, gfs=gfs_winds)


def repack_existing():
    """Convert models written as one file per frame group into one pack per model (no refetch)."""
    for mj in sorted(PATHS.web_models.glob("*.json")):
        meta = json.load(open(mj))
        if not meta.get("files") or all("off" in f for f in meta["files"]):
            continue
        texts = [chunk_text(f) for f in meta["files"]]
        meta["files"] = _write_pack(mj.stem, texts, [f["first"] for f in meta["files"]], [f["n"] for f in meta["files"]])
        json.dump(meta, open(mj, "w"), separators=(",", ":"))
        print("repacked", mj.stem, len(texts), "groups")
