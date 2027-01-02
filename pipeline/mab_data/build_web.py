"""Assemble everything the viewer reads: buoys with model series, isobath contours, the lidar MHW line,
USGS historical shoreline-change transects and the manifest with full provenance."""
from __future__ import annotations

import datetime as dt
import io
import base64
import json
import struct
import zipfile
import zlib

import numpy as np
from pyproj import CRS, Transformer
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString
from skimage.measure import find_contours

from .config import MHW_NAVD88, PATHS
from .models import chunk_text
from .dem import O, tsize
from .net import get

USGS_REGIONS = ["NewJerseyN", "NewJerseyS", "DelmarvaN", "DelmarvaS_SVA", "LongIsland", "NewEnglandS", "MA_Islands", "CapeCod"]


def load_model(mid):
    d = PATHS.web_models; m = json.load(open(d / f"{mid}.json")); g = m["grid"]; nv = len(m["vars"])
    data = np.zeros((len(m["times"]), nv, g["ny"], g["nx"]), np.uint8)
    for f in m["files"]:
        data[f["first"]:f["first"] + f["n"]] = np.frombuffer(zlib.decompress(base64.b64decode(chunk_text(f))), np.uint8).reshape(f["n"], nv, g["ny"], g["nx"])
    return m, data


def point_series(m, data, lat, lon):
    g = m["grid"]; i = int(round((g["lat1"] - lat) / g["dlat"])); j = int(round((lon - g["lon0"]) / g["dlon"]))
    keys = [v["key"] for v in m["vars"]]; ref = keys.index("hs") if "hs" in keys else 0; best = None
    for r in range(6):
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                ii, jj = i + di, j + dj
                if 0 <= ii < g["ny"] and 0 <= jj < g["nx"] and data[0, ref, ii, jj] != 255 and (best is None or di * di + dj * dj < best[0]):
                    best = (di * di + dj * dj, ii, jj)
        if best:
            break
    if not best:
        return None
    _, ii, jj = best; out = {"time": m["times"], "cell": [round(g["lat1"] - ii * g["dlat"], 4), round(g["lon0"] + jj * g["dlon"], 4)]}
    for k, v in enumerate(m["vars"]):
        b = data[:, k, ii, jj].astype(float); val = np.where(b == 255, np.nan, v["offset"] + b * v["scale"])
        out[v["key"]] = [None if not np.isfinite(x) else round(float(x), 2) for x in val]
    if m["kind"] == "wind":
        u, v = np.array(out.pop("u"), float), np.array(out.pop("v"), float)
        out["ws"] = [None if not np.isfinite(x) else round(float(x), 1) for x in np.hypot(u, v)]
        out["wd"] = [None if not np.isfinite(x) else round(float(x)) for x in np.degrees(np.arctan2(-u, -v)) % 360]
    return out


def buoys_with_models(model_ids):
    B = json.load(open(PATHS.web_data / "buoys_obs.json")); models = {m: load_model(m) for m in model_ids}
    for b in B:
        b["models"] = {}
        for mid, (m, data) in models.items():
            if m["kind"] == "wave" and not b["wave"]:
                continue
            s = point_series(m, data, b["lat"], b["lon"])
            if s:
                b["models"][mid] = s
    json.dump(B, open(PATHS.web_data / "buoys.json", "w"), separators=(",", ":"))
    # what the map needs at start-up (positions and latest readings); the full record loads on the first buoy tap
    lite = [{k: b[k] for k in ("id", "name", "lat", "lon", "owner", "wave", "latest") if k in b} for b in B]
    for l, b in zip(lite, B):
        sp = b.get("spec") or {}
        if sp.get("time"):
            l["spec"] = {k: v[-1:] for k, v in sp.items()}
        o = b.get("obs") or {}
        if o.get("time"):   # the last 30 h, hourly at most, so the map can show each buoy's reading at the slider time
            keep, last = [], None
            cut = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=30)).strftime("%Y-%m-%dT%H:%M")
            for k, t in enumerate(o["time"]):
                if t[:16] >= cut and (last is None or t[:13] != last):
                    keep.append(k); last = t[:13]
            if keep:
                l["recent"] = {key: [o[key][k] for k in keep] for key in ("time", "WVHT", "DPD", "WSPD", "GST", "WDIR") if key in o}
    json.dump(lite, open(PATHS.web_data / "buoys_lite.json", "w"), separators=(",", ":"))


def contours_and_mhw():
    Z10 = None
    feats = []
    land = PATHS.cache / "focus_z14_land.npy"   # with the 3DEP land lidar once eo.topo() has run
    M14 = np.load(land if land.exists() else PATHS.cache / "focus_z14_mosaic.npy"); fm = json.load(open(PATHS.cache / "focus_z14_meta.json"))

    def to_ll(z, x0, y0, r, c):
        xm = -O + x0 * tsize(z) + (c + .5) * tsize(z) / 256; ym = O - y0 * tsize(z) - (r + .5) * tsize(z) / 256
        return xm / 6378137.0 * 180 / np.pi, np.degrees(2 * np.arctan(np.exp(ym / 6378137.0)) - np.pi / 2)
    if (PATHS.cache / "z10_dem.npy").exists():
        Z10 = np.load(PATHS.cache / "z10_dem.npy"); zm = json.load(open(PATHS.cache / "z10_meta.json"))
        Zs = gaussian_filter(np.nan_to_num(Z10, nan=0), 1.0)
        for d in [10, 20, 30, 40, 50, 60, 80, 100, 200, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500]:
            for c in find_contours(Zs, -d):
                if len(c) < 12:
                    continue
                ln = LineString(list(zip(*to_ll(10, zm["X0"], zm["Y0"], c[:, 0], c[:, 1])))).simplify(.0015)
                if ln.length >= .05:
                    feats.append({"type": "Feature", "properties": {"d": d, "set": "regional"}, "geometry": {"type": "LineString", "coordinates": [[round(x, 4), round(y, 4)] for x, y in ln.coords]}})
    if Z10 is None and (PATHS.web_data / "contours.json").exists():   # keep the regional contours already built
        feats = [f for f in json.load(open(PATHS.web_data / "contours.json"))["features"] if f["properties"].get("set") == "regional"]
    Ms = gaussian_filter(np.nan_to_num(M14, nan=-30), 1.0)
    for d in [2, 4, 6, 8, 10, 12, 15]:
        for c in find_contours(Ms, -d):
            if len(c) < 20:
                continue
            ln = LineString(list(zip(*to_ll(14, fm["x0"], fm["y0"], c[:, 0], c[:, 1])))).simplify(.00006)
            if ln.length >= .004:
                feats.append({"type": "Feature", "properties": {"d": d, "set": "nearshore"}, "geometry": {"type": "LineString", "coordinates": [[round(x, 5), round(y, 5)] for x, y in ln.coords]}})
    json.dump({"type": "FeatureCollection", "features": feats}, open(PATHS.web_data / "contours.json", "w"), separators=(",", ":"))
    mhw = []
    for c in find_contours(gaussian_filter(np.nan_to_num(M14, nan=-30), .6), MHW_NAVD88):
        if len(c) < 30:
            continue
        ln = LineString(list(zip(*to_ll(14, fm["x0"], fm["y0"], c[:, 0], c[:, 1])))).simplify(.00003)
        if ln.length >= .003:
            mhw.append({"type": "Feature", "properties": {}, "geometry": {"type": "LineString", "coordinates": [[round(x, 6), round(y, 6)] for x, y in ln.coords]}})
    json.dump({"type": "FeatureCollection", "features": mhw}, open(PATHS.web_data / "mhw.json", "w"), separators=(",", ":"))


def _read_shp(zbytes):
    z = zipfile.ZipFile(io.BytesIO(zbytes)); names = z.namelist(); pick = lambda ext: z.read([n for n in names if n.lower().endswith(ext)][0])
    shp, dbf, prj = pick(".shp"), pick(".dbf"), pick(".prj").decode("latin1")
    nrec, hlen, rlen = struct.unpack("<IHH", dbf[4:12]); fields, off = [], 32
    while dbf[off] != 0x0D:
        fields.append((dbf[off:off + 11].split(b"\x00")[0].decode("latin1"), chr(dbf[off + 11]), dbf[off + 16])); off += 32
    recs = []
    for r in range(nrec):
        o = hlen + r * rlen + 1; rec = {}
        for name, ft, fl in fields:
            v = dbf[o:o + fl].decode("latin1").strip(); o += fl
            if ft in "NF":
                try:
                    v = float(v)
                except ValueError:
                    v = None
            rec[name] = v
        recs.append(rec)
    geoms, off = [], 100
    while off < len(shp):
        clen = struct.unpack(">I", shp[off + 4:off + 8])[0] * 2; st = struct.unpack("<i", shp[off + 8:off + 12])[0]
        if st in (3, 13, 23):
            npart, npt = struct.unpack("<ii", shp[off + 44:off + 52]); po = off + 52 + 4 * npart
            geoms.append(np.frombuffer(shp[po:po + 16 * npt], "<f8").reshape(npt, 2))
        else:
            geoms.append(None)
        off += 8 + clen
    return recs, geoms, prj


def usgs_transects():
    out = []
    for reg in USGS_REGIONS:
        r = get(f"https://pubs.usgs.gov/of/2010/1119/data/{reg}_LT.zip", 300)
        if r is None:
            continue
        recs, geoms, prj = _read_shp(r.content); tr = Transformer.from_crs(CRS.from_wkt(prj), 4326, always_xy=True)
        key = next((k for k in recs[0] if "LRR" in k.upper()), None)
        for rec, g in zip(recs, geoms):
            if g is not None and rec.get(key) is not None:
                lo, la = tr.transform(g[:, 0], g[:, 1])
                out.append(dict(r=reg, p="LT", rate=round(rec[key], 2), a=[round(lo[0], 6), round(la[0], 6)], b=[round(lo[-1], 6), round(la[-1], 6)]))
    json.dump(out, open(PATHS.web_data / "usgs_transects.json", "w"), separators=(",", ":"))


def manifest(model_ids, sources, fresh=None, stale_h=12):
    """fresh: one row per live layer (what it shows and when the pipeline last pulled it); the viewer's data-age badge
    turns to a warning when any row's last pull is more than stale_h hours old."""
    man = dict(built=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), models=list(model_ids),
               files=dict(buoys="data/buoys.json", buoys_lite="data/buoys_lite.json", tides="data/tides.json", breaks="data/breaks.json", twl="data/twl.json", sat="data/sat_shorelines.json",
                          usgs="data/usgs_transects.json", contours="data/contours.json", mhw="data/mhw.json", sandbars="data/sandbars.json"), sources=sources)
    if fresh:
        man["fresh"] = fresh; man["stale_h"] = stale_h
    if (PATHS.web_data / "eo.json").exists():
        man["files"]["eo"] = "data/eo.json"
    # Phase 2 scoreboard (python -m mab_data.score, run apart from the refresh): always listed, because a refresh that does
    # not build it (the cloud job) must not hide the copy the app already has; the publisher never removes data files
    man["files"]["scores"] = "data/scores.json"
    man["files"]["surfrecord"] = "data/surfrecord.json"    # the street surf record (surfrecord.py), listed always for the same reason
    man["files"]["timemachine"] = "data/timemachine.json"  # the sand time machine (timemachine.py), likewise
    man["files"]["waterlevel"] = "data/waterlevel.json"    # water level and flood hours (waterlevel.py), likewise
    man["files"]["livebars"] = "data/livebars.json"        # live sandbars (livebars.py), likewise
    man["files"]["wavedepth"] = "data/wavedepth.json"      # depth from wave speed (wavedepth.py), likewise
    man["files"]["surge"] = "data/surge.json"              # storm mode: water levels (surge.py); streets, drains and tiles are static in data/storm/
    man["files"]["sandwatch"] = "data/sandwatch.json"      # sand watch (weekly.py)
    man["files"]["survey"] = "data/survey.json"            # beach surveys (survey.py), static
    man["files"]["ensemble"] = "data/ensemble.json"        # the wave ensemble at the buoys with its tested band (ensemble.py)
    man["files"]["trust"] = "data/trust.json"              # how far to trust the wind forecast (trust.py)
    man["files"]["erosion"] = "data/erosion.json"          # the storm's pull on the sand and each dune's risk (erosion.py)
    man["files"]["beach"] = "data/beach.json"              # every street's beach of today, its sandbar, its exposure, and six storms run over it (sandsim.py)
    if (PATHS.web_data / "passes.json").exists(): man["files"]["passes"] = "data/passes.json"      # every satellite pass along the beach (passes.py)
    if (PATHS.web_data / "looks.json").exists(): man["files"]["looks"] = "data/looks.json"         # clouds every 20 minutes, the coast every day (goes.py)
    if (PATHS.web_data / "twin.json").exists(): man["files"]["twin"] = "data/twin.json"            # the live beach: the water's edge by the day, the sea by the hour (twin.py)
    man["files"]["currents"] = "data/currents.json"        # measured surface currents (currents.py)
    man["files"]["reports"] = "data/reports.json"          # NWS storm reports on our shore (reports.py)
    json.dump(man, open(PATHS.web_data / "manifest.json", "w"), indent=1)
    return man
