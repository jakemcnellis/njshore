"""Phase 2 replay store: past forecasts rebuilt with no look-ahead, and the observations that score them.

Each past 00z / 12z GFS-Wave cycle counts as issued ISSUE_LAG_H hours after it starts (its 0-120 h files are all out by
then). A replayed forecast may use only what existed at that issue time: the cycle itself, buoy observations up to the
issue time, tide predictions (astronomical, known in advance) and the static bathymetry. Nothing later.

Store (cache/replay/, reused by later runs; a file already there is never fetched again):
  gfswave/YYYYMMDDHH.npz   the app's 1/6 degree GFS-Wave grid, 0-120 h every 3 h: hs tp dir, two swells, wind sea, and
                           the GFS 10 m wind (u, v) that forced it (float16, NaN on land), plus times (epoch s)
  bull/YYYYMMDDHH.json.gz  NOAA's own GFS-Wave point bulletins at the scoring buoys (hourly)
  obs/<station>.csv.gz     NDBC standard met at the scoring buoys (waves and wind), refreshed each run
  cdip/209p1_rt.nc         CDIP 209 (= NDBC 44091) directional spectra for the buoy correction, refreshed each run

  python -m mab_data.replay --days 92
"""
from __future__ import annotations

import contextlib
import argparse
import datetime as dt
import gzip
import json
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PATHS
from .net import get

UTC = dt.timezone.utc
ROOT, STATIC = PATHS.cache / "replay", PATHS.cache             # what the passes gave, and the surf statics (surf_static.py)


@contextlib.contextmanager
def stretch(region: str = ""):
    """Everything below works on a further stretch of coast (surf_region.py) while this is open: its own transects, foam, record and
    statics. Buoy readings and tides are the first stretch's (links in its folder)."""
    global ROOT, STATIC
    old = ROOT, STATIC
    if region:
        ROOT, STATIC = PATHS.cache / f"replay_{region}", PATHS.cache / f"surf_{region}"; ROOT.mkdir(parents=True, exist_ok=True)
        for d in ("obs", "tides"):
            (old[0] / d).mkdir(parents=True, exist_ok=True)          # in a new work folder the first stretch's may not be there yet: a link to nothing would stop the next call
            if not (ROOT / d).exists(): (ROOT / d).symlink_to(old[0] / d)
    try: yield ROOT
    finally: ROOT, STATIC = old
S3 = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
NDBC = "https://www.ndbc.noaa.gov/data"
CDIP209 = "https://thredds.cdip.ucsd.edu/thredds/fileServer/cdip/realtime/209p1_rt.nc"
STEPS = list(range(0, 121, 3))
ISSUE_LAG_H = 5
KEYS = {"HTSGW": "hs", "PERPW": "tp", "DIRPW": "dir", "SWELL1": "sw1h", "SWPER1": "sw1t", "SWDIR1": "sw1d", "SWELL2": "sw2h",
        "SWPER2": "sw2t", "SWDIR2": "sw2d", "WVHGT": "wwh", "WVPER": "wwt", "WVDIR": "wwd", "UGRD": "u", "VGRD": "v"}
# scoring buoys inside the app's domain that NDBC reports and NOAA writes GFS-Wave bulletins for
STATIONS = {"44065": "New York Harbor Entrance", "44025": "Long Island (Fire Island)", "44091": "Barnegat (CDIP 209)",
            "44066": "Texas Tower", "44009": "Delaware Bay", "44017": "Montauk Point", "44097": "Block Island",
            "44089": "Wallops Island", "44014": "Virginia Beach", "44100": "Duck"}
BAD = {"WVHT": 99, "DPD": 99, "APD": 99, "MWD": 999, "WSPD": 99, "GST": 99, "WDIR": 999}
# every wave buoy in the app's domain (lat, lon): the live map correction (assim.correct_models) uses whichever of them
# reported in the 3 h before a run, so the replay needs all of their readings (list as of 2026-12-17, plus the scoring
# buoys that were silent that week)
WAVE_BUOYS = {"41025": (35.026, -75.380), "41083": (35.725, -74.853), "41120": (35.258, -75.285), "44008": (40.500, -69.254),
              "44014": (36.603, -74.837), "44020": (41.497, -70.283), "44025": (40.258, -73.175), "44056": (36.200, -75.714),
              "44065": (40.368, -73.701), "44079": (36.175, -74.827), "44084": (38.537, -75.044), "44085": (41.387, -71.032),
              "44086": (36.001, -75.421), "44088": (36.612, -74.839), "44090": (41.840, -70.329), "44091": (39.772, -73.769),
              "44095": (35.750, -75.330), "44097": (40.966, -71.123), "44099": (36.915, -75.722), "44100": (36.257, -75.593),
              "44066": (39.618, -72.644), "44009": (38.461, -74.692), "44017": (40.693, -72.049), "44089": (37.756, -75.334)}


def cycles(days: int, now: dt.datetime | None = None) -> list[dt.datetime]:
    """00z and 12z cycles from `days` ago up to the newest one already issued (start + ISSUE_LAG_H) by `now`."""
    now = now or dt.datetime.now(UTC)
    last = now - dt.timedelta(hours=ISSUE_LAG_H); last = last.replace(hour=last.hour - last.hour % 12, minute=0, second=0, microsecond=0)
    n = days * 2
    return [last - dt.timedelta(hours=12 * k) for k in range(n, -1, -1)]


def cycles_between(start: dt.date, end: dt.date) -> list[dt.datetime]:
    """00z and 12z cycles from start to end (both days included)."""
    t = dt.datetime(start.year, start.month, start.day, tzinfo=UTC); out = []
    while t.date() <= end:
        out.append(t); t += dt.timedelta(hours=12)
    return out


def issue_time(t0: dt.datetime) -> dt.datetime:
    return t0 + dt.timedelta(hours=ISSUE_LAG_H)


# ------------------------------------------------------------------ GFS-Wave grids
def fetch_grid(cyc: str) -> str:
    """One cycle onto the app's 1/6 degree grid, the same sampling as models.gfswave (nearest point)."""
    from .models import grid, read_regular, sample_nearest
    out = ROOT / "gfswave" / f"{cyc}.npz"
    if out.exists():
        return "have"
    t0 = dt.datetime.strptime(cyc, "%Y%m%d%H").replace(tzinfo=UTC)
    base = f"{S3}/gfs.{t0:%Y%m%d}/{t0:%H}/wave/gridded/gfswave.t{t0:%H}z.atlocn.0p16"
    G, LONS, LATS = grid(1 / 6)
    arr = {k: np.full((len(STEPS), G["ny"], G["nx"]), np.nan, np.float32) for k in KEYS.values()}
    tmp = Path(tempfile.mkdtemp()) / "f.grib2"
    for j, h in enumerate(STEPS):
        idx, g = get(f"{base}.f{h:03d}.grib2.idx", 60), get(f"{base}.f{h:03d}.grib2", 120)
        if idx is None or g is None:
            return f"missing f{h:03d}"
        order = []
        for line in idx.text.strip().splitlines():
            q = line.split(":"); order.append(q[3] + (q[4].split()[0] if q[3] in ("SWELL", "SWPER", "SWDIR") else ""))
        tmp.write_bytes(g.content)
        for sn, valid, v, gi, k in read_regular(tmp):
            key = KEYS.get(order[k - 1])
            if key:
                arr[key][j] = sample_nearest(v, gi, LONS, LATS)
    tmp.unlink(missing_ok=True)
    times = np.array([int((t0 + dt.timedelta(hours=h)).timestamp()) for h in STEPS])
    out.parent.mkdir(parents=True, exist_ok=True); part = out.with_name(out.stem + ".part.npz")
    np.savez_compressed(part, times=times, **{k: a.astype(np.float16) for k, a in arr.items()})
    os.replace(part, out)
    return "ok"


def load_grid(cyc: str) -> dict:
    z = np.load(ROOT / "gfswave" / f"{cyc}.npz")
    return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ GFS-Wave buoy bulletins
def fetch_bulls(cyc: str) -> str:
    out = ROOT / "bull" / f"{cyc}.json.gz"
    if out.exists():
        return "have"
    t0 = dt.datetime.strptime(cyc, "%Y%m%d%H")
    texts = {}
    for sta in STATIONS:
        r = get(f"{S3}/gfs.{t0:%Y%m%d}/{t0:%H}/wave/station/bulls.t{t0:%H}z/gfswave.{sta}.bull", 60)
        if r is not None:
            texts[sta] = r.text
    if not texts:
        return "missing"
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out.with_suffix(".part"), "wt") as f:
        json.dump(texts, f)
    os.replace(out.with_suffix(".part"), out)
    return "ok"


def parse_bull(text: str, t0: dt.datetime) -> pd.DataFrame:
    """Rows of a WAVEWATCH III bulletin: valid time, total Hs, and each wave system (Hs, Tp, direction from). tp and dir
    are the biggest system's (checked 2026-12-17 against the gridded DIRPW at 44091: printed 277 = from 89-97)."""
    rows, last = [], t0
    for line in text.splitlines():
        if not line.startswith(" |"):
            continue
        cells = line.strip().strip("|").split("|")
        try:
            day, hour = (int(x) for x in cells[0].split())
            hst = float(cells[1].split()[0])
        except (ValueError, IndexError):
            continue
        t = last
        while (t.day, t.hour) != (day, hour):            # walk forward to the printed day and hour
            t += dt.timedelta(hours=1)
            if t - last > dt.timedelta(days=3):
                raise ValueError(f"bulletin time {day} {hour} not found after {last}")
        last = t
        parts = []
        for c in cells[2:]:
            v = c.replace("*", " ").split()
            if len(v) == 3:     # bulletins print the direction waves travel TO; stored here as FROM, like DIRPW and NDBC MWD
                parts.append((float(v[0]), float(v[1]), (float(v[2]) + 180) % 360))
        top = max(parts, key=lambda p: p[0]) if parts else (np.nan, np.nan, np.nan)
        rows.append(dict(time=pd.Timestamp(t), hs=hst, tp=top[1], dir=top[2], parts=parts))
    return pd.DataFrame(rows).set_index("time")


def load_bulls(cyc: str) -> dict:
    with gzip.open(ROOT / "bull" / f"{cyc}.json.gz", "rt") as f:
        return json.load(f)


# ------------------------------------------------------------------ buoy observations
def ndbc_obs(station: str, start: dt.datetime, end: dt.datetime) -> pd.DataFrame:
    """NDBC standard met for start..end: archived months, the month not yet archived, and the last 45 days (realtime2)."""
    import gzip as gz
    from .obs import MONTH_CODES, MONTHS, parse_ndbc
    parts, years_done = [], set()
    for yr in range(start.year, end.year + 1):          # a finished year comes as one file once NDBC publishes it
        if yr >= dt.datetime.now(UTC).year:
            continue
        try:
            r = get(f"{NDBC}/historical/stdmet/{station}h{yr}.txt.gz", 120, tries=2)
        except RuntimeError:
            r = None
        if r is not None:
            txt = gz.decompress(r.content).decode("latin1")
            if "WVHT" in txt[:300] or "WSPD" in txt[:300]:
                parts.append(parse_ndbc(txt)); years_done.add(yr)
    m = pd.Period(start.strftime("%Y-%m"), "M")
    while m <= pd.Period(end.strftime("%Y-%m"), "M"):
        if m.year in years_done:
            m += 1; continue
        mon, code = MONTHS[m.month - 1], MONTH_CODES[m.month - 1]
        for url in (f"{NDBC}/stdmet/{mon}/{station}{code}{m.year}.txt.gz", f"{NDBC}/stdmet/{mon}/{station}.txt"):
            try:
                r = get(url, 60, tries=2)
            except RuntimeError:
                r = None
            if r is None:
                continue
            txt = gz.decompress(r.content).decode("latin1") if url.endswith(".gz") else r.text
            if "WVHT" in txt[:300]:
                parts.append(parse_ndbc(txt)); break
        m += 1
    r = get(f"https://www.ndbc.noaa.gov/data/realtime2/{station}.txt", 60)
    if r is not None:
        parts.append(parse_ndbc(r.text))
    if not parts:
        return pd.DataFrame()
    df = pd.concat(parts)
    keep = [c for c in ["WDIR", "WSPD", "GST", "WVHT", "DPD", "APD", "MWD"] if c in df]
    df = df[keep].apply(pd.to_numeric, errors="coerce")
    for c, bad in BAD.items():
        if c in df:
            df.loc[df[c] >= bad, c] = np.nan
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]


def fetch_obs(start: dt.datetime, end: dt.datetime, log=print) -> dict:
    (ROOT / "obs").mkdir(parents=True, exist_ok=True)

    def one(sta):
        df = ndbc_obs(sta, start, end); old = load_obs(sta)      # merged into what earlier runs fetched
        if not old.empty:
            df = pd.concat([old, df]) if not df.empty else old
            df = df[~df.index.duplicated(keep="last")].sort_index()
        if not df.empty:
            df.to_csv(ROOT / "obs" / f"{sta}.csv.gz")
        return sta, len(df)
    with ThreadPoolExecutor(6) as ex:
        n = dict(ex.map(one, sorted(set(STATIONS) | set(WAVE_BUOYS))))
    log("buoy obs rows:", n)
    return n


def load_obs(station: str) -> pd.DataFrame:
    p = ROOT / "obs" / f"{station}.csv.gz"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


# ------------------------------------------------------------------ CDIP 209 (NDBC 44091) spectra
def fetch_cdip209(max_age_h: float = 6, log=print) -> Path:
    p = ROOT / "cdip" / "209p1_rt.nc"
    if p.exists() and time.time() - p.stat().st_mtime < max_age_h * 3600:
        return p
    p.parent.mkdir(parents=True, exist_ok=True)
    r = get(CDIP209, 900)
    p.with_suffix(".part").write_bytes(r.content); os.replace(p.with_suffix(".part"), p)
    log("CDIP 209 spectra:", round(len(r.content) / 1e6, 1), "MB")
    return p


# CDIP 209's archived deployments (read remotely over OPeNDAP, only the slice needed); the realtime file starts where
# d11 ends. Older deployments report 64 frequency bands, the current buoy 100: each segment keeps its own.
CDIP_ARCHIVE = [("https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/archive/209p1/209p1_d10.nc", "2022-06-10", "2024-01-12T18:00"),
                ("https://thredds.cdip.ucsd.edu/thredds/dodsC/cdip/archive/209p1/209p1_d11.nc", "2024-01-12T18:00", "2025-06-25T15:00")]
CDIP_RT_FROM = "2025-06-25T15:00"


def _cdip_segment(src, start: dt.datetime, end: dt.datetime) -> dict | None:
    import netCDF4
    with netCDF4.Dataset(src) as d:
        t = d["waveTime"][:].astype(np.int64); k = np.where((t >= start.timestamp()) & (t <= end.timestamp()))[0]
        if len(k) == 0:
            return None
        f = d["waveFrequency"][:].astype(np.float64); sl = slice(int(k[0]), int(k[-1]) + 1)
        E, a1, b1, a2, b2 = (np.ma.filled(d[v][sl].astype(np.float64), np.nan) for v in
                             ("waveEnergyDensity", "waveA1Value", "waveB1Value", "waveA2Value", "waveB2Value"))
        flag = d["waveFlagPrimary"][sl] if "waveFlagPrimary" in d.variables else np.ones(len(t[sl]))
    good = np.asarray(flag) == 1
    return dict(t=t[sl][good], f=f, e=E[good], alpha1=np.degrees(np.arctan2(b1, a1))[good] % 360,
                alpha2=(np.degrees(np.arctan2(b2, a2)) / 2)[good] % 360, r1=np.hypot(a1, b1)[good], r2=np.hypot(a2, b2)[good])


def cdip209_spectra(start: dt.datetime, end: dt.datetime) -> dict:
    """Energy density and directional moments in NDBC's form (alpha1, alpha2 = directions waves come from, degrees
    true; r1, r2) for start..end, as segments (each on its own frequency bands): {"segs": [...], "t": all times}.
    CDIP's a1, b1, a2, b2 use the 'coming from' compass convention, so alpha1 = atan2(b1, a1), alpha2 = atan2(b2, a2) / 2."""
    segs = []
    for url, lo, hi in CDIP_ARCHIVE:
        lo_, hi_ = (dt.datetime.fromisoformat(x).replace(tzinfo=UTC) for x in (lo, hi))
        if start < hi_ and end > lo_:
            s = _cdip_segment(url, max(start, lo_), min(end, hi_))
            if s is not None:
                segs.append(s)
    if end > dt.datetime.fromisoformat(CDIP_RT_FROM).replace(tzinfo=UTC):
        s = _cdip_segment(fetch_cdip209(), start, end)
        if s is not None:
            segs.append(s)
    return dict(segs=segs, t=np.concatenate([s["t"] for s in segs]) if segs else np.array([]))


# ------------------------------------------------------------------ NDBC realtime spectra (what the live app reads)
SPEC_EXT = ["data_spec", "swdir", "swdir2", "swr1", "swr2"]


def ndbc_spec_archive(station: str = "44091", log=print) -> dict:
    """The buoy's NDBC realtime2 spectra, merged into a growing archive (realtime2 keeps only 45 days). These are the
    rows the live correction reads: NDBC quantizes 44091's densities (steps of ~1/256 of the peak) and zeroes weak
    low-frequency energy that CDIP's own files keep, so a replay of the live method should read these where they exist.
    Returns {ext: {epoch s: (values, freqs)}}."""
    import re
    p = ROOT / "ndbc_spec" / f"{station}.json.gz"
    S = {e: {} for e in SPEC_EXT}
    if p.exists():
        with gzip.open(p, "rt") as f:
            raw = json.load(f)
        S = {e: {float(t): (np.array(v), np.array(fr)) for t, (v, fr) in raw.get(e, {}).items()} for e in SPEC_EXT}
    n0 = len(S["data_spec"])
    for ext in SPEC_EXT:
        r = get(f"https://www.ndbc.noaa.gov/data/realtime2/{station}.{ext}", 60)
        if r is None:
            continue
        for line in r.text.splitlines():
            if line.startswith("#"):
                continue
            q = line.split(); t = dt.datetime(int(q[0]), int(q[1]), int(q[2]), int(q[3]), int(q[4]), tzinfo=UTC).timestamp()
            pr = re.findall(r"([-\d.]+)\s+\(([\d.]+)\)", line)
            S[ext][t] = (np.array([float(a) for a, b in pr]), np.array([float(b) for a, b in pr]))
    p.parent.mkdir(parents=True, exist_ok=True); part = p.with_name(f"{p.name}.{os.getpid()}.part")   # own temp name: runs can overlap
    with gzip.open(part, "wt") as f:
        json.dump({e: {str(t): [v.tolist(), fr.tolist()] for t, (v, fr) in S[e].items()} for e in SPEC_EXT}, f)
    os.replace(part, p)
    log(f"NDBC {station} spectra archive: {len(S['data_spec'])} times ({len(S['data_spec']) - n0} new)")
    return S


def load_ndbc_spec(station: str = "44091") -> dict:
    """The archive as it stands (read only; replay.run and archive_live add to it)."""
    p = ROOT / "ndbc_spec" / f"{station}.json.gz"
    if not p.exists():
        return {e: {} for e in SPEC_EXT}
    with gzip.open(p, "rt") as f:
        raw = json.load(f)
    return {e: {float(t): (np.array(v), np.array(fr)) for t, (v, fr) in raw.get(e, {}).items()} for e in SPEC_EXT}


# ------------------------------------------------------------------ the live record (each refresh)
def _round(a, nd):
    a = np.round(np.asarray(a, float), nd)
    return [[None if not np.isfinite(x) else float(x) for x in row] for row in a]


def archive_live(log=print) -> dict:
    """What this refresh forecast, kept for scoring later: NWPS (no public archive) and MAB-HR (ours) as the app serves
    them, sampled at every wave buoy, tide gauge and every 4th break point; the per-street surf forecast and the gauges'
    water-level forecasts (NWS, P-ETSS surge on the tide) as served; and
    44091's NDBC spectra from the last 26 h (the rows the buoy correction read). One set of files per run under
    cache/replay/live/ (the cloud job pushes these and never pulls them back)."""
    from .surf import load_model, model_at
    stamp = dt.datetime.now(UTC).strftime("%Y%m%d%H%M"); live = ROOT / "live"; done = {}
    pts = {"b" + sid: (lo, la) for sid, (la, lo) in WAVE_BUOYS.items()}
    wd = PATHS.web_data
    if (wd / "tides.json").exists():
        for t in json.load(open(wd / "tides.json")):
            pts["g" + str(t["id"])] = (float(t["lon"]), float(t["lat"]))
    if (wd / "breaks.json").exists():
        for x in json.load(open(wd / "breaks.json"))["b"][::4]:
            pts["s" + str(x["id"])] = (float(x["p"][0]), float(x["p"][1]))
    lon = np.array([p[0] for p in pts.values()]); lat = np.array([p[1] for p in pts.values()])
    for mid, keys in [("nwps", ["hs", "tp", "dir", "zos", "sw"]), ("hr", ["hs", "tp", "dir", "sw", "wwh"])]:
        try:
            meta, steps = load_model(mid)
        except FileNotFoundError:
            continue
        have = [v["key"] for v in meta["vars"]]; cyc = meta["cycle"].replace("-", "").replace(":", "").replace("T", "")[:10]
        g = meta["grid"]       # model_at clamps to the grid edge: points outside the model's grid get nothing
        inside = ((lon >= g["lon0"] - g["dlon"] / 2) & (lon <= g["lon0"] + (g["nx"] - 0.5) * g["dlon"]) &
                  (lat <= g["lat1"] + g["dlat"] / 2) & (lat >= g["lat1"] - (g["ny"] - 0.5) * g["dlat"]))
        vals = {k: _round([np.where(inside, model_at(meta, steps, k, lon, lat, i), np.nan) for i in range(len(steps))], 1 if k == "dir" else 2)
                for k in keys if k in have}
        rec = dict(model=mid, cycle=meta["cycle"], cycles=meta.get("cycles"), run=stamp, times=meta["times"], points=list(pts),
                   lon=lon.round(4).tolist(), lat=lat.round(4).tolist(), values=vals, assim=meta.get("assim"), nesting=meta.get("nesting"),
                   buoy_correction=meta.get("buoy_correction"))
        p = live / mid / f"{cyc}_{stamp}.json.gz"; p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wt") as f:
            json.dump(rec, f, separators=(",", ":"))
        done[mid] = p.stat().st_size
    for name in ("breaks", "waterlevel", "erosion", "ensemble"):       # the per-street surf forecast, the gauges' water-level forecasts (waterlevel.py), the dune forecast (erosion.py)
        if (wd / f"{name}.json").exists():
            p = live / name / f"{stamp}.json.gz"; p.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(p, "wb") as f:
                f.write((wd / f"{name}.json").read_bytes())
            done[name] = p.stat().st_size
    try:
        S = ndbc_spec_archive(log=lambda *a: None) if (ROOT / "ndbc_spec").exists() else None
        if S is None:
            S = {e: {} for e in SPEC_EXT}
            import re
            for ext in SPEC_EXT:
                r = get(f"https://www.ndbc.noaa.gov/data/realtime2/44091.{ext}", 60)
                for line in (r.text.splitlines() if r is not None else []):
                    if line.startswith("#"):
                        continue
                    q = line.split(); t = dt.datetime(int(q[0]), int(q[1]), int(q[2]), int(q[3]), int(q[4]), tzinfo=UTC).timestamp()
                    pr = re.findall(r"([-\d.]+)\s+\(([\d.]+)\)", line)
                    S[ext][t] = ([float(a) for a, b in pr], [float(b) for a, b in pr])
        cut = time.time() - 26 * 3600
        rows = {e: {str(int(t)): [list(map(float, v)), list(map(float, fr))] for t, (v, fr) in S[e].items() if t >= cut} for e in SPEC_EXT}
        p = live / "ndbc44091" / f"{stamp}.json.gz"; p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(p, "wt") as f:
            json.dump(rows, f)
        done["ndbc44091"] = p.stat().st_size
    except Exception as e:  # noqa: BLE001 - the record never stops a refresh
        log("44091 spectra not archived:", repr(e)[:120])
    log("live record:", {k: f"{v / 1e3:.0f} KB" for k, v in done.items()})
    return done


# ------------------------------------------------------------------ run
def run(days: int = 92, workers: int = 6, log=print, start: dt.date | None = None, end: dt.date | None = None) -> dict:
    """The last `days`, or start..end (dates) when given."""
    cyc = [c.strftime("%Y%m%d%H") for c in (cycles_between(start, end) if start else cycles(days))]
    log(f"replay: {len(cyc)} cycles, {cyc[0]} to {cyc[-1]}")
    t = time.time(); res = {}
    with ThreadPoolExecutor(8) as ex:
        b = list(ex.map(fetch_bulls, cyc))
    log("bulletins:", {s: b.count(s) for s in set(b)}, f"{time.time() - t:.0f}s")
    with ProcessPoolExecutor(workers) as ex:
        for i, (c, r) in enumerate(zip(cyc, ex.map(fetch_grid, cyc))):
            res[c] = r
            if (i + 1) % 20 == 0 or i + 1 == len(cyc):
                log(f"grids {i + 1}/{len(cyc)}", {s: list(res.values()).count(s) for s in set(res.values())}, f"{time.time() - t:.0f}s")
    t_lo = dt.datetime.strptime(cyc[0], "%Y%m%d%H").replace(tzinfo=UTC) - dt.timedelta(days=1)
    t_hi = min(dt.datetime.strptime(cyc[-1], "%Y%m%d%H").replace(tzinfo=UTC) + dt.timedelta(days=6), dt.datetime.now(UTC))
    fetch_obs(t_lo, t_hi, log)
    fetch_cdip209(log=log)
    ndbc_spec_archive(log=log)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--days", type=int, default=92); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--start", help="YYYY-MM-DD (with --end: replay that span instead of the last --days)"); ap.add_argument("--end")
    a = ap.parse_args()
    lg = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    d = lambda s: dt.date.fromisoformat(s) if s else None
    run(a.days, a.workers, lg, start=d(a.start), end=d(a.end))
