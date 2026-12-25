"""Observations: NDBC buoys (with swell/wind-sea partitions), NOAA CO-OPS water levels, and the USGS/NOAA
Total Water Level and Coastal Change Forecast (daily dune-impact forecasts for every sandy beach site)."""
from __future__ import annotations

import concurrent.futures as cf
import gzip
import json
import time
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from .config import DOMAIN, PATHS
from .net import SESSION, get

COOPS = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
TWL = "https://coastal.er.usgs.gov/hurricanes/research/twlviewer/api"
TIDE_STATIONS = ["8531680", "8534720", "8536110", "8557380", "8570283", "8631044", "8638901", "8651370", "8652587", "8654467",
                 "8510560", "8518750", "8516945", "8461490", "8452660", "8447930", "8449130"]
COMPASS = {d: i * 22.5 for i, d in enumerate(["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"])}


def parse_ndbc(txt: str) -> pd.DataFrame:
    """Parse NDBC realtime2 / stdmet text (columns kept as text where they are not numeric, e.g. .spec directions)."""
    lines = [l for l in txt.splitlines() if l.strip()]
    hdr = lines[0].lstrip("#").split(); rows = [l.split() for l in lines if not l.startswith("#")]
    df = pd.DataFrame(rows, columns=hdr[:len(rows[0])]).replace("MM", np.nan)
    yy = df["YY"] if "YY" in df else df["YYYY"]
    t = pd.to_datetime(yy + "-" + df["MM"] + "-" + df["DD"] + " " + df["hh"] + ":" + df["mm"], utc=True, errors="coerce")
    df = df.drop(columns=[c for c in ["YY", "YYYY", "MM", "DD", "hh", "mm"] if c in df]); df.index = t
    return df.sort_index()


def ndbc_buoys(days: int = 7) -> list[dict]:
    xmlt = get("https://www.ndbc.noaa.gov/activestations.xml", 60).text
    out, since = [], pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    for st in ET.fromstring(xmlt).findall("station"):
        a = st.attrib; la, lo = float(a["lat"]), float(a["lon"])
        if not (DOMAIN.contains(lo, la) and a.get("met") == "y"):
            continue
        r = get(f"https://www.ndbc.noaa.gov/data/realtime2/{a['id'].upper()}.txt", 60)
        if r is None:
            continue
        df = parse_ndbc(r.text).apply(pd.to_numeric, errors="coerce"); df = df[df.index >= since]
        if df.empty:
            continue
        keep = [c for c in ["WDIR", "WSPD", "GST", "WVHT", "DPD", "APD", "MWD", "PRES", "ATMP", "WTMP"] if c in df]
        dfr = df[keep].resample("1h").mean()
        rec = dict(id=a["id"].upper(), name=a.get("name", ""), lat=la, lon=lo, owner=a.get("owner", ""), wave=bool("WVHT" in df and df["WVHT"].notna().sum() > 5),
                   obs={"time": [t.strftime("%Y-%m-%dT%H:%MZ") for t in dfr.index], **{c: [None if not np.isfinite(v) else round(float(v), 2) for v in dfr[c]] for c in keep}})
        if rec["wave"]:
            rs = get(f"https://www.ndbc.noaa.gov/data/realtime2/{rec['id']}.spec", 60)
            if rs is not None:
                sp = parse_ndbc(rs.text); sp = sp[sp.index >= since]
                rec["spec"] = {"time": [t.strftime("%Y-%m-%dT%H:%MZ") for t in sp.index]}
                for c in ["SwH", "SwP", "WWH", "WWP", "MWD"]:
                    if c in sp:
                        rec["spec"][c] = [None if pd.isna(v) else float(v) for v in pd.to_numeric(sp[c], errors="coerce")]
                for c in ["SwD", "WWD"]:
                    if c in sp:
                        rec["spec"][c] = [COMPASS.get(v) for v in sp[c]]
        lt = {}
        for k, vals in rec["obs"].items():
            if k != "time":
                idx = [i for i, x in enumerate(vals) if x is not None]
                if idx:
                    lt[k] = vals[idx[-1]]; lt[k + "_t"] = rec["obs"]["time"][idx[-1]]
        rec["latest"] = lt; out.append(rec)
    return out


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_CODES = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "a", "b", "c"]


def ndbc_history(station: str, years: list[int]) -> pd.DataFrame:
    """Wave height and dominant period history.

    A finished year comes as one file (historical/stdmet/{station}h{year}.txt.gz). Until NDBC publishes it, the year
    comes month by month as stdmet/{Mon}/{station}{m}{year}.txt.gz, with m = 1-9, a, b, c, and the latest month not yet
    archived as stdmet/{Mon}/{station}.txt. The last 45 days come from realtime2.
    """
    parts = []
    for yr in years:
        r = get(f"https://www.ndbc.noaa.gov/data/historical/stdmet/{station}h{yr}.txt.gz", 120)
        if r is not None:
            parts.append(parse_ndbc(gzip.decompress(r.content).decode("latin1")))
            continue
        for mon, code in zip(MONTHS, MONTH_CODES):
            for url in (f"https://www.ndbc.noaa.gov/data/stdmet/{mon}/{station}{code}{yr}.txt.gz",
                        f"https://www.ndbc.noaa.gov/data/stdmet/{mon}/{station}.txt"):
                try:
                    r = get(url, 60, tries=2)
                    if r is None:
                        continue
                    txt = gzip.decompress(r.content).decode("latin1") if url.endswith(".gz") else r.text
                except (RuntimeError, OSError):  # server error or a truncated archive: skip that month
                    continue
                if "WVHT" in txt[:300]:
                    parts.append(parse_ndbc(txt))
                    break
    r = get(f"https://www.ndbc.noaa.gov/data/realtime2/{station}.txt", 60)
    if r is not None:
        parts.append(parse_ndbc(r.text))
    df = pd.concat(parts)[["WVHT", "DPD"]].apply(pd.to_numeric, errors="coerce")
    df = df[(df["WVHT"] < 90) & (df["DPD"] < 90)]
    return df[~df.index.duplicated()].sort_index()


def coops_water_level(station: str, begin: pd.Timestamp, end: pd.Timestamp, datum: str = "NAVD", product: str = "water_level") -> pd.Series:
    """CO-OPS water level (6-min) or hourly_height, chunked by 30 days, in metres."""
    rows = []
    for a0 in pd.date_range(begin, end, freq="30D"):
        a1 = min(a0 + pd.Timedelta(days=30), end)
        j = SESSION.get(COOPS, params=dict(product=product, application="MAB_viewer", begin_date=a0.strftime("%Y%m%d %H:%M"), end_date=a1.strftime("%Y%m%d %H:%M"),
                                           datum=datum, station=station, time_zone="gmt", units="metric", format="json"), timeout=120).json()
        rows += j.get("data", [])
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows); df["t"] = pd.to_datetime(df["t"], utc=True); df["v"] = pd.to_numeric(df["v"], errors="coerce")
    return df.groupby("t")["v"].mean().sort_index()


def tide_gauges() -> list[dict]:
    md = {s["id"]: s for s in get("https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations.json?type=waterlevels", 60).json()["stations"]}
    now = pd.Timestamp.now(tz="UTC"); out = []
    for sid in TIDE_STATIONS:
        s = md.get(sid)
        if not s:
            continue
        rec = dict(id=sid, name=s["name"], lat=float(s["lat"]), lon=float(s["lng"]))
        for datum in ["NAVD", "MSL"]:
            obs = coops_water_level(sid, now - pd.Timedelta(days=3), now, datum)
            if len(obs):
                rec["datum"] = datum; break
        if "datum" not in rec:
            continue
        obs = obs.resample("30min").mean()
        rec["obs"] = {"time": [t.strftime("%Y-%m-%dT%H:%MZ") for t in obs.index], "v": [None if not np.isfinite(v) else round(float(v), 3) for v in obs]}
        j = SESSION.get(COOPS, params=dict(product="predictions", application="MAB_viewer", begin_date=(now - pd.Timedelta(days=3)).strftime("%Y%m%d %H:%M"),
                                           end_date=(now + pd.Timedelta(days=3)).strftime("%Y%m%d %H:%M"), datum=rec["datum"], station=sid, time_zone="gmt",
                                           units="metric", interval="30", format="json"), timeout=60).json()
        pr = j.get("predictions", [])
        rec["pred"] = {"time": [pd.Timestamp(p["t"], tz="UTC").strftime("%Y-%m-%dT%H:%MZ") for p in pr], "v": [round(float(p["v"]), 3) for p in pr]}
        dj = SESSION.get(f"https://api.tidesandcurrents.noaa.gov/mdapi/prod/webapi/stations/{sid}/datums.json", params={"units": "metric"}, timeout=60).json()
        dd = {d["name"]: d["value"] for d in dj.get("datums", [])}
        if dd.get("NAVD88") is not None:
            rec["datums_navd"] = {k: round(dd[k] - dd["NAVD88"], 3) for k in ["MHHW", "MHW", "MSL", "MLW", "MLLW"] if dd.get(k) is not None}
        out.append(rec)
    return out


def _tw(path, params=None):
    for _ in range(3):
        r = SESSION.get(TWL + path, params=params or {}, headers={"Accept": "application/json"}, timeout=120)
        if r.status_code == 200:
            return r.json()
    return None


def _tw_all(path):
    out, page = [], 1
    while True:
        j = _tw(path, {"pageSize": 100, "pageNumber": page})
        if not isinstance(j, list):
            break
        out += j
        if len(j) < 100:
            break
        page += 1
    return out


def coastal_change_forecast(regions=((5, "PHI"), (8, "OKX"), (6, "AKQ"), (3, "MHX"), (1, "BOX")), series_regions=("PHI",)) -> dict:
    """Latest USGS/NOAA TWL forecast: every site in the Bight with dune toe/crest, max impact, and hourly TWL series
    for the chosen regions plus any site forecast to reach collision or worse."""
    f2 = lambda x: None if x in (None, "") else round(float(x), 3)
    regs, sites = {}, []
    for rid, abbr in regions:
        fc = _tw(f"/regions/{rid}/forecasts", {"pageSize": 3})
        if not fc:
            continue
        f0 = fc[0]; regs[abbr] = dict(issued=f"{f0['date']}T{f0['time'][:5]}Z", maxImpact=f0["maxPredictedImpact"], hours=f0["duration"])
        for s in _tw_all(f"/regions/{rid}/forecasts/{f0['id']}/sites"):
            la, lo = float(s["siteLatitude"]), float(s["siteLongitude"])
            if DOMAIN.contains(lo, la):
                sites.append(dict(_rid=rid, _fid=f0["id"], id=s["id"], lat=la, lon=lo, loc=s.get("location"), city=s.get("city"), st=s.get("stateOrTerritory"),
                                  feat=s.get("siteFeatureType"), toe=f2(s.get("toeHeight")), crest=f2(s.get("crestHeight")), slope=f2(s.get("beachSlope")),
                                  measured=s.get("dateElevationMeasured"), impact=s.get("maxPredictedImpact"), code=int(s.get("maxPredictedImpactCode") or 0),
                                  hc=f2(s.get("predictedDurationOfCollision")), ho=f2(s.get("predictedDurationOfOverwash")), hi=f2(s.get("predictedDurationOfInundation")),
                                  region=abbr, src=s.get("dataReleaseUrl")))

    end = time.time() + 240                                  # a storm switches on hundreds of sites from Cape Cod to Carolina: ours first, then the worst, for four minutes at most

    def series(s):
        if time.time() > end:
            return s["id"], None
        rows = _tw_all(f"/regions/{s['_rid']}/forecasts/{s['_fid']}/sites/{s['id']}/waterLevels")
        rows = sorted(rows, key=lambda r: r["dateTime"])
        col = lambda k, nd=2: [None if r.get(k) in (None, "") else round(float(r[k]), nd) for r in rows]
        return s["id"], (dict(t0=rows[0]["dateTime"], n=len(rows), twl=col("twl"), lo=col("twl05"), hi=col("twl95"), tws=col("tideWindSetup"), ru=col("runup"),
                              hs=col("hs"), pp=col("pp", 1), ic=[int(r.get("predictedImpactCode") or 0) for r in rows]) if rows else None)
    need = sorted((s for s in sites if s["region"] in series_regions or s["code"] >= 1), key=lambda s: (s["region"] not in series_regions, -s["code"]))
    with cf.ThreadPoolExecutor(8) as ex:
        ts = dict(ex.map(series, need))
    for s in sites:
        if ts.get(s["id"]):
            s["ts"] = ts[s["id"]]
        s.pop("_rid"); s.pop("_fid")
    return dict(regions=regs, sites=sites, source="USGS/NOAA Total Water Level and Coastal Change Forecast API",
                url="https://coastal.er.usgs.gov/hurricanes/research/twlviewer/")


def write_all(log=print, dunes=True):
    """dunes=False leaves out the USGS coastal change forecast (over a thousand sites: 4 minutes in a storm)."""
    d = PATHS.web_data
    json.dump(ndbc_buoys(), open(d / "buoys_obs.json", "w"), separators=(",", ":")); log("buoys")
    json.dump(tide_gauges(), open(d / "tides.json", "w"), separators=(",", ":")); log("tides")
    if not dunes: return
    json.dump(coastal_change_forecast(), open(d / "twl.json", "w"), separators=(",", ":")); log("coastal change forecast")
