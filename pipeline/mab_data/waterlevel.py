"""Phase 2B, pick 4: water level and flood hours at three NOAA gauges (Atlantic City, Barnegat Light, Sandy Hook).

Per gauge, all in feet above the gauge's own mean lower low water (MLLW):
  observed   NOAA CO-OPS water level, last 3 days (preliminary), hourly
  tide       NOAA CO-OPS astronomical prediction, 3 days back to 5 days ahead
  surge now  observed minus tide (everything the weather adds: surge, set-up, the background anomaly)
  NWS        the official NWS forecast for the gauge (NWPS gauge service) and its flood stages (minor, moderate, major)
  scenarios  NOAA P-ETSS storm surge (GEFS-driven) at 10%, mean and 90% exceedance, added to the CO-OPS tide: only the
             surge is taken from P-ETSS, so no datum is mixed (its storm-tide text gives no datum)
  waves      this app's surf forecast at the nearest street (wave height at 10 m depth, period), with the power
             0.49 H^2 T kW per metre of crest

Flood hours: the NWS forecast at or above a flood stage. Amber hours: water in the top quarter of the forecast tide
heights while the 6-hour wave energy is in the top tenth of buoy 44091's record since 2017 (the atlas's rule). Still
water only: waves running up the beach go higher, and flood stages apply at their own gauge only.

  python -m mab_data.waterlevel       writes web/data/waterlevel.json
"""
from __future__ import annotations

import datetime as dt
import json
import re
import time

import numpy as np

from .config import PATHS
from .net import get

UTC = dt.timezone.utc
GAUGES = [dict(id="8534720", lid="ACYN4", name="Atlantic City", sub="ocean pier", lat=39.3567, lon=-74.4183),
          dict(id="8533615", lid="BGLN4", name="Barnegat Light", sub="inside the inlet", lat=39.7617, lon=-74.1100),
          dict(id="8531680", lid="SDHN4", name="Sandy Hook", sub="bay side", lat=40.4669, lon=-74.0094)]
COOPS = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"
NWPS = "https://api.water.noaa.gov/nwps/v1/gauges/"
PETSS = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/petss/prod/"


def _coops(sid, product, t0, t1, interval=None):
    u = (f"{COOPS}?product={product}&application=mab_surf&datum=MLLW&units=english&time_zone=gmt&format=json&station={sid}"
         f"&begin_date={t0:%Y%m%d %H:%M}&end_date={t1:%Y%m%d %H:%M}" + (f"&interval={interval}" if interval else ""))
    js = get(u, 60).json(); rows = js.get("predictions") or js.get("data") or []
    out = []
    for r in rows:
        try:
            out.append([int(dt.datetime.strptime(r["t"], "%Y-%m-%d %H:%M").replace(tzinfo=UTC).timestamp()), float(r["v"])])
        except (KeyError, ValueError):
            continue
    return out


def _hourly(rows):
    """6-minute readings -> the reading on each whole hour (or the nearest within 12 min)."""
    if not rows:
        return []
    a = np.array(rows, float); out = []
    for h in range(int(a[0, 0] // 3600 * 3600), int(a[-1, 0]) + 1, 3600):
        k = int(np.argmin(np.abs(a[:, 0] - h)))
        if abs(a[k, 0] - h) <= 720:
            out.append([h, round(float(a[k, 1]), 2)])
    return out


def _nws(lid):
    info = get(NWPS + lid, 60).json(); fc = get(NWPS + lid + "/stageflow/forecast", 60).json()
    cats = {k: v.get("stage") for k, v in (info.get("flood", {}).get("categories") or {}).items() if v.get("stage") not in (None, -9999)}
    rows = []
    for r in fc.get("data", []):
        if r.get("primary") is not None and r["primary"] > -900:
            rows.append([int(dt.datetime.fromisoformat(r["validTime"].replace("Z", "+00:00")).timestamp()), round(float(r["primary"]), 2)])
    return dict(name=info.get("name"), flood={k: cats[k] for k in ("minor", "moderate", "major") if k in cats}, issued=fc.get("issuedTime"),
                rows=rows, unit=fc.get("primaryUnits"), mllw="MLLW" in (info.get("name") or ""))


def _petss_latest():
    """The newest P-ETSS cycle on NOMADS: (YYYYMMDD, HH)."""
    idx = get(PETSS, 60).text; days = sorted(re.findall(r'href="petss\.(\d{8})/"', idx))
    for d in reversed(days):
        sub = get(f"{PETSS}petss.{d}/", 60).text
        cyc = sorted(set(re.findall(r"petss\.t(\d\d)z\.e10\.stormsurge\.east\.txt", sub)))
        if cyc:
            return d, cyc[-1]
    return None


def _petss_station(text, sid):
    """Hourly values (tenths of ft) for one station in a P-ETSS station text product; the product's first hour."""
    L = text.splitlines(); hdr = L[2] if len(L) > 2 else ""
    m = re.match(r"\s*(\d\d)Z", hdr); h0 = int(m.group(1)) if m else None
    for k, l in enumerate(L):
        if l.strip().startswith(sid + " "):
            vals = []
            for j in range(k + 1, min(k + 8, len(L))):
                if re.match(r"\s*\d{7}\s", L[j]):
                    break
                vals += [int(x) for x in L[j].split()]
            return h0, vals
    return h0, []


def _petss(gauges, log=print):
    lat = _petss_latest()
    if not lat:
        return None
    d, c = lat; out = {"cycle": f"{d[:4]}-{d[4:6]}-{d[6:]}T{c}:00Z"}
    t_cyc = dt.datetime.strptime(d + c, "%Y%m%d%H").replace(tzinfo=UTC)
    for kind in ("e10", "mean", "e90"):
        txt = get(f"{PETSS}petss.{d}/petss.t{c}z.{kind}.stormsurge.east.txt", 90).text
        for g in gauges:
            h0, vals = _petss_station(txt, g["id"])
            if not vals or h0 is None:
                continue
            first = t_cyc + dt.timedelta(hours=((h0 - t_cyc.hour) % 24) or 24)          # the first listed hour after the cycle
            out.setdefault(g["id"], {})[kind] = [[int((first + dt.timedelta(hours=i)).timestamp()), v / 10] for i, v in enumerate(vals)]
    return out


def _waves(g):
    """The surf forecast at the street nearest the gauge: (time, Hs at 10 m in ft, period s, power kW/m)."""
    try:
        B = json.load(open(PATHS.web_data / "breaks.json"))
    except (OSError, ValueError):
        return []
    k = min(range(len(B["b"])), key=lambda n: (B["b"][n]["s"][0] - g["lon"]) ** 2 * np.cos(np.radians(g["lat"])) ** 2 + (B["b"][n]["s"][1] - g["lat"]) ** 2)
    b = B["b"][k]; out = []
    for i, t in enumerate(B["meta"]["times"]):
        h, tp = b["h10"][i], b["tp"][i]
        if h is None or tp is None:
            continue
        hm, ts = h / 100, tp / 10
        out.append([int(dt.datetime.fromisoformat(t.replace("Z", "+00:00")).timestamp()), round(hm * 3.28084, 1), round(ts, 1), round(0.49 * hm * hm * ts, 1)])
    return dict(street=b["name"], town=b["town"], rows=out)


def _energy_p90():
    """Top-tenth threshold of the 6-hour wave energy at buoy 44091 since 2017 (kWh per metre of crest)."""
    from . import replay as R
    o = R.load_obs("44091")[["WVHT", "DPD"]].dropna(); o = o[o.index >= "2017-01-01"]
    p = (0.49 * o["WVHT"] ** 2 * o["DPD"]).resample("1h").mean().interpolate(limit=3)
    e6 = p.rolling(6, min_periods=4).sum()
    return round(float(e6.quantile(0.9)), 1)


def _windows(times, flags):
    out, start = [], None
    for t, f in zip(times, flags):
        if f and start is None:
            start = t
        if not f and start is not None:
            out.append([start, prev]); start = None
        prev = t
    if start is not None:
        out.append([start, prev])
    return out


def build(log=print) -> dict:
    now = dt.datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    t0, t1 = now - dt.timedelta(days=3), now + dt.timedelta(days=5)
    try:
        e90 = _energy_p90()
    except Exception as e:  # noqa: BLE001
        e90 = None; log("wave energy threshold unavailable:", repr(e)[:100])
    try:
        P = _petss(GAUGES, log)
    except Exception as e:  # noqa: BLE001
        P = None; log("P-ETSS unavailable:", repr(e)[:100])
    out = dict(meta=dict(built=now.strftime("%Y-%m-%dT%H:%MZ"), unit="ft MLLW", energy_p90_kwh_m=e90, petss_cycle=P and P.get("cycle"),
                         method=" ".join(__doc__.split("python -m")[0].split())), gauges=[])
    for g in GAUGES:
        G = dict(g)
        try:
            pred = _coops(g["id"], "predictions", t0, t1, "h")
        except Exception as e:  # noqa: BLE001
            pred = []; log(g["name"], "tide unavailable:", repr(e)[:80])
        try:
            obs = _hourly(_coops(g["id"], "water_level", t0, now + dt.timedelta(hours=1)))
        except Exception as e:  # noqa: BLE001
            obs = []; log(g["name"], "observed water unavailable:", repr(e)[:80])
        if not obs:                                  # some gauges reach CO-OPS late or not at all: the NWS relay of the same gauge
            try:
                ob = get(NWPS + g["lid"] + "/stageflow/observed", 60).json().get("data", [])
                rows = [[int(dt.datetime.fromisoformat(r["validTime"].replace("Z", "+00:00")).timestamp()), float(r["primary"])] for r in ob
                        if r.get("primary") is not None and r["primary"] > -900]
                obs = [r for r in _hourly(sorted(rows)) if r[0] >= int(t0.timestamp())]; G["obs_src"] = "NWS relay"
            except Exception as e:  # noqa: BLE001
                log(g["name"], "NWS observed unavailable:", repr(e)[:80])
        pm = dict(pred); G["tide"] = pred; G["obs"] = obs
        res = [[t, round(v - pm[t], 2)] for t, v in obs if t in pm]
        G["surge_now"] = res[-1] if res else None
        try:
            N = _nws(g["lid"]); G["nws"] = N
        except Exception as e:  # noqa: BLE001
            N = None; G["nws"] = None; log(g["name"], "NWS forecast unavailable:", repr(e)[:80])
        if P and g["id"] in P:
            S = P[g["id"]]; rows = []
            for i, (t, _) in enumerate(S.get("mean", [])):
                if t in pm:
                    rows.append([t] + [round(pm[t] + S[k][i][1], 2) if k in S and i < len(S[k]) else None for k in ("e90", "mean", "e10")])
            G["petss"] = rows                       # [time, low (90% exceeded), mean, high (10% exceeded)] in ft MLLW
        W = _waves(g); G["waves"] = W
        # flood hours (official forecast at a flood stage) and amber hours (high water with strong waves)
        fut = [r for r in pred if r[0] >= int(now.timestamp())]
        if fut:
            p75 = float(np.percentile([v for _, v in fut], 75)); G["tide_p75"] = round(p75, 2)
            nwsm = dict(N["rows"]) if N and N.get("rows") else {}
            minor = (N or {}).get("flood", {}).get("minor")
            wl = {t: nwsm.get(t, v + (G["surge_now"][1] if G["surge_now"] else 0)) for t, v in fut}     # NWS where it runs, else tide + today's surge
            wv = {r[0]: r[3] for r in (W.get("rows", []) if W else [])}
            tt = sorted(wl); e6 = {}
            for t in tt:
                ks = [k for k in wv if t - 6 * 3600 < k <= t]
                if ks:
                    e6[t] = float(np.interp(np.arange(t - 5 * 3600, t + 1, 3600), sorted(wv), [wv[k] for k in sorted(wv)]).sum())
            G["flood_hours"] = _windows(tt, [minor is not None and t in nwsm and nwsm[t] >= minor for t in tt])
            G["amber_hours"] = _windows(tt, [wl[t] >= p75 and e90 is not None and e6.get(t, 0) >= e90 for t in tt])
            G["peak"] = max(([t, v] for t, v in nwsm.items() if t >= int(now.timestamp())), key=lambda x: x[1], default=None)
        out["gauges"].append(G)
        log(f"{g['name']}: {len(obs)} observed h, {len(pred)} tide h, NWS {len(N['rows']) if N else 0} h (flood stages {N['flood'] if N else '-'}), "
            f"P-ETSS {len(G.get('petss', []))} h, surge now {G['surge_now']}, flood windows {G.get('flood_hours')}, amber windows {G.get('amber_hours')}")
    (PATHS.web_data / "waterlevel.json").write_text(json.dumps(out, separators=(",", ":")))
    return out


if __name__ == "__main__":
    build(lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True))
