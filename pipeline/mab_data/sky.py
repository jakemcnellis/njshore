"""Cloud cover, visibility and cloud base for the coming week at five places on our shore, hour by hour: what the 3-D views hang in the sky.

From the National Weather Service's own forecast grid (api.weather.gov, public domain, no key). Writes web/data/sky.json:
{built, t0 (epoch of the first hour), places: [{n, lon, lat, sky: [%], vis: [km or null], base: [m or null], t: [C]}]}.
"""
from __future__ import annotations

import datetime as dt, json, re

from .config import PATHS
from .net import get

PLACES = (("Point Pleasant Beach", 40.092, -74.036), ("Seaside Heights", 39.944, -74.070), ("Barnegat Light", 39.757, -74.104), ("Ship Bottom", 39.643, -74.180), ("Atlantic City", 39.357, -74.420))
UTC = dt.timezone.utc


def hours(layer, t0, n, k=1.0, nd=0):
    """The grid's spells ("2026-12-25T22:00:00+00:00/PT3H") as one value an hour."""
    out = [None] * n
    for v in (layer or {}).get("values", []):
        a, d = v["validTime"].split("/"); m = re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:\d+M)?)?", d); h = int(m[1] or 0) * 24 + int(m[2] or 0) if m else 1; i = int((dt.datetime.fromisoformat(a).timestamp() - t0) // 3600)
        if v["value"] is None: continue
        for j in range(max(i, 0), min(i + max(h, 1), n)): out[j] = round(v["value"] * k, nd) if nd else round(v["value"] * k)
    return out


def build(log=print, n=168):
    t0 = int(dt.datetime.now(UTC).timestamp() // 3600 - 6) * 3600; L = []; old = {}
    f = PATHS.web_data / "sky.json"
    try: old = {p["n"]: (json.loads(f.read_text())["t0"], p) for p in json.loads(f.read_text())["places"]}
    except Exception: pass                                                              # noqa: BLE001 - the first run
    for name, la, lo in PLACES:
        try:
            g = get(f"https://api.weather.gov/points/{la},{lo}", 40, tries=3).json()["properties"]["forecastGridData"]; p = get(g, 60, tries=3).json()["properties"]
            L.append(dict(n=name, lat=la, lon=lo, sky=hours(p.get("skyCover"), t0, n), vis=hours(p.get("visibility"), t0, n, .001, 1), base=hours(p.get("ceilingHeight"), t0, n), t=hours(p.get("temperature"), t0, n, 1, 1)))
        except Exception as e:                                                          # noqa: BLE001 - the last forecast stands in, moved to the new start
            if name in old:
                a, p = old[name]; s = (t0 - a) // 3600; L.append({k: (v[s:] + [None] * s if isinstance(v, list) and s > 0 else v) for k, v in p.items()})
            log("clouds at", name, "not read:", repr(e)[:100])
    if not L: raise RuntimeError("no cloud forecast")
    f.write_text(json.dumps(dict(built=int(dt.datetime.now(UTC).timestamp()), t0=t0, places=L), separators=(",", ":"))); log("clouds for", len(L), "places; Seaside Heights, next 24 h (%):", next((p["sky"][6:30] for p in L if p["n"] == "Seaside Heights"), None)); return L


if __name__ == "__main__": build()
