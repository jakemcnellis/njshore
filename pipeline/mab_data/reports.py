"""What people reported to the National Weather Service: the local storm reports of the Mount Holly office for our shore.

Each report has a time, a place rounded to about a mile, who sent it and a line or two of text. Water reports (coastal flood, flood, flash
flood, storm surge) are kept with the water our gauges read at that hour, so the app can say what its street map had there then.
NWS keeps its text products for about a week, so every refresh adds the new ones to the ones it has (45 days).

Source: api.weather.gov, product LSR, office PHI. Public domain; reports are preliminary.

  python -m mab_data.reports        writes web/data/reports.json
"""
from __future__ import annotations

import datetime as dt
import gzip
import json
import re
import time

from .config import PATHS

UTC = dt.timezone.utc
API = "https://api.weather.gov/products"
HEAD = {"User-Agent": "mab-surf/1.0 (interactive coastal map)", "Accept": "application/ld+json"}
BOX = (39.25, 40.55, -74.75, -73.90)                               # south, north, west, east
KEEP = re.compile(r"flood|surge|surf|tide|erosion|rip current|seiche|heavy rain|wnd|wind|tornado|waterspout|debris|wave", re.I)
ZONE = {"EST": 5, "EDT": 4, "CST": 6, "CDT": 5, "MST": 7, "MDT": 6, "PST": 8, "PDT": 7, "AKST": 9, "AKDT": 8, "HST": 10, "UTC": 0, "GMT": 0}
PLAIN = {"Non-Tstm Wnd Gst": "Wind gust", "Non-Tstm Wnd Dmg": "Wind damage", "Tstm Wnd Gst": "Thunderstorm wind gust", "Tstm Wnd Dmg": "Thunderstorm wind damage", "High Sust Winds": "Steady high wind",
         "Marine Tstm Wind": "Thunderstorm wind on the water", "Misc Mrn/Srf Hz": "Surf or water hazard", "Marine Hail": "Hail on the water"}


def parse(text: str) -> list[dict]:
    """The reports in one product: two fixed-width lines each, then remarks."""
    m = re.search(r"^\s*\d{3,4} [AP]M ([A-Z]{3,4}) \w{3} \w{3} \d{1,2} \d{4}", text, re.M); off = ZONE.get(m.group(1)) if m else None
    if off is None:
        return []
    L = text.splitlines(); out = []; i = 0
    while i < len(L) - 1:
        a = re.match(r"^(\d{4}) ([AP]M)\s+(\S.*?)\s{2,}(\S.*?)\s+(\d{2}\.\d+)N\s+(\d{2,3}\.\d+)W", L[i]) or re.match(r"^(\d{4}) ([AP]M)\s{5}(.{16}) (.{23}) (\d{2}\.\d+)N\s+(\d{2,3}\.\d+)W", L[i]); b = re.match(r"^(\d{2})/(\d{2})/(\d{4})(.*)$", L[i + 1])
        if not a or not b:
            i += 1; continue
        ev, place = L[i][12:29].strip(), L[i][29:53].strip()       # fixed columns; the pattern above only finds the line
        h = int(a.group(1)[:2]) % 12 + (12 if a.group(2) == "PM" else 0); t = dt.datetime(int(b.group(3)), int(b.group(1)), int(b.group(2)), h, int(a.group(1)[2:]), tzinfo=UTC) + dt.timedelta(hours=off); r = L[i + 1]; mag, county, st, who = r[12:29].strip(), r[29:48].strip(), r[48:52].strip(), r[53:].strip(); i += 2; txt = []
        while i < len(L) and not re.match(r"^\d{4} [AP]M\s", L[i]) and not L[i].startswith(("&&", "$$")):
            if L[i].strip():
                txt.append(L[i].strip())
            i += 1
        ev = PLAIN.get(ev.title() if ev.isupper() else ev, ev[:1].upper() + ev[1:].lower()); sea = re.match(r"^[A-Z]{2}Z\d{3}", county)
        out.append(dict(t=int(t.timestamp()), ev=ev, place=_place(place), county="" if sea or not re.match(r"^[A-Z]{2}$", st) else county.title() if county.isupper() else county, st="" if sea or not re.match(r"^[A-Z]{2}$", st) else st, lat=float(a.group(5)), lon=-float(a.group(6)), mag=_mag(mag), who=who, txt=" ".join(txt)[:420]))
    return out


def _place(p):
    """'1 NNE Seaside Heights' reads '1 mile north-northeast of Seaside Heights'."""
    m = re.match(r"^(\d+(?:\.\d+)?) ([NSEW]{1,3}) (.+)$", p); w = dict(N="north", S="south", E="east", W="west")
    if not m:
        return p
    d = m.group(2); k = [w[c] for c in d]; name = k[0] if len(k) == 1 else k[0] + k[1] if len(k) == 2 else f"{k[0]}-{k[1]}{k[2]}"; return m.group(3) if float(m.group(1)) == 0 else f"{m.group(1)} mile{'' if m.group(1) == '1' else 's'} {name} of {m.group(3)}"


def _mag(m):
    """'M58 MPH' or 'E1.50 INCH': measured or estimated."""
    q = re.match(r"^([MEU])\s*([\d.]+)\s*(.*)$", m)
    return m if not q else f"{float(q.group(2)):g} {q.group(3).lower()}{dict(M=' measured', E=' estimated').get(q.group(1), '')}"


def _levels():
    """hour -> water at the gauges of the storm map (cm NAVD88): readings, then the newest forecast."""
    S = json.loads((PATHS.web_data / "surge.json").read_text()); ids = [n["id"] for n in S["nodes"]]; f = PATHS.cache / "surge_runs.json.gz"; ob = json.load(gzip.open(f, "rt"))["obs"] if f.exists() else {}; fc = {n["id"]: dict(zip(S["t"], [o if o is not None else c for o, c in zip(n["obs"], n["fc"])])) for n in S["nodes"]}

    def at(t):
        h = t // 3600 * 3600; out = []
        for i in ids:
            v = [ob.get(i, {}).get(str(x), fc[i].get(x)) for x in (h, h + 3600)]; v = [x for x in v if x is not None]
            if not v:
                return None
            out.append(round(v[0] + (v[-1] - v[0]) * (t - h) / 3600))
        return out
    return at


def build(log=print) -> dict:
    from .net import get
    f = PATHS.web_data / "reports.json"; old = json.loads(f.read_text()).get("reports", []) if f.exists() else []; now = time.time()
    G = get(f"{API}/types/LSR/locations/PHI", 60, HEAD).json().get("@graph", []); seen = PATHS.cache / "lsr_seen.json"; done = json.loads(seen.read_text()) if seen.exists() else {}; new = []; bad = 0
    for g in G:
        if g["id"] in done:
            continue
        try:
            P = parse(get(f"{API}/{g['id']}", 60, HEAD).json()["productText"]); done[g["id"]] = [int(now), len(P)]; new += P
        except Exception as e:  # noqa: BLE001 - tried again at the next refresh
            bad += 1; log("storm report product skipped:", repr(e)[:100])
    s, n, w, e = BOX; mine = [r for r in new if s <= r["lat"] <= n and w <= r["lon"] <= e and KEEP.search(r["ev"])]; at = _levels()
    for r in mine:
        r["lv"] = at(r["t"])
    key = lambda r: (r["t"], r["ev"].lower(), round(r["lat"], 2), round(r["lon"], 2)); D = {key(r): r for r in old}
    for r in mine:                                                        # a later product corrects an earlier one
        D[key(r)] = r
    R = sorted((r for r in D.values() if now - r["t"] < 45 * 86400), key=lambda r: -r["t"]); water = sum(bool(re.search("flood|surge", r["ev"], re.I)) for r in R)
    out = dict(built=dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), products=len(G), newest=max((g["issuanceTime"] for g in G), default=None), method=" ".join(__doc__.split("  python -m")[0].split()), reports=R)
    f.write_text(json.dumps(out, separators=(",", ":"))); seen.write_text(json.dumps({k: v for k, v in done.items() if now - v[0] < 30 * 86400})); log(f"NWS storm reports: {len(G)} products this week, {len(new)} new reports read, {len(mine)} of them on our shore; {len(R)} kept, {water} about water{f', {bad} products failed' if bad else ''}"); return out


if __name__ == "__main__":
    build(lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True))
