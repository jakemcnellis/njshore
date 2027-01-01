"""The storm warning that shows first when the app opens: what is coming, how bad, when and where. data/threat.json.

Two kinds of numbers, kept apart in every line: what the National Weather Service has issued (its watches and warnings, the
words of its forecast discussion, its own forecast grid, its tide-gauge forecasts) and this app's own, marked experimental.
Nothing is forecast here. It reads what the storm step has just made (surge.json, rain.json, ensemble.json, the model
suite) and what api.weather.gov says now. The warning is on while wind, rain, tide or surf reach the levels in LEVELS, or
the NWS has a watch or warning out for the shore, within six days.

  python -m mab_data.threat
Sources: NOAA NWS (api.weather.gov, public domain, no key); this app's own files.
"""
from __future__ import annotations

import datetime as dt, hashlib, io, json, re
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image

from .config import PATHS
from .net import get
from .sky import PLACES, hours

UTC = dt.timezone.utc; NY = ZoneInfo("America/New_York")
API = "https://api.weather.gov"
WORD = ("none", "Elevated", "High", "Severe")
LEVELS = dict(gust=(35, 45, 58), rain=(1.0, 1.75, 3.0), surf=(8, 11, 16))          # mph, inches of storm rain, feet of wave offshore: Elevated, High, Severe
SHORE = re.compile(r"Ocean|Monmouth|Atlantic|Cape May", re.I)
KIND = re.compile(r"Coastal Flood|Flood Watch|Flash Flood|High Wind|Wind Advisory|Storm (Watch|Warning)|Gale|Hurricane|Tropical|Winter Storm|Blizzard", re.I)
OCEAN_G, BAY_G = "ACYN4", ("SBTN4", "MTLN4", "BASN4")
WHERE = ("Ocean County", "Atlantic City area", "Monmouth County", "Cape May County")        # the app's shore first


def _lv(k, v):
    return sum(v >= x for x in LEVELS[k]) if v is not None else 0


def _when(t):
    """'Sunday night', 'Monday afternoon': the part of the day, New Jersey time."""
    d = dt.datetime.fromtimestamp(t, NY); h = d.hour
    if h < 5: return (d - dt.timedelta(days=1)).strftime("%A") + " night"
    return d.strftime("%A") + (" morning" if h < 12 else " afternoon" if h < 17 else " evening" if h < 20 else " night")


def _clock(t):
    d = dt.datetime.fromtimestamp(t, NY); return f"{d:%a} {d.hour % 12 or 12}{':%02d' % d.minute if d.minute else ''} {'AM' if d.hour < 12 else 'PM'}"


def _load(name):
    try: return json.loads((PATHS.web_data / name).read_text())
    except Exception: return None          # noqa: BLE001 - what is missing is left out, and the card says less


def _secs(t):
    return int(t) if isinstance(t, (int, float)) else int(dt.datetime.fromisoformat(str(t).replace("Z", "+00:00")).timestamp())


def nws_alerts(log):
    L, ok = [], False
    for q in ("area=NJ", "zone=ANZ450,ANZ451,ANZ452,ANZ453,ANZ454,ANZ455"):
        try:
            for f in get(f"{API}/alerts/active?{q}", 40, tries=3).json()["features"]:
                p = f["properties"]; marine = q.startswith("zone")
                if not KIND.search(p["event"]) or not (marine or SHORE.search(p.get("areaDesc") or "")): continue
                e = dict(e=p["event"], on=p.get("onset") or p.get("effective"), off=p.get("ends") or p.get("expires"), sea=marine)
                where = None if marine else _where(p.get("areaDesc") or "")
                old = next((x for x in L if all(x[k] == e[k] for k in e)), None)
                if old is None: L.append(dict(e, where=where))
                elif where and (old["where"] is None or WHERE.index(where) < WHERE.index(old["where"])): old["where"] = where
            ok = True
        except Exception as ex:          # noqa: BLE001
            log("threat: NWS alerts not read:", repr(ex)[:120])
    # the same kind of watch with different hours in different counties: each line says whose hours they are, Ocean County first
    many = {x["e"] for x in L if not x["sea"] and sum(y["e"] == x["e"] and not y["sea"] for y in L) > 1}
    for x in L:
        w = x.pop("where", None)
        if x["e"] in many and w: x["e"] += f" ({w})"
    L.sort(key=lambda x: (x["sea"], "Ocean County" not in x["e"] and "(" in x["e"]))
    return L, ok


def _where(area):
    return next((name for name, k in zip(WHERE, ("Ocean", "Atlantic", "Monmouth", "Cape May")) if k in area), None)


def nws_words(log):
    """The newest forecast discussion of NWS Mount Holly: its key message on the storm and its paragraphs on rain, wind and tide, word for word."""
    try:
        first = get(f"{API}/products/types/AFD/locations/PHI", 40, tries=3).json()["@graph"][0]
        q = get(f"{API}/products/{first['id']}", 40, tries=3).json(); x = q["productText"]
    except Exception as ex:          # noqa: BLE001
        log("threat: NWS discussion not read:", repr(ex)[:120]); return None
    flat = lambda s: re.sub(r"\s+", " ", s).strip()
    out = dict(t=_secs(q["issuanceTime"]), key=None, part={})
    m = re.search(r"\.KEY MESSAGES\.\.\.(.*?)&&", x, re.S)
    if m:
        msgs = [flat(s) for s in re.split(r"\n\s*\n|\n(?=\d\. )", m[1]) if flat(s)]
        hit = [re.sub(r"^\d\.\s*", "", s) for s in msgs if re.search(r"coastal storm|nor'?easter|strong storm|hurricane|tropical", s, re.I)]
        out["key"] = hit[0] if hit else None
    for k, head in (("rain", r"Heavy rain[^:\n]*:"), ("wind", r"(?:Strong |Damaging |High )?Winds?:"), ("coast", r"(?:Coastal|Tidal) [Ff]looding:")):
        m = re.search(r"(?m)^" + head + r"(.*?)(?=\n\s*\n)", x, re.S)
        if m: out["part"][k] = flat(m[1])[:900]
    m = re.search(r"(?m)^\.MARINE\.\.\.(.*?)^&&", x, re.S)
    if m:
        sea = [flat(s) for s in re.split(r"\n\s*\n", m[1]) if re.search(r"\bseas?\b", s, re.I) and re.search(r"feet|\bft\b", s)]
        hit = [s for s in sea if re.search(r"storm|gale", s, re.I)]
        if hit: out["part"]["surf"] = hit[0][:600]
    return out


def nws_grid(t0, n, log):
    """NWS forecast grid at five places on the shore: gusts (mph) and the direction they come from hour by hour, rain (inches) hour by hour."""
    out = []
    for name, la, lo in PLACES:
        try:
            g = get(f"{API}/points/{la},{lo}", 40, tries=3).json()["properties"]["forecastGridData"]; p = get(g, 60, tries=3).json()["properties"]
            rain = np.zeros(n)
            for v in (p.get("quantitativePrecipitation") or {}).get("values", []):
                a, d = v["validTime"].split("/"); m = re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?)?", d); h = max(1, int(m[1] or 0) * 24 + int(m[2] or 0)) if m else 1; i = int((dt.datetime.fromisoformat(a).timestamp() - t0) // 3600)
                for j in range(max(i, 0), min(i + h, n)): rain[j] = (v["value"] or 0) / 25.4 / h
            out.append(dict(n=name, gust=hours(p.get("windGust"), t0, n, 0.621371), dir=hours(p.get("windDirection"), t0, n), rain=rain))
        except Exception as ex:          # noqa: BLE001
            log("threat: NWS grid at", name, "not read:", repr(ex)[:100])
    return out


def model_gusts(a, b, log):
    """Each model's highest gust (mph) at the five places between a and b, for the models that reach to the end of the storm."""
    mx = PATHS.web_data / "mx"
    try: ix = json.loads((mx / "index.json").read_text())
    except Exception: return []          # noqa: BLE001
    out = []
    for m in ix["models"]:
        f = m["fields"].get("g"); T = [m["run"] + 3600 * h for h in m["steps"]]
        if not f or T[-1] < b - 6 * 3600: continue
        use = [i for i, t in enumerate(T) if a - 3 * 3600 <= t <= b + 3 * 3600 and i not in f.get("miss", [])]
        if not use: continue
        try:
            raw = (mx / f"{m['id']}.bin").read_bytes()[f["o"]:f["o"] + f["n"]]; z = np.asarray(Image.open(io.BytesIO(raw)).convert("L"))
            g = ix["grids"][m["grid"]]; e = ix["enc"]["g"]; top = []
            for _, la, lo in PLACES:
                x = int(round((lo - g["lon0"]) / g["d"])); y = int(round((g["lat1"] - la) / g["d"]))
                c = [int(z[(i // f["cols"]) * g["ny"] + y, (i % f["cols"]) * g["nx"] + x]) for i in use]
                top.append(max((e[1] + (v - 1) * e[2] for v in c if v), default=0) * 2.23694)
            if max(top) > 0: out.append(dict(n=m["short"], mph=round(max(top))))
        except Exception as ex:          # noqa: BLE001
            log("threat: gusts of", m["id"], "not read:", repr(ex)[:100])
    return out


def compass(d):
    return None if d is None else ("north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest")[int((d + 22.5) // 45) % 8]


def waters(a, b, sg):
    """Highest water at every gauge between a and b, and the high tides at the ocean and three bays."""
    T = [_secs(t) for t in sg["t"]]; lo, hi = a - 6 * 3600, b + 24 * 3600
    use = [i for i, t in enumerate(T) if lo <= t <= hi]
    if not use: return [], []
    G, tides = [], []
    for n in sg["nodes"]:
        ft = lambda cm, n=n: None if cm is None else round(cm / 30.48 + n["off"], 1)
        stage = lambda cm, n=n: 0 if cm is None else 3 if cm >= n["flood"]["major"] else 2 if cm >= n["flood"]["moderate"] else 1 if cm >= n["flood"]["minor"] else 0
        fc = [(n["fc"][i], i) for i in use if n["fc"][i] is not None]
        if not fc: continue
        v, i = max(fc); top = max((n["hi"][j] for j in use if n["hi"][j] is not None), default=v)
        nws = [(n["nws"][j], j) for j in use if n.get("nws") and n["nws"][j] is not None]
        q = dict(id=n["id"], n=n["name"], t=T[i], ft=ft(v), s=stage(v), ft_hi=ft(top), s_hi=stage(top), minor=ft(n["flood"]["minor"]))
        if nws:
            w, j = max(nws); q.update(nws_ft=ft(w), nws_s=stage(w), nws_t=T[j])
        G.append(q)
        if n["id"] == OCEAN_G or n["id"] in BAY_G:
            f = n["fc"]
            for i in use:
                if 0 < i < len(T) - 1 and None not in (f[i - 1], f[i], f[i + 1]) and f[i] > f[i + 1] and f[i] >= f[i - 1]:
                    w = n["nws"][i] if n.get("nws") else None
                    tides.append(dict(id=n["id"], n=n["name"], t=T[i], ft=ft(f[i]), s=stage(f[i]), ft_hi=ft(n["hi"][i]), s_hi=stage(n["hi"][i]), nws_ft=ft(w)))
    return G, sorted(tides, key=lambda q: q["t"])


STAGE = ("no flood stage", "minor flooding", "moderate flooding", "major flooding")


def coast_hazard(G):
    if not G: return None
    fc = max(q["s"] for q in G); hi = max(q["s_hi"] for q in G); nws = max((q.get("nws_s", 0) for q in G), default=0); best = max(fc, nws)
    at = lambda k, v: [q["n"].replace(" (ocean)", " ocean").replace(",", "") for q in G if q[k] >= v]
    level = 3 if best >= 2 or len(at("s_hi", 3)) >= 3 else 2 if len(at("s", 1)) >= 3 or len(at("s_hi", 2)) >= 3 else 1 if max(best, hi) >= 1 else 0      # one gauge touching its lowest stage is not a High
    names = lambda L: ", ".join(L[:4]) + (f" and {len(L) - 4} more" if len(L) > 4 else "")
    short = lambda s: STAGE[s].replace(" flooding", "")
    wide = max([v for v in (1, 2, 3) if len(at("s_hi", v)) >= min(3, len(G))], default=0)          # the stage the high end reaches at three gauges or more: one creek alone does not make the headline
    if best >= 1:
        flooded = sorted(q["t"] for q in G if q["s"] >= 1) or sorted(q["nws_t"] for q in G if q.get("nws_s", 0) >= 1)
        head = f"{short(best).capitalize()} flooding likely in the back bays" if not any(q["id"] == OCEAN_G and q["s"] >= 1 for q in G) else f"{short(best).capitalize()} flooding likely, ocean and bays"
        head += f", {_when(flooded[len(flooded) // 2])}" + (f"; {short(wide)} possible" if wide > best else "")
        only = lambda v: [x for x in at("s", v) if x not in at("s", v + 1)]                                  # each gauge is named under its own stage, never under a higher one
        text = "This app's best estimate reaches " + ", and ".join(f"{STAGE[v]} at {names(only(v))}" for v in range(fc, 0, -1) if only(v)) + "." if fc >= 1 else "The NWS forecast reaches flood stage."
        if hi > fc: text += f" The high end reaches {STAGE[hi]} at {names(at('s_hi', hi))}."
    elif hi >= 1:
        head = f"Not certain: could reach {short(wide or 1)} flooding"
        text = f"This app's best estimate stays under flood stage, but the high end reaches {STAGE[hi]} at {names(at('s_hi', hi))}. A slower storm keeps the onshore wind on the water for more high tides."
    else:
        head = "Water stays under flood stage on this run"; text = "Neither the best estimate nor the high end reaches flood stage at any of the gauges."
    w = [q for q in G if "nws_ft" in q]
    if w: text += " NWS forecast at its three ocean gauges: " + "; ".join(f"{q['n'].replace(' (ocean)', '')} {q['nws_ft']} ft ({'below flood stage' if not q['nws_s'] else STAGE[q['nws_s']]})" for q in w) + "."
    return dict(k="coast", name="Coastal flooding", level=level, head=head, text=text)


def build(log=print):
    now = int(dt.datetime.now(UTC).timestamp()); t0 = now // 3600 * 3600; n = 144
    sg, rn, en = _load("surge.json"), _load("rain.json"), _load("ensemble.json")
    grid = nws_grid(t0, n, log); alerts, alerts_read = nws_alerts(log); words = nws_words(log)
    # the storm's hours: the rain blend's storm, widened by the hours the NWS grid has gusts of 35 mph or more
    st = (rn or {}).get("storm") or {}
    a, b = (st.get("a"), st.get("b")) if st.get("b", 0) > now else (None, None)
    windy = [i for i in range(n) if any((g["gust"][i] or 0) >= LEVELS["gust"][0] for g in grid)]
    if windy:
        w0, w1 = t0 + 3600 * windy[0], t0 + 3600 * (windy[-1] + 1)
        if a is None or w0 < b + 24 * 3600: a, b = min(a or w0, w0), max(b or w1, w1)
        if a > w1 + 24 * 3600: a, b = w0, w1
    # a few drops of rain are not the storm: then the days go by the highest waves, if they are high
    if not windy and (a is None or max(st.get("mid") or [0]) < .5):
        e_ = ((en or {}).get("b") or {}).get("44091") or dict(t=[], mid=[]); k_ = [i for i, t in enumerate(e_["t"]) if now <= t <= now + 5 * 86400 and e_["mid"][i] is not None]
        if k_:
            i_ = max(k_, key=lambda i: e_["mid"][i])
            if e_["mid"][i_] / 30.48 >= LEVELS["surf"][0]: a, b = max(t0, e_["t"][i_] - 12 * 3600), e_["t"][i_] + 12 * 3600
    if a is None: a, b = t0, t0 + 72 * 3600
    out = dict(built=now, a=a, b=b, on=False, level=0, hazards=[], tides=[], gauges=[], alerts=alerts, alerts_read=alerts_read)
    H = []
    i0, i1 = max(0, (a - t0) // 3600 - 3), min(n, (b - t0) // 3600 + 6)
    # wind
    peak = None
    for g in grid:
        for i in range(i0, i1):
            if g["gust"][i] is not None and (peak is None or g["gust"][i] > peak[0]): peak = (g["gust"][i], t0 + 3600 * i, g["dir"][i], g["n"])
    mods = model_gusts(a, b, log)
    med = int(np.median([m["mph"] for m in mods])) if mods else None
    if peak or med:
        top = max(peak[0] if peak else 0, med or 0)
        bits = []
        if peak: bits.append(f"NWS forecast grid: gusts up to {round(peak[0])} mph ({peak[3]}, {_when(peak[1])}" + (f", from the {compass(peak[2])}" if peak[2] is not None else "") + ").")
        if mods: bits.append(f"{len(mods)} models: highest gust at these places {min(m['mph'] for m in mods)} to {max(m['mph'] for m in mods)} mph, middle one {med}.")
        w = (dict(k="wind", name="Wind", level=_lv("gust", top), head=(("Gusts " + (f"{round(min(peak[0], med) / 5) * 5} to " if peak and med and round(min(peak[0], med) / 5) != round(top / 5) else "to about ") + f"{round(top / 5) * 5} mph") if top >= 25 else "Not a windy one on this run"), text=" ".join(bits), at=peak[1] if peak else None))
        # raw model gusts run high on the coast: Severe needs the NWS grid or the calibrated blend of models (NBM) near it too
        official = max([peak[0] if peak else 0] + [m["mph"] for m in mods if m["n"] == "NBM"])
        if w["level"] == 3 and official < 50:
            r = round(official / 5) * 5; high = sorted(m["mph"] for m in mods)[-4:]
            w.update(level=2, head=f"Gusts {r - 5} to {r + 5} mph likely; {round(high[0] / 5) * 5}+ possible", text=w["text"] + f" Rated High, not Severe: the NWS grid and the calibrated blend of models stay near {round(official)} mph, while several raw models run much higher.")
        H.append(w)
    # rain
    if st.get("mid") and st.get("b", 0) > now:
        mid, hi, lo = max(st["mid"]), max(st["hi"]), min(st["lo"])
        nws = [float(g["rain"][i0:i1].sum()) for g in grid]
        text = f"This app's blend of {len(rn.get('src', []))} rain forecasts: about {min(st['mid']):.1f} to {mid:.1f} in along the shore, and up to {hi:.1f} in if it runs high."
        if nws and max(nws) > 0: text += f" NWS forecast grid at five shore places: {min(nws):.1f} to {max(nws):.1f} in."
        H.append(dict(k="rain", name="Rain and rivers", level=_lv("rain", max(mid, max(nws, default=0))), head=f"About {mid:.1f} in of rain, up to {hi:.1f} in" + (", on soaked ground" if words and re.search(r"saturat|water ?logged|soaked", words["part"].get("rain", ""), re.I) else ""), text=text, at=(st.get("peak", {}).get("when") or [None])[0], lo=round(lo, 2), mid=round(mid, 2), hi=round(hi, 2), nws=round(max(nws, default=0), 2)))
    # tide and surge
    if sg:
        G, tides = waters(a, b, sg); out["gauges"], out["tides"] = G, tides; h = coast_hazard(G)
        if h:
            h["at"] = max(G, key=lambda q: q["s_hi"] * 100 + q["ft_hi"] - q["minor"])["t"]; H.append(h)
    # surf and beach
    e = ((en or {}).get("b") or {}).get("44091")
    if e:
        use = [i for i, t in enumerate(e["t"]) if a - 6 * 3600 <= t <= b + 24 * 3600]
        if use:
            i = max(use, key=lambda i: e["mid"][i]); mid, hi = e["mid"][i] / 30.48, max(e["hi"][j] for j in use) / 30.48
            H.append(dict(k="surf", name="Surf and beaches", level=_lv("surf", mid), head=f"Waves offshore about {round(mid)} ft, up to {round(hi)} ft", text=f"NOAA wave ensemble at the Barnegat buoy, corrected by this app: {round(mid)} ft around {_when(e['t'][i])}, 8 in 10 chance of no more than about {round(hi)} ft. Beaches that lost sand this week have less to give.", at=e["t"][i]))
    order = dict(coast=0, rain=1, wind=2, surf=3); H.sort(key=lambda h: (-h["level"], order[h["k"]]))
    if words:
        for h in H:
            if h["k"] in words["part"]: h["nws_words"] = words["part"][h["k"]]
        out["nws"] = dict(t=words["t"], key=words["key"])
    lvl = max((h["level"] for h in H), default=0)
    watch = [x for x in alerts if not x["sea"] and re.search(r"Watch|Warning|Advisory", x["e"]) and _secs(x["off"] or now + 1) > now]
    sea = [x for x in alerts if x["sea"] and re.search(r"Gale|Storm|Hurricane", x["e"]) and _secs(x["off"] or now + 1) > now]
    out.update(hazards=H, level=lvl, on=bool((lvl >= 2 or watch or sea) and a - now < 6 * 86400 and b > now - 6 * 3600))
    ne = peak is not None and peak[2] is not None and (peak[2] <= 100 or peak[2] >= 330)
    # it is called a storm when wind, rain or surf make it one, and a nor'easter when that wind comes off the ocean; else the water alone gives the headline
    got = {h["k"]: h["level"] for h in H}; strong = max((got.get(q, 0) for q in ("wind", "rain", "surf")), default=0); said = bool(words and words.get("key") and re.search(r"coastal storm|nor'?easter", words["key"], re.I))
    name = "Nor'easter" if said or (ne and (got.get("wind", 0) >= 1 or got.get("surf", 0) >= 2)) else "Storm" if strong >= 1 else "High water"
    w0, w1 = _when(a), _when(b); head = next((h["head"] for h in H if h["k"] == "coast"), None)
    out["name"] = name; out["title"] = head if name == "High water" and head and got.get("coast", 0) else f"{name}: {w0}" + ("" if w0 == w1 else f" into {w1}")
    do = []
    k = {h["k"]: h["level"] for h in H}
    if k.get("coast", 0) >= 1 or k.get("rain", 0) >= 2: do.append(f"Move cars off streets that flood before {_when(min((q['t'] for q in out['tides'] if q['s_hi'] >= 1), default=b))}.")
    if k.get("wind", 0) >= 2: do.append(f"Bring in or tie down loose things before {_when(a)}. Charge phones: power can go out.")
    if k.get("rain", 0) >= 1 or k.get("coast", 0) >= 1: do.append("Do not drive or walk into flood water.")
    if k.get("surf", 0) >= 1: do.append("Stay off the beach, jetties and dune edges while the surf is up.")
    do.append("Follow NWS and your town. Emergencies: 911. This app is not for dispatch.")
    out["todo"] = do
    out["levels"] = {h["k"]: h["level"] for h in H}
    old = _load("threat.json") or {}
    moved = [f"{h['name']}: {WORD[old['levels'][h['k']]]} to {WORD[h['level']]}" for h in H if h["k"] in (old.get("levels") or {}) and old["levels"][h["k"]] != h["level"]]
    kind = lambda x: x["e"].split(" (")[0]
    new = sorted({kind(x) for x in watch + sea} - {kind(x) for x in old.get("alerts", [])})
    if new: moved.append("New from NWS: " + ", ".join(new))
    out["changed"] = moved
    out["rev"] = hashlib.sha1(json.dumps([out["on"], out["levels"], sorted({kind(x) for x in watch + sea}), _when(a)]).encode()).hexdigest()[:10]
    (PATHS.web_data / "threat.json").write_text(json.dumps(out, separators=(",", ":")))
    log("storm warning:", "ON" if out["on"] else "off", WORD[lvl], out["title"], {h["name"]: WORD[h["level"]] for h in H}, "changed:", moved or "nothing")
    return out


if __name__ == "__main__": build()
