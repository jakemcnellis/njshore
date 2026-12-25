"""How high the three rivers with flood stages near us come up, hour by hour, and when they are back in their banks: Toms River, Metedeconk,
Manasquan (two gauges). The NWS forecasts these only while they flood.

Rain on the land each gauge drains goes through a small model of ground and brooks: a soil that fills and dries, the part that runs off (more
the wetter it is), three quick stores in a row (faster the fuller), two slower ones, the ground water, and the time the water needs to the
gauge. Five sets of its 13 numbers per river, each fitted on NOAA's hourly 1 km rain (AORC) and the USGS record of 2010 to 2025 with other
years left out (rivers_fit.py). They were fitted on what they are for: the hours after a moment in a storm, with the river's own reading of
that moment known. Here every set runs through the last four months, is put right by the newest readings, and runs on with every rain member
of rain.py, so each answer is a chance: crest, its hour, and the hour the river is under flood stage again. A second opinion comes from
NOAA's National Water Model, brought to the gauge's own flow of today. Experimental.

Rain so far: hour by hour from radar and gauges (MRMS), kept from run to run; before that day by day from the station grid of the regional
climate centers (ACIS). Flow and stage: USGS.
"""
from __future__ import annotations

import datetime as dt, gzip, json, sys
from pathlib import Path

import numpy as np

from .config import PATHS
from .net import SESSION, get

UTC = dt.timezone.utc; H = 3600; STATIC = Path(__file__).with_name("static_rivers.json"); API = "https://api.water.noaa.gov/nwps/v1"
R = dict(toms=dict(lid="TMRN4", usgs="01408500", reach="9453743", name="Toms River", at="near Toms River", lon=-74.223, lat=39.986, st=(11, 12, 13, 14)),
         mete=dict(lid="LAWN4", usgs="01408120", reach="9442143", name="Metedeconk", at="Lakewood", lon=-74.153, lat=40.092, st=(7, 8, 9, 10)),
         allen=dict(lid="ALLN4", usgs="01408029", reach="9441199", name="Manasquan", at="Allenwood", lon=-74.118, lat=40.146, st=(13, 14.5, 17, 18)),
         sqnk=dict(lid="SAMN4", usgs="01408000", reach="9442083", name="Manasquan", at="Squankum", lon=-74.156, lat=40.163, st=(7, 8.5, 10, 11)))
SPIN, BEFORE = 125 * 24, 72                                      # hours the model runs before now; hours whose stores are kept
T12 = (.5, 1.5, 5.3, 10.7, 15.8, 20.9, 24, 23, 19.4, 13.4, 7.9, 3.2)       # monthly mean temperature at Toms River, C


def _stage(S, q):
    """Stage (ft) for a flow (cfs) from the gauge's own pairs of readings since 2010; beyond the highest flow the last slope goes on."""
    r = np.array(S["rating"]); x, y = np.log(r[:, 0]), r[:, 1]; k = max((y[-1] - y[-4]) / (x[-1] - x[-4]), 0); l = np.log(np.maximum(q, 1e-3)); return np.where(l > x[-1], y[-1] + k * (l - x[-1]), np.interp(l, x, y))


def _flow(S, h):
    """The other way round."""
    r = np.array(S["rating"]); x, y = np.log(r[:, 0]), r[:, 1]; k = max((y[-1] - y[-4]) / (x[-1] - x[-4]), 1e-3); return float(np.exp(x[-1] + (h - y[-1]) / k if h > y[-1] else np.interp(h, y, x)))


def dry_air(t):
    """Water the air could take from the ground in each hour that ends at t (epoch), mm: Oudin's formula with the month's mean temperature."""
    d = np.asarray(t, float) / 86400; y = (d - 14610) % 365.25; z = (d % 1) * 24 - 5; T = np.interp(y, np.r_[-15, np.arange(12) * 30.44 + 15.2, 380], np.r_[T12[-1], T12, T12[0]]); phi = np.radians(40.05); de = .409 * np.sin(2 * np.pi * y / 365 - 1.39); ws = np.arccos(-np.tan(phi) * np.tan(de))
    ra = 24 * 60 / np.pi * .082 * (1 + .033 * np.cos(2 * np.pi * y / 365)) * (ws * np.sin(phi) * np.sin(de) + np.cos(phi) * np.cos(de) * np.sin(ws)); return np.maximum(ra / 2.45 * (T + 5) / 100, 0) * np.maximum(np.sin((z % 24 - 6) / 12 * np.pi), 0) * np.pi / 24


def run(st, P, E, th, keep=0):
    """The model over the hours of P (hours, columns): st the seven stores (7, columns), th its 13 numbers (13, columns). Returns the runoff in
    mm an hour (before the travel time), the stores at the end, and those before each of the last `keep` hours."""
    Sm, b, kp, be, al, kf, km, kg, fi, cp, gl, ep, _ = th; of, om, og = (1 - np.exp(-1 / k) for k in (kf, km, kg)); S, x1, x2, x3, m1, m2, g = st.copy(); b1 = 1 + b; top = Sm * b1; q = np.empty((len(P), th.shape[1])); K = []
    for i in range(len(P)):
        if keep and i >= len(P) - keep: K.append(np.stack([S, x1, x2, x3, m1, m2, g]))
        p = P[i] * cp; qi = fi * p; p1 = p - qi; e = E[i] * np.minimum(1, S / (.6 * Sm)); n = np.maximum(p1 - e, 0)
        r = np.maximum(n - (Sm - S) + Sm * np.maximum(1 - (top * (1 - np.maximum(1 - S / Sm, 0) ** (1 / b1)) + n) / top, 0) ** b1, 0); r = np.minimum(r, n); S = np.clip(np.where(n > 0, S + n - r, S - (e - p1)), 0, Sm); c = np.minimum(kp * (S / Sm) ** be, S); S = S - c
        x1 = x1 + al * r + qi; o = x1 * np.minimum(of * (1 + ep * x1), .95); x1 = x1 - o; x2 = x2 + o; o = x2 * np.minimum(of * (1 + ep * x2), .95); x2 = x2 - o; x3 = x3 + o; o = x3 * np.minimum(of * (1 + ep * x3), .95); x3 = x3 - o; y = o
        m1 = m1 + (1 - al) * r; o = m1 * om; m1 = m1 - o; m2 = m2 + o; o = m2 * om; m2 = m2 - o; y = y + o; g = g + c * (1 - gl); o = g * og; g = g - o; q[i] = y + o
    return q, np.stack([S, x1, x2, x3, m1, m2, g]), np.stack(K) if K else None


def late(q, lag):
    """Runoff (hours, columns) at the gauge after each column's travel time; the first hours of q must lie before the first hour wanted."""
    n = np.floor(lag).astype(int); f = lag - n; m = int(n.max()) + 1; j = np.arange(q.shape[1]); i = np.arange(m, len(q))[:, None]; return (1 - f) * q[i - n, j] + f * q[i - n - 1, j]


# ---- rain on the land above each gauge
MRMS = "https://noaa-mrms-pds.s3.amazonaws.com"; BOX = (-74.50, 39.93, -74.05, 40.29)         # the four basins


def _cut(b):
    """One MRMS map (gz) -> mm on the box of the basins, 1 km."""
    import eccodes as ec
    h = ec.codes_new_from_message(gzip.decompress(b))
    try: a = ec.codes_get_values(h).reshape(ec.codes_get(h, "Nj"), ec.codes_get(h, "Ni")); la, lo = ec.codes_get(h, "latitudeOfFirstGridPointInDegrees"), ec.codes_get(h, "longitudeOfFirstGridPointInDegrees")
    finally: ec.codes_release(h)
    lo = lo - 360 if lo > 180 else lo; j0, j1, i0, i1 = round((la - BOX[3]) * 100), round((la - BOX[1]) * 100) + 1, round((BOX[0] - lo) * 100), round((BOX[2] - lo) * 100) + 1; x = a[j0:j1, i0:i1].astype(np.float32); x[x < 0] = np.nan; return x, la - .01 * np.arange(j0, j1), lo + .01 * np.arange(i0, i1)


def _inside(S, lon, lat, grow=0.):
    from shapely import contains_xy
    from shapely.geometry import Polygon
    X, Y = np.meshgrid(lon, lat) if np.ndim(lon) == 1 else (lon, lat); return {k: contains_xy(Polygon(S[k]["land"]).buffer(grow), X, Y) for k in R}


def rain_so_far(S, now, near, log=print):
    """mm on each basin for every hour from SPIN hours ago up to `now` (a full hour): {river: array}. near(label) -> {river: mm} from the
    places of rain.py for an hour whose map is missing."""
    from concurrent.futures import ThreadPoolExecutor
    from .pools import workers
    f = PATHS.cache / "rivers_rain.json"; ks = list(R); n1 = int(now.timestamp()); hrs = [n1 - H * i for i in range(SPIN)][::-1]
    try: C = json.loads(f.read_text())
    except Exception: C = {}                                                                   # noqa: BLE001 - the first run
    C.setdefault("h", {}); C.setdefault("d", {}); want = [t for t in hrs[-60:] if not (str(t) in C["h"] and C["h"][str(t)][4])]; url = lambda t, p, a: (lambda q: f"{MRMS}/CONUS/{p}_QPE_{a}_00.00/{q:%Y%m%d}/MRMS_{p}_QPE_{a}_00.00_{q:%Y%m%d-%H}0000.grib2.gz")(dt.datetime.fromtimestamp(t, UTC))

    def one(t):
        for p, a, fin in (("MultiSensor", "01H_Pass2", 1), ("MultiSensor", "01H_Pass1", 0), ("RadarOnly", "01H", 0)):
            try: r = get(url(t, p, a), 60, tries=2)
            except Exception: r = None                                                         # noqa: BLE001
            if r is not None and len(r.content) > 500: return t, r.content, fin
        return t, None, 0
    if want:
        ex = workers(2)
        try:
            with ThreadPoolExecutor(12) as net: J = [(t, ex.submit(_cut, b), fin) for t, b, fin in net.map(one, want) if b]
            M = None
            for t, j, fin in J:
                x, la, lo = j.result(); M = M or _inside(S, lo, la); C["h"][str(t)] = [round(float(np.nanmean(x[M[k]])), 2) for k in ks] + [fin]
        finally: ex.shutdown()
    day0 = dt.datetime.fromtimestamp(hrs[0], UTC).date(); have = {d for d in C["d"]}; days = [str(day0 + dt.timedelta(days=i)) for i in range(SPIN // 24 + 2)]
    if [d for d in days[:-3] if d not in have]:                                                # day d of the grid: the 24 hours that end at 12 UTC on d
        try:
            r = SESSION.post("https://data.rcc-acis.org/GridData", json=dict(grid="1", bbox=",".join(str(v) for v in BOX), sdate=days[0], edate=days[-1], elems="pcpn", meta="ll"), timeout=90).json(); M = _inside(S, np.array(r["meta"]["lon"]), np.array(r["meta"]["lat"]), .012)
            for d, x in r["data"]:
                x = np.array(x, float); x[x < 0] = np.nan
                if all(np.isfinite(x[M[k]]).any() for k in ks): C["d"][d] = [round(float(np.nanmean(x[M[k]])) * 25.4, 2) for k in ks]
        except Exception as e: log("rivers: day grid not read:", repr(e)[:100])                # noqa: BLE001 - the last one stands in
    C["h"] = {t: v for t, v in C["h"].items() if int(t) > hrs[0]}; C["d"] = {d: v for d, v in C["d"].items() if d >= str(day0)}; f.write_text(json.dumps(C, separators=(",", ":"))); out = np.zeros((SPIN, 4)); how = [0, 0, 0, 0]
    for i, t in enumerate(hrs):
        h = C["h"].get(str(t)); d = C["d"].get(str((dt.datetime.fromtimestamp(t - 1, UTC) + dt.timedelta(hours=12)).date()))
        if h: out[i] = h[:4]; how[0] += 1
        elif (v := near(t)) is not None: out[i] = [v[k] for k in ks]; how[1] += 1
        elif d: out[i] = np.array(d) / 24; how[2] += 1
        else: out[i] = 3.5 / 24; how[3] += 1                                                   # an ordinary day: only where nothing at all is known
    log(f"rivers: rain on the basins, hours from maps {how[0]}, from our places {how[1]}, from the day grid {how[2]}, unknown {how[3]}; last 48 h (in)", dict(zip(ks, (np.nansum(out[-48:], 0) / 25.4).round(2).tolist()))); return {k: out[:, i] for i, k in enumerate(ks)}


def _nwm(v, S, q_now, now, until):
    """National Water Model: crest over the next days as a stage at the gauge, its flow scaled to what the gauge reads today."""
    top = None
    for ser in ("medium_range_blend", "medium_range", "short_range"):
        try: j = get(f"{API}/reaches/{v['reach']}/streamflow?series={ser}", 40).json()
        except Exception: continue                                                 # noqa: BLE001
        for key in ("mediumRangeBlend", "mediumRange", "shortRange"):
            q = j.get(key) or {}; d = (q.get("series") or q.get("mean") or q.get("member1") or {}).get("data") or []
            f = [(x["validTime"], float(x["flow"])) for x in d if x.get("flow") is not None]
            if len(f) < 10: continue
            t = [dt.datetime.fromisoformat(a.replace("Z", "+00:00")) for a, _ in f]; near = [b for a, (_, b) in zip(t, f) if abs((a - now).total_seconds()) < 4 * 3600] or [f[0][1]]; k = float(np.clip(q_now / max(np.mean(near), 1), .4, 2.5)) if q_now else 1.0; i = int(np.argmax([b for _, b in f]))
            if t[-1].timestamp() < until: continue                                  # it ends before the storm does: no crest in it
            return dict(crest=round(float(_stage(S, f[i][1] * k)), 1), at=int(t[i].timestamp()), series=ser, to=int(t[-1].timestamp()))
    return top


def formula(S, rain, q0, cold):
    """Crest flow (mm an hour) after a storm from its rain (mm in two days), the flow before it and the season: the plain rule fitted on the same storms.
    In the first day of a storm the middle of this and the model has been nearer than either."""
    l = np.log(np.maximum(rain, 12.7) / 25.4); c = S["c"]; return np.exp(c[0] + c[1] * l + c[2] * l * l + c[3] * np.log(np.maximum(q0, 1e-4)) + c[4] * cold)


def trend(seen, ours, turned, h):
    """Once a river has turned, its own fall over the last three hours against the model's (both ln per hour) goes on for about three hours: a fifth less
    off in those hours, a tenth in the five after (storms of the past). While it still rises the same made the crest forecast worse: left out there."""
    return np.exp(np.clip(np.nan_to_num(seen - ours), -.15, .15) * 3 * (1 - np.exp(-h / 3))) if turned else np.ones_like(h, float)


def _two_days(x):
    """The most rain in 48 hours, by column."""
    c = np.concatenate([np.zeros((1, x.shape[1])), np.cumsum(x, 0)]); return (c[48:] - c[:-48]).max(0) if len(x) > 48 else c[-1]


def ahead(S, hist, mem, E, ob, ago, cut, cold, rng, draws=3):
    """One river. hist: mm an hour up to now; mem: (hours, members) after it; E: dry_air for all those hours; ob: flow (mm an hour) by hour of hist, NaN
    where there is none; ago: hours since the storm of now began, None before it; cut: hours of mem that belong to it (the next one begins there). Returns (first hour's place counted from the
    start of hist, flow (hours, columns), each column's set and member, what the stores were put right by)."""
    th = np.array(S["m"]).T; e = S["err"]; n0 = len(hist); T = int(np.flatnonzero(np.isfinite(ob)).max()) + 1; st = np.zeros((7, th.shape[1])); st[0] = th[0] * .5; st[6] = 20.; q, _, K = run(st, np.repeat(hist[:T, None], th.shape[1], 1), E[:T], th, BEFORE); g = late(q, th[12]); z = np.nanmean(ob[T - 2:T]); L = np.clip(z / np.maximum(g[-2:].mean(0), 1e-6), .2, 5); out, lab = [], []; M = mem.shape[1]; one = lambda x: np.repeat(x[:, None], M, 1); o_ = ob[max(n0 - (ago or 24) - 6, 0):T]; i = int(np.nanargmax(o_)); turned = bool(z < .97 * o_[i] and len(o_) - i > 2); d = e["down" if turned else "up"]; seen = (np.log(max(ob[T - 1], 1e-9)) - np.log(max(ob[T - 4], 1e-9))) / 3 if T > 4 else np.nan; ours = (np.log(np.maximum(g[-1], 1e-9)) - np.log(np.maximum(g[-4], 1e-9))) / 3          # d: how sure, for a river that has turned or one still rising
    if ago: R1 = _two_days(np.concatenate([one(hist[n0 - ago:]), mem[:cut]])); b4 = ob[max(n0 - ago - 12, 0):n0 - ago + 1]; q1 = float(np.nanmedian(b4)) if np.isfinite(b4).any() else float(z)
    else: R1 = _two_days(mem[:cut]); q1 = float(z)
    for c in range(th.shape[1]):
        n = int(th[12, c]); f = th[12, c] - n; s = K[-(n + 1), :, c].copy(); s[1:] *= L[c]; P = np.concatenate([one(hist[T - n - 1:]), mem]); Ec = E[T - n - 1:T - n - 1 + len(P)]; go = lambda P, k: (lambda y: ((1 - f) * y[1:] + f * y[:-1])[:n0 - T + len(mem)])(run(np.repeat(s[:, None], k, 1), P, Ec, np.repeat(th[:, c:c + 1], k, 1))[0]); i2 = n0 - (T - n - 1) + cut
        P0 = P[:, :1].copy(); P0[max(n + 1 - int(e["seen"]), 0):] = 0; P1 = P.copy(); P1[i2:] = 0; y0 = go(P0, 1); y1 = go(P1, M) if cut < len(mem) else None; y = go(P, M); y1 = y if y1 is None else y1             # water from rain the river has answered to; with the rest of this storm; with the next one
        A, B, C = y0, np.maximum(y1 - y0, 0), np.maximum(y - y1, 0); j = min(n0 - T + cut + n + 2, len(y)); w = S.get("rule", .5); J = np.arange(M)

        def mend(x, part, a, b_, rain, q0):                            # how much more or less water of that rain brings the crest to the middle of model and rule
            if b_ - a < 6: return np.ones(M)
            i = a + x[a:b_].argmax(0); top = x[i, J]; m = part[i, J]; aim = top ** (1 - w) * np.maximum(formula(S, rain, q0, cold), q0) ** w; return np.where((rain >= 12.7) & (m > .05 * top), np.clip(1 + (aim - top) / np.maximum(m, 1e-9), .4, 2.5), 1.)
        r1 = mend(A + B, B, 0, j, R1, q1); y = A + r1 * B; y = y + C * mend(y + C, C, j, len(y), _two_days(mem[cut:]), y[min(j, len(y) - 1)]) if cut < len(mem) else y
        h = np.arange(1, len(y) + 1)[:, None]; m3 = trend(seen, ours[c], turned, h); y, y0 = y * m3, y0 * m3; sd = np.sqrt(d["a"] ** 2 * (1 - np.exp(-h / d["tau"])) + (d["b"] * np.clip(1 - y0 / np.maximum(y, 1e-9), 0, 1)) ** 2 + (d["c"] * np.minimum(np.abs(np.log(np.maximum(y, 1e-9) / max(z, 1e-9))), 1.5)) ** 2 + 4e-4)
        for _ in range(draws): out.append(y * np.exp(sd * rng.standard_normal(M))); lab.append(np.stack([np.full(M, c), J]))
    return T, np.concatenate(out, 1), np.concatenate(lab, 1), L


def _wq(x, w, p):
    """Weighted quantiles along the columns: x (hours, columns) or (columns,)."""
    x = np.atleast_2d(x); o = np.argsort(x, 1); c = np.cumsum(w[o], 1); c /= c[:, -1:]; return np.stack([np.take_along_axis(x, o, 1)[np.arange(len(x)), np.minimum((c < q).sum(1), x.shape[1] - 1)] for q in p])


def storms(past, mem, w, back=96):
    """The rains the river has just had or will get, by the middle of all members: [(first hour, last hour)] counted from now (0 = the hour that begins now,
    -5 = five hours ago). Four tenths of an inch or more, spells parted by 18 hours with next to nothing."""
    back = min(back, len(past)); x = np.r_[past[-back:], mem @ w / w.sum()]; wet = np.flatnonzero(x >= .25)
    if not len(wet): return []
    return [(int(g[0]) - back, int(g[-1]) - back) for g in np.split(wet, np.flatnonzero(np.diff(wet) > 18) + 1) if x[g[0]:g[-1] + 1].sum() >= 10]


def talk(L, n):
    """Which of them is the storm of now, one that has begun or begins within six hours: (hours since it began or None, hours until the one after it or n)."""
    now = [a for a, _ in L if a <= 6]; ago = -now[-1] if now and now[-1] < 0 else None; return ago, next((a for a, _ in L if a > 6), n)


LEADS = (6, 12, 24, 48, 72, 96)                                               # hours ahead at which every run is judged


def keep(out, seen, now, log=print, days=120):
    """Every run (at most one in three hours) kept next to what the rivers did afterwards, cache/rivers_log.json.gz, and the score since the
    record began: how far off the middle line was so many hours ahead, how far off "it stays as it is" would have been, and how often the
    reading lay in the 8-in-10 band; once for all hours and once for those in which the river had moved by half a foot or more."""
    import gzip
    f = PATHS.cache / "rivers_log.json.gz"; K = json.load(gzip.open(f, "rt")) if f.exists() else dict(runs=[], obs={}); n = now.timestamp()
    for i, o in seen.items(): K["obs"].setdefault(i, {}).update({str(h): y for h, y in o.items()})
    if not K["runs"] or n - K["runs"][-1]["at"] > 3 * H - 600:
        r = {}
        for e in out:
            g = e["f"]; j = [int((e["read"] // H * H + x * H - g["t0"]) // g["dt"]) for x in LEADS]
            r[e["id"]] = dict(read=e["read"], now=e["now"], top=e["top"], f=[[g[k][q] for k in ("lo", "mid", "hi")] if 0 <= q < len(g["mid"]) else None for q in j], crest=e["crest"] if e["on"] else None, up=e["up"], next=e["next"] and [e["next"][k] for k in ("lo", "mid", "hi", "t", "p")], nws=e["nws"], nwm=e["nwm"] and e["nwm"]["crest"])
        K["runs"].append(dict(at=int(n), r=r))
    K["runs"] = [r for r in K["runs"] if n - r["at"] < days * 24 * H]; K["obs"] = {i: {h: y for h, y in o.items() if n - int(h) * H < (days + 6) * 24 * H} for i, o in K["obs"].items()}
    with gzip.open(f, "wt") as g: json.dump(K, g, separators=(",", ":"))
    E = {}
    for r in K["runs"]:
        for i, q in r["r"].items():
            for j, x in enumerate(LEADS):
                y = K["obs"].get(i, {}).get(str(int(q["read"] // H) + x)); z = q["f"][j]
                if y is None or z is None or int(q["read"] // H) + x >= n // H: continue              # the hour has to be over
                for k in ("all", "moved") if abs(y - q["now"]) >= .5 else ("all",): E.setdefault((k, j), []).append((abs(z[1] - y), abs(q["now"] - y), z[0] - .05 <= y <= z[2] + .05))
    g = lambda k, m, d: [None if len(E.get((k, j), [])) < 12 else round(float(np.mean([e[m] for e in E[(k, j)]])), d) for j in range(len(LEADS))]
    s = dict(since=K["runs"][0]["at"], runs=len(K["runs"]), leads=list(LEADS), **{k: dict(n=[len(E.get((k, j), [])) for j in range(len(LEADS))], miss=g(k, 0, 2), still=g(k, 1, 2), band=g(k, 2, 2)) for k in ("all", "moved")})
    log("rivers on record since", dt.datetime.fromtimestamp(s["since"], UTC).strftime("%b %d"), s["runs"], "runs; ft off by hours ahead", LEADS, "all", s["all"], "moved", s["moved"]); return s


def build(t, A, w, now, log=print):
    """t: hour marks (the start of each hour); A: rain members (members, hours, places) in inches, measured up to now; w: their weights. Writes web/data/rivers.json."""
    from .rain import AT, BACK
    S = json.loads(STATIC.read_text()); out = []; hrs = {}; names = [a[0] for a in AT]; W3 = {k: np.array([S[k]["at"].get(a, 0.) for a in names]) for k in R}; n1 = int(t[BACK]); at = lambda x: (lambda i: {k: float(A[0, i] @ W3[k]) * 25.4 for k in R} if 0 <= i < BACK else None)(int(round((x - H - t[0]) / H)))
    past = rain_so_far(S, dt.datetime.fromtimestamp(n1, UTC), at, log); lab = n1 - H * np.arange(SPIN)[::-1]; fut = n1 + H * np.arange(1, A.shape[1] - BACK + 25); E = dry_air(np.r_[lab, fut]); mem = {k: np.concatenate([(A[:, BACK:] @ W3[k]).T * 25.4, np.zeros((24, len(A)))]) for k in R}                                 # a day without rain at the end, for the crests of the last hours
    j = get("https://waterservices.usgs.gov/nwis/iv/?format=json&parameterCd=00060,00065&siteStatus=all&period=P5D&sites=" + ",".join(v["usgs"] for v in R.values()), 90, tries=3).json(); D = {}
    for s in j["value"]["timeSeries"]:
        k = s["sourceInfo"]["siteCode"][0]["value"], s["variable"]["variableCode"][0]["value"]; D[k] = [(dt.datetime.fromisoformat(v["dateTime"]).timestamp(), float(v["value"])) for v in s["values"][0]["value"] if float(v["value"]) > -900]
    for k, v in R.items():
        f = S[k]; h = D.get((v["usgs"], "00065")) or []; q = D.get((v["usgs"], "00060")) or []
        if not h: log("no reading at", v["name"], v["at"]); continue
        if not q or q[-1][0] < h[-1][0] - 3 * H: q = [(x, _flow(f, y)) for x, y in h]                      # no flow given: from the stage
        if now.timestamp() - h[-1][0] > 12 * H: log("last reading at", v["name"], v["at"], "is", round((now.timestamp() - h[-1][0]) / H), "hours old: left out"); continue
        mm = .0283168 * 3.6 / f["km2"]; ob = np.full(SPIN, np.nan); G = {}
        for x, y in q: G.setdefault(int(x // H), []).append(y)
        for i, x in enumerate(lab):
            if x // H in G: ob[i] = np.mean(G[x // H]) * mm
        ago, nx = talk(storms(past[k], mem[k], w), len(mem[k])); T, Y, C, L = ahead(f, past[k], mem[k], E, ob, ago, nx, now.month in (11, 12, 1, 2, 3, 4), np.random.default_rng(3)); ww = w[C[1]] / w[C[1]].sum(); t1 = int(lab[0] + T * H); hn, qn = h[-1][1], q[-1][1]; off = hn - float(_stage(f, qn)); Z = _stage(f, Y / mm) + off * np.exp(-np.arange(1, len(Y) + 1) / 72)[:, None]; tt = t1 + H * np.arange(len(Z)); st0 = max(n1 - ((ago or 18) + 6) * H, h[-1][0] - 96 * H)          # this storm: from six hours before its rain
        cut = min(max(nx + int(f["m"][0][12]) + 2 + SPIN - T, 6), len(Z)); fl = v["st"][1]; wq = lambda x, *p: _wq(np.asarray(x, float), ww, p)[:, 0]          # hours of Z that belong to this storm: until the next rain can be felt
        seen = [(y, x) for x, y in h if x >= st0] or [(hn, h[-1][0])]; top = max(seen); lo, mid, up = _wq(Z, ww, (.1, .5, .9)); Z1, Z2 = Z[:cut], Z[cut:]; hi = Z1.max(0); more = hi > top[0] + .05; crest = np.maximum(hi, top[0]); ct = wq(np.where(more, tt[Z1.argmax(0)], top[1]), .1, .5, .9); cr = wq(crest, .1, .5, .9)
        over = Z1 >= fl; wet = over.any(0); last = np.where(wet, tt[np.minimum(cut - over[::-1].argmax(0), len(Z) - 1)], h[-1][0]); dry = [int(x) for x in _wq(last.astype(float), ww if hn >= fl else np.where(wet, ww, 0), (.1, .5, .9))[:, 0]] if hn >= fl or float(ww[wet].sum()) >= .5 else None
        P = [round(100 * float(ww[crest >= x].sum())) for x in v["st"]]; b3 = [y for x, y in h if x <= h[-1][0] - 3 * H]; N = _nwm(v, f, qn, now, now.timestamp() + 12 * H); nws = nxt = None
        if len(Z2) > 12:                                                          # the storm after this one
            z2 = Z2.max(0); c2 = wq(z2, .1, .5, .9); q2 = [round(100 * float(ww[z2 >= x].sum())) for x in v["st"]]
            if q2[0] >= 10 or c2[1] - float(mid[cut - 1]) >= .7: nxt = dict(lo=round(float(c2[0]), 1), mid=round(float(c2[1]), 1), hi=round(float(c2[2]), 1), t=[int(x) for x in wq(tt[cut + Z2.argmax(0)], .1, .5, .9)], p=q2, a=int(tt[cut]))
        try:
            g = [x for x in get(f"{API}/gauges/{v['lid']}/stageflow/forecast", 40).json().get("data", []) if (x.get("primary") or -999) > -900]
            if g: b = max(g, key=lambda x: x["primary"]); nws = [b["primary"], int(dt.datetime.fromisoformat(b["validTime"].replace("Z", "+00:00")).timestamp())]
        except Exception: pass                                                     # noqa: BLE001 - only issued while a river floods
        got = float(past[k][-ago:].sum()) / 25.4 if ago else 0.; rest = float((mem[k][:max(cut - (SPIN - T), 0)].sum(0) * w).sum() / w.sum()) / 25.4; n = min(len(Z), 109); r1 = lambda a: [round(float(x), 2) for x in a[:n]]; hh = {}
        for x, y in h: hh[int(x // H)] = [int(x), y]
        B = {}
        for x, y in h: B.setdefault(int(x // H), []).append(y)
        hrs[v["lid"]] = {x: round(float(np.mean(y)), 2) for x, y in B.items()}
        e = dict(id=v["lid"], name=v["name"], at=v["at"], lon=v["lon"], lat=v["lat"], km2=round(f["km2"]), st=list(v["st"]), now=round(hn, 2), read=int(h[-1][0]), tr=round(hn - (b3[-1] if b3 else hn), 2), top=[round(top[0], 2), int(top[1])], up=round(100 * float(ww[more].sum())),
                 mid=round(float(cr[1]), 1), lo=round(float(cr[0]), 1), hi=round(float(cr[2]), 1), p=P, when=int(ct[1]), crest=dict(lo=round(float(cr[0]), 2), mid=round(float(cr[1]), 2), hi=round(float(cr[2]), 2), t=[int(x) for x in ct]), on=int(ago is not None), dry=dry, next=nxt, rain=round(got + rest, 1), nwm=N, nws=nws, miss=f["miss"], last=[hh[x] for x in sorted(hh)][-100:], f=dict(t0=t1, dt=H, lo=r1(lo), mid=r1(mid), hi=r1(up))); out.append(e)
        say = lambda x: dt.datetime.fromtimestamp(x, UTC).strftime("%a %d %H:%MZ"); log(f"river {v['name']} at {v['at']}: now {e['now']} ft ({e['tr']:+.2f} in 3 h), highest {e['top'][0]} {say(top[1])}, chance of more {e['up']} %; crest {e['mid']} ({e['lo']} to {e['hi']}) {say(ct[1])}; stages {v['st']}, chances {P} %; under {fl} ft {[say(x) for x in dry] if dry else None}; next {nxt and [nxt['lo'], nxt['mid'], nxt['hi'], say(nxt['t'][1]), nxt['p']]}; put right x {np.round(L, 2).tolist()}; National Water Model {N and N['crest']}, NWS {nws}")
    try: sc = keep(out, hrs, now, log)
    except Exception as x: sc = None; log("the river record was not kept:", repr(x)[:160])                                        # noqa: BLE001 - the forecast stands without it
    (PATHS.web_data / "rivers.json").write_text(json.dumps(dict(built=int(now.timestamp()), rivers=out, score=sc), separators=(",", ":"))); return out
