"""The water level from many sources at once, for the twelve gauges of the storm map.

Until 2026-12-23 the five bay gauges without an NWS forecast hung on one chain: the NWS level at Atlantic City, the GFS wind and the
GFS-Wave height. Now every link has several sources, and what comes out is a set of possible levels instead of one line:

Ocean at Atlantic City   the NWS forecast, NOAA's P-ETSS surge ensemble on the tide, and two ocean models that carry tide, wind and
                         pressure themselves: STOFS-2D-Global (as it comes, and its surge on the official tide) and STOFS-3D-Atlantic.
                         Each is first set right by the last 25 hours of the gauge. Tested on 31 floods since Feb 2025: the ocean models
                         miss by 9 to 11 cm an hour, their mean by 8 to 10.
The same, at the Marina  the bays follow the level inside the inlet, and in high waves the pier gauge reads lower than that. So every
                         source is also set right by the Marina gauge, STOFS-2D's own point there is added, and a second set of
                         weights turns that into the bays' levels; the answer is the mean of both (surge.py, train_more).
Wind at buoy 44065       every model of the suite that reaches the hour (HRRR, RRFS, HRDPS, NBM, GFS, IFS, ICON, GDPS, UKMO, AIFS, ...).
Waves at buoy 44091      GFS-Wave, ECMWF's wave model, NWPS and this app's own field, each scaled by how it did in the past days.
Rain on the shore        the members of rain.py: rain falls on the bay and runs off into it (surge.py, rain_features).
The gauges themselves    STOFS-2D also has points at Little Egg Inlet, Waretown, Barnegat Light, Manasquan, the Marina, Inside
                         Thorofare and Margate. There the answer is part
                         ours, part STOFS, in the shares that did best on 34 floods. Its Mantoloking point behaves like the open sea and
                         is left out; it has none at Ship Bottom and Absecon Creek.

multi() returns the middle, the band (10 to 90 %) and all members, which the street map (compound.py) uses.
"""
from __future__ import annotations

import datetime as dt, json, pickle, threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import suite as S
from .config import PATHS

UTC = dt.timezone.utc; F2C = 30.48; FT = 3.28084
A2 = "https://noaa-gestofs-pds.s3.amazonaws.com/stofs_2d_glo.{d:%Y%m%d}/stofs_2d_glo.t{d:%H}z.points.{k}.nc"
A3 = "https://noaa-nos-stofs3d-pds.s3.amazonaws.com/STOFS-3D-Atl/stofs_3d_atl.{d:%Y%m%d}/stofs_3d_atl.t{d:%H}z.points.{k}.nc"
POINT = dict(ACYN4="8534720", TKTN4="8534319", WATN4="8533541", BGLN4="8533615", MSNN4="8632591", ATLN4="8534638", ALCN4="est4836", MGTN4="8534836")
SHARE = dict(TKTN4=.5, WATN4=.3, BGLN4=.5, MSNN4=.3, ATLN4=.5, ALCN4=.5, MGTN4=.3)                      # how much of the answer at a gauge is STOFS-2D's (34 floods, Feb 2025 to Dec 2026)
OCEAN = dict(nws=.34, stofs2=.24, stofs3=.24, petss=.18)
SD_CM = dict(ACYN4=9.0, MSNN4=8.0, MTLN4=7.5, BASN4=7.5, ATLN4=7.5, ALCN4=7.5, MGTN4=7.0, ASCN4=7.5)                   # spread the tests call for a day or more ahead, cm (others 6.0)
WINDS = ("hrrr", "rrfs", "hrdps", "refs", "nbm", "gfs", "ifs", "icon", "gdps", "ukmo", "aifs", "aigfs", "geml", "gefs", "ens")
_lk = threading.Lock()                                                     # the NetCDF library reads one file at a time


def points(url, d, k, want):
    """Hourly series (ft, model datum) at gauge points of one STOFS station file, kept on disk: files of 8 to 25 MB, whole because each holds one record a time step."""
    import netCDF4
    tag = "2e" if "gestofs" in url else "3d"; f = PATHS.cache / "stofs"; f.mkdir(parents=True, exist_ok=True); f = f / f"{tag}_{k}_{d:%Y%m%d%H}.pkl"
    if f.exists():
        try: return pd.read_pickle(f)
        except Exception: f.unlink()                                       # noqa: BLE001 - written by another Python: fetch it again
    b = S.fetch(url.format(d=d, k=k))
    if b is None: return None
    with _lk:
        q = netCDF4.Dataset("x", memory=b); n = [b"".join(np.ma.filled(x, b" ")).decode(errors="replace") for x in q["station_name"][:]]; u = q["time"].units.split("since")[1].split("!")[0].replace("UTC", "").strip()[:19]
        t = pd.to_datetime(np.asarray(q["time"][:]), unit="s", origin=pd.Timestamp(u)).round("1min"); o = {}
        for l, sid in want.items():
            i = next((i for i, x in enumerate(n) if sid in x), None)
            if i is not None: v = np.ma.filled(q["zeta"][:, i], np.nan).astype(float); v[(v < -20) | (v > 20)] = np.nan; o[l] = v * FT
        q.close()
    o = pd.DataFrame(o, index=t); o = o[o.index.minute == 0]; o = o[~o.index.duplicated()]; o.to_pickle(f)
    for g in sorted(f.parent.glob("*.pkl"))[:-60]: g.unlink()
    return o


def stofs(now, log=print):
    """{'2d': (newest run, frame), '2s': surge only, '3d': ...}: each frame reaches back 25 h or more (the run of a day before fills in behind)."""
    out = {}; aware = now.replace(tzinfo=UTC)
    def two(k):
        r = S.newest(lambda d: S.exists(A2.format(d=d, k=k)), now=aware); a, b = points(A2, r, k, POINT), points(A2, r - dt.timedelta(hours=24), k, POINT); return r, a if b is None else a.combine_first(b)
    def three():
        r = S.newest(lambda d: S.exists(A3.format(d=d, k="cwl")), cycles=(12,), back=52, now=aware); return r, points(A3, r, "cwl", dict(ACYN4=POINT["ACYN4"]))
    for nm, fn in (("2d", lambda: two("cwl")), ("2s", lambda: two("swl")), ("3d", three)):
        try: out[nm] = fn()
        except Exception as e: log(f"STOFS {nm} not read:", repr(e)[:140])           # noqa: BLE001 - the others carry on
    return out


def settle(m, ob, now, idx):
    """A model's level set right by the gauge: its mean miss of the last 25 h (one whole double tide) and, fading, half of the last six."""
    m = m.reindex(idx); e = (ob - m).loc[now - pd.Timedelta(hours=25):now].dropna()
    if len(e) < 6: return m
    b = float(e.mean()) * (1.0 if len(e) >= 16 else .5); z = (ob - m - b).loc[now - pd.Timedelta(hours=6):now].dropna(); lead = np.maximum((idx - now) / pd.Timedelta(hours=1), 0)
    return m + b + (.5 * float(z.mean()) * np.exp(-lead / 36) if len(z) >= 4 else 0)


def winds(lat, lon, idx, now, log=print, factor=.9):
    """10 m wind (m/s, east and north) at a point from every model of the suite, hourly on idx, at the height of the buoy (x 0.9)."""
    from PIL import Image
    import io
    d = PATHS.web_data / "mx"; out = {}
    try: X = json.loads((d / "index.json").read_text())
    except Exception as e: log("no model suite:", repr(e)[:80]); return out                       # noqa: BLE001
    for m in X["models"]:
        F = m["fields"]
        if m["id"] not in WINDS or "u" not in F or "v" not in F: continue
        g = X["grids"][m["grid"]]; b = (d / f"{m['id']}.bin").read_bytes(); x, y = (lon - g["lon0"]) / g["d"], (g["lat1"] - lat) / g["d"]; i, j = int(x), int(y); fx, fy = x - i, y - j; w = np.array([[(1 - fx) * (1 - fy), fx * (1 - fy)], [(1 - fx) * fy, fx * fy]]); q = {}
        for k in "uv":
            a = np.asarray(Image.open(io.BytesIO(b[F[k]["o"]:F[k]["o"] + F[k]["n"]])).convert("L")); e = X["enc"][k]; v = []
            for n in range(len(m["steps"])):
                r, c = divmod(n, F[k]["cols"]); t = a[r * g["ny"] + j:r * g["ny"] + j + 2, c * g["nx"] + i:c * g["nx"] + i + 2].astype(float); v.append(np.nan if n in F[k].get("miss", []) or (t == 0).any() else float(((e[1] + (t - 1) * e[2]) * w).sum()))
            s = pd.Series(v, index=pd.to_datetime([m["run"] + 3600 * h for h in m["steps"]], unit="s")).dropna(); q[k] = s.reindex(s.index.union(idx)).interpolate("time", limit_area="inside").reindex(idx) * factor if len(s) > 3 else pd.Series(np.nan, idx)
        if q["u"].loc[now:].notna().sum() >= 12: out[m["id"]] = (q["u"], q["v"], m["run"], m["short"])
    return out


def waves(B, idx, now, sid="44091"):
    """Wave height (m) at the buoy: its readings, and each wave model ahead of now, scaled by how it compared over the past days."""
    b = next((x for x in B if x["id"] == sid), None); ob = (b or {}).get("obs") or {}; out = {}
    if not b: return pd.Series(np.nan, idx), out
    ser = lambda t, v: pd.Series([np.nan if x is None else float(x) for x in v], index=pd.to_datetime([q.replace("Z", "") for q in t]))
    o = ser(ob["time"], ob["WVHT"]) if ob.get("WVHT") else pd.Series(dtype=float, index=pd.DatetimeIndex([])); o.index = o.index.round("1h"); o = o.groupby(level=0).mean().reindex(idx)
    for k, m in (b.get("models") or {}).items():
        if not m.get("hs"): continue
        s = ser(m["time"], m["hs"]).dropna(); s = s[~s.index.duplicated()]
        if len(s) < 6: continue
        s = s.reindex(s.index.union(idx)).interpolate("time", limit_area="inside").reindex(idx); r = (o / s).loc[now - pd.Timedelta(hours=72):now].dropna(); out[k] = s * (float(np.clip(r.median(), .75, 1.35)) if len(r) >= 4 else 1.0)
    return o, out


def multi(now, idx, ob, tide, nws, pe, B, ST, catch_up, rain=None, log=print, seed=7, n=146):
    """now: naive UTC hour. ob, nws: {gauge: series in ft NAVD88 on idx}. pe: {'mean', 'e10', 'e90'} surge in ft. rain: (members, weights) hourly
    inches on idx, or None. Returns dict(mid, lo, hi, members (n, hours, gauges), src, share) for the gauges of surge.FIT and Atlantic City."""
    from . import surge as SU
    rng = np.random.default_rng(seed); fut = idx > now; lead = np.maximum((idx - now) / pd.Timedelta(hours=1), 0).values; H1 = pd.Timedelta(hours=1); src = {}
    # ---- the ocean
    st = stofs(now, log); oc, spread = {}, {}
    if nws.get("ACYN4") is not None and nws["ACYN4"].notna().sum() > 12: oc["nws"] = nws["ACYN4"]
    two = [settle(st["2d"][1]["ACYN4"], ob["ACYN4"], now, idx)] if "2d" in st else []; two += [settle(st["2s"][1]["ACYN4"].reindex(idx) + tide, ob["ACYN4"], now, idx)] if "2s" in st else []
    if two: oc["stofs2"] = sum(two) / len(two)
    if "3d" in st: oc["stofs3"] = settle(st["3d"][1]["ACYN4"], ob["ACYN4"], now, idx)
    if pe["mean"].notna().sum() > 24: oc["petss"] = settle(tide + pe["mean"], ob["ACYN4"], now, idx)
    an = (ob["ACYN4"] - tide).loc[now - pd.Timedelta(hours=25):now].dropna(); plain = tide + (float(an.mean()) if len(an) >= 12 else 0.0)
    if not oc: oc["tide"] = plain
    W = {k: OCEAN.get(k, .1) for k in oc}; sp = (pe["e10"] - pe["e90"]).abs().fillna(0) / 2.56      # P-ETSS spread as one standard deviation
    def chain(oc, g, plain):                                               # every source at one gauge (g: its readings): readings, then the source, joined where the gauge stands now; where a source ends the mean goes on, its last gap fading
        num = sum(oc[k].fillna(0) * W.get(k, .1) for k in oc); den = sum(oc[k].notna() * W.get(k, .1) for k in oc); mean = (num / den.where(den > 0)).fillna(plain); last = g.last_valid_index(); past = g.interpolate(limit=3, limit_area="inside").where(idx <= (last or idx[0]))
        def ocean(x):
            x = x.copy(); e = x.last_valid_index()
            if e is not None and e < idx[-1]: gap = float((x - mean).loc[:e].tail(12).mean()); x = x.combine_first(mean + gap * np.exp(-np.maximum((idx - e) / H1, 0) / 24))
            x = x.fillna(mean); miss = (g - x).loc[now - 24 * H1:now]; z = miss.dropna(); x = x + (catch_up(miss - z.mean(), idx, lead) * .6 if len(z) else 0); return past.combine_first(x).interpolate(limit=6)
        O = {k: ocean(v) for k, v in oc.items()}; O["mean"] = ocean(mean); return O
    O = chain(oc, ob["ACYN4"], plain); mob = ob["ATLN4"] + ST.get("tie", 0.0) if "ATLN4" in ob else pd.Series(np.nan, idx); O2 = None
    if ST.get("fit2") and mob.loc[now - pd.Timedelta(hours=25):now].notna().sum() >= 12 and mob.last_valid_index() >= now - 6 * H1:
        gap = (mob - ob["ACYN4"]).loc[now - pd.Timedelta(hours=25):now].dropna(); gap = float(gap.mean()) if len(gap) >= 12 else 0.0; oc2 = {}
        if "nws" in oc: oc2["nws"] = oc["nws"] + gap
        if "stofs2" in oc:
            q = [settle(st["2d"][1]["ACYN4"], mob, now, idx)] if "2d" in st else []; q += [settle(st["2s"][1]["ACYN4"].reindex(idx) + tide, mob, now, idx)] if "2s" in st else []; oc2["stofs2"] = sum(q) / len(q)
            if "2d" in st and "ATLN4" in st["2d"][1]: oc2["stofs2"] = (oc2["stofs2"] + settle(st["2d"][1]["ATLN4"], mob, now, idx)) / 2
        if "stofs3" in oc: oc2["stofs3"] = settle(st["3d"][1]["ACYN4"], mob, now, idx)
        if "petss" in oc: oc2["petss"] = settle(tide + pe["mean"], mob, now, idx)
        if "tide" in oc: oc2["tide"] = oc["tide"] + gap
        O2 = chain(oc2, mob, plain + gap); log(f"the Marina stands {gap * F2C:+.1f} cm against the pier over the last 25 h; bays read at both")
    else: log("no Marina readings: the bays follow the pier gauge alone")
    # ---- wind, waves, rain
    w = SU._buoy(B, "44065", "gfs", idx, dict(ws=("WSPD", "ws", .90), wd=("WDIR", "wd", 1.0))); s, d = w["ws"][0], np.radians(w["wd"][0]); uo, vo = -s * np.sin(d), -s * np.cos(d); V = winds(40.369, -73.703, idx, now, log)
    if not V: s, d = w["ws"][1], np.radians(w["wd"][1]); V = dict(gfs=(-s * np.sin(d), -s * np.cos(d), None, "GFS"))
    um, vm = (pd.concat([q[i] for q in V.values()], axis=1).median(axis=1) for i in (0, 1)); full = lambda o, x, m: o.combine_first(x).combine_first(m).interpolate(limit=8).bfill(limit=60).ffill(limit=48)
    U = {k: (full(uo, q[0], um), full(vo, q[1], vm)) for k, q in V.items()}; U["mid"] = (full(uo, um, um), full(vo, vm, vm)); hs, M = waves(B, idx, now)
    mm = pd.concat(M.values(), axis=1).mean(axis=1) if M else pd.Series(1.5, idx); HS = {k: full(hs, v, mm) for k, v in M.items()} or {"flat": full(hs, mm, mm)}; HS["mid"] = full(hs, mm, mm)
    dry = pd.Series(0.0, idx); R = [dry] if rain is None else [pd.Series(np.cumsum(np.nan_to_num(r)), idx) for r in rain[0]]; rw = np.ones(len(R)) / len(R) if rain is None else np.asarray(rain[1], float) / np.sum(rain[1]); rm = pd.Series(np.cumsum(sum(a * np.nan_to_num(r) for a, r in zip(rw, rain[0]))), idx) if rain is not None else dry
    RLO, RHI = np.array(ST["range"]["lo"]), np.array(ST["range"]["hi"]); G = {l: (np.array(ST["fit"][l]["w"]), ST["fit"][l]["c"]) for l in SU.FIT}; G2 = {l: (np.array(f["w"]), f["c"]) for l, f in (ST.get("fit2") or {}).items()}; R2 = [np.array(ST["range2"][k]) for k in ("lo", "hi")] if "range2" in ST else None; KR = {l: np.array((ST.get("rain") or {}).get(l) or [0.0] * len(SU.RAINS)) for l in SU.FIT}
    def bay(ac, uv, h, cum, ac2=None):
        sp_ = np.hypot(*uv); X = np.clip(SU.features(ac, uv[0] * sp_, uv[1] * sp_, h), RLO, RHI); Q = np.nan_to_num(SU.rain_features(cum)); y = {l: X @ g + c for l, (g, c) in G.items()}
        if ac2 is not None:                                                # the second look, from inside the inlet; at the Marina itself that is the level as it stands
            X2 = np.clip(SU.features(ac2, uv[0] * sp_, uv[1] * sp_, h), *R2); y = {l: (v + (X2 @ G2[l][0] + G2[l][1] if l in G2 else ac2.values - ST["tie"])) / 2 for l, v in y.items()}
        return {l: v + Q @ KR[l] for l, v in y.items()}
    mid = bay(O["mean"], U["mid"], HS["mid"], rm, O2 and O2["mean"])
    direct = {l: settle(st["2d"][1][l], ob[l], now, idx) for l in SHARE if "2d" in st and l in st["2d"][1]}
    corr = {l: catch_up((ob[l] - pd.Series(mid[l], idx)).loc[now - 24 * H1:now], idx, lead) for l in SU.FIT}
    def join(l, ours):                                                     # ours (caught up with the gauge) and STOFS's own point
        ours = pd.Series(ours, idx) + corr[l]; q = direct.get(l)
        if q is None: return ours
        return ours * (1 - SHARE[l]) + q.fillna(ours) * SHARE[l]
    C = {l: join(l, mid[l]) for l in SU.FIT}; C["ACYN4"] = O["mean"]
    # ---- the members: each draws an ocean source, a wind, a wave model; member k carries rain member k. What the tests miss beyond that spread is added on
    pick = lambda K, p, m: [K[i] for i in rng.permutation(np.repeat(np.arange(len(K)), np.maximum(1, np.round(np.asarray(p) / np.sum(p) * m)).astype(int)))[:m]]; m = len(R) if rain is not None else n
    def deal(K, p): q = pick(K, p, m); return q + [K[int(i)] for i in rng.integers(0, len(K), m - len(q))]
    ko = deal(list(oc), [W[k] for k in oc]); ku = deal(list(V), np.ones(len(V))); kh = deal(list(M) or ["mid"], np.ones(max(1, len(M)))); z = rng.permutation((np.arange(m) + .5) / m); from scipy.stats import norm; z = norm.ppf(z); z2 = norm.ppf(rng.permutation((np.arange(m) + .5) / m)); A = np.zeros((m, len(idx), len(SU.NODES))); ids = [q["id"] for q in SU.NODES]
    for k in range(m):
        e = sp * z2[k] * (.8 if ko[k] == "petss" else .4) * fut; ac = O[ko[k]] + e; y = bay(ac, U[ku[k]], HS[kh[k]], R[k] if rain is not None else dry, O2 and O2[ko[k]] + e); A[k, :, ids.index("ACYN4")] = ac
        for l in SU.FIT: A[k, :, ids.index(l)] = join(l, y[l])
    grow = np.minimum(1, .45 + lead / 40) * fut
    for l in [*SU.FIT, "ACYN4"]:
        j = ids.index(l); q = A[:, :, j]; q += C[l].values - np.median(q, 0); sd = q.std(0); need = SD_CM.get(l, 6.0) / F2C * grow; q += np.sqrt(np.maximum(need ** 2 - sd ** 2, 0)) * z[:, None]                        # centred on the blend; the band as wide as the tests ask
    lo, hi = (pd.DataFrame(np.quantile(A, p, 0), idx, ids) for p in (.1, .9)); run = lambda r: None if r is None else (r.strftime("%Y-%m-%dT%H:%MZ") if hasattr(r, "strftime") else dt.datetime.fromtimestamp(r, UTC).strftime("%Y-%m-%dT%H:%MZ"))
    f = fut & (idx <= now + 72 * H1); top = lambda x: round(float(x[f].max()), 2)
    src = dict(ocean=[dict(id=k, run=run(st["2d"][0] if k == "stofs2" else st["3d"][0] if k == "stofs3" else None), top=top(O[k])) for k in oc], wind=[dict(id=k, name=v[3], run=run(v[2]), top=round(float(np.hypot(v[0], v[1])[f].max()) / .9 * 1.94384)) for k, v in V.items()], waves=[dict(id=k, top=round(float(v[f].max()), 1)) for k, v in M.items()],
               direct={l: dict(ours=top(pd.Series(mid[l], idx) + corr[l]), stofs=top(q), share=SHARE[l]) for l, q in direct.items()}, members=m)
    log("ocean at Atlantic City, highest of the next 3 days (ft NAVD88):", {q["id"]: q["top"] for q in src["ocean"]}, "blend", top(C["ACYN4"])); log("wind at 44065, strongest (kt at 10 m):", {q["id"]: q["top"] for q in src["wind"]}); log("waves at 44091, highest (m):", {q["id"]: q["top"] for q in src["waves"]}); log("ours and STOFS at the gauges:", src["direct"])
    return dict(mid=C, lo=lo, hi=hi, A=A, ids=ids, src=src)
