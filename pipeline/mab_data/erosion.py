"""How much sand a storm can move: the Storm Erosion Index, for every storm since May 1991 and for the days ahead.

The index (Miller and Livermont 2008; for New Jersey, Lemke and Miller 2020) puts waves, water level and hours together the way a beach
feels them: each hour's intensity is how far the shore would step back if those waves and that water stayed (a Bruun rule with wave
setup, Dean and Dalrymple 2002)

    IEI = W (0.068 Hb + S) / (B + 1.28 Hb),   W = (hb / A) ** 1.5,   Hb = 0.8 hb

with Hb the breaking height, S the water level over mean sea level, B the berm (2.5 m) and A the sand's fall-shape number. PEI is a
storm's strongest hour, SEI the sum over its hours. It says how hard a storm pulls on the sand, not how much a given beach loses. On
New Jersey's survey lines in 18 storms (Lemke and Miller 2021, doi 10.3390/jmse9121428) dunes mostly lost under 5% below a PEI of 69
and mostly more than that above 102; in between it depended on the beach.

Waves   NDBC 44025 (since 1991) and 44009 (since 1986), hourly, carried to breaking with linear theory; ours lie between them.
Water   Atlantic City gauge (NOAA 8534720), hourly, over mean sea level.
Storm   as in Lemke and Miller: from the first to the last hour with breaking waves above their 95th percentile or water above its
        99.9th, gaps under 48 h bridged. Waves of steepness under 0.01 (height over the deep-water length of the
        peak period) or running offshore do not count.
"""
from __future__ import annotations

import gzip
import io
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PATHS

BUOYS = {"44025": (40.8, 1991), "44009": (30.0, 1986)}           # depth m, first year
B, A = 2.5, .145                                                  # berm m; sand 0.4 mm
AZ = 105.0                                                        # the way our beaches face (degrees from north): Manasquan to Little Egg Inlet
DIR = PATHS.cache / "erosion"


def buoy(sta, y0=None, y1=None, log=print):
    """Hourly wave height, average and peak period, direction from NDBC's yearly files, cached."""
    from .net import get
    DIR.mkdir(parents=True, exist_ok=True); out = []; now = pd.Timestamp.utcnow().year
    for y in range(y0 or BUOYS[sta][1], (y1 or now - 1) + 1):
        f = DIR / f"{sta}_{y}.csv.gz"
        if not f.exists():
            try:
                r = get(f"https://www.ndbc.noaa.gov/data/historical/stdmet/{sta}h{y}.txt.gz", 90); t = gzip.decompress(r.content).decode("latin1") if r.content[:2] == b"\x1f\x8b" else r.text
            except Exception as e:  # noqa: BLE001
                if y < now - 1:
                    pd.DataFrame(columns=["t", "hs", "tp", "tm", "dir"]).to_csv(f, index=False)
                log(sta, y, "no file:", repr(e)[:70]); continue
            L = [x for x in t.splitlines() if x.strip()]; h = L[0].replace("#", "").split(); d = pd.DataFrame([x.split()[:len(h)] for x in L[1:] if not x.startswith("#")], columns=h).apply(pd.to_numeric, errors="coerce"); yy = d[h[0]].where(d[h[0]] > 1900, d[h[0]] + 1900); mm = d["mm"] if "mm" in d and h.index("mm") > 3 else 0
            q = pd.DataFrame(dict(t=pd.to_datetime(dict(year=yy, month=d["MM"], day=d["DD"], hour=d["hh"])) + pd.to_timedelta(mm, unit="min"), hs=d["WVHT"], tp=d["DPD"], tm=d["APD"], dir=d["MWD"])); q = q[(q.hs < 30) & (q.hs > 0)]; q.loc[q.tp > 30, "tp"] = np.nan; q.loc[q.tm > 30, "tm"] = np.nan; q.loc[(q.dir > 360) | (q.dir < 0), "dir"] = np.nan; q.to_csv(f, index=False)
        q = pd.read_csv(f, parse_dates=["t"]); out.append(q)
    d = pd.concat(out).set_index("t").sort_index(); return d[~d.index.duplicated()].resample("1h").first()


_LEVEL = {}


def level(y0=1986, y1=None, log=print):
    """Atlantic City's hourly water level over mean sea level (m), cached by year. Asked for once in ten minutes, however many steps want it."""
    k = (y0, y1); t = time.time()
    if k not in _LEVEL or t - _LEVEL[k][0] > 600: _LEVEL[k] = (t, _level(y0, y1, log))
    return _LEVEL[k][1].copy()


def _level(y0, y1, log):
    from .net import get
    DIR.mkdir(parents=True, exist_ok=True); out = []; now = pd.Timestamp.utcnow()
    for y in range(y0, (y1 or now.year) + 1):
        f = DIR / f"ac_{y}.csv.gz"
        old = pd.read_csv(f, parse_dates=["t"]) if f.exists() else None
        if old is not None and y < now.year and (y < now.year - 1 or (len(old) and old.t.iloc[-1] >= pd.Timestamp(f"{y}-12-31 20:00"))):      # the year just over is asked for again until its last day is in
            out.append(old); continue
        e = f"{y}1231" if y < now.year else now.strftime("%Y%m%d"); j = {}
        try:
            j = get(f"https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product=hourly_height&station=8534720&datum=MSL&time_zone=gmt&units=metric&format=json&application=mab&begin_date={y}0101&end_date={e}", 60, tries=2).json()
        except Exception as x:  # noqa: BLE001
            log("level", y, repr(x)[:80])
        q = pd.DataFrame(j.get("data", [])); q = pd.DataFrame(dict(t=pd.to_datetime(q["t"]), s=pd.to_numeric(q["v"], errors="coerce"))) if len(q) else pd.DataFrame(columns=["t", "s"])
        if len(q):
            q.to_csv(f, index=False)
        out.append(q if len(q) or old is None else old)
    d = pd.concat([x for x in out if len(x)]).set_index("t").sort_index()["s"]; return d[~d.index.duplicated()].resample("1h").first()


def breaking(hs, tp, depth, off=0.0):
    """Breaking height (m) of waves measured in `depth` m and running `off` degrees from straight onshore: linear shoaling and refraction to Hb = 0.8 h."""
    hs, tp = np.asarray(hs, float), np.asarray(tp, float); w = 2 * np.pi / tp; g = 9.81

    def cgk(h):
        k = w * w / g / np.sqrt(np.tanh(np.maximum(w * w * h / g, 1e-9)))
        for _ in range(6):
            th = np.tanh(k * h); k = k - (g * k * th - w * w) / (g * th + g * k * h * (1 - th * th))
        kh = k * h; return k, .5 * (1 + 2 * kh / np.sinh(np.minimum(2 * kh, 60))) * w / k
    k0, c0 = cgk(np.full_like(hs, depth)); s0 = np.sin(np.radians(np.clip(np.abs(off), 0, 89))); h = np.maximum(hs / .8, .1)
    for _ in range(40):
        k, c = cgk(h); sb = np.clip(s0 * k0 / k, 0, 1); H = hs * np.sqrt(c0 / c) * np.sqrt(np.sqrt(1 - s0 ** 2) / np.sqrt(np.maximum(1 - sb ** 2, 1e-6))); h = .5 * h + .5 * H / .8
    return .8 * h


def iei(hb, s, b=B, a=A):
    return np.maximum(0, (hb / .8 / a) ** 1.5 * (.068 * hb + s) / (b + 1.28 * hb))


# ---------- the record: every storm since 1991 ----------
W25, STEEP, Q, GAP = .6, .01, (.95, .999), 48           # 44025's share (44009 the rest); steepness on the peak period; thresholds; hours
NAMES = {"1991-10": "the Halloween storm of 1991", "1992-12": "the December 1992 storm", "1996-01": "the January 1996 blizzard", "1998-02": "the February 1998 storms", "2005-10": "the October 2005 storm",
         "2009-11": "the November 2009 storm (Nor'Ida)", "2011-08": "Hurricane Irene", "2012-10": "Hurricane Sandy", "2016-01": "winter storm Jonas (January 2016)", "2018-03": "the March 2018 storms", "2019-10": "the October 2019 storm",
         "2021-02": "the February 2021 storm", "2025-08": "Hurricane Erin offshore (August 2025)", "2025-10": "the October 2025 storm", "2026-09": "the September 2026 storm", "2026-11": "the Thanksgiving 2026 storm", "2026-12": "the Christmas week 2026 storms"}
PUBLISHED = {"1992-12": (3238, 98), "2012-10": (3204, 124), "2009-11": (3128, 79), "2005-10": (2166, 58), "2008-09": (1855, 56)}    # Lemke and Miller 2020, table 3, Manasquan Inlet to Barnegat Inlet: SEI, PEI


def _replay_obs(sta):
    from . import replay as R
    o = R.load_obs(sta); o.index = o.index.tz_localize(None); o = o[~o.index.duplicated()]; return o[["WVHT", "DPD", "MWD"]].resample("1h").first().rename(columns=dict(WVHT="hs", DPD="tp", MWD="dir"))


def series(log=print):
    """Hourly waves off our coast (between 44025 and 44009) and Atlantic City's level over mean sea level, 1991 to now."""
    a, b = buoy("44025", log=log), buoy("44009", log=log); a, b = (x[["hs", "tp", "dir"]].combine_first(_replay_obs(s)) for x, s in ((a, "44025"), (b, "44009"))); c = _replay_obs("44091"); s = level(log=log); ix = pd.date_range("1991-05-01", max(a.index[-1], c.index[-1]), freq="1h"); f = lambda x: x.reindex(ix).interpolate(limit=6); a, b, c = f(a[["hs", "tp"]]).join(a["dir"].reindex(ix)), f(b[["hs", "tp"]]).join(b["dir"].reindex(ix)), f(c[["hs", "tp"]]).join(c["dir"].reindex(ix))
    # where one buoy is silent the other speaks, scaled by how the two compare when both do; 44091 (off Barnegat) fills what is left
    both = a.hs.notna() & b.hs.notna(); r9 = float(np.exp(np.median(np.log(a.hs[both] / b.hs[both])))); k = c.hs.notna() & a.hs.notna(); r1 = float(np.exp(np.median(np.log(a.hs[k] / c.hs[k])))); big = lambda x, y: x.where(x.notna(), y)
    A_, B_ = big(a.hs, b.hs * r9), big(b.hs, a.hs / r9); hs = np.exp(W25 * np.log(A_) + (1 - W25) * np.log(B_)); hs = hs.where(hs.notna(), c.hs * r1 / r9 ** (1 - W25)); tp = big(big(a.tp, b.tp), c.tp); d = big(big(a["dir"], b["dir"]), c["dir"])
    return pd.DataFrame(dict(hs=hs, tp=tp, dir=d, s=s.reindex(ix).interpolate(limit=3)))


def intensity(D):
    """Breaking height and hourly erosion intensity; offshore-running and gentle swell hours are left empty."""
    off = (D["dir"] - AZ + 180) % 360 - 180; ok = (((off.abs() <= 90) | D["dir"].isna()) & (D.hs / (9.81 * D.tp ** 2 / 2 / np.pi) >= STEEP) & D.hs.notna() & D.tp.notna()).values; v = np.full(len(D), np.nan); v[ok] = breaking(D.hs.values[ok], D.tp.values[ok], 40., off.fillna(0).values[ok]); hb = pd.Series(v, index=D.index); return hb, pd.Series(np.where(np.isfinite(v), iei(v, D.s.values), np.nan), index=D.index)


def storms(D, th=None, ts=None, clean=True):
    hb, I = intensity(D); th = float(hb.where(D.hs.isna(), hb.fillna(0)).quantile(Q[0])) if th is None else th; ts = float(D.s.quantile(Q[1])) if ts is None else ts; t = D.index[((hb > th) | (D.s > ts)).values]; out = []
    if not len(t):
        return pd.DataFrame(columns="a b h sei pei hb s peak".split()), th, ts, hb, I
    g = np.r_[0, np.cumsum(np.diff(t.values) / np.timedelta64(1, "h") >= GAP)]
    for k in np.unique(g):
        a, b = t[g == k][0], t[g == k][-1]; x = I[a:b]
        if x.notna().any():
            out.append((a, b, len(x), float(x.fillna(x.mean()).sum()), float(x.max()), float(hb[a:b].max()), float(D.s[a:b].max()), x.idxmax()))
    return pd.DataFrame(out, columns="a b h sei pei hb s peak".split()), th, ts, hb, I


def climate(log=print):
    """Every storm since May 1991, cached; the check against the published storms goes into the file."""
    D = series(log); X, th, ts, _, _ = storms(D); ym = lambda x: pd.Timestamp(x).strftime("%Y-%m"); chk = {}
    for m, (sei, pei) in PUBLISHED.items():
        q = X[(X.a.map(ym) == m) | (X.b.map(ym) == m)].sort_values("sei")
        if len(q):
            chk[m] = [round(q.sei.iloc[-1]), sei, round(float(q.pei.max())), pei]
    ok = D.hs.notna().groupby(D.index.year).mean(); log(f"{len(X)} storms since 1991-05 (waves known {D.hs.notna().mean() * 100:.0f}% of hours, worst year {ok.idxmin()} {ok.min() * 100:.0f}%); breaking waves over {th:.2f} m or water over {ts:.2f} m; ours / published SEI, PEI: {chk}")
    out = dict(th=round(th, 3), ts=round(ts, 3), since="1991-05", until=str(D.index[-1]), storms=[[str(r.a)[:13], str(r.b)[:13], int(r.h), round(r.sei), round(r.pei, 1), round(r.hb, 2), round(r.s, 2)] for r in X.itertuples()], check=chk); (DIR / "climate.json").write_text(json.dumps(out)); return out


# ---------- the days ahead ----------
AC_MSL = -.122                                          # mean sea level at Atlantic City, m NAVD88 (NOAA datums, 8534720)
PTS = {"44025": (40.258, -73.175), "44009": (38.461, -74.692)}


def _sec(ix):
    return np.asarray((pd.DatetimeIndex(ix) - pd.Timestamp("2000-01-01")) / pd.Timedelta("1s"), float)


def ahead(log=print):
    """Last five and next five days, hourly: GFS-Wave and ECMWF at the two offshore buoys (their mean), buoy readings where the hour is past, our ocean level."""
    from .surf import load_model, model_at
    warnings.filterwarnings("ignore", "Mean of empty slice"); now = pd.Timestamp.utcnow().tz_localize(None).floor("h"); ix = pd.date_range(now - pd.Timedelta(days=5), now + pd.Timedelta(days=5), freq="1h"); H, P, Dd = {}, {}, {}
    for mid in ("gfswave", "ecwam"):
        try:
            meta, st = load_model(mid)
        except FileNotFoundError:
            continue
        t = _sec(pd.to_datetime([x.replace("Z", "") for x in meta["times"]]))
        for s, (la, lo) in PTS.items():
            v = {k: np.array([float(model_at(meta, st, k, np.array([lo]), np.array([la]), i)[0]) for i in range(len(st))]) for k in ("hs", "tp", "dir")}; g = np.isfinite(v["hs"]) & np.isfinite(v["tp"])
            if g.sum() < 8:
                continue
            f = lambda y: np.interp(_sec(ix), t[g], y[g], left=np.nan, right=np.nan); H[mid, s], P[mid, s] = f(v["hs"]), f(v["tp"]); r = np.radians(v["dir"]); Dd[mid, s] = np.degrees(np.arctan2(f(np.sin(r)), f(np.cos(r)))) % 360
    m = lambda s: np.nanmean([H[k] for k in H if k[1] == s], 0) if any(k[1] == s for k in H) else np.full(len(ix), np.nan)
    a, b = m("44025"), m("44009"); a, b = np.where(np.isfinite(a), a, b), np.where(np.isfinite(b), b, a); hs = np.exp(W25 * np.log(a) + (1 - W25) * np.log(b)); tp = np.nanmean([P[k] for k in P if k[1] == "44025"], 0); r = np.radians([Dd[k] for k in Dd if k[1] == "44025"]); dr = np.degrees(np.arctan2(np.nanmean(np.sin(r), 0), np.nanmean(np.cos(r), 0))) % 360
    for q in json.loads((PATHS.web_data / "buoys.json").read_text()):                      # the hours already measured
        if q["id"] == "44025" and q.get("obs"):
            o = q["obs"]; g = pd.DataFrame(dict(hs=o.get("WVHT"), tp=o.get("DPD"), dir=o.get("MWD")), index=pd.to_datetime([x.replace("Z", "") for x in o["time"]]), dtype=float); g = g[~g.index.duplicated()].reindex(ix); k = g.hs.notna().values & (ix <= now); rt = np.nanmedian(hs[k] / g.hs.values[k]) if k.sum() > 24 and np.isfinite(hs[k]).any() else 1.; hs[k] = g.hs.values[k] * (rt if .75 < rt < 1.1 else .95); k &= g.tp.notna().values; tp[k] = g.tp.values[k]; k &= g["dir"].notna().values; dr[k] = g["dir"].values[k]
    S = json.loads((PATHS.web_data / "surge.json").read_text()); n = next(q for q in S["nodes"] if q["id"] == "ACYN4"); t = _sec(pd.to_datetime([str(x).replace("Z", "") for x in S["t"]]) if isinstance(S["t"][0], str) else pd.to_datetime(S["t"], unit="s")); f = lambda v: (lambda y: np.interp(_sec(ix), t[np.isfinite(y)], y[np.isfinite(y)], left=np.nan, right=np.nan) / 100 - AC_MSL)(np.array([np.nan if q is None else q for q in v], float)); s = f([a if a is not None else b for a, b in zip(n["fc"], n["obs"])]); lo, hi = (np.where(np.isfinite(z), z, s) for z in (f(n["lo"]), f(n["hi"])))
    return now, pd.DataFrame(dict(hs=hs, tp=tp, dir=dr, s=s, lo=lo, hi=hi), index=ix)


def coming(C, log=print):
    """The strongest storm that is not over yet, its range, and where it stands in the record; None when nothing crosses the thresholds."""
    now, D = ahead(log); out = None; X, _, _, hb, I = storms(D, C["th"], C["ts"]); X = X[X.b >= now]
    if len(X):
        r = X.sort_values("pei").iloc[-1]; w = {}
        from .ensemble import ratio
        q = ratio("44025", D.index) or (.88, 1.12)                          # waves at the edge of the tested 8-in-10 band (ensemble.py; 12 % where it is missing), water at the edge of its likely range
        for k, m in zip(("lo", "hi"), q):
            Y = storms(D.assign(hs=D.hs * m, s=D[k]), C["th"], C["ts"])[0]; Y = Y[(Y.b >= r.a) & (Y.a <= r.b)]; w[k] = [round(float(Y.sei.max())), round(float(Y.pei.max()), 1)] if len(Y) else [0, 0.]
        R = [x for x in C["storms"] if x[1] < str(r.a)[:13]]; rank = lambda j, v: 1 + sum(x[j] > v for x in R); near = lambda j, v: [x for x in sorted(R, key=lambda x: abs(math.log(max(x[j], 1) / max(v, 1))))[:3]]
        out = dict(a=str(r.a), b=str(r.b), peak=str(r.peak), h=int(r.h), sei=round(float(r.sei)), pei=round(float(r.pei), 1), lo=w["lo"], hi=w["hi"], hb=round(float(r.hb), 2), hs=round(float(D.hs[r.a:r.b].max()), 2), s=round(float(r.s), 2), rank_pei=int(rank(4, r.pei)), rank_sei=int(rank(3, r.sei)), n=len(R), near=near(4, r.pei)); log("storm ahead:", out)
    else:
        log("no storm crosses the thresholds in the next five days; strongest hour", round(float(I[now:].max()), 1))
    k = D.index >= now; return dict(storm=out, t0=str(D.index[k][0]), iei=[None if not np.isfinite(v) else round(float(v), 1) for v in I[k]], quiet=round(float(np.nanmax(I[k])), 1) if np.isfinite(I[k]).any() else None)


# ---------- every street's dune ----------
PAST = dict(sandy=("2012-10-28", "2012-10-31 12:00"), jonas=("2016-01-22 12:00", "2016-01-25 12:00"), oct18=("2018-10-26 12:00", "2018-10-28 12:00"), sep26=("2026-09-22", "2026-09-29"), nov26=("2026-11-26", "2026-11-29"), dec24=("2026-12-23", "2026-12-25 18:00"), dec28=("2026-12-27", "2026-12-30"))     # ids as in surge.json


def _k(w, h):
    k = w * w / 9.81 / np.sqrt(np.tanh(np.maximum(w * w * h / 9.81, 1e-9)))
    for _ in range(8):
        th = np.tanh(k * h); k = k - (9.81 * k * th - w * w) / (9.81 * th + 9.81 * k * h * (1 - th * th))
    return k


def carry(hs, tp, off, d0, d1=10., cap=.55):
    """Waves from depth d0 to d1, `off` degrees from straight onshore (the app's w3Carry)."""
    w = 2 * np.pi / tp; k0, k1 = _k(w, d0), _k(w, d1); cg = lambda k, h: w / k * .5 * (1 + 2 * k * h / np.sinh(np.minimum(2 * k * h, 60))); a0 = np.radians(np.clip(off, -80, 80)); a1 = np.arcsin(np.clip(np.sin(a0) * k0 / k1, -.97, .97)); return np.minimum(hs * np.sqrt(cg(k0, d0) / cg(k1, d1) * np.cos(a0) / np.cos(a1)), cap * d1)


def runup2(h10, tp, beta):
    """Two-percent runup (m) of waves h10 at 10 m depth (Stockdon and others 2006; the app's runup2)."""
    w = 2 * np.pi / tp; k = _k(w, 10.); n = .5 * (1 + 20 * k / np.sinh(20 * k)); H0 = h10 * np.sqrt(n * w / k / (9.81 * tp / 4 / np.pi)); L0 = 1.5613 * tp * tp; HL = H0 * L0
    return np.where(beta / np.sqrt(H0 / L0) < .3, .043 * np.sqrt(HL), 1.1 * (.35 * beta * np.sqrt(HL) + np.sqrt(HL * (.563 * beta * beta + .004)) / 2))


def attack(eta, h10, tp, toe, beta):
    """Wave attack on the dune foot over hourly series [t] or [t, street]: the sum of (highest water over the foot) squared over the period (m2 s-1 x s = m2);
    the hours the waves reach it; the highest reach (m NAVD88)."""
    tw = (eta if eta.ndim == 2 else eta[:, None]) + runup2(h10, tp, beta[None, :]); o = np.nan_to_num(np.maximum(0, tw - toe[None, :])); I = (o ** 2 / np.nan_to_num(tp, nan=10.)).sum(0) * 3600; return np.where(np.isfinite(toe), I, np.nan), (o > 0).sum(0), np.where(np.isfinite(tw).any(0), np.nanmax(np.where(np.isfinite(tw), tw, -99), 0), np.nan)


def _coops(sta, a, b, datum="NAVD"):
    """Hourly water level of a NOAA gauge; the newest days, which have no verified hours yet, from the six-minute readings."""
    from .net import get
    def ask(p): j = get(f"https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product={p}&station={sta}&datum={datum}&time_zone=gmt&units=metric&format=json&application=mab&begin_date={a:%Y%m%d}&end_date={b:%Y%m%d}", 60).json().get("data", []); return pd.Series([float(q["v"]) if q["v"] != "" else np.nan for q in j], index=pd.to_datetime([q["t"] for q in j]), dtype=float)
    h = ask("hourly_height")
    if (b - a).days < 30 and (not len(h) or h.index[-1] < min(b, pd.Timestamp.now("UTC").tz_localize(None)) - pd.Timedelta(hours=12)):
        m = ask("water_level")
        if len(m): h = h.combine_first(m[m.index.minute == 0])
    return h


def past(sid, log=print):
    """A storm on record, hourly: waves at the buoy, its depth, and the ocean level at Atlantic City and at Sandy Hook (cached)."""
    f = DIR / f"past_{sid}.csv"
    if not f.exists():
        a, b = (pd.Timestamp(x) for x in PAST[sid]); ix = pd.date_range(a, b, freq="1h"); y = a.year
        if sid == "sandy":                                       # no 44091 yet: between 44025 and 44009, 40 m of water
            p, q = (buoy(s, y, y)[["hs", "tp", "dir"]].reindex(ix).interpolate(limit=4) for s in ("44025", "44009")); W = pd.DataFrame(dict(hs=np.exp(W25 * np.log(p.hs) + (1 - W25) * np.log(q.hs)), tp=p.tp, dir=p["dir"].fillna(q["dir"]).interpolate())); d = 40.
        else:
            W = _replay_obs("44091").reindex(ix).interpolate(limit=4); d = 25.
        ac = _coops("8534720", a, b + pd.Timedelta(days=1)).reindex(ix).interpolate(limit=3); sh = ac.copy()
        if sid == "sandy":                                       # Sandy Hook's gauge died near the peak; the Battery, 40 minutes behind it, fills the gap
            sh = _coops("8531680", a, b + pd.Timedelta(days=1)).reindex(ix); bt = _coops("8518750", a, b + pd.Timedelta(days=1)).reindex(ix).interpolate(limit=2); m = sh.isna(); sh[m] = np.interp(_sec(ix) + 2520, _sec(ix), bt.values)[m.values]
        W = W.assign(ac=ac, sh=sh.where(sh.notna(), ac + .05), depth=d).round(3)
        if b > pd.Timestamp.now("UTC").tz_localize(None) - pd.Timedelta(hours=6): W.index.name = "t"; return W.reset_index()      # not over yet: not kept
        W.to_csv(f, index_label="t"); log("storm on record:", sid, len(W), "hours, waves to", round(float(W.hs.max()), 1), "m")
    return pd.read_csv(f, parse_dates=["t"])


SANDY = json.loads(Path(__file__).with_name("static_erosion.json").read_text())      # what Sandy took from 497 dunes at each strength of attack (sandy_test())
CAP = .10                                               # steepest beach used: the steepest in the Sandy set


def _beach():
    """Each street's newest dune (foot, top) and the dry beach in front of it: dune foot to today's water's edge, metres."""
    V = json.loads((PATHS.web_data / "survey.json").read_text()); W = json.loads((PATHS.web_data / "sandwatch.json").read_text())["width"] if (PATHS.web_data / "sandwatch.json").exists() else []; W = W + [None] * (len(V["dune"]) - len(W)); f = lambda d, j: np.nan if not d or d[j] is None else float(d[j]); crest, toe = (np.array([f(d, j) for d in V["dune"]]) for j in (1, 2)); toe = np.where(np.isfinite(crest), toe, np.nan)
    return toe, crest, np.array([a[0] if a else next((x for x in reversed(l) if x is not None), np.nan) for a, l in zip(W, V["m"]["width"])], float)


def _slope(toe, w):
    beta = np.clip((toe - .43) / np.maximum(8, w), .02, CAP); return np.where(np.isfinite(beta), beta, .06)


def _cut(I):
    """How far back an attack of this strength moved the dune face in Sandy (middle street), metres."""
    k, v = SANDY["curve"]; return np.interp(np.nan_to_num(I), k, v)


def dunes(log=print):
    """Wave attack on every street's dune foot over the forecast, and what five storms on record would do to today's dunes. The dune foot is
    the newest lidar's. "fc2" is the forecast once more with every foot moved back as far as the storms of the last twelve months would have
    cut it, going by Sandy: the truth lies between, nearer the first where a town has built the dune up again."""
    B = json.loads((PATHS.web_data / "breaks.json").read_text()); b = B["b"]; toe, crest, w = _beach(); S = json.loads((PATHS.web_data / "surge.json").read_text()); n = next(q for q in S["nodes"] if q["id"] == "ACYN4"); t = _sec(pd.to_datetime([str(x).replace("Z", "") for x in S["t"]]) if isinstance(S["t"][0], str) else pd.to_datetime(S["t"], unit="s")); v = np.array([np.nan if (a if a is not None else c) is None else (a if a is not None else c) for a, c in zip(n["fc"], n["obs"])], float) / 100; g = np.isfinite(v)
    tb = pd.to_datetime([x.replace("Z", "") for x in B["meta"]["times"]]); now = pd.Timestamp.utcnow().tz_localize(None).floor("h"); ix = pd.date_range(max(now, tb[0]), min(tb[-1], pd.Timestamp("2000-01-01") + pd.Timedelta(seconds=float(t[g][-1]))), freq="1h"); c = lambda k, q: np.array([np.interp(_sec(ix), _sec(tb), np.array([np.nan if y is None else y for y in x[k]], float) / q) for x in b]).T
    fc = lambda w: attack(np.interp(_sec(ix), t[g], v[g]), c("h10", 100), c("tp", 10), toe, _slope(toe, w)); I, h, z = fc(w); r = lambda a: [None if not np.isfinite(y) else int(round(float(y))) for y in a]; out = dict(fc=r(I), hrs=r(np.where(np.isfinite(I), h, np.nan)), over=[int(k) for k in np.nonzero(np.nan_to_num(z - crest, nan=-9) >= 0)[0]], past={})
    az = np.array([x["az"] for x in b], float); lat = np.array([x["s"][1] for x in b]); since = 0.; out["since"] = []
    for sid in PAST:
        try:
            P = past(sid, log); q = np.clip((lat - 39.355) / (40.467 - 39.355), 0, 1); eta = P.ac.values[:, None] * (1 - q) + P.sh.values[:, None] * q; off = (P["dir"].values[:, None] - az[None, :] + 180) % 360 - 180; tp = np.repeat(P.tp.values[:, None], len(b), 1); H = np.where(np.abs(np.nan_to_num(off)) < 90, carry(P.hs.values[:, None], tp, np.nan_to_num(off), float(P.depth.iloc[0])), .05); out["past"][sid] = r(attack(eta, H, tp, toe, _slope(toe, w))[0])
            if P.t.iloc[-1] > now - pd.Timedelta(days=365):
                since = since + np.nan_to_num(attack(eta, H, tp, toe, _slope(toe, w + _cut(since)))[0]); out["since"].append(sid)
        except Exception as e:  # noqa: BLE001
            log("storm on record failed:", sid, repr(e)[:120])
    out["fc2"] = r(fc(w + _cut(since))[0]) if out["since"] else out["fc"]
    k = np.isfinite(I); G = np.digitize(I[k], SANDY["edges"]); log("with the last year's storms taken off the dunes first:", np.bincount(np.digitize([x for x in out["fc2"] if x is not None], SANDY["edges"]), minlength=5).tolist()); log(f"dunes: {int(k.sum())} streets, waves reach the foot at {int((I[k] > 0).sum())}; by strength {np.bincount(G, minlength=5).tolist()}; over the top at {len(out['over'])}"); return out


def build(log=print):
    C = json.loads((DIR / "climate.json").read_text()) if (DIR / "climate.json").exists() else None
    if C is None or C["until"][:10] < (pd.Timestamp.now("UTC") - pd.Timedelta(days=4)).strftime("%Y-%m-%d"):      # the record follows within days: a storm that just passed counts at once
        C = climate(log)
    A_ = coming(C, log); D = dunes(log); nm = lambda x: next((v for m, v in NAMES.items() if x[0].startswith(m) or x[1].startswith(m)), None); top = {}
    for x in sorted(C["storms"], key=lambda x: -x[4]):                      # one mark per named storm: its strongest
        if nm(x) and nm(x) not in top:
            top[nm(x)] = [round(x[4]), x[3], x[0][:10]]
    st = A_["storm"]
    if st:
        st["near"] = [[x[0][:10], round(x[4]), x[3], nm(x)] for x in st["near"]]
    out = dict(meta=dict(built=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), since=C["since"], until=C["until"][:10], n=len(C["storms"]), check=C["check"], method=" ".join(__doc__.split("Waves   NDBC")[0].split())), **A_, rec=[[x[0][:10], round(x[4]), x[3]] for x in C["storms"] if x[4] >= 15], marks=[[k, *v] for k, v in top.items()], sandy={k: v for k, v in SANDY.items() if k not in ("back", "back_what", "curve")}, back=SANDY["back"], **D)
    f = PATHS.web_data / "erosion.json"; f.write_text(json.dumps(out, separators=(",", ":"))); log(f"erosion.json {f.stat().st_size / 1e3:.0f} KB"); return out


if __name__ == "__main__":
    build(lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True))
