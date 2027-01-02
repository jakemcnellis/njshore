"""The live beach: where the water's edge of every street lies at this hour and how sure that is, where it has lain every day since mid-September, and the sea by the hour that moved it
and will move it. The 3-D beach runs its clock on this (viewer: phase17/twin.js); beachnow.py takes today's edge from it.

Filter    a state for every 500 m of beach, carried on day by day and put right by every satellite pass (shoreline.py). How fast a beach may wander, how much more in a storm, how far one
          pass is off as a whole and place by place, and how far wet sand after a high tide shifts what the satellite takes for the edge were learnt on 2017 to 2023 (static_twin.json)
          and tried on the passes since: TEST. Backwards over the last months the days between two passes know of both (Rauch, Tung and Striebel).
Streets   the state between the blocks, and each 100 m line's own place against them from the passes of the last five months.
Sea       up to now measured: waves at buoy 44091 off Barnegat Light, level at Atlantic City and Sandy Hook; from now on the app's forecast (sandsim.ahead).
Contains modified Copernicus Sentinel data.

  python -m mab_data.twin      writes web/data/twin.json
"""
from __future__ import annotations

import base64, datetime as dt, json, time, warnings, zlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PATHS

HERE = Path(__file__).parent; PAR = json.loads((HERE / "static_twin.json").read_text()); BLK = 5; SP = 500.; REC = {"": PATHS.web_data / "sat_shorelines.json", "ac": PATHS.cache / "replay_ac/sat_shorelines.json"}; EPOCH = pd.Timestamp("1970-01-01")
START = "2026-09-12"; LONG = 190                                    # the clock begins before the autumn's storms; a winter later it follows at this distance (days)
_S = None


def begin():
    now = pd.Timestamp.now("UTC").tz_localize(None).normalize(); return max(pd.Timestamp(START), now - pd.Timedelta(days=LONG))


# ---------------- the sea since then
CON = np.array([28.9841042, 30.0, 28.4397295, 30.0821373, 15.0410686, 13.9430356, 14.9589314, 13.3986609, 27.9682084, 28.5125831, 29.5284789, 57.9682084, 86.9523127, .0410686, .0821373])      # speeds of the tide's parts, degrees an hour: M2 S2 N2 K2 K1 O1 P1 Q1 2N2 NU2 L2 M4 M6 SA SSA


def _gauge(sta, a, b):
    """Hourly level of a NOAA gauge, asked once and not for long: when the service is down the clock must not stand still for it."""
    from .net import SESSION
    def ask(p): r = SESSION.get(f"https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?product={p}&station={sta}&datum=NAVD&time_zone=gmt&units=metric&format=json&application=mab&begin_date={a:%Y%m%d}&end_date={b:%Y%m%d}", timeout=25); r.raise_for_status(); j = r.json().get("data", []); return pd.Series([float(q["v"]) if q["v"] != "" else np.nan for q in j], index=pd.to_datetime([q["t"] for q in j]), dtype=float)
    h = ask("hourly_height"); 
    if not len(h) or h.index[-1] < min(b, pd.Timestamp.now("UTC").tz_localize(None)) - pd.Timedelta(hours=12): m = ask("water_level"); h = h.combine_first(m[m.index.minute == 0]) if len(m) else h
    return h


def _tide(s, ix):
    """The astronomical tide at the hours ix, by least squares from the measured hours s."""
    f = lambda t: (lambda h: np.c_[np.ones(len(h)), *(g(np.radians(c * h)) for c in CON for g in (np.cos, np.sin))])((t - pd.Timestamp("2026-01-01")).total_seconds().values / 3600.); q = s.dropna(); return pd.Series(f(ix) @ np.linalg.lstsq(f(q.index), q.values, rcond=None)[0], index=ix)


def water(a, log=print):
    """Hourly level at Atlantic City and Sandy Hook (m NAVD88) since a day. Measured hours stay in the cache; holes, while the gauge service is down, are the tide and the surge between the
    hours on either side, and are asked for again the next time."""
    from . import erosion as E
    f = PATHS.cache / "erosion/twin_level.csv"; now = pd.Timestamp.now("UTC").tz_localize(None).floor("h"); old = pd.read_csv(f, index_col=0, parse_dates=True) if f.exists() else pd.DataFrame(columns=["ac", "sh"], dtype=float); old.index = pd.DatetimeIndex(old.index); ix = pd.date_range(a, now, freq="1h"); D = old.reindex(ix).astype(float); ver = E.level(log=lambda *q: None)["2024-06-01":] + E.AC_MSL; D["ac"] = D.ac.combine_first(ver.reindex(ix))
    for s in E.PAST:                                                 # storms already on file
        g = PATHS.cache / f"erosion/past_{s}.csv"
        if g.exists(): q = pd.read_csv(g, parse_dates=["t"]).set_index("t"); D["ac"] = D.ac.combine_first(q.ac.reindex(ix)); D["sh"] = D.sh.combine_first(q.sh.reindex(ix))
    down = False
    for k, sta in (("ac", "8534720"), ("sh", "8531680")):
        miss = D.index[D[k].isna()]; q = min(miss[0] if len(miss) else now, now - pd.Timedelta(hours=6)).normalize()
        while q <= now and not down:
            e = min(q + pd.Timedelta(days=28), now + pd.Timedelta(days=1)); hole = D[k][q:e].isna().any()
            try: D[k] = _gauge(sta, q, e).reindex(ix).combine_first(D[k]) if hole else D[k]
            except Exception as x: down = True; log("NOAA's gauge service does not answer, holes are bridged:", repr(x)[:110])                           # noqa: BLE001
            q = e + pd.Timedelta(days=1)
    D.to_csv(f); O = D.copy(); td = _tide(ver[ver.index > now - pd.Timedelta(days=800)], ix)
    try: _, R = E.ahead(lambda *q: None); q = (R.s + E.AC_MSL).reindex(ix)[now - pd.Timedelta(days=4):]; O["ac"] = O.ac.combine_first(q)                 # the last days as the surge step holds them (it has a second way to the gauges)
    except Exception as x: log("level of the last days not at hand:", repr(x)[:120])                                                                       # noqa: BLE001
    n = int(O.ac.isna().sum()); O["ac"] = O.ac.where(O.ac.notna(), td + (O.ac - td).interpolate(limit_direction="both")); d = (O.sh - O.ac).rolling(25, center=True, min_periods=6).mean().interpolate(limit_direction="both").fillna(.05); O["sh"] = O.sh.where(O.sh.notna(), O.ac + d)
    if n: log(f"level: {n} hours of {len(ix)} bridged by the tide")
    return O


def sea(log=print):
    """Hour by hour since the clock's begin to five days ahead: waves, period, direction at 25 m of water, level at the two ends of our shore; and how many of them are measured."""
    global _S
    if _S is not None and time.time() - _S[0] < 1500: return _S[1]
    from . import erosion as E, sandsim
    a = begin(); w = E._replay_obs("44091")
    try:                                                             # the last days as the hourly step reads them
        o = next(q for q in json.loads((PATHS.web_data / "buoys.json").read_text()) if q["id"] == "44091")["obs"]; g = pd.DataFrame(dict(hs=o["WVHT"], tp=o["DPD"], dir=o["MWD"]), index=pd.to_datetime([x.replace("Z", "") for x in o["time"]]), dtype=float); w = g[~g.index.duplicated()].resample("1h").first().combine_first(w)
    except Exception as x: log("buoy 44091's last hours not at hand:", repr(x)[:120])                                                                     # noqa: BLE001
    L = water(a - pd.Timedelta(days=2), log); now = pd.Timestamp.now("UTC").tz_localize(None).floor("h"); ix = pd.date_range(a, now, freq="1h"); W = w.reindex(ix); W["hs"] = W.hs.interpolate(limit=8); W["tp"] = W.tp.interpolate(limit=8); W["dir"] = W["dir"].ffill(limit=8)
    if W.hs.isna().any():                                            # a silent buoy: the two outer ones, scaled, as erosion.py does
        s = E.series(log=lambda *q: None).reindex(ix); r = float(np.nanmedian(W.hs / s.hs)) if (W.hs.notna() & s.hs.notna()).sum() > 200 else .9; W = W.combine_first(pd.DataFrame(dict(hs=s.hs * r, tp=s.tp, dir=s["dir"])))
    M = W.join(L.interpolate(limit=12)).ffill().bfill(); M["sh"] = M.sh.where(M.sh.notna(), M.ac + .05); F = None
    try: F = sandsim.ahead(log).set_index("t")[["hs", "tp", "dir", "ac", "sh"]]; F = F[F.index > now]
    except Exception as x: log("no sea ahead:", repr(x)[:160])                                                                                             # noqa: BLE001 - the clock then ends now
    out = (M, F); _S = (time.time(), out); return out


# ---------------- the record
def record(r, L):
    """Every pass: day, edge as seen (tide and set-up put back in), level at the pass, highest level of the 13 hours before, run-up of its waves."""
    from .shoreline import MHW_NAVD88 as MHW
    d = json.loads(REC[r].read_text()); tr = d["transects"]; f = lambda k: np.array([np.nan if v is None else v for v in d[k]], float); X = np.array([[np.nan if v is None else v for v in q] for q in d["x"]], float); sl = np.array([t["slope"] for t in tr]); eta, hs, tp = f("eta"), f("hs"), f("tp"); t = pd.DatetimeIndex([pd.Timestamp(q).tz_localize(None) for q in d["dates"]])
    su = .35 * sl[None] * np.sqrt(hs * 9.81 * tp ** 2 / (2 * np.pi))[:, None]; raw = X - (eta[:, None] + np.nan_to_num(su) - MHW) / sl[None]; hi = np.array([(lambda a: a.max() if a.notna().sum() > 9 else np.nan)(L[q - pd.Timedelta(hours=13):q]) for q in t], float)
    return dict(t=t, T=(t - EPOCH).total_seconds().values / 86400, X=X, raw=raw, eta=eta, hi=hi, run=np.sqrt(hs * 1.56 * tp ** 2), hs=hs, c=np.array([q["c"] for q in tr]), dates=d["dates"], sats=d["sats"])


def levels(log=print):
    """Atlantic City's level over NAVD88 for the whole record of passes: verified hours, the last weeks from the clock's own sea."""
    from . import erosion as E
    s = E.level(log=lambda *a: None)["2024-06-01":] + E.AC_MSL; return sea(log)[0].ac.combine_first(s).sort_index()


def jobs(r, lat):
    """Days on which pumped sand was reaching a place: there the filter lets the edge jump."""
    from . import longrun as LR
    P = LR.pumped(LR.record(r)[0], lat); n = len(lat) // BLK; J = [[] for _ in range(n)]
    for k in range(n):
        for q in P[k * BLK:k * BLK + BLK]:
            for m, _, _ in q: a = (pd.Timestamp(LR.Y0 + m // 12, m % 12 + 1, 1) - EPOCH).days; J[k].append((a - 45, a + 50))
    return J


# ---------------- the filter, day by day, and back again
def state(r="", log=print, upto=None):
    """Edge of every 100 m line on every day since the clock's begin (m seaward of the line's base point, at the level the app calls high water) and its range now."""
    warnings.filterwarnings("ignore", "All-NaN|Mean of empty"); p = PAR["ac" if r else "main"]; R = record(r, levels(log)); ok = np.isfinite(R["eta"]) & (np.nan_to_num(R["hs"], nan=9) <= 2.6)
    if upto is not None: ok &= R["T"] <= upto
    Y = R["raw"] + (p["ge"] * (R["eta"] + .1) + p["gh"] * (np.where(np.isfinite(R["hi"]), R["hi"], .61) - .61) + p["gr"] * (np.nan_to_num(R["run"], nan=9.2) - 9.2))[:, None]; calm = R["hs"] <= 2.2; Y = Y + np.nanmedian((R["X"] - Y)[calm], 0)[None]                      # same zero as the edges the app has used so far, which were held against the lasers
    m = Y.shape[1]; n = m // BLK; B = np.stack([np.where(np.isfinite(Y[:, k * BLK:k * BLK + BLK]).sum(1) >= 2, np.nanmedian(Y[:, k * BLK:k * BLK + BLK], 1), np.nan) for k in range(n)], 1); lat = R["c"][:, 1]; J = jobs(r, lat)
    M, _ = sea(log); w = M.hs; E2 = (w ** 2).resample("D").mean(); EH = np.clip(w - 2.5, 0, None).resample("D").sum(); day = lambda s, k, v: float(s.get(EPOCH + pd.Timedelta(days=int(k)), v)); eh = _storms()
    d = np.abs(np.arange(n)[:, None] - np.arange(n)) * SP; S = np.exp(-d / 1500.); I = np.eye(n); q, qc, qs, rr, sb = (float(np.exp(p[k])) for k in ("lnq", "lnqc", "lnqs", "lnr", "lnsb")); wave = p.get("wave"); mu = np.nanmedian(B[:12], 0); mu = np.where(np.isfinite(mu), mu, np.nanmedian(mu)); x = np.zeros(n); P = 15. ** 2 * S + 25. * I
    k0 = int(R["T"][0]); k1 = int(np.floor((pd.Timestamp.now("UTC").tz_localize(None) - EPOCH).total_seconds() / 86400)) if upto is None else int(upto); keep = (begin() - EPOCH).days; s0, s1 = summer(); first = min(keep, s0); obs = {}; chk = []
    for i in np.flatnonzero(ok): obs.setdefault(int(R["T"][i]), []).append(i)
    H = []; last = None
    for k in range(k0, k1 + 1):
        xp, A = x, np.ones(n)
        if k > k0:
            e = day(EH, k, np.nan); e = eh.get(k, 0.) if not np.isfinite(e) else e; u = (qs * e / 24) ** 2
            if wave: E_ = day(E2, k, np.nan); E_ = 1.2 if not np.isfinite(E_) else E_; dE = E_ - (wave["a"] * x + wave["b"]); c = np.where(dE < 0, np.exp(wave["lncp"]), np.exp(wave["lncm"])) * np.sqrt(E_); xp = x - c * dE; A = 1 + c * wave["a"]
            Q = q * q * S + (qc * qc + u) * I + u * S; j = np.array([any(a <= k < b for a, b in J[z]) for z in range(n)])
            if j.any(): Q = Q + np.diag(np.where(j, 9., 0.)) + 9. * S * j[:, None] * j[None]
            Pp = P * A[:, None] * A[None] + Q
        else: Pp = P
        x, P = xp, Pp
        for i in obs.get(k, []):
            o = np.flatnonzero(np.isfinite(B[i]))
            if len(o) < 6: continue
            y = B[i, o] - mu[o] - x[o]; N = np.full(len(o), rr * rr); sg = np.sqrt(np.diag(P)[o] + N + sb * sb); z = np.abs(y - np.median(y)) / sg; N = N * np.where(z > 3, (z / 3) ** 2, 1); G = P[np.ix_(o, o)] + np.diag(N) + sb * sb; K = np.linalg.solve(G, P[o]).T; chk.append((R["dates"][i], R["sats"][i], len(o), float(np.median(np.abs(y))), float(np.median(y)), float(np.median(sg)))) if k > k1 - 125 else None; x = x + K @ y; P = P - K @ P[o]; P = (P + P.T) / 2; last = i
        if k >= first - 1: H.append((k, xp, Pp, x, P, A))
    # backwards: every day learns from the passes after it
    xs, Ps = H[-1][3], H[-1][4]; out = [xs]
    for h in range(len(H) - 2, -1, -1): C = np.linalg.solve(H[h + 1][2], (H[h][4] * H[h + 1][5][None]).T).T; xs = H[h][3] + C @ (xs - H[h + 1][1]); out.append(xs)
    Z = np.array(out[::-1]) + mu; K_ = np.array([h[0] for h in H]); ctr = np.arange(n) * BLK + (BLK - 1) / 2; line = lambda v: np.interp(np.arange(m), ctr, v)
    # what sets a line apart from its stretch: the middle of the passes of five months, drawn to nothing where few saw it
    Zl = np.array([line(v) for v in Z]); D = []
    for i in np.flatnonzero(ok & (R["T"] > R["T"].max() - 150)):
        k = int(R["T"][i]); h = int(np.clip(k - K_[0], 0, len(K_) - 1)); v = Y[i] - Zl[h]; D.append(v - np.nanmedian(v))
    D = np.array(D); c = np.isfinite(D).sum(0); own = np.nan_to_num(np.nanmedian(D, 0)) * c / (c + 3.); own = np.clip(own, -25, 25); sd = np.sqrt(line(np.diag(H[-1][4])) + 9.)
    log(f"live edge {r or 'main'}: {n} stretches, {int(ok.sum())} passes, last {R['dates'][last]} ({R['sats'][last]}); range now {np.median(sd):.1f} m (middle line)"); m_ = (K_ >= s0) & (K_ <= s1); g = K_ >= keep; return dict(days=K_[g], x=Zl[g] + own, sd=sd, c=R["c"], last=R["dates"][last], sat=R["sats"][last], summer=Zl[m_].mean(0) + own if m_.sum() > 20 else None, chk=chk)


def summer():
    """First and last day (since 1970) of the last summer that is over, or from July on of this one: mid-June to mid-September."""
    n = pd.Timestamp.now("UTC").tz_localize(None); y = n.year - (n.month < 7); return tuple((pd.Timestamp(q) - EPOCH).days for q in (f"{y}-06-15", f"{y}-09-15"))


def _storms():
    """Wave excess of the days before the clock's begin (buoys 44025 and 44009, scaled to 44091)."""
    from . import erosion as E
    try: s = E.series(log=lambda *a: None).hs["2024-06-01":] * .93; v = np.clip(s - 2.5, 0, None).resample("D").sum(); return {(k - EPOCH).days: float(e) for k, e in v.items() if np.isfinite(e)}
    except Exception: return {}                                                                                                                             # noqa: BLE001


_X = {}


def live(r="", log=print):
    """state(), once an hour and place."""
    if r not in _X or time.time() - _X[r][0] > 1500: _X[r] = (time.time(), state(r, log))
    return _X[r][1]


# ---------------- for the page
def b64(a): return base64.b64encode(zlib.compress(np.ascontiguousarray(a).tobytes(), 9)).decode()


def build(log=print):
    t0 = time.time(); B = json.loads((PATHS.web_data / "breaks.json").read_text())["b"]; S = np.array([b["s"] for b in B], float); V = {}; best = np.full(len(B), 1e9); X = None; last = None
    for r in REC:
        if not REC[r].exists(): continue
        q = live(r, log); c = q["c"]; V[r] = q; d = np.hypot((c[None, :, 0] - S[:, None, 0]) * .77, c[None, :, 1] - S[:, None, 1]) * 111.; i = d.argmin(1); near = d[np.arange(len(S)), i]; X = np.full((len(B), len(q["days"])), np.nan) if X is None else X; sd = np.full(len(B), np.nan) if r == "" else sd; use = near < np.minimum(best, .35); D = q["x"] - q["x"][-1]; D = np.stack([np.convolve(np.pad(v, 1, mode="edge"), [.25, .5, .25], "valid") for v in D]); X[use] = D[:, i[use]].T; sd[use] = q["sd"][i[use]]; best = np.minimum(best, near); last = max(last or "", q["last"])
    ks = np.flatnonzero(np.isfinite(X).all(1)); days = V[""]["days"]; M, F = sea(log); A = pd.concat([M, F]) if F is not None else M; A = A[A.index >= EPOCH + pd.Timedelta(days=int(days[0]))]; I = lambda v, m: [int(round(float(x) * m)) for x in v]
    now = V[""]; ck = [[q[0], q[1], q[2], round(q[3], 1), round(q[4], 1), round(q[5], 1)] for q in now["chk"]][-16:]; out = dict(check=ck, built=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), last=[now["last"], now["sat"]], test=PAR.get("test"), d=dict(t0=f"{EPOCH + pd.Timedelta(days=int(days[0])):%Y-%m-%d}", n=int(len(days)), q=.5, k=[int(k) for k in ks], v=b64(np.clip(np.round(X[ks] * 2), -127, 127).astype(np.int8))), sd=I(sd[ks], 10),
                            F=dict(t0=f"{A.index[0]:%Y-%m-%d %H:%M}", n=len(A), now=len(M[M.index >= A.index[0]]) - 1, depth=25, hs=I(A.hs, 100), tp=I(A.tp, 10), dir=I(A["dir"], 1), ac=I(A.ac, 100), sh=I(A.sh, 100)))
    f = PATHS.web_data / "twin.json"; f.write_text(json.dumps(out, separators=(",", ":"))); q = X[ks][:, 0]; log(f"live beach: {len(ks)} streets, {len(days)} days, sea {len(A)} h ({out['F']['now']} measured), edge since {out['d']['t0']} p10 p50 p90 {np.round(np.percentile(-q, [10, 50, 90]), 1)} m, {f.stat().st_size // 1000} KB, {time.time() - t0:.0f} s"); return out


if __name__ == "__main__":
    build(lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True))
