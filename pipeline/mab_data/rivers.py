"""How high the three rivers with flood stages near us could come up: Toms River, Metedeconk, Manasquan (two gauges).

The NWS forecasts these only while they flood. Here: the peak flow after the 320 rains of 0.9 inch or more since 2010, from the rain of two
days, the flow it started from (which carries how wet the ground is) and the season, turned into a stage by the gauge's own readings; run with every rain member of rain.py, so the
answer is a chance. A second opinion comes from NOAA's National Water Model, brought to the gauge's own flow of today. Experimental.

  python -m mab_data.rivers --train RAIN_PKL STAGE_PKL FLOW_PKL     fit and test (static_rivers.json)
"""
from __future__ import annotations

import datetime as dt, json, sys
from pathlib import Path

import numpy as np

from .config import PATHS
from .net import get

UTC = dt.timezone.utc; STATIC = Path(__file__).with_name("static_rivers.json"); API = "https://api.water.noaa.gov/nwps/v1"
R = dict(toms=dict(lid="TMRN4", usgs="01408500", reach="9453743", name="Toms River", at="near Toms River", lon=-74.223, lat=39.986, st=(11, 12, 13, 14)),
         mete=dict(lid="LAWN4", usgs="01408120", reach="9442143", name="Metedeconk", at="Lakewood", lon=-74.153, lat=40.092, st=(7, 8, 9, 10)),
         allen=dict(lid="ALLN4", usgs="01408029", reach="9441199", name="Manasquan", at="Allenwood", lon=-74.118, lat=40.146, st=(13, 14.5, 17, 18)),
         sqnk=dict(lid="SAMN4", usgs="01408000", reach="9442083", name="Manasquan", at="Squankum", lon=-74.156, lat=40.163, st=(7, 8.5, 10, 11)))


def _stage(S, q):
    """Stage (ft) for a flow (cfs) from the gauge's own pairs of readings since 2010; beyond the highest flow the last slope goes on."""
    r = np.array(S["rating"]); x, y = np.log(r[:, 0]), r[:, 1]; k = max((y[-1] - y[-4]) / (x[-1] - x[-4]), 0); l = np.log(np.maximum(q, 1e-3)); return np.where(l > x[-1], y[-1] + k * (l - x[-1]), np.interp(l, x, y))


def train(rain, stage, flow, log=print):
    """Peak flow after each rain against rain, the flow before it and the season, in logarithms; then to stage. Every year judged by the others."""
    import pandas as pd, pickle
    A, _ = pickle.load(open(rain, "rb")); G, Q = pd.read_pickle(stage), pd.read_pickle(flow); r2 = A.mean(axis=1).fillna(0).rolling(2).sum(); cand, s, out = [], r2.copy(), {}
    while s.max() >= .9: t = s.idxmax(); cand.append(t); s[t - pd.Timedelta(days=3):t + pd.Timedelta(days=3)] = 0
    for k, v in R.items():
        g, q = G[k], Q[k]; w = pd.concat([q, g], axis=1).dropna(); w.columns = ["q", "h"]; w = w[w.q > .5]; e = np.unique(np.quantile(w.q, np.r_[np.linspace(0, .98, 40), .985, .99, .995, .998, .9995, .99995, 1])); cur = w.groupby(np.digitize(w.q, e[1:-1])).median(); T = dict(rating=[[round(float(a), 1), round(float(h), 2)] for a, h in zip(cur.q.values, np.maximum.accumulate(cur.h.values))]); E = []
        for t in cand:
            a = t - pd.Timedelta(days=2) + pd.Timedelta(hours=12); pre, post, hp = q[a - pd.Timedelta(hours=12):a + pd.Timedelta(hours=3)], q[a:a + pd.Timedelta(days=5)], g[a:a + pd.Timedelta(days=5)]
            if pre.notna().sum() < 6 or post.notna().sum() < 90 or hp.notna().sum() < 90: continue
            q0 = float(pre.median())
            if q0 > .5: E.append((t, float(r2[t]), q0, float(post.max()), float(hp.max()), (post.idxmax() - a) / pd.Timedelta(hours=1), t.month in (11, 12, 1, 2, 3, 4)))
        E = pd.DataFrame(E, columns=["t", "R", "q0", "qp", "crest", "lag", "cold"]); E = E[E.qp > E.q0 * 1.02]; L = np.log(E.R); X = np.column_stack([np.ones(len(E)), L, L ** 2, np.log(E.q0), E.cold.astype(float)]); y = np.log(E.qp.values); yr = E.t.dt.year.values; p = np.full(len(E), np.nan)
        for yy in set(yr): m = yr != yy; c = np.linalg.lstsq(X[m], y[m], rcond=None)[0]; p[~m] = X[~m] @ c
        c = np.linalg.lstsq(X, y, rcond=None)[0]; f = _stage(T, np.exp(p)); d = f - E.crest.values; b = E.R.values >= 2.5; r = y - p; big = E[b].assign(f=f[b]).sort_values("crest", ascending=False).head(6)
        out[k] = dict(c=[round(float(x), 4) for x in c], sd=round(float(r.std()), 3), sdbig=round(float(r[b].std()), 3), lag=round(float(E[E.R >= 2].lag.median())), n=len(E), miss=round(float(np.abs(d).mean()), 2), big=dict(n=int(b.sum()), miss=round(float(np.abs(d[b]).mean()), 2), bias=round(float(d[b].mean()), 2)), minor=int((E.crest >= v["st"][1]).sum()), **T)
        log(v["name"], v["at"], {q_: out[k][q_] for q_ in ("c", "sd", "sdbig", "lag", "n", "miss", "big", "minor")}, "highest crests and ours:", [(str(x.t)[:10], round(x.R, 1), round(x.crest, 1), round(x.f, 1)) for x in big.itertuples()])
    STATIC.write_text(json.dumps(out, separators=(",", ":")))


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


def build(t, A, w, storm, now, log=print):
    """t: hour marks; A: rain members (members, hours, places) in inches; storm: (first, last) hour of the storm, epoch. Writes web/data/rivers.json."""
    S = json.loads(STATIC.read_text()); out = []; from .rain import AT; pl = [i for i, a in enumerate(AT) if a[0] in ("Toms River", "Manasquan", "Pinelands")]; c = np.concatenate([np.zeros((len(A), 1)), np.cumsum(A[:, :, pl].mean(2), 1)], 1); r2 = (c[:, 48:] - c[:, :-48]).max(1); rng = np.random.default_rng(3); z = rng.standard_normal(len(A) * 8); W = np.tile(w, 8) / 8; cold = now.month in (11, 12, 1, 2, 3, 4)
    j = get("https://waterservices.usgs.gov/nwis/iv/?format=json&parameterCd=00060,00065&siteStatus=all&period=P4D&sites=" + ",".join(v["usgs"] for v in R.values()), 90, tries=3).json(); D = {}
    for s in j["value"]["timeSeries"]:
        k = s["sourceInfo"]["siteCode"][0]["value"], s["variable"]["variableCode"][0]["value"]; D[k] = [(dt.datetime.fromisoformat(v["dateTime"]).timestamp(), float(v["value"])) for v in s["values"][0]["value"] if float(v["value"]) > -900]
    for k, v in R.items():
        h = D.get((v["usgs"], "00065")) or []; q = D.get((v["usgs"], "00060")) or []
        if not h: log("no reading at", v["name"], v["at"]); continue
        if not q: log("no flow at", v["name"], v["at"]); continue
        a = min(storm[0], now.timestamp()); pre = [y for x, y in q if a - 12 * 3600 <= x <= a + 3 * 3600] or [q[-1][1]]; q0 = max(float(np.median(pre)), 1); f = S[k]; l = np.log(np.maximum(r2, .05)); m = f["c"][0] + f["c"][1] * l + f["c"][2] * l ** 2 + f["c"][3] * np.log(q0) + f["c"][4] * cold; m = np.maximum(np.maximum(np.exp(np.tile(m, 8) + f["sdbig" if (w * r2).sum() >= 2 else "sd"] * z), q0), q[-1][1]); m = np.maximum(_stage(f, m), h[-1][1]); o = np.argsort(m); cw = np.cumsum(W[o]); at = lambda p: round(float(m[o][min(len(o) - 1, int(np.searchsorted(cw, p)))]), 1)
        n = _nwm(v, f, q[-1][1], now, storm[1] - 6 * 3600); nws = None
        try:
            g = [x for x in get(f"{API}/gauges/{v['lid']}/stageflow/forecast", 40).json().get("data", []) if (x.get("primary") or -999) > -900]
            if g: b = max(g, key=lambda x: x["primary"]); nws = [b["primary"], int(dt.datetime.fromisoformat(b["validTime"].replace("Z", "+00:00")).timestamp())]
        except Exception: pass                                                     # noqa: BLE001 - only issued while a river floods
        e = dict(id=v["lid"], name=v["name"], at=v["at"], lon=v["lon"], lat=v["lat"], st=list(v["st"]), now=round(h[-1][1], 1), read=int(h[-1][0]), mid=at(.5), lo=at(.1), hi=at(.9), p=[round(100 * float(W[m >= s].sum())) for s in v["st"]], when=int(storm[1] + max(0, f["lag"] - 48) * 3600), rain=round(float((w * r2).sum()), 1), nwm=n, nws=nws, miss=f["big"]["miss"], n=f["n"], last=[[int(x), y] for x, y in h[::max(1, len(h) // 60)]]); out.append(e); log(f"river {v['name']} at {v['at']}: now {e['now']} ft, crest {e['mid']} ({e['lo']} to {e['hi']}), stages {v['st']}, chances {e['p']} %, National Water Model {n and n['crest']}, NWS {nws}")
    (PATHS.web_data / "rivers.json").write_text(json.dumps(dict(built=int(now.timestamp()), rivers=out), separators=(",", ":"))); return out


if __name__ == "__main__":
    if "--train" in sys.argv: train(*sys.argv[2:5])
