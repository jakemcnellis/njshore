"""Phase 2B, pick 1: the street surf record.

Every clear Sentinel-2 pass since 2017 with waves breaking from the open sea (breakscore's foam cache, one file per
pass day) becomes, for each of the app's streets: where the outer edge of the foam sat (metres from the street's
mean-high-water line, and from the waterline at that pass's tide), the buoy conditions at the pass (44091 height,
period, direction) and the tide. From that:

  - the record per street: median, middle half and number of passes with breaking seen;
  - the foam frequency along each street's line (share of clear passes with foam at each distance);
  - a test of "days like this" (the passes whose waves and tide were most like the day in question) against the
    street's usual spot, trained on 2017-2025 and tested on 2026, with no look-ahead.

  python -m mab_data.surfrecord [--reuse] [--pairs]   builds cache/replay/surfrecord.npz (--reuse: load it), runs the
      2026 test, writes web/data/surfrecord.json; --pairs adds the record's forecasts to the scoreboard's break pairs

What it cannot say: foam marks where waves broke at the moment of a pass, not the bar's depth; foam drifts after
breaking; the detector starts 30 m seaward of the waterline, so a pure shorebreak leaves no edge. Contains modified
Copernicus Sentinel data.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import replay as R
from .breakscore import DX, EDGE_DN, break_geometry, load_transects, outer_edge, statics
from .config import PATHS

UTC = dt.timezone.utc
AC, SH = "8534720", "8531680"                      # Atlantic City, Sandy Hook: blended by latitude as surf.py does
TEST_FROM = "20260101"                             # the test year (no look-ahead: the library is everything before)
SCALE = dict(hs=0.6, tp=2.0, dir=30.0, tide=0.46)  # one unit of difference: 2 ft, 2 s, 30 deg, 1.5 ft of tide (the atlas's units)


def _tides_year(station: str, year: int) -> tuple[np.ndarray, np.ndarray]:
    """Hourly NAVD88 tide predictions for one year, cached in cache/replay/tides/."""
    p = R.ROOT / "tides" / f"{station}_{year}.npz"
    if p.exists():
        z = np.load(p); return z["t"], z["v"]
    from .surf import tide_predictions
    tt, vv = [], []
    for m in range(1, 13):                         # month by month keeps each request small
        t0 = dt.datetime(year, m, 1, tzinfo=UTC) - dt.timedelta(hours=2)
        n_h = (dt.datetime(year + (m == 12), m % 12 + 1, 1, tzinfo=UTC) - t0).days * 24 + 4
        t, v = tide_predictions(station, t0, n_h); tt.append(t); vv.append(v)
    t = np.concatenate(tt); v = np.concatenate(vv); k = np.unique(t, return_index=True)[1]
    p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, t=t[k], v=v[k])
    return t[k], v[k]


def build(log=print) -> dict:
    from .sandbar import D
    trans = load_transects(); BR, PZ, RT = statics(); tid, a, c, _ = break_geometry(BR, PZ, trans)
    byid = {t["id"]: i for i, t in enumerate(trans)}
    col = np.array([byid.get(int(t), -1) if t >= 0 else -1 for t in tid])          # break -> row in the transect list
    files = sorted((R.ROOT / "foam").glob("????????.npz"))
    days, T, hs, tp, mwd, E, IM, OWL, FQ, NI = [], [], [], [], [], [], [], [], np.zeros((len(trans), len(D))), np.zeros((len(trans), len(D)))
    t0 = time.time()
    for f in files:
        z = np.load(f, allow_pickle=False); F = z["F"].astype(np.float32)
        days.append(f.stem); T.append(np.datetime64(str(z["date"]).replace("Z", "")[:19], "s").astype(np.int64))
        hs.append(float(z["hs"])); tp.append(float(z["tp"])); mwd.append(float(z["mwd"]))
        fin = np.isfinite(F); IM.append(fin.any(1)); OWL.append(_owl(F, D))
        E.append(np.array([outer_edge(F[j]) if IM[-1][j] else np.nan for j in range(len(trans))], np.float32))
        FQ += np.where(fin, F >= EDGE_DN, False); NI += fin
    T = np.array(T); E = np.array(E); IM = np.array(IM); OWL = np.array(OWL, np.float32)
    log(f"record: {len(days)} pass days {days[0]}-{days[-1]}, {len(trans)} transects ({time.time() - t0:.0f} s)")
    # tide at each pass for every street, and the waterline that tide puts on the street's profile
    years = sorted({int(d[:4]) for d in days})
    with ThreadPoolExecutor(4) as ex:
        tabs = dict(zip([(s, y) for s in (AC, SH) for y in years], ex.map(lambda sy: _tides_year(*sy), [(s, y) for s in (AC, SH) for y in years])))
    tA = np.concatenate([tabs[(AC, y)][0] for y in years]); vA = np.concatenate([tabs[(AC, y)][1] for y in years])
    tS = np.concatenate([tabs[(SH, y)][0] for y in years]); vS = np.concatenate([tabs[(SH, y)][1] for y in years])
    lat10 = np.array([b["p10"][1] for b in BR]); w = np.clip((lat10 - 39.355) / (40.467 - 39.355), 0, 1)
    eta = np.interp(T, tA, vA)[:, None] * (1 - w) + np.interp(T, tS, vS)[:, None] * w          # days x breaks
    Z = np.asarray(PZ, float); WL = np.full(eta.shape, np.nan, np.float32)
    for d in range(len(days)):
        h = eta[d][:, None] - Z; wl = np.argmax(~(h > 0.05) & np.isfinite(h), axis=1)
        WL[d] = a - c * wl * DX
    rec = dict(days=np.array(days), T=T, hs=np.array(hs), tp=np.array(tp), mwd=np.array(mwd), eta=eta.astype(np.float32),
               E=E, IM=IM, WL=WL, OWL=OWL, col=col, a=a, c=c, D=D, FQ=FQ.astype(np.float32), NI=NI.astype(np.float32),
               tx=np.array([[t["bx"], t["by"], t["nx"], t["ny"]] for t in trans], float))
    np.savez_compressed(R.ROOT / "surfrecord.npz", **rec)
    return rec


def _owl(F, D) -> np.ndarray:
    """Each transect's water's edge on one pass (transect metres from MHW): where the foam detector found 30 m of
    open water (sandbar._foam starts its profile 30 m seaward of it); NaN where the pass did not see the transect."""
    fin = np.isfinite(F); has = fin.any(1); out = np.full(F.shape[0], np.nan, np.float32)
    out[has] = D[np.argmax(fin, axis=1)[has]] - 30.0
    return out


def load() -> dict:
    z = np.load(R.ROOT / "surfrecord.npz", allow_pickle=False)
    rec = {k: z[k] for k in z.files}
    if "OWL" not in rec:                          # records built before 2026-12-18: add each pass's water's edge
        from .sandbar import D
        rec["OWL"] = np.array([_owl(np.load(R.ROOT / "foam" / f"{d}.npz")["F"].astype(np.float32), D) for d in rec["days"].astype(str)], np.float32)
        np.savez_compressed(R.ROOT / "surfrecord.npz", **rec)
    return rec


def append(log=print) -> list:
    """Add to the record every foam day in the cache that it does not hold yet (new passes; the record stays in time
    order). Works from the saved record, so a machine holding only the newest foam files (the cloud job) keeps the
    decade intact. Returns the days added."""
    from .sandbar import D
    p = R.ROOT / "surfrecord.npz"
    if not p.exists():
        return list(build(log)["days"])
    rec = load(); have = set(rec["days"].astype(str))
    new = [f for f in sorted((R.ROOT / "foam").glob("????????.npz")) if f.stem not in have]
    if not new:
        return []
    trans = load_transects(); BR, PZ, RT = statics()
    a, c = rec["a"], rec["c"]; Z = np.asarray(PZ, float)
    lat10 = np.array([b["p10"][1] for b in BR]); w = np.clip((lat10 - 39.355) / (40.467 - 39.355), 0, 1)
    rows = dict(days=[], T=[], hs=[], tp=[], mwd=[], E=[], IM=[], eta=[], WL=[], OWL=[])
    FQ = rec["FQ"].astype(np.float64).copy(); NI = rec["NI"].astype(np.float64).copy()
    for f in new:
        z = np.load(f, allow_pickle=False); F = z["F"].astype(np.float32); fin = np.isfinite(F); im = fin.any(1)
        T = int(np.datetime64(str(z["date"]).replace("Z", "")[:19], "s").astype(np.int64)); yr = int(f.stem[:4])
        tA, vA = _tides_year(AC, yr); tS, vS = _tides_year(SH, yr)
        et = np.interp(T, tA, vA) * (1 - w) + np.interp(T, tS, vS) * w
        h = et[:, None] - Z; wl = np.argmax(~(h > 0.05) & np.isfinite(h), axis=1)
        rows["days"].append(f.stem); rows["T"].append(T); rows["hs"].append(float(z["hs"])); rows["tp"].append(float(z["tp"])); rows["mwd"].append(float(z["mwd"]))
        rows["E"].append(np.array([outer_edge(F[j]) if im[j] else np.nan for j in range(len(trans))], np.float32)); rows["IM"].append(im)
        rows["eta"].append(et.astype(np.float32)); rows["WL"].append((a - c * wl * DX).astype(np.float32)); rows["OWL"].append(_owl(F, D))
        FQ += np.where(fin, F >= EDGE_DN, False); NI += fin
    out = dict(rec)
    for k in ("days", "T", "hs", "tp", "mwd"):
        out[k] = np.concatenate([rec[k], np.array(rows[k], dtype=rec[k].dtype)])
    for k in ("E", "IM", "eta", "WL", "OWL"):
        out[k] = np.concatenate([rec[k], np.array(rows[k], dtype=rec[k].dtype)])
    o = np.argsort(out["T"], kind="stable")
    for k in ("days", "T", "hs", "tp", "mwd", "E", "IM", "eta", "WL", "OWL"):
        out[k] = out[k][o]
    out["FQ"], out["NI"] = FQ.astype(np.float32), NI.astype(np.float32)
    np.savez_compressed(p, **out); _LIB.pop(str(R.ROOT), None)
    log(f"record: {len(new)} pass days added ({', '.join(f.stem for f in new)}); {len(out['days'])} in all")
    return [f.stem for f in new]


def _cond(rec, d, n):
    return np.array([rec["hs"][d], rec["tp"][d], rec["mwd"][d], rec["eta"][d, n]], float)


def test(rec: dict, log=print, ks=(10, 20, 40)) -> dict:
    """Train 2017-2025, test 2026: each 2026 pass and street with an edge, predicted from the library only."""
    days = rec["days"]; lib = days < TEST_FROM; tst = ~lib; col = rec["col"]
    E, WL = rec["E"], rec["WL"]; hs, tp, mw, eta = rec["hs"], rec["tp"], rec["mwd"], rec["eta"]
    out = {k: [] for k in ["obs", "usual_mhw", "usual_wl", "day", "brk"] + [f"an{k}_mhw" for k in ks] + [f"an{k}_wl" for k in ks]}
    for n, j in enumerate(col):
        if j < 0:
            continue
        el = E[lib, j]; ok = np.isfinite(el)
        if ok.sum() < 10:
            continue
        el = el[ok]; wll = WL[lib, n][ok]; rel = el - wll
        ch, ct, cm, ce = hs[lib][ok], tp[lib][ok], mw[lib][ok], eta[lib, n][ok]
        for d in np.where(tst)[0]:
            if not np.isfinite(E[d, j]):
                continue
            dd = (np.abs(ch - hs[d]) / SCALE["hs"] + np.nan_to_num(np.abs(ct - tp[d]) / SCALE["tp"], nan=1.0)
                  + np.nan_to_num(np.abs(((cm - mw[d] + 180) % 360) - 180) / SCALE["dir"], nan=1.0) + np.abs(ce - eta[d, n]) / SCALE["tide"])
            order = np.argsort(dd)
            out["obs"].append(E[d, j]); out["day"].append(days[d]); out["brk"].append(n)
            out["usual_mhw"].append(np.median(el)); out["usual_wl"].append(np.median(rel) + WL[d, n])
            for k in ks:
                out[f"an{k}_mhw"].append(np.median(el[order[:k]])); out[f"an{k}_wl"].append(np.median(rel[order[:k]]) + WL[d, n])
    o = {k: np.array(v) for k, v in out.items()}
    res = {}
    for k in [x for x in o if x not in ("obs", "day", "brk")]:
        e = o[k] - o["obs"]; res[k] = dict(n=int(np.isfinite(e).sum()), bias=round(float(np.nanmean(e)), 1), mae=round(float(np.nanmean(np.abs(e))), 1),
                                            rmse=round(float(np.sqrt(np.nanmean(e ** 2))), 1))
    log("test 2026 (library 2017-2025, %d pass days; %d street-passes): %s" % (int(lib.sum()), res["usual_mhw"]["n"],
        " | ".join(f"{k} {v['mae']}/{v['rmse']}" for k, v in res.items())))
    return dict(res=res, pairs=o)


# ------------------------------------------------------------------ days like this, for live forecasts and the scoreboard
K_LIKE = 20
B44091 = (39.772, -73.769)


def like(rec: dict, conds: np.ndarray, eta: np.ndarray, lib: np.ndarray | None = None, k: int = K_LIKE):
    """conds: (nt, 3) buoy-like height, period, direction per time; eta: (nt, nb) tide per time and street.
    Returns median, 25th and 75th percentile of the foam edge (transect metres from MHW) on the k library passes most
    like each time, per street: three (nt, nb) arrays (NaN where a street has fewer than 10 passes with an edge)."""
    E = rec["E"]; col = rec["col"]; nt, nb = eta.shape
    lib = np.ones(len(rec["days"]), bool) if lib is None else lib
    hs, tp, md, et = rec["hs"][lib], rec["tp"][lib], rec["mwd"][lib], rec["eta"][lib]          # et: (passes, nb)
    Eb = np.full((nb, int(lib.sum())), np.nan, np.float32); ok = col >= 0
    Eb[ok] = E[lib][:, col[ok]].T
    have = np.isfinite(Eb); enough = have.sum(1) >= 10
    med, q1, q3 = (np.full((nt, nb), np.nan, np.float32) for _ in range(3))
    for i in range(nt):
        h, t, m = conds[i]
        if not np.isfinite(h):
            continue
        base = (np.abs(hs - h) / SCALE["hs"] + np.nan_to_num(np.abs(tp - t) / SCALE["tp"], nan=1.0)
                + np.nan_to_num(np.abs(((md - m + 180) % 360) - 180) / SCALE["dir"], nan=1.0))          # (passes,)
        dd = base[None, :] + np.abs(et.T - eta[i][:, None]) / SCALE["tide"]                           # (nb, passes)
        dd = np.where(have, dd, np.inf); idx = np.argsort(dd, axis=1)[:, :k]
        pick = np.take_along_axis(Eb, idx, axis=1); pick = np.where(np.take_along_axis(have, idx, axis=1), pick, np.nan)
        with np.errstate(all="ignore"):
            med[i] = np.nanmedian(pick, 1); q1[i] = np.nanpercentile(pick, 25, axis=1); q3[i] = np.nanpercentile(pick, 75, axis=1)
    for x in (med, q1, q3):
        x[:, ~enough] = np.nan
    return med, q1, q3


def to_waterline(rec: dict, D: np.ndarray, wl_idx: np.ndarray, dx: float = DX) -> np.ndarray:
    """Transect metres from MHW (nt, nb) -> metres seaward of the waterline at that time, along each street's profile
    (wl_idx: the profile index of the waterline, counted from the 10 m point, as in surf.forecast)."""
    return wl_idx * dx - (rec["a"][None, :] - D) / rec["c"][None, :]


_LIB: dict = {}                                    # one for each stretch of coast


def library():
    """The record for live forecasts (all passes), or None when it has not been built."""
    k = str(R.ROOT)
    if k not in _LIB and (R.ROOT / "surfrecord.npz").exists():
        _LIB[k] = load()
    return _LIB.get(k)


def write_web(name: str, out: dict) -> None:
    """web/data/<name>.json: this stretch's part is kept beside its record, the app's file is all parts joined, street after
    street in the order of breaks.json."""
    first = PATHS.cache / "replay" / f"web_{name}.json"; w = PATHS.web_data / f"{name}.json"; J = lambda o: json.dumps(o, separators=(",", ":"))
    if not first.exists() and R.ROOT != first.parent: first.write_text(w.read_text())            # the first stretch's, from before there were two
    (R.ROOT / f"web_{name}.json").write_text(J(out)); o = json.loads(first.read_text())
    for r, nm in (("ac", "Longport to Brigantine"),):
        p = PATHS.cache / f"replay_{r}" / f"web_{name}.json"
        if p.exists():
            q = json.loads(p.read_text()); o["b"] += q["b"]; m = q["meta"]
            o["meta"].setdefault("more", []).append(dict(name=nm, streets=len(q["b"]), passes=m.get("passes"), years=m.get("years"), test=m.get("test") or m.get("tests")))
            if "f" in o: o["f"] += q["f"]
    w.write_text(J(o))


def export_web(rec: dict, test_res: dict | None = None, log=print) -> dict:
    """web/data/surfrecord.json: per street the all-passes record (metres from the waterline at each pass, and from
    the street's MHW shoreline for the profile chart), its last passes, and the foam frequency along each street's
    transect for the map layer."""
    from pyproj import Transformer
    BR = json.load(open(R.STATIC / "surf_breaks.json")); PZ = np.load(R.STATIC / "surf_profiles.npy")
    E, WL, col, a, c, D = rec["E"], rec["WL"], rec["col"], rec["a"], rec["c"], rec["D"]
    days = rec["days"]; yrs = [int(days[0][:4]), int(days[-1][:4])]
    MHW = 0.55; st = []
    for n in range(len(col)):
        j = col[n]
        if j < 0:
            st.append(None); continue
        m = np.isfinite(PZ[n]) & (PZ[n] >= MHW); d10 = float(np.argmax(m) * DX) if m.any() else float(BR[n]["d10"])
        e = E[:, j]; okd = np.isfinite(e); seen = int(rec["IM"][:, j].sum())
        if okd.sum() < 5:
            st.append(dict(n=int(okd.sum()), m=seen)); continue
        ow = rec["OWL"][okd, j]                                    # that pass's own water's edge (else the survey's at its tide)
        rel = (e[okd] - np.where(np.isfinite(ow), ow, WL[okd, n])) / c[n]   # metres out from the water's edge at each pass
        xs = d10 - (a[n] - e[okd]) / c[n]                          # metres from the shoreline on the app's profile chart
        last = np.where(okd)[0][-8:]
        st.append(dict(n=int(okd.sum()), m=seen, med=int(round(np.median(rel))), q1=int(round(np.percentile(rel, 25))), q3=int(round(np.percentile(rel, 75))),
                       xm=int(round(np.median(xs))), x1=int(round(np.percentile(xs, 25))), x3=int(round(np.percentile(xs, 75))),
                       last=[[str(days[d]), int(round((E[d, j] - (rec["OWL"][d, j] if np.isfinite(rec["OWL"][d, j]) else WL[d, n])) / c[n])), round(float(rec["hs"][d]), 1)] for d in last]))
    # foam frequency along each transect, 0-590 m from MHW in 10 m steps, as percent of clear passes
    utm2ll = Transformer.from_crs(32618, 4326, always_xy=True); ii = np.where((D >= 0) & (D < 600))[0]
    fr = []
    for j, (bx, by, nx, ny) in enumerate(rec["tx"]):
        ni = rec["NI"][j, ii].reshape(-1, 2).sum(1); fq = rec["FQ"][j, ii].reshape(-1, 2).sum(1)
        if ni.max() < 20:
            continue
        pct = np.where(ni >= 20, np.round(100 * fq / np.maximum(ni, 1)), -1).astype(int)
        lo0, la0 = utm2ll.transform(bx, by); lo1, la1 = utm2ll.transform(bx + nx * 600, by + ny * 600)
        fr.append([round(lo0, 6), round(la0, 6), round(lo1, 6), round(la1, 6), pct.tolist()])
    out = dict(meta=dict(built=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), passes=len(days), first=str(days[0]), last=str(days[-1]), years=yrs,
                         k_like=K_LIKE, scale=SCALE, test=test_res,
                         method=("Every clear Sentinel-2 pass (10 m pixels, Earth Search) with waves breaking from the open sea at buoy 44091: "
                                 "the outer edge of the breaking foam along each street's line (the most seaward run of bright foam, read from "
                                 "the near-infrared), measured from that pass's own water's edge. 'Days like this' takes the "
                                 f"{K_LIKE} passes whose buoy height, period, direction and tide were closest to the forecast hour (one unit = "
                                 "2 ft, 2 s, 30 deg or 1.5 ft of tide). Foam drifts after breaking and the detector starts 30 m out, so a pure "
                                 "shorebreak leaves no edge. Contains modified Copernicus Sentinel data."),
                         freq_step_m=10), b=st, f=fr)
    write_web("surfrecord", out)
    log(f"surfrecord.json: {sum(1 for x in st if x and 'med' in x)} streets with a record, {len(fr)} foam-frequency lines, "
        f"{(PATHS.web_data / 'surfrecord.json').stat().st_size / 1e6:.2f} MB")
    return out


def score_pairs(rec: dict, log=print) -> None:
    """Adds the record's two forecasts to the scoreboard's break pairs (2026), trained on the passes before 2026 only:
    rec_usual (the street's median edge) and rec_like (days like this, from the same cycle's forecast at 44091)."""
    import pandas as pd
    bp = pd.read_csv(R.ROOT / "break_pairs.csv.gz", dtype={"day": str, "cycle": str})
    P = pd.read_csv(R.ROOT / "pairs.csv.gz", dtype={"cycle": str, "station": str})
    P = P[P["station"] == "44091"].copy(); P["vt"] = (pd.to_datetime(P["valid"], utc=True) - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta("1s")
    days = rec["days"]; lib = days < TEST_FROM; dmap = {d: i for i, d in enumerate(days)}
    col = rec["col"]; E = rec["E"]
    usual = np.array([np.nanmedian(E[lib, j]) if j >= 0 and np.isfinite(E[lib, j]).sum() >= 10 else np.nan for j in col])
    bp["rec_usual"] = usual[bp["brk"].to_numpy()]
    bp["rec_like"] = np.nan
    for (day, cyc), g in bp.groupby(["day", "cycle"]):
        d = dmap.get(day)
        if d is None:
            continue
        q = P[(P["cycle"] == cyc) & (np.abs(P["vt"] - rec["T"][d]) <= 7200)]
        if not len(q):
            continue
        q = q.iloc[(q["vt"] - rec["T"][d]).abs().argsort().iloc[0]]
        med, _, _ = like(rec, np.array([[q["ours_hs"], q["gfs_tp"], q["gfs_dir"]]]), rec["eta"][d][None, :], lib)
        bp.loc[g.index, "rec_like"] = med[0][g["brk"].to_numpy()]
    bp.to_csv(R.ROOT / "break_pairs.csv.gz", index=False)
    log(f"break pairs: record forecasts added to {int(bp['rec_like'].notna().sum())} of {len(bp)} rows")


if __name__ == "__main__":
    import sys
    lg = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
    rec = load() if "--reuse" in sys.argv else build(lg)
    t = test(rec, lg)["res"]
    export_web(rec, {k: v for k, v in t.items() if k in ("usual_mhw", f"an{K_LIKE}_mhw")}, lg)
    if "--pairs" in sys.argv:
        score_pairs(rec, lg)
