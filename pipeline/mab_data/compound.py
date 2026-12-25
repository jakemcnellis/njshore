"""Street flooding from tide and rain together, as chances: 146 possible storms run over every street block (experimental).

A storm here is one rain forecast member of rain.py (hour by hour at nine places, so with its own heaviest hour) paired with one water-level
member of levels.py (its own ocean source, wind and waves), one capacity of the storm drains and the same wet ground. For each block and
each quarter of an hour:

  standing rain S     grows by the rain times how much runs off now, and leaves through the drains:  dS/dt = w R - C f
  the drains          carry C inches an hour (0.5 to 2, drawn per storm: nobody has published how well ours work) while the bay is low.
                      f falls with the square root of the drop left between the water in the street and the bay, from 60 cm down, and is
                      zero once the bay stands over the grate. A block without a tidal outlet nearby keeps f = 1 until the bay reaches it.
  drains to the sea   beach blocks let out through pipes across the beach (Atlantic City's own drain map; the state's list elsewhere). They follow
                      the ocean gauge, SEA_UP higher for the waves that pile up over the pipe's mouth, and carry SEA_SHARE of C (sand over the outlets)
  depth from rain     what the lidar ponds (ponds.py) hold for S inches that cannot leave
  depth from the bay  the flood map's level for that block (floodmap.py)
  depth               the greater of the two

The start is 36 h back, on measured rain and readings. Out: the chance of 6 inches or more in each hour, at any time, the chance of a foot,
the middle and the band of the highest water, what causes it, the hour, and for the map the middle standing rain of every block and pond tile.

What it was held against: on the 177 days with half an inch of rain or more since October 2024, seven rain gauges on our shore told the nine
days with officially reported flash floods by the heaviest hour (0.95 on a scale where 0.5 is chance and 1 perfect), much better than by the
day's total (0.78). Replayed on 120 past days this street model did no better at that than the heaviest hour alone (0.87 against 0.92 on
the 98 days with a quarter inch in an hour), and its days with the most blocks under bay water were the known coastal floods. The ponds do NOT single out the reported spots: read a green block as "this is where water would stand", not as a record.
"""
from __future__ import annotations

import ctypes, json, subprocess, time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PATHS

HERE = Path(__file__).parent
NG, SEAM = 12, 39.4532                                                     # gauges (surge.py NODES); the latitude where the two street grids meet
ACG = [(8, -74.4236, 39.3778), (9, -74.4569, 39.3536), (10, -74.5131, 39.3375), (11, -74.5, 39.4231)]
SEA, SEA_UP, SEA_SHARE = 7, 40., .5                                         # the ocean gauge in NODES; cm; nobody measures either of the last two: set by hand 2026-12-24, one video to check them
CAPS, CAPW = (.5, 1.0, 1.5, 2.0), (.2, .4, .25, .15)                       # what the drains carry, inches an hour, and how likely we hold it


def lib():
    so, src = PATHS.cache / "compound.so", HERE / "compound.c"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime: subprocess.run(["gcc", "-O3", "-march=x86-64-v3", "-fopenmp", "-shared", "-fPIC", "-w", "-o", str(so), str(src), "-lm"], check=True)
    return ctypes.CDLL(str(so))


def gauge_weights(lon, lat, river):
    """Which gauges speak for a spot (stW in storm.js): linear along the bay, Little Egg Inlet for the south-west, the inlet's own tide near
    Barnegat Light; south of SEAM the four gauges around Atlantic City, the nearest most (distance to the fourth power)."""
    lon, lat, river = (np.asarray(x) for x in (lon, lat, river)); W = np.zeros((len(lon), NG), np.float32); N = [(39.5089, 0), (39.6542, 1), (39.77, 2), (39.9461, 4), (40.0406, 5)]; k = np.clip(np.searchsorted([n[0] for n in N[1:]], lat, "left"), 0, 3)
    a, b = np.array([n[0] for n in N])[k], np.array([n[0] for n in N])[k + 1]; t = np.clip((lat - a) / (b - a), 0, 1); r = np.arange(len(lon)); g = np.array([n[1] for n in N]); W[r, g[k]] += 1 - t; W[r, g[k + 1]] += t
    w = np.clip((-74.25 - lon) / .04, 0, 1) * np.clip((39.665 - lat) / .02, 0, 1); W *= (1 - w)[:, None]; W[:, 0] += w; w = np.exp(-(((lon + 74.1106) * 85.5) ** 2 + ((lat - 39.7608) * 111) ** 2) / 6.25); w[w <= .01] = 0; W *= (1 - w)[:, None]; W[:, 3] += w; W[river > 0] = 0; W[river > 0, 6] = 1; a = np.flatnonzero((lat < SEAM) & (river == 0))
    if len(a):
        q = np.stack([1 / (((lon[a] - x) * 86.1) ** 2 + ((lat[a] - y) * 111) ** 2 + .25) ** 2 for _, x, y in ACG], 1); q[q < .02 * q.sum(1, keepdims=True)] = 0; W[a] = 0; W[np.ix_(a, [g[0] for g in ACG])] = q / q.sum(1, keepdims=True)
    return W


def rain_places(lon, lat):
    """The two nearest of rain.AT for each spot and their shares."""
    from .rain import LAT, LON
    d = np.hypot((np.asarray(lon)[:, None] - LON) * 85.4, (np.asarray(lat)[:, None] - LAT) * 111); i = np.argsort(d, 1)[:, :2]; q = 1 / np.maximum(np.take_along_axis(d, i, 1), .5); return i.astype(np.int32), (q / q.sum(1, keepdims=True)).astype(np.float32)


def static():
    """Blocks in the order of streets.json, ponds in the order of ponds.json."""
    s, p = (json.loads((PATHS.web_data / "storm" / f).read_text()) for f in ("streets.json", "ponds.json")); q = np.cumsum(np.array(s["p"]).reshape(-1, 2), 0) / 1e5; k = np.array(s["k"]); e = np.cumsum(k); m = e - k + k // 2; even = (k % 2 == 0) | (k <= 1); c = np.where(even[:, None], (q[m] + q[np.maximum(m - 1, e - k)]) / 2, q[m])
    l0 = np.array(s["a"], float); lv = np.stack([l0, l0 + np.array(s["b"]), l0 + np.array(s["c"])], 1); pd_ = np.stack([np.array(p[x], float) for x in "abc"], 1); T = list(p["tiles"].items()); n = 32768; xy = np.array([list(map(int, t[0].split("/")[:2])) for t in T]); sea = np.zeros(len(l0), bool); sea[p.get("s", [])] = True; tl = np.stack([(xy[:, 0] + .5) / n * 360 - 180, np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (xy[:, 1] + .5) / n))))], 1)
    return dict(c=c, river=np.array(s["r"]), lv=lv, pd=pd_, o=np.array(p["o"], float), town=np.array(s["t"]), towns=s["towns"], sea=sea, tsea=np.array([t[0].endswith("/s") for t in T]), tkeys=[t[0] for t in T], tc=tl, to=np.array([t[1][2] for t in T], float))


def run(c, river, lv, pd_, o, lev, rain, cap, wet, w, now, sub=4, sea=None):
    """The C engine. lev: (storms, hours, 12 gauges) cm NAVD88; rain: (storms, hours, 9 places) inches in the hour that begins there."""
    nb, (ns, nt, ng) = len(c), lev.shape; nh = nt - now; f4 = lambda a: np.ascontiguousarray(a, np.float32); P = lambda a, t=ctypes.c_float: a.ctypes.data_as(ctypes.POINTER(t)); ri, rw = rain_places(c[:, 0], c[:, 1]); sea = np.zeros(nb, bool) if sea is None else sea; Wb = gauge_weights(c[:, 0], c[:, 1], river); Wo = Wb.copy(); Wo[sea] = 0; Wo[sea, SEA] = 1; A = [f4(x) for x in (Wb, lev, rw, rain, lv, pd_, np.where(sea, o - SEA_UP, o), cap, wet, w, np.where(sea, SEA_SHARE, 1.), Wo)]; ri = np.ascontiguousarray(ri)
    ch, sm, dm = (np.zeros((nb, nh), np.uint8) for _ in range(3)); out, cnt = np.zeros((nb, 10), np.float32), np.zeros((ns, nt), np.int32); u8 = ctypes.c_ubyte; Wg, L, rw, r, lv, pd_, o, cap, wet, w, sh, Wo = A
    lib().compound(nb, ns, nt, now, sub, ng, P(Wg), P(Wo), P(L), r.shape[2], P(ri, ctypes.c_int), P(rw), P(r), P(lv), P(pd_), P(o), P(cap), P(wet), P(w), P(sh), P(ch, u8), P(sm, u8), P(dm, u8), P(out), P(cnt, ctypes.c_int)); return ch, sm, dm, out, cnt


def ground(day, log=print):
    """How much of the rain runs off now, against an ordinary day: from the rain of the last ten days, 10 % less after a dry spell to 10 % more on soaked ground."""
    d = np.nan_to_num(np.nanmean(day[:, 1:8], 1)) / 25.4; api = float((d * .9 ** np.arange(1, len(d) + 1)).sum()); w = 1 + .1 * float(np.clip((api - 1.0) / 1.5, -1, 1)); log(f"ground: {d.sum():.1f} in in {len(d)} days, index {api:.2f}, runoff x {w:.2f}"); return w, float(d.sum()), api


def build(t, now_i, lev, rain, w, day, hours=84, log=print, seed=11):
    """t: hour marks (epoch s); lev, rain: members on them; w: weights. Writes data/mix.json and mix.bin."""
    t0 = time.time(); B = static(); ns = len(lev); rng = np.random.default_rng(seed); order = np.argsort(rng.random(ns)); cap = np.empty(ns); q = (np.arange(ns) + .5) / ns; cap[order] = np.array(CAPS)[np.searchsorted(np.cumsum(CAPW), q, "right").clip(0, 3)]; wf, rain10, api = ground(day, log); wet = np.full(ns, wf); n = min(len(t), now_i + hours + 1); lev, rain = lev[:, :n], rain[:, :n]
    ch, sm, dm, out, cnt = run(B["c"], B["river"], B["lv"], B["pd"], B["o"], lev, rain, cap, wet, w, now_i, sea=B["sea"]); nt = len(B["tc"]); _, tsm, _, _, _ = run(B["tc"], np.zeros(nt), np.full((nt, 3), 9999.), np.zeros((nt, 3)), B["to"], lev, rain, cap, wet, w, now_i, sea=B["tsea"])
    any6, any12 = out[:, 0], out[:, 1]; f = cnt[:, now_i:].astype(float); qt = lambda p: [int(round(_wq(f[:, k], w, p))) for k in range(f.shape[1])]; mx = f.max(1); hd = dict(built=int(time.time()), t0=int(t[now_i]), hours=ch.shape[1], storms=ns, blocks=len(ch), wet=round(wf, 2), rain10=round(rain10, 1), caps=list(CAPS), capw=list(CAPW))
    hd["count"] = dict(mid=qt(.5), lo=qt(.1), hi=qt(.9), most=[int(round(_wq(mx, w, p))) for p in (.1, .5, .9)]); byt = {}
    for i, nm in enumerate(B["towns"]):
        k = B["town"] == i
        if (any6[k] >= .1).any(): byt[nm] = [int((any6[k] >= .5).sum()), int((any6[k] >= .1).sum()), int(k.sum())]
    hd["towns"] = byt; cause = np.argmax(out[:, 2:6], 1) + 1; cause[any6 < .02] = 0; worst = np.where(out[:, 6] < 0, 255, np.clip(np.rint(out[:, 6]), 0, 254)); u = lambda a: np.clip(np.rint(a), 0, 255).astype(np.uint8)
    parts = dict(any6=u(any6 * 100), any12=u(any12 * 100), cause=u(cause), worst=u(worst), lo=u(out[:, 9]), mid=u(out[:, 7]), hi=u(out[:, 8]), ch=ch, sm=sm, dm=dm, tsm=tsm); blob, ix = bytearray(), {}
    for k, a in parts.items(): ix[k] = [len(blob), list(a.shape)]; blob += a.tobytes()
    hd["ix"] = ix; hd["tiles"] = B["tkeys"]; d = PATHS.web_data; (d / "mix.bin").write_bytes(bytes(blob)); (d / "mix.json").write_text(json.dumps(hd, separators=(",", ":")))
    log(f"streets: {ns} storms over {len(ch)} blocks in {time.time() - t0:.0f} s; blocks with 6 in or more at the worst hour {hd['count']['most']} (low, middle, high); chance 50 % or more on {int((any6 >= .5).sum())}, 10 % or more on {int((any6 >= .1).sum())}; causes", dict(zip(("bay", "rain on shut drains", "both", "rain faster than drains"), np.bincount(cause[any6 >= .1], minlength=5)[1:].tolist())), f"{len(blob) / 1e6:.1f} MB raw"); return hd, parts


def _wq(x, w, p):
    i = np.argsort(x); c = np.cumsum(np.asarray(w)[i]); return x[i][min(len(x) - 1, int(np.searchsorted(c, p * c[-1])))]
