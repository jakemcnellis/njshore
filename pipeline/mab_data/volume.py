"""Whole NEXRAD Level 2 volumes for the 3-D storm view: every tilt, each sweep with its own time.

A volume is 14 to 25 sweeps in 5 to 7 minutes. The lowest one is repeated up to four times (SAILS), so near the ground there is a new
picture every 100 seconds; every sweep is kept as its own moment and the viewer carries the storm along between them.
What is kept of a gate: rain and snow from 5 dBZ in 1 dB steps, wind unfolded (radar.unfold) in 1 m/s steps, and, a degree wide and
averaged over three gates, correlation in steps of .01 and drop shape in half dB; the last three only where there is rain or snow.
Echoes that are neither (birds, dust, ground: low correlation and weak) are dropped. Range 230 km. Rows run clockwise from north, 720 or 360 of them as the radar scanned; columns are
250 m gates. Each array is one lossless grey WebP.

Lightning flashes seen by the GOES satellite in the same minutes come along (lightning.py).

Output: web/data/vol/index.json and <site>.bin with the newest volumes; the past storms (`python -m mab_data.volume past OUT`) are
built once. Temperature levels for hail come from the HRRR model's own analysis (heights of 0 and -20 C above sea level).
"""
import datetime as dt, gzip, json, re, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from . import nexrad as nx, radar as rd
from .net import get

UTC = dt.timezone.utc
NG = 920                                                     # gates kept: 2.1 + 230 km
MOMS = ("ref", "vel", "rho", "zdr")
SITES = {"KDIX": ("Fort Dix", 4), "KDOX": ("Dover", 2), "KOKX": ("Long Island", 2)}          # volumes kept of each
# past storms: key, name, when, note, radar, first and last volume, the storm's path ((time, lon, lat) twice) and how far to keep round it (km west, east, south, north)
PAST = [
    ("lbi21", "Barnegat Light tornado", "Jul 2021", "July 29, 2021, a little after 9 PM: a supercell crosses Ocean County. Its EF2 tornado ran from Waretown over Barnegat Bay into High Bar Harbor.", "KDIX", "202107300036", "202107300134",
     (("202107300043", -74.387, 39.794), ("202107300133", -73.977, 39.704)), (24, 52, 22, 40)),
    ("ida21", "Mullica Hill tornado", "Sep 2021", "September 1, 2021, a little after 6 PM: the EF3 tornado from what was left of Hurricane Ida, Mullica Hill to Wenonah.", "KDIX", "202109012150", "202109012251",
     (("202109012154", -75.406, 39.524), ("202109012246", -75.008, 39.974)), (24, 40, 20, 50)),
]
FADE = 9.0                                                   # km over which a cut-out storm fades at its edges


def merged(cuts):
    """The low tilts are scanned twice, once for rain and once for wind: the two become one sweep, timed at its middle."""
    out = []
    for c in cuts:
        if len(c["az"]) < (680 if c["sp"] == 1 else 340): continue                                   # cut short
        el = float(np.median(c["el"])); p = out[-1] if out else None
        if p and abs(p["el"] - el) < .25 and "vel" not in p["m"] and "vel" in c["m"] and p["sp"] == c["sp"]:
            p["m"]["vel"] = c["m"]["vel"]; p["c2"] = c; p["t1"] = c["t1"]; p["nyq"] = c["nyq"]; p["el"] = (p["el"] + el) / 2; continue
        out.append(dict(el=el, sp=c["sp"], t=c["t"], t1=c["t1"], nyq=c["nyq"], m=dict(c["m"]), c1=c, c2=c))
    return out


def thin_dual(k, a, wet):
    """Correlation or drop shape: mean of three gates and, where the radar steps half a degree, of two rows."""
    v = a.astype(np.float32); w = (wet & (a > 1)).astype(np.float32); v *= w
    if a.shape[0] == 720: v, w = v[::2] + v[1::2], w[::2] + w[1::2]
    q = lambda x: x + np.pad(x, ((0, 0), (1, 0)))[:, :-1] + np.pad(x, ((0, 0), (0, 1)))[:, 1:]
    v, n = q(v), q(w); m = v / np.maximum(n, 1); st, z = (3, 0) if k == "rho" else (8, 128)
    return np.where(w > 0, np.clip(np.rint((m - z) / st) * st + z, 2, 255), 0).astype(np.uint8)


def sweep(s, mask=None):
    """One sweep as coarse 8-bit arrays, weather only."""
    el, sp = s["el"], s["sp"]; na = 720 if sp == 1 else 360; o = {}
    top = 21000.0; far = NG if el < 4 else min(NG, int(top / np.sin(np.deg2rad(el)) / 250) + 8)
    g = lambda k: rd.recode(k, s["m"][k], nx.grid(s["c2"] if k == "vel" else s["c1"], k, far)) if k in s["m"] else None
    z = g("ref")
    if z is None: return None
    rho = g("rho"); wet = z >= 76
    if rho is not None: wet &= ~((rho > 1) & (rho < 164) & (z < 116))                                 # correlation under .75 and under 25 dBZ: not weather
    if mask is not None:                                                                              # a storm cut out of its surroundings: weaker toward the edge, gone outside
        f = mask(na, far, el, s["t"]); z = np.where(f < 1, np.clip(z - (1 - f) * 90, 0, 255), z).astype(np.uint8); wet &= z >= 76
    import cv2
    n = cv2.boxFilter(np.pad(wet.astype(np.float32), ((1, 1), (0, 0)), "wrap"), -1, (3, 3), normalize=False)[1:-1]; wet &= n > 2      # lone specks
    if not wet.any(): return dict(el=el, na=na, t=s["t"], t1=s["t1"], m={})
    o["ref"] = np.where(wet, rd.steps("ref", z), 0).astype(np.uint8)
    v = g("vel")
    if v is not None and s["nyq"]:
        v, _ = rd.unfold(v, el, s["nyq"]); near = cv2.dilate(np.pad(wet.astype(np.uint8), ((1, 1), (0, 0)), "wrap"), np.ones((3, 3), np.uint8))[1:-1] > 0
        o["vel"] = np.where(near & (v > 1), rd.steps("vel", v), 0).astype(np.uint8)
    for k in ("rho", "zdr"):
        a = g(k)
        if a is not None: o[k] = thin_dual(k, a, wet)
    return dict(el=el, na=na, t=s["t"], t1=s["t1"], nyq=s["nyq"], m=o)


def cutout(site, path, ext):
    """1 inside a box that moves with the storm, falling to 0 over FADE km at its edges."""
    P = lambda q: dt.datetime.strptime(q, "%Y%m%d%H%M").replace(tzinfo=UTC).timestamp(); (ta, xa, ya), (tb, xb, yb) = path; ta, tb = P(ta), P(tb); kx = 111.2 * np.cos(np.deg2rad(site[0]))

    def f(na, ng, el, t):
        q = (t - ta) / (tb - ta); cx, cy = (xa + (xb - xa) * q - site[1]) * kx, (ya + (yb - ya) * q - site[0]) * 111.2
        az = (np.arange(na) + .5) * 2 * np.pi / na; d = (2.125 + .25 * np.arange(ng)) * np.cos(np.deg2rad(el)); x, y = np.outer(np.sin(az), d) - cx, np.outer(np.cos(az), d) - cy
        e = np.minimum(np.minimum(x + ext[0], ext[1] - x), np.minimum(y + ext[2], ext[3] - y)); return np.clip(e / FADE, 0, 1).astype(np.float32)
    return f


def read(job):
    """A volume file -> its sweeps, packed. job: key, products, (path, extent) of a cut-out or None, largest number of repeats of the lowest tilt."""
    key, moms, cut, most = job
    try:
        raw = get(nx.BUCKET + key, 180).content; raw = gzip.decompress(raw) if key.endswith(".gz") else raw
        cuts, vol = nx.sweeps(raw, moms); S = merged(cuts); mask = cutout((vol["lat"], vol["lon"]), *cut) if cut else None; out = []
        low = [i for i, s in enumerate(S) if s["el"] < .7]
        if len(low) > most: drop = set(low) - set(low[int(round(q))] for q in np.linspace(0, len(low) - 1, most)); S = [s for i, s in enumerate(S) if i not in drop]
        for s in S:
            q = sweep(s, mask)
            if q is None: continue
            e = dict(el=round(q["el"], 2), na=q["na"], t=round((q["t"] + q["t1"]) / 2, 1))
            if q["m"]:
                w = np.flatnonzero(q["m"]["ref"].any(0)); g = int(min(q["m"]["ref"].shape[1], (w[-1] + 8) // 4 * 4)); e["g"] = g
                for k, a in q["m"].items():
                    if k in moms: e[k] = rd.webp(np.ascontiguousarray(a[:, :g]))
                if q.get("nyq"): e["nyq"] = round(q["nyq"], 1)
            out.append(e)
        return dict(key=key, t=round(S[0]["t"]), t1=round(S[-1]["t1"]), vcp=vol.get("vcp"), lat=vol["lat"], lon=vol["lon"], h=int(vol["h"]) + int(vol["feed"]), cuts=out)
    except Exception as e: return dict(key=key, err=repr(e)[:200])


def lay(V, b):
    """Volumes into one file; the index keeps offset and length."""
    out = []
    for v in V:
        C = []
        for c in v["cuts"]:
            d = {k: q for k, q in c.items() if k not in MOMS}
            for k in MOMS:
                if k in c: d[k] = [len(b), len(c[k])]; b += c[k]
            C.append(d)
        out.append(dict(t=v["t"], t1=v["t1"], vcp=v["vcp"], cuts=C))
    return out


# ------------------------------------------------------------------------------------------------ how high it freezes
def freezing(lat, lon, t, hours=(0,), log=print):
    """[(time, height of 0 C, height of -20 C)] in metres above sea level at one place, from the HRRR run that covers t (AWS archive)."""
    from .suite import by_idx, read as gread
    import eccodes as ec
    out = []; t = t.replace(minute=0, second=0, microsecond=0); ages = (1, 2, 3, 4, 7)
    for back in ages:
        run = t - dt.timedelta(hours=back); B = f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.wrfsfcf{{:02d}}.grib2"
        try:
            for h in hours:
                f = back + h
                if f > (48 if run.hour % 6 == 0 else 18): break
                b = by_idx(B.format(f), [r"HGT:0C isotherm", r"HGT:highest tropospheric freezing level", r"HGT:253 K level", r"HGT:263 K level"]); v = {}
                if not b: break
                p = 0
                while (p := b.find(b"GRIB", p)) >= 0:
                    n = int.from_bytes(b[p + 8:p + 16], "big"); m = ec.codes_new_from_message(b[p:p + n]); p += n
                    try: v[(ec.codes_get(m, "typeOfLevel"), ec.codes_get(m, "level"))] = float(ec.codes_grib_find_nearest(m, lat, lon)[0]["value"])
                    finally: ec.codes_release(m)
                out.append((t + dt.timedelta(hours=h), v))
            if out: break
        except Exception as e: log("freezing level", run, repr(e)[:120]); out = []
    R = []
    for q, v in out:
        k = {str(a): x for a, x in v.items()}; h0 = next((x for a, x in v.items() if "isothermZero" in a[0]), None) or next((x for a, x in v.items() if "reezing" in a[0]), None); c20 = next((x for a, x in v.items() if a[1] in (253, 25300)), None); c10 = next((x for a, x in v.items() if a[1] in (263, 26300)), None)
        if c20 is None and h0 is not None: c20 = c10 + (c10 - h0) if c10 else h0 + 3200          # no such level in this run: the usual lapse rate
        if h0 is not None: R.append([int(q.timestamp()), int(max(0, h0)), int(max(c20, h0 + 500))])
    return R


def struck(t0, t1, box, most=2500, log=print):
    """Lightning flashes seen by the GOES satellite (lightning.py) between two times; a day without any costs a few MB of small files."""
    from . import lightning
    try:
        F, n = lightning.flashes(t0, t1, box, log); log(f"lightning: {len(F)} flashes in {n} files, {t0:%d %H:%M} to {t1:%H:%M}Z"); return [f[:4] for f in F[-most:]]
    except Exception as e: log("lightning skipped", repr(e)[:160]); return None


def build(out, now=None, log=print, cap=6e6):
    """The newest volumes of the three radars. Rain everywhere makes big files: then older volumes go, the far radars first."""
    now = now or dt.datetime.now(UTC); out = Path(out); out.mkdir(parents=True, exist_ok=True); S, t0 = {}, time.time(); jobs = []
    for sid, (name, n) in SITES.items():
        v = nx.volumes(sid, now, 1.6)
        if len(v) > 1 and (now - v[-1][0]).total_seconds() < 330: v = v[:-1]                                # still being written
        for i, (t, k, _) in enumerate(v[-n:][::-1]): jobs.append((sid, i, (k, MOMS if sid == "KDIX" and i < 2 else ("ref", "vel", "rho")[:3 if i == 0 else 2] , None, 4 if sid == "KDIX" else 1)))
    with ProcessPoolExecutor(2) as ex: R = list(ex.map(read, [j[2] for j in jobs]))
    for (sid, i, _), r in zip(jobs, R):
        if r.get("err"): log(f"volume {sid} {r['key'][-22:]} unreadable: {r['err']}"); continue
        S.setdefault(sid, []).append((i, r))
    size = lambda r: sum(len(c[k]) for c in r["cuts"] for k in MOMS if k in c); tot = lambda: sum(size(r) for L in S.values() for _, r in L); n0 = tot()
    for sid, keep in (("KOKX", 1), ("KDOX", 1), ("KDIX", 3), ("KOKX", 0), ("KDIX", 2), ("KDOX", 0), ("KDIX", 1)):
        while sid in S and tot() > cap and len(S[sid]) > keep: S[sid].sort(key=lambda q: q[0]); S[sid].pop()
    for sid, L in S.items():
        if tot() > cap:
            for _, r in L:
                for c in r["cuts"]: c.pop("zdr", None)
    ix = dict(built=int(now.timestamp()), ng=NG, r0=2125, dr=250, codes=rd.CODES, sites={}); bins = {}
    for sid, L in S.items():
        L = [r for _, r in sorted(L, key=lambda q: -q[0])]
        if not L: continue
        b = bytearray(); V = lay(L, b); g = L[-1]; bins[sid] = b
        try: fz = freezing(g["lat"], g["lon"], dt.datetime.fromtimestamp(L[-1]["t"], UTC), range(0, 14, 3), log)
        except Exception as e: fz = []; log("freezing level skipped", repr(e)[:120])
        ix["sites"][sid] = dict(name=SITES[sid][0], lat=round(g["lat"], 5), lon=round(g["lon"], 5), h=g["h"], file=f"{sid}.bin", env=fz, vols=V)
        log(f"volume {sid}: {len(V)} from {dt.datetime.fromtimestamp(V[0]['t'], UTC):%d %H:%M}Z to {dt.datetime.fromtimestamp(V[-1]['t1'], UTC):%H:%M}Z, {len(V[-1]['cuts'])} sweeps in the newest, {len(b) / 1e6:.1f} MB" + (f", freezing at {fz[0][1]} m" if fz else ""))
    if not ix["sites"]: raise RuntimeError("no radar volume could be read")
    T0 = min(v["vols"][0]["t"] for v in ix["sites"].values()); fl = struck(dt.datetime.fromtimestamp(T0 - 300, UTC), now, (-77.2, 37.9, -71.8, 42.1), log=log)
    if fl is not None: ix["fl"] = fl
    for f in out.glob("*.bin"): f.unlink()
    for s, b in bins.items(): (out / f"{s}.bin").write_bytes(bytes(b))
    (out / "index.json").write_text(json.dumps(ix, separators=(",", ":"))); log(f"volumes: {sum(map(len, bins.values())) / 1e6:.1f} MB (of {n0 / 1e6:.1f}), {time.time() - t0:.0f} s"); return ix


def storm_flashes(path, ext, g, t0, t1, log=print):
    """Flashes inside the moving cut-out of a past storm."""
    P = lambda q: dt.datetime.strptime(q, "%Y%m%d%H%M").replace(tzinfo=UTC).timestamp(); (ta, xa, ya), (tb, xb, yb) = path; ta, tb = P(ta), P(tb); k = 111.2 * np.cos(np.deg2rad(g["lat"])); m = .8
    F = struck(t0 - dt.timedelta(minutes=5), t1, (min(xa, xb) - m, min(ya, yb) - m, max(xa, xb) + m, max(ya, yb) + m), 5000, log) or []; out = []
    for f in F:
        q = (f[0] - ta) / (tb - ta); x, y = (f[1] - xa - (xb - xa) * q) * k, (f[2] - ya - (yb - ya) * q) * 111.2
        if -ext[0] < x < ext[1] and -ext[2] < y < ext[3]: out.append(f)
    log(f"  {len(out)} of them in the storm"); return out


def past(out, log=print, only=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); f = out / "index.json"; ix = json.loads(f.read_text()) if f.exists() else dict(ng=NG, r0=2125, dr=250, codes=rd.CODES, storms={})
    for key, name, when, note, sid, a, b, path, ext in PAST:
        if only and key not in only: continue
        P = lambda s: dt.datetime.strptime(s, "%Y%m%d%H%M").replace(tzinfo=UTC); t0, t1 = P(a), P(b); K = [k for t, k, _ in nx.volumes(sid, t1, (t1 - t0).total_seconds() / 3600)]
        with ProcessPoolExecutor(2) as ex: R = list(ex.map(read, [(k, MOMS, (path, ext), 3) for k in K]))
        bad = [r for r in R if r.get("err")]; R = [r for r in R if not r.get("err")]
        if bad: log(key, "unreadable:", bad[0])
        g = R[-1]; q = bytearray(); V = lay(R, q); (out / f"{key}.bin").write_bytes(bytes(q)); T = [dt.datetime.fromtimestamp(v["t"], UTC) for v in V]
        fz = freezing(g["lat"], g["lon"], T[len(T) // 2], (0,), log); fl = storm_flashes(path, ext, g, T[0], dt.datetime.fromtimestamp(V[-1]["t1"], UTC), log)
        ix["storms"][key] = dict(name=name, when=when, note=note, path=[list(path[0])[1:], list(path[1])[1:]], fl=fl, sites={sid: dict(name=SITES[sid][0], lat=round(g["lat"], 5), lon=round(g["lon"], 5), h=g["h"], file=f"{key}.bin", env=fz, vols=V)})
        log(f"past storm {key}: {len(V)} volumes {T[0]:%Y-%m-%d %H:%M} to {T[-1]:%H:%M}Z, {len(q) / 1e6:.2f} MB, {sum(len(v['cuts']) for v in V)} sweeps, 0 C at {fz}")
    f.write_text(json.dumps(ix, separators=(",", ":"))); return ix


if __name__ == "__main__":
    if sys.argv[1] == "past": past(sys.argv[2], only=sys.argv[3:] or None)
    else: build(sys.argv[1], dt.datetime.strptime(sys.argv[2], "%Y%m%d%H%M").replace(tzinfo=UTC) if len(sys.argv) > 2 else None)
