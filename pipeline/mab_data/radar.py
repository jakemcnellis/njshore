"""Radar for the app: NEXRAD Level 2 loops from three sites, and NOAA's national mosaic (MRMS) cut to the region.

Level 2 (nexrad.py): every volume of the last two hours from Fort Dix (KDIX), Dover (KDOX) and Upton (KOKX), 0.5 degree sweep:
reflectivity, velocity, correlation and differential reflectivity at the radar's own 0.5 degree x 250 m, in steps of 1 dB, 1 m/s and .01.
The higher tilts come with the whole volumes (volume.py). Velocity beyond the radar's limit wraps round; it is unfolded here with a wind fit per range ring (`unfold`).
MRMS: the quality-controlled base-reflectivity mosaic (1 km, every 6 min) and the rain totals it adds up.
Both are NOAA open data (public domain). Written to web/data/nx/: index.json and one .bin of lossless grey WebP frames per
site and product; index.json holds each frame's time, offset and length.
"""
import datetime as dt, gzip, io, json, re, struct, sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
from PIL import Image
from . import nexrad as nx
from .net import get

UTC = dt.timezone.utc
SITES = {"KDIX": "Fort Dix", "KDOX": "Dover", "KOKX": "Upton"}
MRMS = "https://noaa-mrms-pds.s3.amazonaws.com/"
BOX = (-79.5, 34.5, -68.5, 43.0)                              # west, south, east, north of the mosaic
GATES = {"ref": 1832, "vel": 1192, "rho": 1192, "zdr": 1192}
# how a stored code c becomes a value: (c - offset) / scale; code 0 = nothing measured, 1 = range folded
CODES = {"ref": (2.0, 66.0), "vel": (2.0, 129.0), "rho": (300.0, -60.5), "zdr": (16.0, 128.0)}


def webp(a):
    q = io.BytesIO(); Image.fromarray(a, "L").save(q, "WEBP", lossless=True, quality=60, method=3, exact=True); return q.getvalue()


def recode(name, m, a):
    """Any packing the radar used -> the 8-bit code of CODES."""
    sc, of = CODES[name]
    if a.dtype == np.uint8 and abs(m["sc"] - sc) < 1e-3 and abs(m["of"] - of) < 1e-2: return a
    v = (a.astype(np.float32) - m["of"]) / m["sc"]; c = np.clip(np.rint(v * sc + of), 2, 255).astype(np.uint8); c[a < 2] = a[a < 2]
    if name == "zdr": c = np.where(c > 1, np.clip(((c.astype(int) - 126) // 4) * 4 + 128, 2, 252), c).astype(np.uint8)      # quarter-dB steps: finer is noise
    return c


def steps(k, a):
    """Coarser steps, finer than what the radar itself can tell apart (1 dB, 1 m/s, .01): the files shrink by a quarter."""
    c = a.astype(np.int16)
    if k == "ref": c = (c - 66 + 1) // 2 * 2 + 66
    elif k == "vel": c = (c - 129 + 1) // 2 * 2 + 129
    elif k == "rho": c = (c + 1) // 3 * 3
    else: return a
    return np.where(a > 1, np.clip(c, 2, 255), a).astype(np.uint8)


def _wind(z, w, az, el, vn, u0, v0, span, step):
    """The wind (u, v) that best explains folded velocities of one range ring. z = exp(i pi v / vn) summed per azimuth, w = weight."""
    g = np.arange(-span, span + .1, step); U, V = np.meshgrid(u0 + g, v0 + g); U, V = U.ravel(), V.ravel()
    p = np.pi / vn * np.cos(el) * (np.outer(U, np.sin(az)) + np.outer(V, np.cos(az)))
    s = (np.cos(p) @ z.real + np.sin(p) @ z.imag) / max(w.sum(), 1e-6); k = int(s.argmax()); return U[k], V[k], float(s[k])


def unfold(code, el, vn, dr=250.0, r0=2125.0):
    """Unfold a velocity sweep. The radar only knows speeds up to +/- vn; stronger wind comes back with the wrong sign.
    A uniform wind is fitted to each 5 km ring (folding does not disturb the fit), smoothed along range, and every gate is
    moved by whole multiples of 2 vn to the value nearest that wind; regions that still meet their neighbours with a jump of
    about 2 vn are then joined up (`join`). Returns new codes (0.5 m/s steps, +/- 63 m/s) and the share of gates moved."""
    na, ng = code.shape; ok = code >= 2; v = (code.astype(np.float32) - 129) / 2
    if not vn or ok.mean() < .002: return code, 0.0
    az = (np.arange(na) + .5) * 2 * np.pi / na; e = np.deg2rad(el); step = max(1, na // 180); azc = az.reshape(-1, step).mean(1)
    ring = 20; nr = ng // ring; ph = np.where(ok, np.exp(1j * np.pi * v / vn), 0)
    Z = ph[:, :nr * ring].reshape(na // step, step, nr, ring).sum((1, 3)); W = ok[:, :nr * ring].reshape(na // step, step, nr, ring).sum((1, 3)).astype(np.float32)
    # each azimuth counts once however many gates it has: a dense sector must not decide alone
    q = np.where(W > 3, Z / np.maximum(W, 1), 0); w = (W > 3).astype(np.float32); fit = np.full((nr, 2), np.nan); u = vv = 0.0; have = False
    for i in range(nr):
        if w[:, i].sum() < 45 * 4 / 4: continue                       # under a quarter of the circle
        if have: a = _wind(q[:, i], w[:, i], azc, e, vn, u, vv, 9, 1.5)
        if not have or a[2] < .55:
            a = _wind(q[:, i], w[:, i], azc, e, vn, 0, 0, 48, 3); a = _wind(q[:, i], w[:, i], azc, e, vn, a[0], a[1], 3, 1)
        if a[2] > .5: fit[i] = u, vv = a[:2]; have = True
    good = np.isfinite(fit[:, 0])
    if not good.any(): return code, 0.0
    x = np.arange(nr); f = np.stack([np.interp(x, x[good], fit[good, k]) for k in (0, 1)], 1); k = np.ones(5) / 5
    f = np.stack([np.convolve(np.pad(f[:, j], 2, "edge"), k, "valid") for j in (0, 1)], 1)
    fr = np.stack([np.interp((np.arange(ng) + .5) / ring - .5, x, f[:, j]) for j in (0, 1)], 1)
    ref = np.cos(e) * (np.outer(np.sin(az), fr[:, 0]) + np.outer(np.cos(az), fr[:, 1])); n = np.rint((ref - v) / (2 * vn)); o = v + 2 * vn * n
    o = join(o, ok, vn)
    import cv2                                                             # last, lone gates: compare with the mean of a 9 x 9 window
    a = np.where(ok, np.clip(o * 2 + 129, 2, 255), 0).astype(np.float32); m = ok.astype(np.float32)
    s, c = cv2.blur(np.pad(a, ((4, 4), (0, 0)), "wrap"), (9, 9))[4:-4], cv2.blur(np.pad(m, ((4, 4), (0, 0)), "wrap"), (9, 9))[4:-4]
    near = np.where(c > .25, (s / np.maximum(c, .01) - 129) / 2, o); d = np.rint((near - o) / (2 * vn)); d[np.abs(near - o) < 1.35 * vn] = 0; o += 2 * vn * d
    out = np.where(ok, np.clip(np.rint(o * 2 + 129), 2, 255), code).astype(np.uint8); return out, float((np.abs(o - v)[ok] > .5).mean())


def join(o, ok, vn):
    """Region joining: gates that agree with their neighbours form regions; where two regions meet with a jump of about 2 vn, the
    smaller one is moved by it. Longest borders first. The largest region keeps the wind fit's answer."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    na, ng = o.shape; ix = np.arange(na * ng).reshape(na, ng); f = o.ravel(); P = []
    for a, b, k in ((ix, np.roll(ix, -1, 0), ok & np.roll(ok, -1, 0)), (ix[:, :-1], ix[:, 1:], ok[:, :-1] & ok[:, 1:]), (ix[:, :-2], ix[:, 2:], ok[:, :-2] & ok[:, 2:])): P.append(np.stack([a[k], b[k]]))
    a, b = np.concatenate(P, 1); d = f[b] - f[a]; same = np.abs(d) < .8 * vn
    n, lab = connected_components(coo_matrix((np.ones(same.sum(), np.int8), (a[same], b[same])), shape=(na * ng, na * ng)), directed=False)
    size = np.bincount(lab, weights=ok.ravel()); jump = np.abs(d) > 1.1 * vn; la, lb = lab[a[jump]], lab[b[jump]]; dj = d[jump]; keep = (la != lb) & (size[la] > 25) & (size[lb] > 25)
    if not keep.any(): return o
    la, lb, dj = la[keep], lb[keep], dj[keep]; sw = la > lb; la[sw], lb[sw] = lb[sw], la[sw].copy(); dj[sw] *= -1
    key, inv = np.unique(la.astype(np.int64) * n + lb, return_inverse=True); cnt = np.bincount(inv); mean = np.bincount(inv, weights=dj) / cnt
    par, off, sz = {}, {}, {}

    def root(x):
        s_ = 0.0
        while par.get(x, x) != x: s_ += off[x]; x = par[x]
        return x, s_
    for q in np.argsort(-cnt):
        if cnt[q] < 6: break
        x, y = divmod(int(key[q]), n); (rx, sx), (ry, sy) = root(x), root(y)
        if rx == ry: continue
        j = np.rint((mean[q] + sy - sx) / (2 * vn)) * 2 * vn                                    # how far y sits from x now
        zx, zy = sz.get(rx, size[rx]), sz.get(ry, size[ry])
        if zx >= zy: par[ry], off[ry], sz[rx] = rx, -j, zx + zy
        else: par[rx], off[rx], sz[ry] = ry, j, zx + zy
    mv = np.zeros(n, np.float32)
    for x in par: mv[x] = root(x)[1]
    return o + mv[lab].reshape(na, ng) * ok


def low(url, moments, tries=((0, 3_000_000), (3_000_000, 7_000_000), (7_000_000, 14_000_000))):
    """The first sweeps of a volume: only the head of the file is downloaded, more only if the lowest pair is not complete."""
    raw = b""
    if url.endswith(".gz"): tries = ()                                 # older files are gzipped whole: no reading in parts
    if not tries: cuts, vol = nx.sweeps(gzip.decompress(get(nx.BUCKET + url, 120).content), moments, first_cuts=3); return [c for c in cuts if len(c["az"]) >= (700 if c["sp"] == 1 else 350)], vol
    for a, b in tries:
        r = get(nx.BUCKET + url, 60, headers={"Range": f"bytes={a}-{b - 1}"})
        if r is None: break
        raw += r.content; cuts, vol = nx.sweeps(raw, moments, first_cuts=3)
        full = [c for c in cuts if len(c["az"]) >= (700 if c["sp"] == 1 else 350)]
        if any("ref" in c["m"] for c in full) and any("vel" in c["m"] for c in full) or len(r.content) < b - a: return full, vol
    return full, vol


def pick(cuts, name):
    """The lowest complete sweep that holds this product; reflectivity from the long-range cut."""
    c = [q for q in cuts if name in q["m"]]
    if not c: return None
    e0 = min(np.median(q["el"]) for q in c); c = [q for q in c if np.median(q["el"]) < e0 + .25]
    return max(c, key=lambda q: max(len(d) for _, d in q["m"][name]["rows"])) if name == "ref" else c[0]


def encode(cut, name):
    m = cut["m"][name]; a = recode(name, m, nx.grid(cut, name, GATES[name] if name != "ref" else None))
    if a.shape[0] == 360: a = np.repeat(a, 2, 0)
    if a.shape[1] < GATES[name]: a = np.pad(a, ((0, 0), (0, GATES[name] - a.shape[1])))
    a = a[:, :GATES[name]]; moved = 0
    if name == "vel" and cut["nyq"]: a, moved = unfold(a, float(np.median(cut["el"])), cut["nyq"])
    used = np.flatnonzero(a.any(0)); a = a[:, :max(200, int(used[-1]) + 9 if len(used) else 200)]
    return webp(steps(name, a)), a.shape[1], moved


def frame(job):
    """One volume -> its lowest sweeps, encoded."""
    t, key, moments = job
    try:
        cuts, vol = low(key, moments); out = {}
        for n in moments:
            c = pick(cuts, n)
            if c: b, g, mv = encode(c, n); out[n] = dict(b=b, g=g, t=int(c["t"]), el=round(float(np.median(c["el"])), 2), **({"nyq": round(c["nyq"], 1), "moved": round(mv, 3)} if n == "vel" else {}))
        return dict(t=t.timestamp(), vol=vol, m=out)
    except Exception as e: return dict(t=t.timestamp(), err=repr(e)[:160])


def volume(job):
    """Every tilt of one volume: reflectivity and velocity, one sweep per elevation."""
    t, key = job; raw = get(nx.BUCKET + key, 120).content; cuts, vol = nx.sweeps(gzip.decompress(raw) if key.endswith(".gz") else raw, ("ref", "vel")); out = []; full = [c for c in cuts if len(c["az"]) >= (700 if c["sp"] == 1 else 350)]
    for e in sorted({round(float(np.median(c["el"])) * 5) / 5 for c in full}):
        L = [c for c in full if abs(np.median(c["el"]) - e) < .13]; d = dict(el=round(float(np.median(L[0]["el"])), 2), t=int(L[0]["t"]))
        for n in ("ref", "vel"):
            c = [q for q in L if n in q["m"]]
            if c:
                c = max(c, key=lambda q: max(len(z) for _, z in q["m"][n]["rows"])); b, g, _ = encode(c, n); d[n] = dict(b=b, g=g)
        out.append(d)
    return dict(t=t.timestamp(), vcp=vol.get("vcp"), cuts=out)


def site(sid, ex, now, hours, log, most=22, dual=6):
    """The loop of one radar. Reflectivity and velocity in every frame; the two dual-polarisation products in the newest `dual`."""
    v = nx.volumes(sid, now, hours)
    if not v: log(f"radar {sid}: no volumes in the last {hours} h"); return None
    gap = max(1, -(-len(v) // most)); keep = v[::-1][::gap][::-1]
    R = list(ex.map(frame, [(t, k, tuple(GATES) if len(keep) - i <= dual else ("ref", "vel")) for i, (t, k, _) in enumerate(keep)]))
    bad = [r for r in R if r.get("err")]; R = [r for r in R if r.get("m")]
    if not R: raise RuntimeError(f"{sid}: {bad[0]['err'] if bad else 'empty'}")
    g = R[-1]["vol"]; F = [dict(t=int(r["m"].get("ref", next(iter(r["m"].values())))["t"]), vcp=r["vol"].get("vcp"), m=r["m"]) for r in R]; n = sum(len(d["b"]) for f in F for d in f["m"].values())
    log(f"radar {sid}: {len(F)} sweeps {dt.datetime.fromtimestamp(F[0]['t'], UTC):%d %H:%M}-{dt.datetime.fromtimestamp(F[-1]['t'], UTC):%H:%MZ}, VCP {g.get('vcp')}, {n / 1e6:.1f} MB" + (f", {len(bad)} unreadable" if bad else ""))
    return dict(name=SITES[sid], lat=round(g["lat"], 5), lon=round(g["lon"], 5), h=int(g["h"]) + int(g["feed"]), r0=2125, dr=250, frames=F, vol=None)      # the higher beams come with the whole volumes (volume.py)


def coarse(m, name):
    """An older frame of the loop at half the detail (1 degree x 500 m, 2 dB, 2 m/s): about a sixth of the bytes, and in a moving loop nobody can tell."""
    a = np.array(Image.open(io.BytesIO(m["b"])).convert("L")); a = a[:, :a.shape[1] // 2 * 2]; h, w = a.shape
    q = a.reshape(h // 2, 2, w // 2, 2).astype(np.float32); ok = q > (70 if name == "ref" else 1); n = ok.sum((1, 3)); v = np.where(ok, q, 0).sum((1, 3)) / np.maximum(n, 1)
    o = 66 if name == "ref" else 129; c = np.where(n >= 2, np.clip(np.rint((v - o) / 4) * 4 + o, 2, 254), 0).astype(np.uint8); return dict(m, b=webp(c), g=c.shape[1], dr=500, r0=2250)


def thin(S, cap, log):
    """Rain everywhere makes big frames: first the older frames lose detail, then every second one goes, until the loops fit in `cap` bytes."""
    size = lambda: sum(len(d["b"]) for s in S.values() for f in s["frames"] for d in f["m"].values()); n0 = size(); far = [s for k, s in S.items() if k != "KDIX"]; near = [s for k, s in S.items() if k == "KDIX"]
    for n, L in ((3, far), (4, near), (2, far), (3, near), (1, far), (1, near)):      # correlation and drop shape weigh as much as rain: only the newest few
        for s in L:
            if size() > cap:
                for f in s["frames"][:-n]: f["m"].pop("rho", None); f["m"].pop("zdr", None)
    for n, L in ((2, far), (3, near), (1, far), (1, near)):
        for s in L:
            if size() > cap:
                for f in s["frames"][:-n]: f["m"].update({k: coarse(m, k) for k, m in f["m"].items() if k in ("ref", "vel") and "dr" not in m})
    for keep, L in ((8, far), (6, far), (8, near), (5, far), (6, near)):
        for s in L:
            if size() > cap and len(s["frames"]) > keep + 2: old, new = s["frames"][:-keep], s["frames"][-keep:]; s["frames"] = old[::-1][1::2][::-1] + new
    for floor in (6, 2):                                                      # rain everywhere and still too big: down to the newest three, two
        while size() > cap and any(len(s["frames"]) > floor for s in S.values()): max((s for s in S.values() if len(s["frames"]) > floor), key=lambda s: len(s["frames"]) - (4 if s in near else 0))["frames"].pop(0)
    if size() < n0: log(f"radar loops thinned from {n0 / 1e6:.1f} to {size() / 1e6:.1f} MB: {({k: len(s['frames']) for k, s in S.items()})} frames")


def lay(sid, d):
    """Frames back to back in one file per product; the index keeps offset, length and width."""
    bins = {}

    def put(f, b): q = bins.setdefault(f"{sid}_{f}.bin", bytearray()); o = len(q); q += b; return o
    F = [dict(t=f["t"], vcp=f["vcp"], **{n: dict(o=put(n, m["b"]), n=len(m["b"]), g=m["g"], el=m["el"], **{k: m[k] for k in ("nyq", "moved", "dr", "r0") if k in m}) for n, m in f["m"].items()}) for f in d["frames"]]
    V = d["vol"] and dict(t=int(d["vol"]["t"]), vcp=d["vol"]["vcp"], cuts=[dict(el=c["el"], t=c["t"], **{n: dict(o=put("tilts", c[n]["b"]), n=len(c[n]["b"]), g=c[n]["g"]) for n in ("ref", "vel") if n in c}) for c in d["vol"]["cuts"]])
    return dict(d, frames=F, vol=V), bins


# ---------------------------------------------------------------------------------------------------- MRMS mosaic
def mrms_list(prod, day, after=""):
    r = get(f"{MRMS}?list-type=2&prefix=CONUS/{prod}/{day}/" + (f"&start-after=CONUS/{prod}/{day}/MRMS_{prod}_{after}" if after else ""), 60)
    return [(dt.datetime.strptime(m[1], "%Y%m%d-%H%M%S").replace(tzinfo=UTC), m[0]) for m in re.finditer(r"CONUS/[^<]*?_(\d{8}-\d{6})\.grib2\.gz", r.text)] if r else []


def mrms_grid(key):
    """The region of one MRMS file as values. The messages are PNG-packed GRIB2 on a 0.01 degree grid; read without a GRIB library."""
    b = gzip.decompress(get(MRMS + key, 120).content); p, s = 16, {}
    while b[p:p + 4] != b"7777": n = struct.unpack(">I", b[p:p + 4])[0]; s[b[p + 4]] = b[p:p + n]; p += n
    g, d = s[3], s[5]; nxg, nyg = struct.unpack(">II", g[30:38]); u = lambda q: struct.unpack(">I", g[q:q + 4])[0]; sg = lambda x, bits: -(x & (1 << bits - 1) - 1) if x >> bits - 1 else x
    la1, lo1, di, dj = sg(u(46), 32) / 1e6, u(50) / 1e6, u(63) / 1e6, u(67) / 1e6
    ref = struct.unpack(">f", d[11:15])[0]; E = sg(struct.unpack(">H", d[15:17])[0], 16); D = sg(struct.unpack(">H", d[17:19])[0], 16)
    if struct.unpack(">H", d[9:11])[0] != 41: raise ValueError("MRMS packing changed")
    Image.MAX_IMAGE_PIXELS = None; a = np.asarray(Image.open(io.BytesIO(s[7][5:]))); lo1 = lo1 - 360 if lo1 > 180 else lo1
    if a.ndim == 3: a = (a.astype(np.uint32) * np.array([65536, 256, 1][-a.shape[2]:], np.uint32)).sum(2)
    a = a.reshape(nyg, nxg); i0, i1 = round((BOX[0] - lo1) / di), round((BOX[2] - lo1) / di); j0, j1 = round((la1 - BOX[3]) / dj), round((la1 - BOX[1]) / dj)
    v = (ref + a[j0:j1, i0:i1].astype(np.float32) * 2.0 ** E) / 10.0 ** D
    return v, dict(lon0=round(lo1 + (i0 - .5) * di, 4), lat1=round(la1 - (j0 - .5) * dj, 4), dlon=di, dlat=dj)


def mosaic_frame(job):
    t, key, kind = job
    try:
        v, g = mrms_grid(key)
        if kind == "ref": c = np.where(v > -30, np.clip(np.rint(v * 2 + 66), 2, 255), 0).astype(np.uint8); c[c < 66] = 0           # below 0 dBZ is not drawn
        else: c = np.where(v >= .2, np.clip(np.rint(np.sqrt(np.maximum(v, 0)) * 14), 1, 255), 0).astype(np.uint8)                    # rain, mm = (code / 14)^2
        return int(t.timestamp()), webp(c), g, c.shape, float(np.nanmax(v))
    except Exception as e: return int(t.timestamp()), None, repr(e)[:160], None, None


def mosaic(ex, now, hours, log):
    prod = "MergedBaseReflectivityQC_00.50"; t0 = now - dt.timedelta(hours=hours); L = []
    for day in sorted({t0.date(), now.date()}): L += mrms_list(prod, f"{day:%Y%m%d}", f"{t0:%Y%m%d-%H%M%S}" if day == t0.date() else "")
    L = [x for x in L if x[0] >= t0]; pickd = []
    for t, k in reversed(L):                                                                                                          # newest first, six minutes apart
        if not pickd or (pickd[-1][0] - t).total_seconds() >= 350: pickd.append((t, k, "ref"))
    R = [r for r in ex.map(mosaic_frame, pickd[::-1])]; ok = [r for r in R if r[1]]
    if not ok: raise RuntimeError(f"mosaic: {R[0][2] if R else 'no files'}")
    b, F = bytearray(), []
    for t, w, g, sh, mx in ok: F.append(dict(t=t, o=len(b), n=len(w), max=round(mx, 1))); b += w
    out = dict(frames=F, grid=dict(ok[-1][2], nx=ok[-1][3][1], ny=ok[-1][3][0])); bins = {"mosaic.bin": b}; rain, rb = [], bytearray()
    for key, prod, label in (("1h", "RadarOnly_QPE_01H_00.00", "Last hour"), ("24h", "MultiSensor_QPE_24H_Pass1_00.00", "Last 24 hours"), ("72h", "MultiSensor_QPE_72H_Pass1_00.00", "Last 3 days")):
        L = mrms_list(prod, f"{now:%Y%m%d}") or mrms_list(prod, f"{now - dt.timedelta(days=1):%Y%m%d}")
        if not L: continue
        t, w, g, sh, mx = mosaic_frame((*L[-1], "rain"))
        if w: rain.append(dict(key=key, label=label, t=t, o=len(rb), n=len(w), max=round(mx / 25.4, 2))); rb += w
        else: log(f"radar rain total {key} unreadable: {g}")
    if rain: out["rain"] = rain; bins["rain.bin"] = rb
    log(f"radar mosaic: {len(F)} frames to {dt.datetime.fromtimestamp(F[-1]['t'], UTC):%d %H:%MZ}, rain totals {[r['key'] for r in rain]}, {sum(map(len, bins.values())) / 1e6:.1f} MB"); return out, bins


def build(out, now=None, hours=2.0, sites=SITES, log=print, with_mosaic=True, cap=10e6, **opt):
    """Everything for the radar tab. A site that is down is left out and named in index.json; the rest still go."""
    now = now or dt.datetime.now(UTC); out.mkdir(parents=True, exist_ok=True); S, bins, down = {}, {}, []; mos = None
    with ProcessPoolExecutor(2) as ex:
        for s in sites:
            try:
                d = site(s, ex, now, hours, log, **opt)
                if d: S[s] = d
                else: down.append(s)
            except Exception as e: down.append(s); log(f"radar {s} FAILED: {e!r}"[:300])
        if with_mosaic:
            try: mos, b = mosaic(ex, now, hours, log); bins.update(b)
            except Exception as e: log(f"radar mosaic FAILED: {e!r}"[:300])
    if not S and not mos: raise RuntimeError("no radar data at all")
    if mos and sum(map(len, bins.values())) > 0.4 * cap:                      # a wide storm: every second mosaic picture, the newest kept
        src, q = bins["mosaic.bin"], bytearray(); F = mos["frames"][::-1][::2][::-1]
        for f in F: o = len(q); q += src[f["o"]:f["o"] + f["n"]]; f["o"] = o
        mos["frames"] = F; bins["mosaic.bin"] = q; log(f"radar mosaic thinned to {len(F)} frames, {len(q) / 1e6:.1f} MB")
    if S: thin(S, cap - sum(map(len, bins.values())), log)                    # the cap covers loops and mosaic together
    for k in list(S): S[k], b = lay(k, S[k]); bins.update(b)
    for f in out.glob("*.bin"): f.unlink()
    for n, b in bins.items(): (out / n).write_bytes(bytes(b))
    ix = dict(built=int(now.timestamp()), codes=CODES, sites=S, down=down, mosaic=mos, credit="NOAA NEXRAD Level 2 on AWS (NSF Unidata); NOAA MRMS")
    (out / "index.json").write_text(json.dumps(ix, separators=(",", ":"))); return ix


if __name__ == "__main__":
    from pathlib import Path
    a = sys.argv[1:]; t = dt.datetime.strptime(a[1], "%Y%m%d%H%M").replace(tzinfo=UTC) if len(a) > 1 else None
    build(Path(a[0]), t, float(a[2]) if len(a) > 2 else 2.0)
