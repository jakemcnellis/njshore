"""What the satellites saw, the newest look first.

newest()  the photo layer of the Satellite tab: every spot from the newest Sentinel-2 pass that saw it without cloud. Until 2027-01-01 one single pass had to
          be 97 % clear over the whole box, and the layer stood on December 12 while six later passes lay in the catalogue.
beach()   data/passes.json and eo/pass*: the strip along the beach from each of the last passes as map tiles, with the water's edge measured in it (shoreline.py),
          the tide and the waves of that minute, and when the next satellites come over (they repeat to the minute).
waiting() is there a pass newer than the record? One question to the catalogue, so that the hourly run can fetch it at once.

Passes are in the AWS catalogue (Element 84 Earth Search) four to five hours after the satellite; Planetary Computer, which the other satellite layers use, has
them two days later. Contains modified Copernicus Sentinel data."""
from __future__ import annotations

import base64, datetime as dt, json, math, shutil, time
from concurrent.futures import ThreadPoolExecutor

import cv2, numpy as np
from rasterio.enums import Resampling

from . import eo
from .config import PATHS

STAC = "https://earth-search.aws.element84.com/v1"; UTC = dt.timezone.utc; COLL = "sentinel-2-l2a"
BAD = (0, 1, 3, 8, 9, 10)                        # no data, defect, cloud shadow, clouds, cirrus; snow (11) is often surf or bright sand here and counts as clear
OUT = PATHS.web_data / "passes.json"; REC = {"": PATHS.web_data / "sat_shorelines.json", "ac": PATHS.cache / "replay_ac/sat_shorelines.json"}


def items(bbox, days, cloud=101):
    from pystac_client import Client
    now = dt.datetime.now(UTC); span = f"{now - dt.timedelta(days=days):%Y-%m-%dT%H:%M:%SZ}/{now:%Y-%m-%dT%H:%M:%SZ}"
    for k in range(4):
        try: return [i for i in Client.open(STAC).search(collections=[COLL], bbox=bbox, datetime=span, max_items=900).items() if (i.properties.get("eo:cloud_cover") or 0) < cloud]
        except Exception:                                                                                                                                  # noqa: BLE001 - the catalogue now and then answers 502
            if k == 3: raise
            time.sleep(5 * (k + 1))


def passes(its):
    """Items of one overpass together, newest first."""
    g = {}
    for i in its: g.setdefault((i.properties["platform"], i.datetime.strftime("%Y-%m-%d"), i.datetime.hour * 60 + i.datetime.minute >= 957), []).append(i)      # 15:57 UTC parts the two tracks that see the shore
    return sorted((dict(sat=k[0], t=min(i.datetime for i in v), items=v, cloud=float(np.mean([i.properties.get("eo:cloud_cover") or 0 for i in v]))) for k, v in g.items()), key=lambda p: p["t"], reverse=True)


def name(sat): return "Sentinel-" + sat.split("-", 1)[1].upper()


def dn(p, k, z, how=Resampling.bilinear, win=None):
    """One band of a pass on the box's grid; its tiles side by side."""
    out = None
    for i in p["items"]:
        a = eo.read(i.assets[k].href, z, how, dtype="uint16", src_nodata=0, win=win); out = a if out is None else np.where(out > 0, out, a)
    return out


def refl(p, a):
    q = p["items"][0].properties; off = 0. if q.get("earthsearch:boa_offset_applied", True) or float(q.get("s2:processing_baseline") or 0) < 4 else 1000.
    a = a.astype(np.float32); a[a == 0] = np.nan; return (a - off) * 1e-4


def clear13(p, band=None):
    """Where the pass saw the ground, on the z13 grid: its own cloud mask, grown by 70 m, without specks. band: the beach and its surf, which that mask often takes for cloud, bright as they
    are; there a spot is clouded only if the sea and the land around it are."""
    s = dn(p, "scl", 13, Resampling.nearest); got = s > 0; k = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)); cl, sh = np.isin(s, (8, 9, 10)), np.isin(s, (1, 3))
    if band is not None:
        o = (~band & got).astype(np.float32); near = cv2.GaussianBlur((cl & ~band).astype(np.float32), (0, 0), 28) / np.maximum(cv2.GaussianBlur(o, (0, 0), 28), 1e-3); far = near < .25; cl = np.where(band, ~far & (cl | (near > .6)), cl)
    cl = cv2.morphologyEx(cl.astype(np.uint8), cv2.MORPH_OPEN, k(3)); cl = cv2.dilate(cl, k(11)).astype(bool)
    if band is not None: cl &= ~(band & far); sh &= ~(band & far)
    return got & ~cl & ~(sh & cl), got


def band13():
    """Beach and surf of the box on the z13 grid; None where the app has no lines."""
    m = strip_mask(eo.BOX, 120., 270.); return m[::2, ::2] if m.any() else None


def _even(d, m):
    """A smooth field through the differences d where m holds, carried on into the holes: narrow where there is enough to go by, wider where not."""
    o = np.zeros(d.shape, np.float32); done = np.zeros(m.shape, np.float32); k = 4; H, W = m.shape; h, w = H // k, W // k; M = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA); D = cv2.resize(np.where(m[..., None], np.clip(np.nan_to_num(d), -.06, .06), 0).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    out = np.zeros((h, w, 3), np.float32); left = np.ones((h, w), np.float32)
    for sg in (4, 12, 36, 110):
        c = cv2.GaussianBlur(M, (0, 0), sg); v = cv2.GaussianBlur(D, (0, 0), sg) / np.maximum(c, 1e-4)[..., None]; t = left * np.clip((c - .12) / .25, 0, 1); out += v * t[..., None]; left -= t
    return cv2.resize(out, (W, H), interpolation=cv2.INTER_LINEAR)


def newest(box="focus", days=45, log=print, most=8):
    """The newest look at every spot of a box. Skipped while the same passes would be used again."""
    t0 = time.time(); eo.use_box(box); P = passes(items(eo.BBOX, days, 90)); C = eo.C("eo_newest.json"); _, W, H, _, _ = eo.grid(13); bd = band13(); src = np.full((H, W), 255, np.uint8); used = []
    for p in P:
        c, _ = clear13(p, bd); take = c & (src == 255); n = float(take.mean())
        if n < .004: continue
        src[take] = len(used); p["ok"] = c; p["share"] = n; used.append(p); left = float((src == 255).mean())
        if left < .004 or len(used) >= most: break
    if not used: raise RuntimeError("no clear view at all")
    hole = src == 255                                       # spots no pass called clear are mostly bright ground taken for cloud: there the newest of the passes that saw their surroundings clear
    if hole.any():
        best = np.full((H, W), -1., np.float32)
        for k, p in enumerate(used): q = cv2.GaussianBlur(p["ok"].astype(np.float32), (0, 0), 25) + .03 * (len(used) - k); b = hole & (q > best); src[b] = k; best = np.maximum(best, q)
    for k, p in enumerate(used): p["share"] = float((src == k).mean())
    ids = [i.id for p in used for i in p["items"]]; prev = json.loads(C.read_text()) if C.exists() else {}
    if prev.get("used") == ids and prev.get("v") == 2 and (PATHS.web / "eo" / ("photo" + eo.sfx())).exists(): log(f"photo {box}: the same passes as last time"); return prev["photo"]
    _, W14, H14, _, _ = eo.grid(14); num = np.zeros((H14, W14, 3), np.float32); den = np.zeros((H14, W14), np.float32); ref = None; freq = eo.C("eo_freq13.npy"); land = (np.load(freq).astype(np.float32) < .1)[:H, :W] if freq.exists() else None
    for k, p in enumerate(used):
        with ThreadPoolExecutor(3) as ex: R, G, B = [refl(p, a) for a in ex.map(lambda b: dn(p, b, 14), ("red", "green", "blue"))]
        one = (src == k).astype(np.float32); w = cv2.GaussianBlur(one, (0, 0), 6) * p["ok"]; w = np.maximum(w, one); w = cv2.resize(w, (W14, H14), interpolation=cv2.INTER_LINEAR); good = np.isfinite(R) & np.isfinite(G) & np.isfinite(B); w = np.where(good, w, 0); s = np.stack([R[::2, ::2][:H, :W], G[::2, ::2][:H, :W], B[::2, ::2][:H, :W]], -1)
        if ref is None: ref, rok, gain, off = s, p["ok"].copy(), np.ones(3), None
        else:                                                                            # older passes brought to the light of the newest: as a whole by the land both saw, then place by place, so that no seam shows
            m = p["ok"] & rok & np.isfinite(s).all(-1) & np.isfinite(ref).all(-1); a = m & land if land is not None and (m & land).sum() > 3000 else m
            gain = np.array([float(np.clip(np.median(ref[a][:, c]) / max(np.median(s[a][:, c]), 1e-4), .7, 1.45)) for c in range(3)]) if a.sum() > 3000 else np.ones(3); off = _even(ref - s * gain, m)
            new = p["ok"] & ~rok; ref = np.where(new[..., None], s * gain + off, ref); rok |= p["ok"]
        for c, a in enumerate((R, G, B)): num[..., c] += np.where(good, np.maximum(np.nan_to_num(a) * gain[c] + (0 if off is None else cv2.resize(off[..., c], (W14, H14), interpolation=cv2.INTER_LINEAR)), .002), 0) * w
        den += w; del R, G, B; log(f"  {p['t']:%b %d %H:%M} {name(p['sat'])}: {100 * p['share']:.0f} % of the box, light x {np.round(gain, 2).tolist()}")
    rgba = np.zeros((H14, W14, 4), np.uint8)
    for r in range(0, H14, 1024): s = slice(r, r + 1024); q = num[s] / np.maximum(den[s], 1e-6)[..., None]; rgba[s, :, :3] = eo._tone(q[..., 0], q[..., 1], q[..., 2]); rgba[s, :, 3] = np.where(den[s] > .02, 255, 0)
    keep = eo.coast_tiles14(np.load(freq).astype(np.float32)) if freq.exists() else None; tiles = eo.pyramid(rgba, keep, log=log); n = used[0]
    meta = dict(platform=name(n["sat"]), datetime=n["t"].strftime("%Y-%m-%dT%H:%M:%SZ"), ids=ids, cover=1.0, clear=round(used[0]["share"], 3), res="10 m", src="ESA Copernicus Sentinel-2 L2A via Element 84 Earth Search (AWS)",
                parts=[[p["t"].strftime("%Y-%m-%dT%H:%MZ"), name(p["sat"]), round(p["share"], 3)] for p in used], tiles=eo.write_packs(tiles, PATHS.web / "eo" / ("photo" + eo.sfx())))
    C.write_text(json.dumps(dict(used=ids, photo=meta, v=2))); log(f"photo {box}: newest look {n['t']:%b %d %H:%M} UTC ({100 * n['share']:.0f} %), {len(used)} passes, {time.time() - t0:.0f} s"); return meta


def lines():
    """The 100 m lines of both stretches: middle point, seaward direction, the base's place."""
    L = []
    for r, f in REC.items():
        d = json.loads(f.read_text())
        for t in d["transects"]: L.append((r, t["a"], t["b"], t["c"]))
    return L


def strip_mask(box, back=260., out=700.):
    """The strip along the beach on the box's z14 grid: from back m behind the base line to out m off it."""
    tr, W, H, _, _ = eo.grid(14); m = np.zeros((H, W), np.uint8); px = lambda lo, la: np.stack([(eo.merc(lo, la)[0] - tr.c) / tr.a, (tr.f - eo.merc(lo, la)[1]) / tr.a], -1); S = {}
    for r, a, b, c in lines(): S.setdefault(r, []).append((a, b, c))
    for L in S.values():
        a, b, c = (np.array([q[i] for q in L], float) for i in range(3)); f = lambda d: c + (b - a) * (d / 600.); A, B = px(*f(-back).T), px(*f(out).T)
        for i in range(len(L) - 1):
            if np.hypot((c[i + 1, 0] - c[i, 0]) * 85400, (c[i + 1, 1] - c[i, 1]) * 111000) < 400: cv2.fillConvexPoly(m, np.round(np.array([A[i], A[i + 1], B[i + 1], B[i]])).astype(np.int32), 1)
    return m.astype(bool)


def edges(log=print):
    """The water's edge every pass measured, on all lines, metres seaward of the base line: {day: (time, tide m, waves m, at mean high water, as it lay that minute)}."""
    from .shoreline import MHW_NAVD88 as MHW
    out = {}; n = [0, 0]; D = [json.loads(f.read_text()) for f in REC.values()]
    for k, d in enumerate(D):
        n[k] = len(d["transects"]); sl = np.array([t["slope"] for t in d["transects"]])
        for i, q in enumerate(d["dates"]):
            x = np.array([np.nan if v is None else v for v in d["x"][i]], float); hs, tp = d["hs"][i], d["tp"][i]; su = .35 * sl * math.sqrt(hs * 9.81 * tp ** 2 / (2 * math.pi)) if hs is not None and tp is not None else 0.
            out.setdefault(q[:10], [None, None])[k] = (q, d["eta"][i], hs, x, x - (d["eta"][i] + su - MHW) / sl)
    R = {}
    for day, v in out.items(): s = next(q for q in v if q); R[day] = (*s[:3], *(np.concatenate([np.full(n[k], np.nan) if v[k] is None else v[k][j] for k in (0, 1)]) for j in (3, 4)))
    return R


def i16(v): return base64.b64encode(np.where(np.isfinite(v), np.round(np.nan_to_num(v) * 10), -32768).clip(-32768, 32767).astype("<i2").tobytes()).decode()


def coming(P, log=print):
    """The next passes: Sentinel-2 comes back over the same track every ten days to the minute. Only satellites seen on their last two turns count."""
    now = dt.datetime.now(UTC); out = []; T = {}
    for p in P: T.setdefault((p["sat"], p["t"].hour * 60 + p["t"].minute >= 957), []).append(p["t"])
    for (s, _), v in T.items():
        v = sorted(v)
        if len(v) < 2 or abs((v[-1] - v[-2]).total_seconds() - 864000) > 7200 or (now - v[-1]).days > 12: continue
        t = v[-1]
        while t < now: t += dt.timedelta(days=10)
        out += [[t.strftime("%Y-%m-%dT%H:%MZ"), name(s)], [(t + dt.timedelta(days=10)).strftime("%Y-%m-%dT%H:%MZ"), name(s)]]
    return sorted(out)[:6]


def _strip(p, box, m, m13, q, log):
    """One pass over one box's beach: how much of the beach it saw, and the strip as tiles. Kept in cache/passes."""
    f = PATHS.cache / "passes" / f"{p['t']:%Y-%m-%d}_{p['sat'][-2:]}_{box}.json"; d = json.loads(f.read_text()) if f.exists() else {}
    if d.get("v") == 2: return d
    c, _ = clear13(p, band13()); see = float(c[:m13.shape[0], :m13.shape[1]][m13].mean()); d = dict(see=round(see, 3), px=int(m13.sum()), tiles=d.get("tiles") or {}, v=2)
    if see >= .05 and not d["tiles"]:
        with ThreadPoolExecutor(3) as ex: R, G, B = [refl(p, a) for a in ex.map(lambda b: dn(p, b, 14), ("red", "green", "blue"))]
        a = np.where(m & np.isfinite(R), 255, 0).astype(np.uint8); img = np.dstack([np.where(a[..., None] > 0, eo._tone(R, G, B), 0), a])
        for z in (14, 13, 12):
            for x, y, blk in eo.cut_tiles(img, z):
                if blk[..., 3].max() > 0: d["tiles"][f"{z}/{x}/{y}"] = base64.b64encode(eo.webp(blk, q)).decode()
            img = eo.down2(img)
    f.write_text(json.dumps(d)); log(f"  {box} {p['t']:%b %d %H:%M} {name(p['sat'])}: {100 * see:.0f} % of the beach seen, {sum(map(len, d['tiles'].values())) * 3 // 4000} KB"); return d


def beach(n=20, days=130, log=print, q=70, least=.35):
    """The passes along the beach as map tiles: the newest n that saw a good third of it, and the newest three whatever they saw; before them the clear ones a week apart, back to before the
    autumn's storms. Those of the last five weeks that met cloud are only listed. In passes.json: lines, each 100 m line's base point and the step of 100 m seaward from it, in degrees; for each
    pass x, the water's edge on them at mean high water, and w, as it lay that minute (decimetres seaward, int16)."""
    t0 = time.time(); E = edges(); D = PATHS.cache / "passes"; D.mkdir(parents=True, exist_ok=True); out = PATHS.web / "eo" / "pass"; out.mkdir(parents=True, exist_ok=True); P = {}; M = {}; now = dt.datetime.now(UTC)
    for box in ("focus", "south1"):
        eo.use_box(box); P[box] = {(p["t"].strftime("%Y-%m-%d"), p["sat"], p["t"].hour * 60 + p["t"].minute >= 957): p for p in passes(items(eo.BBOX, days))}; m = strip_mask(box); M[box] = (m, m[::2, ::2])
    R = []; names = set(); kept = 0; allp = list(P["focus"].values()); last = now
    for i, (k, p) in enumerate(P["focus"].items()):
        if kept >= n and (last - p["t"]).days < 6: continue
        S = {}
        for box in P:
            if k in P[box]: eo.use_box(box); S[box] = _strip(P[box][k], box, *M[box], q, log)
        see = sum(d["see"] * d["px"] for d in S.values()) / sum(d["px"] for d in S.values()); show = see >= (least if kept < n else .85) or (i < 3 and see >= .05)
        if not show and (now - p["t"]).days > 35: continue
        e = E.get(k[0]); r = dict(t=p["t"].strftime("%Y-%m-%dT%H:%MZ"), sat=name(p["sat"]), cloud=round(p["cloud"]), see=round(100 * see))
        if show:
            tl = {}
            for d in S.values():
                for a, b in d["tiles"].items(): tl[a] = _over(tl[a], b, q) if a in tl else b          # the two boxes share a tile or two at Little Egg Inlet: the later one is laid over the earlier
            nm = f"{p['t']:%Y%m%d}{p['sat'][-2:]}"; names.add(nm); ix = {}; off = 0
            for a in sorted(tl): ix[a] = [0, off, len(tl[a])]; off += len(tl[a])
            (out / nm).mkdir(exist_ok=True); (out / nm / "all.txt").write_text("".join(tl[a] for a in sorted(tl))); kept += 1; last = p["t"]
            r.update(tide=None if e is None else round(e[1] * 3.28084, 1), hs=None if e is None or e[2] is None else round(e[2] * 3.28084, 1), tiles=dict(path=f"eo/pass/{nm}", packs=["all"], tiles=ix, zooms=[12, 13, 14]), x=None if e is None else i16(e[3]), w=None if e is None else i16(e[4]))
        R.append(r)
    for f in out.iterdir():
        if f.name not in names: shutil.rmtree(f) if f.is_dir() else f.unlink()
    for f in [*D.glob("*.npz"), *(f for f in D.glob("20*.json") if f.name[:10] < f"{now - dt.timedelta(days=days + 10):%Y-%m-%d}")]: f.unlink()
    eo.use_box("focus"); OUT.write_text(json.dumps(dict(built=now.strftime("%Y-%m-%dT%H:%MZ"), passes=R, next=coming(allp), lines=[[round(c[0], 5), round(c[1], 5), round((b[0] - a[0]) / 6, 6), round((b[1] - a[1]) / 6, 6)] for _, a, b, c in lines()], src="ESA Copernicus Sentinel-2 L2A via Element 84 Earth Search (AWS); contains modified Copernicus Sentinel data"), separators=(",", ":")))
    log(f"passes along the beach: {kept} shown, {len(R) - kept} under cloud, newest {R[0]['t'] if R else '-'}, {sum(f.stat().st_size for f in out.glob('*/all.txt')) * 3 // 4000} KB, next {coming(allp)[:2]}, {time.time() - t0:.0f} s"); return R


def _over(a, b, q):
    """Two half tiles as one."""
    import io
    from PIL import Image
    A, B = (np.array(Image.open(io.BytesIO(base64.b64decode(v))).convert("RGBA")) for v in (a, b)); m = B[..., 3] > 127; A[m] = B[m]; return base64.b64encode(eo.webp(A, q)).decode()


def waiting(log=print):
    """A pass in the catalogue that the record has not seen, under 60 % cloud (the limit of shoreline.py)."""
    d = json.loads(REC[""].read_text())
    if d["meta"].get("v", 1) < 2: return False                        # the record is read anew first (shoreline.py), which takes a full run
    last = dt.datetime.fromisoformat(d["dates"][-1].replace("Z", "+00:00")); tried = PATHS.cache / "passes/tried.json"; seen = json.loads(tried.read_text()) if tried.exists() else []
    new = [p for p in passes(items([-74.36, 39.46, -73.97, 40.13], max(2, (dt.datetime.now(UTC) - last).days + 1), 60)) if p["t"] > last + dt.timedelta(hours=1) and p["items"][0].id not in seen]
    if new: tried.parent.mkdir(parents=True, exist_ok=True); tried.write_text(json.dumps((seen + [p["items"][0].id for p in new])[-60:])); log("a new pass:", [f"{p['t']:%b %d %H:%M} {name(p['sat'])} {p['cloud']:.0f} % cloud" for p in new])
    return bool(new)


def run(log=print):
    """Photo layer of all boxes, strip along the beach. Each box stands alone."""
    for b in eo.BOXES:
        try:
            m = newest(b, log=log); eo.use_box(b); f = eo.C("eo_optical.json"); d = json.loads(f.read_text()) if f.exists() else None
            if d: d["photo"] = m; f.write_text(json.dumps(d, default=str))
        except Exception as e: log(f"newest look {b} FAILED", repr(e)[:200])                                                                              # noqa: BLE001
    eo.use_box("focus"); beach(log=log); return eo.finalize(log=log)


if __name__ == "__main__":
    import sys
    w = sys.argv[1:]; (beach() if w == ["beach"] else print(waiting()) if w == ["waiting"] else run())
