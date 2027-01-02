"""The looks from space between two close passes: the weather satellite every twenty minutes, and the whole coast in colour every day.

Clouds   GOES-19 GeoColor, about 0.6 mile, the last eight hours. By day true colour, by night clouds over a still picture of the city lights.
Days     VIIRS on NOAA-20 and NOAA-21, true colour, 250 m, early every afternoon, the last two weeks: of a day's two passes the one with less cloud over our shore. Muddy water after a storm
         shows in it, and how far it reaches.

Both come from NASA's Global Imagery Browse Services (GIBS), part of NASA's Earth Science Data and Information System: free and open, no key; they ask for the credit in SRC.

  python -m mab_data.goes      writes web/data/looks.json (pictures in it as JPEG)
"""
from __future__ import annotations

import base64, concurrent.futures as cf, datetime as dt, io, json, math, time

import numpy as np

from .config import PATHS

GIBS = "https://gibs.earthdata.nasa.gov/wmts/epsg3857/best"; SRC = "Imagery from NASA's Global Imagery Browse Services (GIBS), part of NASA's Earth Science Data and Information System (ESDIS)"
Z1, X1, Y1 = 7, (36, 38), (47, 49)                                  # the weather satellite: Virginia to Massachusetts
Z2, X2, Y2 = 9, (148, 151), (192, 195)                              # the daily picture: Delaware Bay to New York
STEP, HOURS, DAYS = 20, 8, 14


def _ll(z, x, y): n = 2 ** z; return x / n * 360 - 180, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))


def box(z, X, Y): (w, n), (e, s) = _ll(z, X[0], Y[0]), _ll(z, X[1] + 1, Y[1] + 1); return [round(v, 5) for v in (w, s, e, n)]


def _tile(u):
    from .net import SESSION
    r = SESSION.get(u, timeout=30)
    return r.content if r.status_code == 200 and len(r.content) > 300 else None


def picture(layer, when, z, X, Y, kind, ex):
    """One picture put together from its tiles; None unless all of them are there."""
    from PIL import Image
    L = [(x, y) for y in range(Y[0], Y[1] + 1) for x in range(X[0], X[1] + 1)]; T = list(ex.map(lambda q: _tile(f"{GIBS}/{layer}/default/{when}/GoogleMapsCompatible_Level{z}/{z}/{q[1]}/{q[0]}.{kind}"), L))
    if any(t is None for t in T): return None
    im = Image.new("RGB", (256 * (X[1] - X[0] + 1), 256 * (Y[1] - Y[0] + 1)))
    for (x, y), t in zip(L, T): im.paste(Image.open(io.BytesIO(t)).convert("RGB"), (256 * (x - X[0]), 256 * (y - Y[0])))
    return im


def _jpg(im, q): b = io.BytesIO(); im.save(b, "JPEG", quality=q, optimize=True, progressive=True); return base64.b64encode(b.getvalue()).decode()


def build(log=print):
    from PIL import Image
    t0 = time.time(); f = PATHS.web_data / "looks.json"; old = json.loads(f.read_text()) if f.exists() else {}; C = {q[0]: q[1] for q in (old.get("clouds") or {}).get("f", [])}; D = {(q[0], q[1]): q for q in (old.get("days") or {}).get("f", [])}; now = dt.datetime.now(dt.timezone.utc).replace(second=0, microsecond=0)
    with cf.ThreadPoolExecutor(8) as ex:
        a = now - dt.timedelta(minutes=now.minute % STEP); want = [(a - dt.timedelta(minutes=STEP * k)).strftime("%Y-%m-%dT%H:%M:00Z") for k in range(HOURS * 60 // STEP + 4)]; K = {}; new = miss = 0
        for w in want:
            if len(K) >= HOURS * 60 // STEP: break
            if w in C: K[w] = C[w]; continue
            try: im = picture("GOES-East_ABI_GeoColor", w, Z1, X1, Y1, "png", ex)
            except Exception as e: log("GOES", w, repr(e)[:100]); break                                                                                    # noqa: BLE001 - the service is down: what is there stays
            if im is None: miss += 1; continue
            K[w] = _jpg(im, 76); new += 1
        if not K: K = C
        L = {}; got = 0; lut = np.clip(255 * (np.arange(256) / 255.) ** .72 * 1.06, 0, 255).astype(np.uint8)
        for k in range(DAYS):
            d = (now - dt.timedelta(days=k)).strftime("%Y-%m-%d"); have = [q for (day, _), q in D.items() if day == d]
            if k > 1 and have or have and have[0][3] == 2: L[d] = have[0]; continue                                  # both satellites looked at already
            best = None; n = 0
            for s, name in (("NOAA20", "NOAA-20"), ("NOAA21", "NOAA-21")):
                try: im = picture(f"VIIRS_{s}_CorrectedReflectance_TrueColor", d, Z2, X2, Y2, "jpg", ex)
                except Exception as e: log("VIIRS", d, repr(e)[:100]); continue                                                                            # noqa: BLE001
                if im is None: continue
                A = np.asarray(im).astype(float); n += 1
                if (A.max(2) < 6).mean() > .5: n -= 1; continue                                                     # the day's pass has not come in yet
                S = shore(A.shape); c = float((A[S].min(1) > 88).mean())                                             # cloud over the shore and the water off it
                if best is None or c < best[0]: best = (c, name, im)
            if best: L[d] = [d, best[1], round(100 * best[0]), n, _jpg(Image.fromarray(lut[np.asarray(best[2])]), 80)]; got += 1
            elif have: L[d] = have[0]
    out = dict(built=now.strftime("%Y-%m-%dT%H:%MZ"), src=SRC, clouds=dict(box=box(Z1, X1, Y1), f=[[k, K[k]] for k in sorted(K)]), days=dict(box=box(Z2, X2, Y2), f=[L[k] for k in sorted(L)])); f.write_text(json.dumps(out, separators=(",", ":"))); log(f"looks from space: {len(K)} of the weather satellite ({new} new, {miss} not there, newest {max(K) if K else '-'}), {len(L)} days ({got} new), {f.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s"); return out


def shore(shape):
    """The squares within about 12 miles of Sandy Hook to Cape May."""
    h, w = shape[:2]; n = 2 ** Z2 * 256; P = np.array([(-74.00, 40.47), (-73.98, 40.25), (-74.03, 40.10), (-74.10, 39.76), (-74.26, 39.55), (-74.42, 39.36), (-74.70, 39.15), (-74.92, 38.94)]); px = (P[:, 0] + 180) / 360 * n - X2[0] * 256; py = (1 - np.arcsinh(np.tan(np.radians(P[:, 1]))) / math.pi) / 2 * n - Y2[0] * 256
    y = np.arange(h); x = np.interp(y, py, px); M = np.abs(np.arange(w)[None] - x[:, None]) < 80; M[(y < py[0]) | (y > py[-1])] = False; return M


if __name__ == "__main__":
    build()
