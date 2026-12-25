"""Lightning seen from space: flashes of the GOES-East Geostationary Lightning Mapper (GLM), for the 3-D storms.

GLM watches the whole disk 500 times a second and groups light pulses into flashes; NOAA posts one file every 20 seconds (level 2, LCFA).
Each flash has a time, the centre of its light (a cell is about 9 by 13 km wide here), and its energy. It sees flashes inside clouds as well
as strikes, by day and night, and cannot tell the two apart; it misses roughly one in five. Heights are not measured.
NOAA open data (public domain), on AWS: noaa-goes16 until April 7, 2025 (GOES-16 was GOES-East until then), noaa-goes19 since.
"""
from __future__ import annotations

import datetime as dt
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .net import get

UTC = dt.timezone.utc
E19 = dt.datetime(2025, 4, 7, 15, tzinfo=UTC)
sat = lambda t: 19 if t >= E19 else 16


def files(t0, t1):
    """Keys whose 20 seconds touch t0..t1."""
    out = []; h = t0.replace(minute=0, second=0, microsecond=0)
    while h <= t1:
        B = f"https://noaa-goes{sat(h)}.s3.amazonaws.com/"; r = get(f"{B}?list-type=2&prefix=GLM-L2-LCFA/{h:%Y}/{h:%j}/{h:%H}/&max-keys=400", 40)
        for k in re.findall(r"<Key>([^<]+)</Key>", r.text if r is not None else ""):
            s = dt.datetime.strptime(re.search(r"_s(\d{13})", k)[1], "%Y%j%H%M%S").replace(tzinfo=UTC)
            if t0 - dt.timedelta(seconds=20) < s <= t1: out.append((s, B + k))
        h += dt.timedelta(hours=1)
    return out


def _read(s, b, box):
    import netCDF4
    with netCDF4.Dataset("m", memory=b) as d:
        la, lo = np.ma.filled(d["flash_lat"][:], np.nan), np.ma.filled(d["flash_lon"][:], np.nan); m = (lo > box[0]) & (lo < box[2]) & (la > box[1]) & (la < box[3]) & (np.ma.filled(d["flash_quality_flag"][:], 1) == 0)
        if not m.any(): return []
        t = np.ma.filled(d["flash_time_offset_of_first_event"][:], 0.0).astype(float); e = np.ma.filled(d["flash_energy"][:], 0.0).astype(float) * 1e15; a = np.ma.filled(d["flash_area"][:], 0.0).astype(float) / 1e6
        # the offsets count seconds from the file's start (product_time counts from 2000-01-01 12:00)
        return [(s.timestamp() + float(q), float(x), float(y), float(w), float(k)) for q, x, y, w, k in zip(t[m], lo[m], la[m], e[m], a[m])]


def flashes(t0, t1, box, log=print):
    """[time (s), lon, lat, brightness: log10 of the energy in units of 100 fJ, extent (km2)], oldest first."""
    F = files(t0, t1); out = []; bad = 0
    with ThreadPoolExecutor(10) as ex:
        for (s, _), f in zip(F, [ex.submit(get, u, 40) for _, u in F]):               # read here, not in the threads: the HDF5 library allows one at a time
            try: r = f.result(); out += _read(s, r.content, box) if r is not None else []
            except Exception as e: bad += 1; err = repr(e)
    if bad: log(f"lightning: {bad} of {len(F)} files unreadable, last {err[:120]}")
    if bad > len(F) / 2: raise RuntimeError("lightning files unreadable")
    out.sort(); return [[round(t, 1), round(x, 3), round(y, 3), round(float(np.clip(np.log10(max(e, 1) / 100), -1, 2)), 2), int(k)] for t, x, y, e, k in out], len(F)


if __name__ == "__main__":
    import sys
    P = lambda s: dt.datetime.strptime(s, "%Y%m%d%H%M").replace(tzinfo=UTC); F, n = flashes(P(sys.argv[1]), P(sys.argv[2]), (-75.6, 38.9, -73.2, 40.9)); print(n, "files", len(F), "flashes"); print(F[:3], F[-2:])
