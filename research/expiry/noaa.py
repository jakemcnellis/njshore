"""Single maps out of NOAA's public archives on AWS, read by byte range: GFS and HRRR forecasts, and MRMS, the rain that fell by radar and gauges."""
import gzip
import time
from concurrent.futures import ThreadPoolExecutor

import eccodes as ec
import numpy as np
import pandas as pd
import requests

S = requests.Session(); S.mount("https://", requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=64, max_retries=2))
gfs = lambda t, l: f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{t:%Y%m%d}/{t:%H}/atmos/gfs.t{t:%H}z.pgrb2.1p00.f{l:03d}"
hrrr = lambda t, l: f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{t:%Y%m%d}/conus/hrrr.t{t:%H}z.wrfsfcf{l:02d}.grib2"
mrms = lambda t: f"https://noaa-mrms-pds.s3.amazonaws.com/CONUS/MultiSensor_QPE_06H_Pass2_00.00/{t:%Y%m%d}/MRMS_MultiSensor_QPE_06H_Pass2_00.00_{t:%Y%m%d-%H}0000.grib2.gz"
hours = lambda h: pd.Timedelta(hours=int(h))
total = lambda l: f":APCP:surface:0-{l // 24} day acc fcst" if l % 24 == 0 else f":APCP:surface:0-{l} hour acc fcst"      # rain since the start of the run


def pmap(f, jobs, n=24):
    with ThreadPoolExecutor(n) as ex: return list(ex.map(f, jobs))


def get(u, a=None, b=None):
    """A file or a part of it. None when it is not there."""
    h = {} if a is None else {"Range": f"bytes={a}-{'' if b is None else b}"}
    for i in range(5):
        try:
            r = S.get(u, timeout=60, headers=h)
            if r.status_code in (200, 206): return r.content
            if r.status_code in (403, 404): return None
        except requests.RequestException: pass
        time.sleep(.5 * (i + 1))
    return None


def decode(b):
    """Every message of a piece of a GRIB2 file, as maps."""
    out, p = [], 0
    while p < len(b) - 16:
        n = int.from_bytes(b[p + 8:p + 16], "big"); h = ec.codes_new_from_message(b[p:p + n]); out.append(ec.codes_get_values(h).astype(np.float32).reshape(ec.codes_get(h, "Nj"), ec.codes_get(h, "Ni"))); ec.codes_release(h); p += n
    return out


def grab(url, names):
    """The maps whose line in the file's index holds each of these names. None when one is missing."""
    t = get(url + ".idx")
    if t is None: return None
    L = t.decode().splitlines(); off = [int(l.split(":")[1]) for l in L] + [None]; out = []
    for n in names:
        i = next((i for i, l in enumerate(L) if n in l), None)
        if i is None: return None
        e = next((o for o in off[i + 1:] if o is None or o != off[i]), None); b = get(url, off[i], None if e is None else e - 1)      # two fields can share one message (u and v): read to the next different place
        if b is None: return None
        d = decode(b); k = sum(off[q] == off[i] for q in range(i)); out.append(d[min(k, len(d) - 1)])
    return out


def radar(t):
    """Rain of the 6 hours before t, mm, on MRMS's own 0.01-degree grid (row 0 = 54.995 N, column 0 = 129.995 W). Below zero: not covered."""
    b = get(mrms(t))
    if b is None: return None
    return decode(gzip.decompress(b))[0]
