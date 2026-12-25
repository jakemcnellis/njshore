"""Ocean surface currents measured by the shore radars of Rutgers and MARACOOS, for the Water tab.

High-frequency radars along the coast see the sea surface move toward or away from them; Rutgers' Center for Ocean Observing Leadership
combines their readings every hour on a 6 km grid (optimal interpolation, QARTOD checks). Here: the newest hour, and the mean of the 25
hours before it, which takes most of the tide out and shows where the water is really going. Kept only where the mapping error of both
components is 0.6 or less, the checks passed and, for the mean, at least 15 of the 25 hours are there.

Source: Rutgers University Center for Ocean Observing Leadership and MARACOOS (funded by U.S. IOOS), hfr.marine.rutgers.edu, dataset
realtime_maracoos_6km_totals_qartod. Free to use and redistribute; not for legal use.

  python -m mab_data.currents        writes web/data/currents.json
"""
from __future__ import annotations

import base64
import datetime as dt
import io
import json
import time

import numpy as np

from .config import PATHS

ERD = "https://hfr.marine.rutgers.edu/erddap/griddap/realtime_maracoos_6km_totals_qartod"
BOX = (37.4, 41.6, -75.9, -69.6)                                   # south, north, west, east
UTC = dt.timezone.utc
CREDIT = "Rutgers University Center for Ocean Observing Leadership and MARACOOS; funded by U.S. IOOS"


def build(log=print, hours=25) -> dict:
    from scipy.io import netcdf_file

    from .net import get
    s, n, w, e = BOX; cut = f"[(last-{(hours - 1) * 3600}):1:(last)][0:1:0][({s}):1:({n})][({w}):1:({e})]"; q = ",".join(v + cut for v in ("u", "v", "u_err", "v_err", "qc_primary_flag"))
    r = get(f"{ERD}.nc?{q}".replace("[", "%5B").replace("]", "%5D"), 180); f = netcdf_file(io.BytesIO(r.content), "r", mmap=False); V = {k: np.array(f.variables[k][:]).astype(float) for k in ("time", "latitude", "longitude")}
    g = {k: np.array(f.variables[k][:]).astype(float)[:, 0] for k in ("u", "v", "u_err", "v_err", "qc_primary_flag")}
    ok = (g["u"] > -5) & (g["v"] > -5) & (np.hypot(g["u"], g["v"]) < 3) & (g["u_err"] >= 0) & (g["u_err"] <= .6) & (g["v_err"] >= 0) & (g["v_err"] <= .6) & (g["qc_primary_flag"] <= 2)
    U, W = np.where(ok, g["u"], np.nan), np.where(ok, g["v"], np.nan); t = V["time"]; la, lo = V["latitude"], V["longitude"]
    if la[0] < la[-1]:                                                # north first, as the app reads its grids
        la, U, W = la[::-1], U[:, ::-1], W[:, ::-1]
    k = len(t) - 1
    while k > 0 and np.isfinite(U[k]).sum() < .5 * np.nanmax([np.isfinite(u).sum() for u in U]):      # the newest hour can still be filling
        k -= 1
    have = np.isfinite(U).sum(0); import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); mu, mv = np.nanmean(U, 0), np.nanmean(W, 0)
    mu[have < 15], mv[have < 15] = np.nan, np.nan; pack = lambda a: base64.b64encode(np.where(np.isfinite(a), np.clip(np.round(a * 100), -127, 127), -128).astype(np.int8).tobytes()).decode(); iso = lambda x: dt.datetime.fromtimestamp(float(x), UTC).strftime("%Y-%m-%dT%H:%MZ")
    out = dict(built=dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ"), t=iso(t[k]), t0=iso(t[0]), t1=iso(t[-1]), hours=len(t), grid=dict(lon0=round(float(lo[0]), 5), lat1=round(float(la[0]), 5), dlon=round(float((lo[-1] - lo[0]) / (len(lo) - 1)), 6), dlat=round(float((la[0] - la[-1]) / (len(la) - 1)), 6), nx=len(lo), ny=len(la)), unit="cm/s",
               now=[pack(U[k]), pack(W[k])], mean=[pack(mu), pack(mv)], cells=[int(np.isfinite(U[k]).sum()), int(np.isfinite(mu).sum())], credit=CREDIT, method=" ".join(__doc__.split("  python -m")[0].split()))
    (PATHS.web_data / "currents.json").write_text(json.dumps(out, separators=(",", ":"))); sp = np.hypot(U[k], W[k]); log(f"currents: {out['t']}, {out['cells'][0]} cells now (typical {np.nanmedian(sp) * 100:.0f} cm/s, fastest {np.nanmax(sp) * 100:.0f}), {out['cells'][1]} in the {out['hours']}-hour mean (typical {np.nanmedian(np.hypot(mu, mv)) * 100:.0f} cm/s)"); return out


if __name__ == "__main__":
    build(lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True))
