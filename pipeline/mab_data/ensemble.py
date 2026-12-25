"""How sure the wave forecast is: NOAA's GEFS-Wave ensemble at our two buoys, ten days ahead, with a band that has been tested.

NCEP runs its wave model 31 times from slightly different starts, four times a day. The runs' mean and spread at each buoy sit in one small text
file inside a tar on AWS (gefs.wave.tHHz.station_tar, 1.9 MB). The band is ours: every 00Z forecast since October 2020 was held against the buoy's
readings (calibrate()). For each day ahead and wave height that gives how far off the mean runs and how wide "8 in 10" really is; the band
is then widened or narrowed by the square root of how the runs differ this time against what is usual (the spread is published since Feb 2026).

Fitted on 2020 to 2024 and tried on 720 forecasts since January 2025: 80 % of the readings fell inside, 79 % when 8 ft or more was forecast;
average miss 0.5 ft one day ahead, 0.75 ft four days, 1.1 ft seven days. Ten days out it is hardly better than the usual for the month (1.35
against 1.43 ft), so nothing past day ten is shown.

  python -m mab_data.ensemble               data/ensemble.json from the newest run
  python -m mab_data.ensemble --calibrate   learn the correction again (reads a few KB of each daily file, about 40 MB in all)
Source: NOAA/NCEP GEFS on AWS Open Data (public domain).
"""
from __future__ import annotations

import datetime as dt
import gzip
import io
import json
import math
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import PATHS
from .net import get

S3 = "https://noaa-gefs-pds.s3.amazonaws.com"; STATIC = Path(__file__).with_name("static_ensemble.json"); BUOYS = {"44091": "Barnegat, NJ", "44025": "Long Island, 30 nautical miles south of Islip, NY"}; DAYS = 10; Z80 = 1.2816
url = lambda r: f"{S3}/gefs.{r:%Y%m%d}/{r:%H}/wave/station/gefs.wave.t{r:%H}z.station_tar"


def parse(text):
    """Rows of a .ts file: time, mean height (m), its spread, mean peak period (s). Files before Feb 2026 hold the means only."""
    out = []
    for line in text.splitlines():
        q = line.split()
        if len(q) >= 5 and len(q[0]) == 8 and q[0].isdigit():
            try:
                v = [float(x) for x in q[2:]]
            except ValueError:
                continue
            out.append((pd.Timestamp(q[0]) + pd.Timedelta(hours=int(q[1])), v[0], v[1] if len(v) >= 6 else np.nan, v[2] if len(v) >= 6 else v[1]))
    return pd.DataFrame(out, columns=["t", "hs", "sd", "tp"])


def newest(now=None):
    now = now or dt.datetime.now(dt.timezone.utc).replace(tzinfo=None); r = now.replace(minute=0, second=0, microsecond=0) - dt.timedelta(hours=now.hour % 6)
    for _ in range(7):
        try:
            q = get(url(r), 90)
            if q is not None and len(q.content) > 5e5:
                T = tarfile.open(fileobj=io.BytesIO(q.content)); return r, {s: parse(T.extractfile(f"gefs.wave.{s}.ts").read().decode("ascii", "replace")) for s in BUOYS}
        except Exception:  # noqa: BLE001 - not posted yet: the run before it
            pass
        r -= dt.timedelta(hours=6)
    raise RuntimeError("no GEFS-Wave run found")


def band(D, run, C, k):
    """Corrected middle and the 8-in-10 band, metres, for a forecast table."""
    x = np.clip((D.t - pd.Timestamp(run)) / pd.Timedelta("24h"), .5, 15.5).values - .5; i = np.floor(x).astype(int).clip(0, 14); f = (x - i)[:, None]; mix = lambda a: np.asarray(a)[i] * (1 - f) + np.asarray(a)[i + 1] * f
    c, r = mix(C["cal"]), mix(C["spread"]); l = np.log(D.hs.values / 1.3); mid = D.hs.values * np.exp(c[:, 0] + c[:, 1] * l); s = np.exp(c[:, 2] + c[:, 3] * l); sd = D.sd.values
    rr = np.where(np.isfinite(sd), np.log(sd / D.hs.values + .005) - (r[:, 0] * l + r[:, 1]), 0.); s = s * np.exp(k * np.clip(rr, -1.2, 1.2)); return mid, mid * np.exp(-Z80 * s), mid * np.exp(Z80 * s)


def build(log=print):
    S = json.loads(STATIC.read_text()); run, F = newest(); out = {}; T = None
    for s, D in F.items():
        D = D[D.t <= pd.Timestamp(run) + pd.Timedelta(days=DAYS)].reset_index(drop=True); m, lo, hi = band(D, run, S["buoys"][s], S["k"]); T = [int(t.timestamp()) for t in D.t]; cm = lambda a: [int(round(float(v) * 100)) for v in a]
        out[s] = dict(name=BUOYS[s], t=T, mid=cm(m), lo=cm(lo), hi=cm(hi), raw=cm(D.hs), tp=[round(float(v), 1) for v in D.tp]); j = int(np.argmax(m)); log(f"{s}: highest {m[j] * 3.281:.0f} ft ({lo[j] * 3.281:.0f} to {hi[j] * 3.281:.0f}) at {D.t[j]:%a %d %HZ}, runs' own spread {D.sd[j] * 3.281:.1f} ft")
    d = dict(meta=dict(built=time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), run=run.strftime("%Y-%m-%dT%H:%MZ"), members=31, runs=S["runs"], since=S["since"], test=S["test"], method=" ".join(__doc__.split("Fitted on")[0].split())), b=out)
    f = PATHS.web_data / "ensemble.json"; f.write_text(json.dumps(d, separators=(",", ":"))); log(f"ensemble.json {f.stat().st_size / 1e3:.0f} KB, run {run:%d %HZ}"); return d


def ratio(sta, ix):
    """Low and high edge of the band over its middle, hour by hour (1, 1 outside the file): what erosion.py puts on the waves."""
    f = PATHS.web_data / "ensemble.json"
    if not f.exists():
        return None
    b = json.loads(f.read_text())["b"][sta]; t = np.array(b["t"], float); h = np.array([x.timestamp() for x in pd.DatetimeIndex(ix)]); m = np.array(b["mid"], float); return tuple(np.interp(h, t, np.array(b[k], float) / m, left=1., right=np.nan) for k in ("lo", "hi"))


# ---------- learning the correction ----------
def _pieces(log):
    """Each day's 00Z text for the two buoys, a few KB by byte range, cached in cache/gefsw/ts.json.gz."""
    from concurrent.futures import ThreadPoolExecutor

    import requests
    f = PATHS.cache / "gefsw" / "ts.json.gz"; f.parent.mkdir(parents=True, exist_ok=True); K = json.load(gzip.open(f, "rt")) if f.exists() else {}; S = requests.Session()
    days = [d.strftime("%Y%m%d") for d in pd.date_range("2020-10-01", pd.Timestamp.utcnow().tz_localize(None) - pd.Timedelta(days=1)) if d.strftime("%Y%m%d") not in K]; at = {}
    if days:                                                       # where the two files sit in a tar of this size: the lists changed twice
        for d in ("20201001", "20230601", "20260601", days[-1]):
            q = S.get(url(pd.Timestamp(d)), timeout=90).content; T = tarfile.open(fileobj=io.BytesIO(q)); at[len(q)] = {s: (T.getmember(f"gefs.wave.{s}.ts").offset, T.getmember(f"gefs.wave.{s}.ts").size) for s in BUOYS}

    def one(d):
        out = {}
        for s in BUOYS:
            for n in at:
                o, z = at[n][s]; r = S.get(url(pd.Timestamp(d)), headers={"Range": f"bytes={o}-{o + z + 2047}"}, timeout=60)
                if r.status_code == 404:
                    return d, None
                b = r.content; i = b.find(f"gefs.wave.{s}.ts".encode() + b"\0")
                if r.status_code == 206 and i >= 0:
                    j = b.find(b" date", i); out[s] = b[j:j + z].decode("ascii", "replace"); break
        return d, out
    with ThreadPoolExecutor(16) as ex:
        K.update({d: o for d, o in ex.map(one, days) if o})
    with gzip.open(f, "wt") as g:
        json.dump(K, g)
    log(f"{len(K)} daily forecasts, {len(days)} asked for now"); return K


def _fit(D):
    P = []
    for d in range(1, 17):
        x = D[D.day == d]; q = np.c_[np.ones(len(x)), np.log(x.hs / 1.3)]; p = np.linalg.lstsq(q, x.e.values, rcond=None)[0]; res = np.abs(x.e.values - q @ p); s = np.linalg.lstsq(q, np.log(res + .02), rcond=None)[0]; P.append([p[0], p[1], s[0] + math.log(np.quantile(res / np.exp(q @ s), .8) / Z80), s[1]])
    return P


def calibrate(log=print):
    from .erosion import _replay_obs
    K = _pieces(log); out = {}; test = None
    for s in BUOYS:
        o = _replay_obs(s).hs.rolling(3, center=True, min_periods=1).mean(); D = pd.concat([parse(v[s]).assign(run=pd.Timestamp(d)) for d, v in K.items() if s in v]); D["o"] = o.reindex(D.t).values; D = D[D.o.gt(.15) & D.hs.gt(.15)]; D["e"] = np.log(D.o / D.hs); D["day"] = np.ceil((D.t - D.run) / pd.Timedelta("24h")).clip(1, 16).astype(int)
        q = D[D.sd.notna()]; sp = [np.polyfit(np.log(x.hs / 1.3), np.log(x.sd / x.hs + .005), 1).round(4).tolist() for x in (q[q.day == d] for d in range(1, 17))]; out[s] = dict(cal=np.round(_fit(D), 4).tolist(), spread=sp)
        if s == "44091":
            P = np.array(_fit(D[D.run < "2025-01-01"])); T = D[D.run >= "2025-01-01"].copy(); p = P[T.day.values - 1]; l = np.log(T.hs.values / 1.3); T["c"] = T.hs * np.exp(p[:, 0] + p[:, 1] * l); w = np.exp(p[:, 2] + p[:, 3] * l); z = np.abs(np.log(T.o / T.c)) <= Z80 * w; big = (T.hs >= 2.5) & (T.day <= 6); cl = o[:"2024-12-31"]; cl = cl.groupby(cl.index.month).median(); ft = lambda a: [round(float(v) * 3.281, 2) for v in np.abs(a).groupby(T.day).mean()]
            test = dict(buoy=s, fit="00Z runs of Oct 2020 to Dec 2024", on="00Z runs since Jan 2025", runs=int(T.run.nunique()), inside=round(float(z.mean()), 2), inside_big=round(float(z[big].mean()), 2), miss_ft=ft(T.o - T.c), season_ft=ft(T.o - T.t.dt.month.map(cl).values)); log("test:", test)
    days = sorted(K); STATIC.write_text(json.dumps(dict(k=.5, since=days[0], until=days[-1], runs=len(K), buoys=out, test=test))); return out


if __name__ == "__main__":
    lg = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
    if "--calibrate" in sys.argv:
        calibrate(lg)
    build(lg)
