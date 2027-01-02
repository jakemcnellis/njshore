"""Does NOAA's AI storm model HRRRCast still put static into the winds at jet level? One line for every run, kept here because NOAA's archive holds only about three days.

Twelve hours ahead, one member (m00) and the average of HRRRCast are laid beside the HRRR of the same start:
  wob   ripples smaller than 40 km in the 300 hPa wind, m/s (root mean square). Real winds there are smooth: about 0.1 in the HRRR
  r20.. wind energy in patterns 20-40, 40-80, 80-160 and 160-320 km wide (east-west), as a multiple of the HRRR's
  err   miss of the wind against the HRRR's own analysis twelve hours later, m/s, at 300, 500 and 850 hPa and 10 m above ground
A day counts as "static" when the member's ripples are at least five times the HRRR's in the middle one of that day's runs.

  python research/hrrrcast/check.py        reads the runs of the last days that are not in log.csv yet, adds them, writes the count into README.md

Runs at 00, 06, 12 and 18 UTC. Sources: NOAA GSL HRRRCast (experimental) and NOAA HRRR, AWS Open Data. No key, no account.
"""
import csv, datetime as dt, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import eccodes as ec
import numpy as np
import requests

HERE = Path(__file__).resolve().parent; LOG = HERE / "log.csv"; LEAD = 12; UTC = dt.timezone.utc; NEED, GOAL, STATIC = 25, 30, 5.0
LEVELS = {"300": "300 mb", "500": "500 mb", "850": "850 mb", "10m": "10 m above ground"}; SRC = ("hrrr", "m00", "avg"); BANDS = (20, 40, 80, 160)
COLS = ["run_utc", *[f"wob_{s}" for s in SRC], *[f"r{b}_{s}" for s in SRC[1:] for b in BANDS], *[f"err{k}_{s}" for k in LEVELS for s in SRC], "checked_utc"]
S = requests.Session(); S.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=12, max_retries=3)); IDX = {}


def url(src, run, lead):
    if src == "hrrr": return f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{run:%Y%m%d}/conus/hrrr.t{run:%H}z.wrfprsf{lead:02d}.grib2"
    return f"https://noaa-gsl-experimental-pds.s3.amazonaws.com/HRRRCast/{run:%Y%m%d}/{run:%H}/hrrrcast.{src}.t{run:%H}z.pgrb2.f{lead:02d}"


def index(u):
    if u not in IDX: r = S.get(u + ".idx", timeout=40); IDX[u] = r.text.splitlines() if r.status_code == 200 else None
    return IDX[u]


def field(u, var, lev):
    """One GRIB message by its byte range, as a grid whose first row is the southernmost."""
    L = index(u); off = [int(x.split(":")[1]) for x in L]; i = next(k for k, x in enumerate(L) if f":{var}:{lev}:" in x); end = next((o for o in off[i + 1:] if o > off[i]), None)
    for k in range(4):
        r = S.get(u, headers={"Range": f"bytes={off[i]}-{'' if end is None else end - 1}"}, timeout=90)
        if r.status_code in (200, 206) and r.content[:4] == b"GRIB": break
        time.sleep(3 * (k + 1))
    else: raise RuntimeError(f"no answer for {var} {lev} of {u}")
    h = ec.codes_new_from_message(r.content); a = ec.codes_get_values(h).reshape(ec.codes_get(h, "Ny"), ec.codes_get(h, "Nx")).astype(np.float32); ec.codes_release(h); return a


wind = lambda u, lev: [field(u, v, lev) for v in ("UGRD", "VGRD")]
inner = lambda a: a[60:-60, 60:-60]


def ripples(w): return float(np.sqrt(sum((inner(f - cv2.GaussianBlur(f, (0, 0), 40 / 5.34 / 3)) ** 2).mean() for f in w)))


def energy(w, dx=3.0):
    """Energy by east-west wavelength along the grid rows: trend taken out, ends tapered."""
    o = np.zeros(len(BANDS))
    for f in w:
        c = f[40:-40, 40:-40].astype(np.float64); n = c.shape[1]; c = c - c.mean(1, keepdims=True); t = np.linspace(-1, 1, n); c = c - (c @ t)[:, None] / (t @ t) * t; P = (np.abs(np.fft.rfft(c * np.hanning(n), axis=1)) ** 2).mean(0); wl = 1 / np.maximum(np.fft.rfftfreq(n, dx), 1e-9)
        o += [P[(wl >= b) & (wl < 2 * b)].sum() for b in BANDS]
    return o


def miss(w, a): return float(np.sqrt(sum((inner(p - q) ** 2).mean() for p, q in zip(w, a))))


def one(run):
    """The line for one run, or None while a file of it is not there (not out yet, or gone again)."""
    U = {s: url(s, run, LEAD) for s in SRC}; A = url("hrrr", run + dt.timedelta(hours=LEAD), 0)
    if any(index(u) is None for u in (*U.values(), A)): return None
    row = dict(run_utc=f"{run:%Y-%m-%d %H:00}", checked_utc=dt.datetime.now(UTC).strftime("%Y-%m-%d %H:%M"))
    for k, lev in LEVELS.items():
        an = wind(A, lev); W = {s: wind(U[s], lev) for s in SRC}
        for s in SRC: row[f"err{k}_{s}"] = round(miss(W[s], an), 2)
        if k == "300":
            E = {s: energy(W[s]) for s in SRC}
            for s in SRC: row[f"wob_{s}"] = round(ripples(W[s]), 3)
            for s in SRC[1:]: row.update({f"r{b}_{s}": round(float(v), 2) for b, v in zip(BANDS, E[s] / E["hrrr"])})
    return row


def days(rows):
    D = {}
    for r in rows: D.setdefault(r["run_utc"][:10], []).append(float(r["wob_m00"]) / float(r["wob_hrrr"]))
    return {d: float(np.median(v)) for d, v in sorted(D.items())}


def report(rows):
    """The count, between two marks in README.md."""
    D = days(rows); hit = sum(v >= STATIC for v in D.values()); md = lambda c: np.median([float(r[c]) for r in rows]); f = HERE / "README.md"
    t = f"""<!--count-->
**{len(D)} of {GOAL} days logged, static on {hit}.** First run {rows[0]['run_utc']} UTC, last {rows[-1]['run_utc']} UTC, {len(rows)} runs.

| 12 hours ahead, middle run | HRRR | HRRRCast, one member | HRRRCast, average |
|---|---|---|---|
| Ripples under 40 km at 300 hPa, m/s | {md('wob_hrrr'):.2f} | {md('wob_m00'):.2f} | {md('wob_avg'):.2f} |
| Wind energy at 80-160 km, times the HRRR's | 1 | {md('r80_m00'):.1f} | {md('r80_avg'):.1f} |
""" + "\n".join(f"| Wind miss at {n}, m/s | {md(f'err{k}_hrrr'):.1f} | {md(f'err{k}_m00'):.1f} | {md(f'err{k}_avg'):.1f} |" for k, n in (("300", "300 hPa"), ("500", "500 hPa"), ("850", "850 hPa"), ("10m", "10 m"))) + "\n<!--/count-->"
    f.write_text(re.sub(r"<!--count-->.*?<!--/count-->", lambda m: t, f.read_text(), flags=re.S)); return len(D), hit


if __name__ == "__main__":
    rows = list(csv.DictReader(LOG.open())) if LOG.exists() else []; have = {r["run_utc"] for r in rows}; now = dt.datetime.now(UTC).replace(tzinfo=None, minute=0, second=0, microsecond=0); last = now - dt.timedelta(hours=now.hour % 6)
    D = set(days(rows)); todo = []; new = 0
    for k in range(18, 1, -1):
        r = last - dt.timedelta(hours=6 * k); d = f"{r:%Y-%m-%d}"
        if f"{r:%Y-%m-%d %H:00}" in have or d not in D and len(D) >= GOAL: continue                     # no new day once the 30 are full
        D.add(d); todo.append(r)

    def safe(r):
        try: return one(r)
        except Exception as e: print(f"{r:%d %b %HZ} skipped:", repr(e)[:200], flush=True); return None      # noqa: BLE001 - the next check tries it again while NOAA still has it
    with ThreadPoolExecutor(3) as ex:
        for r, x in zip(todo, ex.map(safe, todo)):
            if x: rows.append(x); new += 1; print(f"{r:%d %b %HZ}: ripples {x['wob_hrrr']} HRRR, {x['wob_m00']} member, {x['wob_avg']} average; miss at 300 hPa {x['err300_hrrr']}, {x['err300_m00']}, {x['err300_avg']} m/s", flush=True)
    if not rows: sys.exit("nothing to log")
    rows.sort(key=lambda r: r["run_utc"])
    if new:
        with LOG.open("w", newline="") as f: w = csv.DictWriter(f, COLS, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    n, hit = report(rows); print(f"{new} new; {n} days logged, static on {hit}" + (f". The {GOAL} days are full: " + ("report it" if hit >= NEED else "not often enough to report") if n >= GOAL else ""))
