"""Small HTTP helpers with retries (NOMADS sends a malformed HTTP/2 content-length; requests over HTTP/1.1 is fine)."""
from __future__ import annotations

import re
import threading
import time

import requests

SESSION = requests.Session()
SESSION.headers["User-Agent"] = "mab-data/2.1 (Mid-Atlantic Bight wave research)"


PACE = {"nomads.ncep.noaa.gov": 0.55}        # seconds between two requests to one server: NOMADS allows 120 a minute and turns away (302) whoever asks for more, for some minutes
_NEXT, _LOCK = {}, threading.Lock()


def pace(url: str):
    """Waits for this server's turn. Threads of one program share the queue."""
    host = url.split("/")[2] if "//" in url else ""
    if host not in PACE:
        return
    with _LOCK:
        t = max(time.time(), _NEXT.get(host, 0.0)); _NEXT[host] = t + PACE[host]
    time.sleep(max(0.0, t - time.time()))


def get(url: str, timeout: float = 300, headers: dict | None = None, tries: int = 4, gone: tuple = (404,)):
    """GET with retries. Returns the Response for 200/206, None for what is not there (404, or the codes in `gone`), raises after repeated failures."""
    last = None
    for attempt in range(tries):
        try:
            pace(url); r = SESSION.get(url, timeout=timeout, headers=headers or {})
            if r.status_code in (200, 206):
                return r
            if r.status_code in gone:
                return None
            last = f"HTTP {r.status_code}"
            if r.status_code in (302, 403, 429) and url.split("/")[2] in PACE:      # turned away for asking too fast: a real pause, not three seconds
                time.sleep(45 * (attempt + 1)); continue
        except requests.RequestException as e:  # network hiccup, truncated transfer
            last = repr(e)
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"GET failed after {tries} tries: {url} ({last})")


def listing(url: str) -> list[str]:
    """Hrefs of an Apache directory listing (NOMADS)."""
    try:
        r = get(url, 60, gone=(403, 404))              # NOMADS answers 403 for a folder that is not there yet; it answers 302 to whoever asks too fast
    except RuntimeError:
        return []
    return re.findall(r'href="([^"?/][^"?]*)"', r.text) if r is not None else []


def grib_idx(url: str) -> list[dict] | None:
    """Parse a wgrib2 .idx file into records with byte ranges."""
    r = get(url + ".idx", 60)
    if r is None:
        return None
    recs = []
    for line in r.text.strip().splitlines():
        p = line.split(":")
        recs.append(dict(off=int(p[1]), var=p[3], lev=p[4], fcst=p[5] if len(p) > 5 else ""))
    for i, rec in enumerate(recs):
        rec["end"] = recs[i + 1]["off"] - 1 if i + 1 < len(recs) else ""
    return recs


def fetch_grib_subset(url: str, picks: list[tuple[str, str]], path) -> list[tuple[str, str]]:
    """Download only the GRIB2 messages matching (variable, level) pairs, using the .idx byte ranges."""
    recs = grib_idx(url)
    if recs is None:
        return []
    sel = [r for r in recs if (r["var"], r["lev"]) in picks]
    with open(path, "wb") as f:
        for r in sel:
            f.write(get(url, 300, headers={"Range": f"bytes={r['off']}-{r['end']}"}).content)
    return [(r["var"], r["lev"]) for r in sel]
