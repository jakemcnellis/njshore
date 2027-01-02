"""Makes the site's data new and packs it. This is what .github/workflows/refresh.yml runs; it works on any Linux machine with Python 3.13 and gcc.

  python pipeline/run.py storm     gauges, buoys, rain, water levels, streets, rivers, storm reports, the live beach, radar volumes (about 7 minutes on 2 cores)
  python pipeline/run.py full      all of it: the wave and weather models, surf, satellites, sand as well (about 40 minutes)
  python pipeline/run.py auto      whichever of the two is due (pipeline/due.py)
  python pipeline/run.py page      nothing new, only packs what is there

WORK (default ./work) holds the pipeline's own files. The first time it is filled from store/; after that it carries the forecasts, satellite passes and
scores from one run to the next, so keep it. SITE (default ./site) is what gets served: the page and the still data lie there already, this program adds the rest.
A source that does not answer does not stop a run: its layer keeps its last data and its age is shown on the page.
"""
import argparse, base64, datetime as dt, hashlib, io, json, lzma, os, re, shutil, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

import due

ROOT = Path(__file__).resolve().parents[1]; UTC = dt.timezone.utc
STEPS = {"storm": ["--only", "gauges", "water", "rain", "surge", "reports", "twin", "nexrad"], "full": ["--daily"]}
LIMIT = {"storm": 25 * 60, "full": 95 * 60}
NEED = ["surge.json", "rain.json", "rivers.json", "breaks.json", "tides.json", "buoys.json", "buoys_lite.json", "waterlevel.json", "eo.json", "reports.json", "erosion.json", "currents.json", "mix.json", "mix.bin", "storm/streets.json", "storm/ponds.json",
        "nx/index.json", "vol/index.json", "mx/index.json", "models/hr.json", "models/nwps.json", "models/gfswave.json", "models/hrrr.json", "models/gfs.json", "models/sst.json"]     # without one of these a tab would stay empty: then nothing is published


def say(*a): print(dt.datetime.now(UTC).strftime("%H:%M:%S"), *a, flush=True)


def unpack(work: Path):
    """store/ into the work folder: everything the first time, later only what never changes and has a new version here."""
    import numpy as np
    S = ROOT / "store"; ix = json.loads((S / "index.json").read_text()); mark = work / "store.json"; have = json.loads(mark.read_text()) if mark.exists() else {}; n = 0
    for name, e in ix.items():
        if have.get(name) == e["sha"] or have and not e["fixed"]: continue
        d = lzma.decompress(b"".join((S / p).read_bytes() for p in e["parts"])); n += 1
        if e["enc"] == "tar":
            with tarfile.open(fileobj=io.BytesIO(d)) as t: t.extractall(work, filter="data")
            continue
        f = work / name; f.parent.mkdir(parents=True, exist_ok=True)
        if e["enc"] == "cm16": k = np.load(io.BytesIO(d)); np.save(f, np.where(k == -32768, np.nan, k / 100).astype(np.float32))
        else: f.write_bytes(d)
    if not have:                                             # a new start: the record that was kept in the repository (record.yml) is newer than the first one
        for f in (S / "record").glob("*") if (S / "record").exists() else []: shutil.copy2(f, work / ("web/data" if f.name == "reports.json" else "cache") / f.name)
    p, w = S / "press.json", work / "web/data/scan.json"       # what newspapers and towns wrote (links and facts), added to the repository by hand now and then
    if p.exists() and (not w.exists() or json.loads(p.read_text())["built"] > json.loads(w.read_text()).get("built", "")): shutil.copyfile(p, w)
    mark.write_text(json.dumps({**have, **{k: e["sha"] for k, e in ix.items() if e["fixed"] or not have}})); say(f"stored inputs: {n} of {len(ix)} unpacked"); return not have


def refresh(kind, work: Path, env):
    log = work / f"last_{kind}.log"; t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.Popen([sys.executable, "-m", "mab_data.refresh", *STEPS[kind]], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        import threading
        stop = threading.Timer(LIMIT[kind], p.kill); stop.start()
        for ln in p.stdout: f.write(ln); sys.stdout.write(ln[:400] if len(ln) <= 400 else ln[:400] + " ...\n"); sys.stdout.flush()
        rc = p.wait(); stop.cancel()
    bad = [ln.strip()[:240] for ln in log.read_text().split("\n") if re.search(r"FAILED|skipped:", ln)]; say(f"refresh {kind}: code {rc}, {(time.time() - t0) / 60:.1f} min, {len(bad)} steps with trouble"); return rc, bad


def soon(now):
    """When the next forecasts will be online: the page shows the next one, and says so when one is late."""
    return [(now + dt.timedelta(minutes=70 + 60 * k)).strftime("%Y-%m-%dT%H:%M:00Z") for k in range(12)]


def first_tab(site_data: Path):
    """The tab a visitor meets first: the storm while water or a flood warning is about, else the surf."""
    s = json.loads((site_data / "surge.json").read_text()); now = time.time(); T = s["t"]; high = 0
    for n in s["nodes"]:
        m = (n.get("flood") or {}).get("minor"); m = m if isinstance(m, (int, float)) else None
        if m is not None and any(v is not None and now - 3600 < t < now + 48 * 3600 and v >= m - 6 for t, v in zip(T, n["fc"])): high += 1
    return "storm" if high or any(re.search(r"flood|storm|hurricane|surge|tornado", a["event"], re.I) for a in s.get("alerts", [])) else "surf"


def pack(work: Path, site: Path, env, url, note):
    """work/web into the bundles the page reads, the list of them, and the small file by which an open page notices a newer forecast."""
    gone = [n for n in NEED if not (work / "web/data" / n).exists()]
    if gone: raise SystemExit(f"NOT PUBLISHED: these are missing: {gone}")
    sc = work / "schedule.json"; sc.write_text(json.dumps(soon(dt.datetime.now(UTC)))); subprocess.run([sys.executable, "-m", "mab_data.packweb", str(work / "web"), str(site)], env={**env, "MAB_SCHEDULE": str(sc)}, check=True)
    f = site / "data/manifest.json"; man = json.loads(f.read_text()); sizes = dict(zip(man["bundles"], man["bsize"])); wrong = [b for b, n in sizes.items() if not (site / b).exists() or (site / b).stat().st_size != n]
    if wrong: raise SystemExit(f"NOT PUBLISHED: bundles missing or cut: {wrong}")
    man["bundles"] = [b if re.search(r"-[0-9a-f]{8}\.png$", b) else f"{b}?v={hashlib.sha1((site / b).read_bytes()).hexdigest()[:8]}.png" for b in man["bundles"]]      # the still files keep their names: a mark in the address, so that a browser never mixes an old one with a new list
    full = json.loads((work / "state.json").read_text())["full"] if (work / "state.json").exists() else ""      # when the last complete refresh began: due.py reads it off the site
    man["start"] = first_tab(work / "web/data"); man["code"] = os.environ.get("GITHUB_SHA", "")[:7]; man["id"] = hashlib.sha1(json.dumps([man["built"], man["vf"]]).encode()).hexdigest()[:10]; f.write_text(json.dumps(man, separators=(",", ":"), ensure_ascii=False))
    (site / "data/version.json").write_text(json.dumps(dict(id=man["id"], built=man["built"]))); (site / "data/status.json").write_text(json.dumps(dict(built=man["built"], full=full, code=man["code"], start=man["start"], trouble=note), indent=1, ensure_ascii=False))
    old = 0                                                  # the bundles of the version before stay one more round, for pages that are open right now
    if url:
        try:
            get = lambda p, t=60: urllib.request.urlopen(urllib.request.Request(url + p, headers={"User-Agent": "njshore-refresh/1.0"}), timeout=t).read()
            for b in json.loads(get("data/manifest.json"))["bundles"]:
                if b not in sizes and re.fullmatch(r"data/[a-z_]+\d*-[0-9a-f]{8}\.png", b): (site / b).write_bytes(get(b, 180)); old += 1
        except Exception as e: say("the version before could not be read:", repr(e)[:160])                                      # noqa: BLE001 - there is none the first time
    tot = sum(q.stat().st_size for q in site.rglob("*") if q.is_file()); say(f"packed: {len(man['vf'])} files in {len(sizes)} bundles, {old} of the version before kept, site {tot / 1e6:.0f} MB, opens on {man['start']}")
    if tot > 950e6: raise SystemExit("NOT PUBLISHED: the site is too big for GitHub Pages (1 GB)")


def tidy(work: Path):
    """What the next run does not need or gets from store/ again: downloads, compiled helpers (another machine may not run them), the big grids, old records."""
    n = b = 0; C = work / "cache"; mark = work / "store.json"; have = json.loads(mark.read_text()); L = [f for p in ("*.grib2", "*.grb2", "*.idx", "*.so") for f in C.rglob(p)] + [C / x for x in ("shadow", "fetch", "raytrace3")] + [f for d in ("raw_models", "gefsw") for f in (C / d).rglob("*")]
    for name, e in json.loads((ROOT / "store/index.json").read_text()).items():
        if e["fixed"] and e["enc"] != "tar": L.append(work / name); have.pop(name, None)
    L += [f for f in (C / "replay/live").rglob("*") if f.is_file() and f.stat().st_mtime < time.time() - 10 * 86400]
    for f in L:
        if f.is_file(): b += f.stat().st_size; f.unlink(); n += 1
    mark.write_text(json.dumps(have)); say(f"tidied: {n} files, {b / 1e6:.0f} MB; the work folder keeps {sum(q.stat().st_size for q in work.rglob('*') if q.is_file()) / 1e6:.0f} MB")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument("kind", choices=["auto", "storm", "full", "page"]); a.add_argument("--work", default=str(ROOT / "work")); a.add_argument("--site", default=str(ROOT / "site")); a.add_argument("--url", default=os.environ.get("SITE_URL", "")); a = a.parse_args()
    work, site = Path(a.work).resolve(), Path(a.site).resolve(); work.mkdir(parents=True, exist_ok=True); env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "pipeline"), *filter(None, [os.environ.get("PYTHONPATH")])]), "PYTHONUNBUFFERED": "1", "MAB_DATA": str(work), "MAB_DEM_DIR": str(work / "dem"), "MAB_PRUNE_DOWNLOADS": "1"}
    first = unpack(work); kind = a.kind; note = []; st = work / "state.json"; state = json.loads(st.read_text()) if st.exists() else {"full": "2026-01-01T00:00Z"}
    if kind == "auto": kind = "full" if due.stamp(state["full"]) < due.slot(time.time()) else "storm"
    if kind != "full" and any(not (work / "web/data" / n).exists() for n in NEED): kind = "full"; say("the work folder is new: a full run first")
    if kind == "full": state["full"] = dt.datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ")          # written down before it starts: a complete run that fails is not tried again and again while the hourly ones wait
    st.write_text(json.dumps(state))
    if kind != "page": rc, note = refresh(kind, work, env)
    pack(work, site, env, a.url, note); tidy(work)
    if s := os.environ.get("GITHUB_STEP_SUMMARY"): open(s, "a").write(f"### {kind}\n\n" + ("\n".join(f"- {n}" for n in note) or "Every step worked.") + "\n")
