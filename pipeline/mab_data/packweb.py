"""Turns the pipeline's web folder into the form the app is served in: smaller, and readable in pieces on a phone.

The host serves parts of picture files (HTTP Range) but only whole text files, so every tile and model-frame pack is stored as
raw bytes inside a real PNG: a tile costs its own few kilobytes instead of a whole pack, with no base64 overhead. Elevation tiles
become lossless WebP; JSON files are deflated. Nothing is rounded or dropped. Many small files share one bundle; manifest.json's
"vf" says where each logical file sits: {path: [bundle, offset, length, deflated]}.

  python -m mab_data.packweb SRC DST [--static]     SRC holds dem/, data/, eo/ as the pipeline writes them
  DST gets  data/manifest.json and the bundles data/{live,models,eo_*,radar*,suite*}-<contents>.png (each refresh) and, with
            --static, data/still.png, data/nxr.png, data/volr.png, data/front.png, data/street*.png, data/storm/f*.png, dem/p/*.png
Refreshed bundles carry a mark of their contents in their name: an unchanged one is not sent again, and new ones can be sent
ahead of the manifest that points to them.
Each family of bundles (live, models, radar, suite, eo) also holds its own index files, so one family can be swapped for its new
version while the others still wait (tools/changed.py): a refresh never has to hold old and new copies of everything at once.
"""
import base64, hashlib, io, json, os, re, shutil, struct, sys, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

W = 65534; HEAD = 43


def pack(data: bytes) -> bytes:
    """Bytes as an 8-bit grey PNG whose rows are stored, one deflate block each; the last 8 bytes hold the length."""
    n = len(data); w = min(W, n + 8); rows = max(1, -(-(n + 8) // w)); body = bytes(data) + b"\0" * (rows * w - n - 8) + struct.pack("<Q", n)
    z = [b"\x78\x01"]; ad = 1; ln = w + 1
    for r in range(rows):
        row = b"\0" + body[r * w:(r + 1) * w]; z += [struct.pack("<BHH", r == rows - 1, ln, ln ^ 0xFFFF), row]; ad = zlib.adler32(row, ad)
    z.append(struct.pack(">I", ad)); ch = lambda t, b: struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b))
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, rows, 8, 0, 0, 0, 0)) + ch(b"IDAT", b"".join(z)) + ch(b"IEND", b"")


def unpack(png: bytes, off=0, length=None) -> bytes:
    w, rows = struct.unpack(">II", png[16:24])

    def get(p, k):
        out = bytearray()
        while k > 0:
            r, c = divmod(p, w); m = min(k, w - c); s = HEAD + r * (w + 6) + 6 + c; out += png[s:s + m]; p += m; k -= m
        return bytes(out)
    if length is None: length = struct.unpack("<Q", get(rows * w - 8, 8))[0] - off
    return get(off, length)


def _dem_tile(b64):
    import numpy as np
    from PIL import Image
    raw = base64.b64decode(b64); a = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")); q = io.BytesIO()
    Image.fromarray(a).save(q, "WEBP", lossless=True, quality=75, method=4, exact=True); v = q.getvalue()
    assert (np.asarray(Image.open(io.BytesIO(v)).convert("RGB")) == a).all(); return v if len(v) < len(raw) else raw


def write(dst: Path, data: bytes):
    dst.parent.mkdir(parents=True, exist_ok=True); b = pack(data)
    if not dst.exists() or dst.read_bytes() != b: dst.write_bytes(b)
    return len(b)


class Bundle:
    """Logical files back to back in one PNG."""
    def __init__(self, name): self.name, self.b, self.ix = name, bytearray(), {}

    def add(self, path, data, z=False):
        d = zlib.compress(data, 9) if z else bytes(data); self.ix[path] = [self.name, len(self.b), len(d)] + ([1] if z else []); self.b += d

    def save(self, dst): return write(dst / self.name, bytes(self.b))

    def mark(self):
        self.name = f"{self.name[:-4]}-{hashlib.sha1(bytes(self.b)).hexdigest()[:8]}.png"; self.ix = {k: [self.name] + v[1:] for k, v in self.ix.items()}; return self


class BySort(dict):
    """Satellite tile sets, one bundle for each sort (eo/radar_north goes to data/eo_radar.png): they change on different days."""
    def add(self, path, data): k = re.match(r"eo/([a-z]+)", path)[1]; self.setdefault(k, Bundle(f"data/eo_{k}.png")).add(path, data)


b64 = lambda f: base64.b64decode(f.read_text().strip())
js = lambda o: json.dumps(o, separators=(",", ":")).encode()
STILL = ("contours.json", "mhw.json", "usgs_transects.json", "survey.json", "surfrecord.json", "timemachine.json", "oceanmask.json", "oceanmask.txt",
         "elevsrc", "waterfine", "tm/", "lines.json", "nxr/", "volr/", "houses.", "homes.", "trees.", "street/", "front/")                       # data/ files that a refresh does not touch


def dem(src: Path, dst: Path, still: Bundle, target=2.6e6, log=print):
    ix = json.loads((src / "dem/index.json").read_text()); T = ix["tiles"]; by = {}
    for k, e in T.items(): by.setdefault(e[0], []).append((e[1], k, e[2]))
    names, tiles, cur, out = [], {}, bytearray(), dst / "dem/p"; out.mkdir(parents=True, exist_ok=True); tot = 0

    def flush():
        nonlocal cur, tot
        if cur: tot += write(out / f"{names[-1]}.png", bytes(cur)); cur = bytearray()
    with ProcessPoolExecutor() as ex:
        for pi, nm in enumerate(ix["packs"]):
            txt = (src / f"dem/p/{nm}.txt").read_text(); L = sorted(by.get(pi, []))
            if not cur or len(cur) > target: flush(); names.append(nm)
            for (o, k, ln), v in zip(L, ex.map(_dem_tile, [txt[o:o + ln] for o, _, ln in L], chunksize=8)):
                if len(cur) > 1.6 * target: flush(); names.append(f"{nm}_{len(names)}")
                tiles[k] = [len(names) - 1, len(cur), len(v)]; cur += v
        flush()
    ix.update(packs=names, tiles=tiles, format="bytes in PNG", img="webp"); still.add("dem/index.json", js(ix), True); log("dem", len(names), "packs", round(tot / 1e6, 1), "MB")


def storm(src: Path, dst: Path, still: Bundle, target=2.4e6, log=print):
    S, D = src / "data/storm", dst / "data/storm"; ix = json.loads((S / "index.json").read_text()); names, tiles, cur, cache = [], {}, bytearray(), {}; tot = 0
    for k, (p, o, ln) in sorted(ix["tiles"].items(), key=lambda q: (q[1][0], q[1][1])):
        if p not in cache: cache = {p: (S / f"f_{p}.txt").read_text()}
        if not cur or len(cur) > target:
            if cur: tot += write(D / f"f{len(names) - 1}.png", bytes(cur)); cur = bytearray()
            names.append(p)
        b = base64.b64decode(cache[p][o:o + ln]); tiles[k] = [len(names) - 1, len(cur), len(b)]; cur += b
    tot += write(D / f"f{len(names) - 1}.png", bytes(cur)); ix["tiles"] = tiles; ix["packs"] = [f"f{i}.png" for i in range(len(names))]
    for f in S.iterdir():
        if f.name.startswith("f_") or f.name == "index.json": continue
        still.add(f"data/storm/{f.stem}.bin", b64(f)) if f.suffix == ".txt" else still.add(f"data/storm/{f.name}", f.read_bytes(), True)
    still.add("data/storm/index.json", js(ix), True); log("storm", len(names), "packs", round(tot / 1e6, 1), "MB")


def static(src: Path, dst: Path, log=print, dem_ix=None):
    """The parts that only change when the ground does. dem_ix: reuse an index whose packs are already written."""
    st = Bundle("data/still.png"); storm(src, dst, st, log=log)
    if dem_ix is None: dem(src, dst, st, log=log)
    else: st.add("dem/index.json", js(dem_ix), True)
    for f in sorted((src / "data").rglob("*")):
        r = f.relative_to(src / "data").as_posix()
        if f.is_file() and (f.suffix not in (".bin", ".avif") or r in ("houses.bin", "homes.bin", "trees.bin")) and r.startswith(STILL) and not r.startswith(("models/", "storm/")): st.add(f"data/{r[:-4]}.bin", b64(f)) if f.suffix == ".txt" else st.add(f"data/{r}", f.read_bytes(), f.suffix != ".bin")
    old = Bundle("data/nxr.png")                                # radar loops of past storms
    for f in sorted((src / "data/nxr").rglob("*.bin")): old.add(f"data/{f.relative_to(src / 'data').as_posix()}", f.read_bytes())
    pv = Bundle("data/volr.png")                                # whole radar volumes of past storms
    for f in sorted((src / "data/volr").glob("*.bin")): pv.add(f"data/volr/{f.name}", f.read_bytes())
    ph = [Bundle("data/street.png")]                             # air photos of the low streets, read one at a time; the host takes 32 MiB a file at most
    try: q = json.loads((src / "data/street/index.json").read_text()); later = {f"p_{t}.avif" for t in q["tiles"][q.get("first", len(q["tiles"])):]}
    except Exception: later = set()                              # noqa: BLE001 - only the order depends on it
    for f in sorted((src / "data/street").glob("p_*.avif"), key=lambda f: (f.name in later, f.name)):      # a further region's photos come after the first's, so the first bundle stays as it is
        if ph[-1].b and len(ph[-1].b) + f.stat().st_size > 24e6: ph.append(Bundle(f"data/street{len(ph)}.png"))
        ph[-1].add(f"data/street/{f.name}", f.read_bytes())
    fr = Bundle("data/front.png")                                # the beachfront: ground, photos and what stands on it, read tile by tile
    if (src / "data/front/front.bin").exists(): fr.add("data/front/front.bin", (src / "data/front/front.bin").read_bytes())
    shutil.rmtree(dst / "data/aerial", ignore_errors=True)
    n = st.save(dst); more = {b.name: b.save(dst) for b in [old, pv, fr, *ph] if b.ix}; vf = {**st.ix, **old.ix, **pv.ix, **fr.ix}; [vf.update(b.ix) for b in ph]; (dst / "data/still.json").write_text(json.dumps({**vf, "_size": {st.name: n, **more}})); log("still", len(st.ix), "files", round(n / 1e6, 1), "MB;", {k: round(v / 1e6, 1) for k, v in more.items()})


ROOM = 91.5e6                                                     # all that a refresh writes: with the still files the app's host takes 268 MB in all


def tilesets(o, src: Path, eo: Bundle, live: Bundle):
    """eo.json: every {path, packs, tiles} set goes to the satellite bundle, every "x.txt" mask to the live one."""
    if isinstance(o, dict):
        if {"path", "packs", "tiles"} <= o.keys() and isinstance(o["tiles"], dict):
            cur, tiles, cache = bytearray(), {}, {}
            zs = ("10/", "11/", "12/", "13/") if o["path"].startswith("eo/radar") else ("14/",) if o["path"].startswith("eo/pass/") else None      # the radar sees in squares of 65 ft: 50 ft a dot is enough; a strip along the beach is looked at close up only
            for k, (p, a, ln) in sorted(((k, v) for k, v in o["tiles"].items() if zs is None or k.startswith(zs)), key=lambda q: (q[1][0], q[1][1])):
                if p not in cache: cache = {p: (src / o["path"] / f"{o['packs'][p]}.txt").read_text()}
                b = base64.b64decode(cache[p][a:a + ln]); tiles[k] = [0, len(cur), len(b)]; cur += b
            eo.add(o["path"] + "/all.bin", cur); return {**o, "packs": ["all.bin"], "tiles": tiles}
        return {k: tilesets(v, src, eo, live) for k, v in o.items()}
    if isinstance(o, list): return [tilesets(v, src, eo, live) for v in o]
    if isinstance(o, str) and o.endswith(".txt") and (src / "data" / o).exists():
        q = f"data/{o[:-4]}.bin"
        if q not in live.ix and not o.startswith(STILL): live.add(q, b64(src / "data" / o))
        return o[:-4] + ".bin"
    return o


def model(j: Path, src: Path, mo: Bundle, live: Bundle):
    m = json.loads(j.read_text()); R = src / "data/models"; packs, txt = {}, {}
    for f in m.get("files", []):
        q = f["file"][:-4] + ".bin"; cur = packs.setdefault(q, bytearray())
        if f["file"] not in txt: txt[f["file"]] = (R / f["file"]).read_text().strip()
        t = txt[f["file"]]; b = base64.b64decode(t[f["off"]:f["off"] + f["len"]] if f.get("off") is not None else t); f.update(file=q, off=len(cur), len=len(b)); cur += b
    for q, b in packs.items(): mo.add(f"data/models/{q}", b)
    for k in ("edge", "hist"):
        if m.get(k) and m[k].get("file", "").endswith(".txt"): q = m[k]["file"][:-4] + ".bin"; mo.add(f"data/models/{q}", b64(R / m[k]["file"])); m[k]["file"] = q
    mo.add(f"data/models/{j.name}", js(m), True)


def live(src: Path, dst: Path, log=print):
    """Everything a refresh writes: the live files, the model frames, the satellite pictures, and the manifest that finds them."""
    lv, mo, eo = Bundle("data/live.png"), Bundle("data/models.png"), BySort()
    for j in sorted((src / "data/models").glob("*.json")): model(j, src, mo, lv)
    ei = Bundle("data/eo_index.png"); ei.add("data/eo.json", js(tilesets(json.loads((src / "data/eo.json").read_text()), src, eo, ei)), True)
    for f in sorted((src / "data").rglob("*")):
        r = f.relative_to(src / "data").as_posix()
        if not f.is_file() or r in ("manifest.json", "eo.json", "passes.json", "nx/index.json", "mx/index.json", "vol/index.json") or r.startswith(("models/", "storm/", "aerial/", "x/") + STILL): continue
        if f.suffix == ".json": lv.add(f"data/{r}", f.read_bytes(), True)
        elif f.suffix == ".txt" and f"data/{r[:-4]}.bin" not in {**lv.ix, **ei.ix}: lv.add(f"data/{r[:-4]}.bin", b64(f))
        elif r == "mix.bin": lv.add("data/mix.bin", f.read_bytes(), True)              # street chances: mostly zeros
    B = []
    for name, sub in (("radar", "nx"), ("suite", "mx"), ("vol", "vol")):  # raw frame files of the radar and weather-model tabs and whole radar volumes, as they are; the host takes 32 MiB a file at most
        b, k = Bundle(f"data/{name}.png"), 0
        if (src / "data" / sub / "index.json").exists(): b.add(f"data/{sub}/index.json", (src / "data" / sub / "index.json").read_bytes(), True)
        for f in sorted((src / "data" / sub).glob("*.bin")):
            if b.b and len(b.b) + f.stat().st_size > 24e6: B.append(b); k += 1; b = Bundle(f"data/{name}{k}.png")
            b.add(f"data/{sub}/{f.name}", f.read_bytes())
        if b.ix: B.append(b)
    if (src / "data/passes.json").exists():                     # as many passes along the beach, the newest first, as the rest leaves room for: a wide storm fills the radar
        P_ = json.loads((src / "data/passes.json").read_text()); room = ROOM - sum(len(b.b) for b in [*B, lv, mo, ei, *eo.values()])
        for q in P_["passes"]:
            if not q.get("tiles"): continue
            n = sum(v[2] for k, v in q["tiles"]["tiles"].items() if k.startswith("14/")) * 3 // 4; room = room - n if n <= room else 0
            if not room: q.pop("tiles"); q["old"] = 1
        ei.add("data/passes.json", js(tilesets(P_, src, eo, ei)), True)
    B = [lv, mo, ei, *eo.values(), *B]; [b.mark() for b in B]; now = {b.name for b in B}
    for old in (dst / "data").glob("*.png"):
        if re.fullmatch(r"(live|models|eo|eo_[a-z]+|radar\d*|suite\d*|vol\d*)(-[0-9a-f]{8})?\.png", old.name) and f"data/{old.name}" not in now: old.unlink()
    n = [b.save(dst) for b in B]; man = json.loads((src / "data/manifest.json").read_text())
    vf = json.loads((dst / "data/still.json").read_text()); known = vf.pop("_size", {}); [vf.update(b.ix) for b in B]; size = lambda b: (dst / b).stat().st_size if (dst / b).exists() else known[b]
    names = sorted({v[0] for v in vf.values()}); man["bundles"] = names; man["bsize"] = [size(b) for b in names]; man["vf"] = {k: [names.index(v[0])] + v[1:] for k, v in sorted(vf.items())}
    sc = os.environ.get("MAB_SCHEDULE", "")          # when the next updates come
    if os.path.exists(sc): man["sched"] = json.loads(open(sc).read())
    (dst / "data/manifest.json").write_bytes(js(man)); log("live", len(lv.ix), "files; bundles", [round(x / 1e6, 1) for x in n], "MB; manifest", round(len(js(man)) / 1e3), "KB")


if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; s, d = Path(a[0]), Path(a[1])
    if "--static" in sys.argv: static(s, d)
    live(s, d)
