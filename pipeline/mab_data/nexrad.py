"""NEXRAD Level 2 from NOAA's open archive (AWS, run by NSF Unidata), decoded here gate by gate.

Each 0.5 degree sweep keeps what the radar recorded: 720 radials half a degree apart, 250 m gates, the original 8-bit codes.
A sweep is stored as a grey lossless WebP (rows = azimuth from north, columns = range), which a graphics chip can draw directly.
"""
import bz2, datetime as dt, io, re, struct, urllib.request
import numpy as np

BUCKET = "https://unidata-nexrad-level2.s3.amazonaws.com/"
MOM = {b"REF": "ref", b"VEL": "vel", b"SW ": "sw", b"ZDR": "zdr", b"PHI": "phi", b"RHO": "rho"}
MSG = struct.Struct(">HBBHHIHH")                          # size in half-words, channel, type, sequence, julian day, ms, segments, segment
HDR = struct.Struct(">4sIHHfBBHBBBBfBBH")                 # radial header: station, ms, day, azimuth number, azimuth, ..., spacing, status, elevation number, ..., elevation, ..., blocks


def get(url, rng=None, timeout=60):
    q = urllib.request.Request(url, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}); return urllib.request.urlopen(q, timeout=timeout).read()


def volumes(site, now=None, hours=2.0):
    """[(time, key, size)] of the volumes that began in the last `hours`, oldest first."""
    now = now or dt.datetime.now(dt.timezone.utc); out = []
    for d in sorted({(now - dt.timedelta(hours=hours + .3)).date(), now.date()}):
        after = ""
        t0 = now - dt.timedelta(hours=hours + .3)
        if d == t0.date(): after = f"&start-after={d:%Y/%m/%d}/{site}/{site}{t0:%Y%m%d_%H%M%S}"
        x = get(f"{BUCKET}?list-type=2&prefix={d:%Y/%m/%d}/{site}/{after}").decode()
        for k, n in re.findall(r"<Key>([^<]+)</Key>.*?<Size>(\d+)</Size>", x, re.S):
            m = re.search(r"([A-Z]{4})(\d{8}_\d{6})(?:_V\d\d)?(?:\.gz)?$", k)
            if m: out.append((dt.datetime.strptime(m[2], "%Y%m%d_%H%M%S").replace(tzinfo=dt.timezone.utc), k, int(n)))
    return [v for v in sorted(out) if now - dt.timedelta(hours=hours) <= v[0] <= now]


def sweeps(raw, moments=("ref", "vel", "rho", "zdr"), max_el=99.0, first_cuts=None):
    """Decode a volume file (or its first part). Yields dicts, one per elevation cut, in the order scanned."""
    p, cuts, cur, vol = 24, [], None, {}
    want = {k for k, v in MOM.items() if v in moments}
    plain = raw[28:30] != b"BZ"                              # before about 2016 the archive holds the messages unpacked
    while p + 4 <= len(raw):
        if plain: b = raw[p:]; p = len(raw)
        else:
            n = abs(struct.unpack(">i", raw[p:p + 4])[0]); p += 4
            if n == 0 or p + n > len(raw): break
            try: b = bz2.decompress(raw[p:p + n])
            except (OSError, EOFError): break
            p += n
        q = 0; L = len(b)
        while q + 28 <= L:
            size, _, typ, *_ = MSG.unpack_from(b, q + 12)
            if typ != 31: q += 2432; continue
            r = q + 28; h = HDR.unpack_from(b, r); q += 12 + 2 * size
            _, ms, day, _, az, _, _, _, sp, status, eln, _, el, _, _, nb = h
            if cur is None or cur["n"] != eln or status in (0, 3) and cur["az"]:
                if first_cuts and len(cuts) >= first_cuts: return cuts, vol
                cur = {"n": eln, "az": [], "el": [], "t": (day - 1) * 86400 + ms / 1000, "sp": sp, "m": {}, "nyq": None}; cuts.append(cur)
            i = len(cur["az"]); cur["az"].append(az); cur["el"].append(el); cur["t1"] = (day - 1) * 86400 + ms / 1000
            for k in range(min(nb, 10)):
                a = struct.unpack_from(">I", b, r + 32 + 4 * k)[0]
                if not a: continue
                a += r; kind, name = b[a:a + 1], b[a + 1:a + 4]
                if kind == b"D":
                    if name not in want or el > max_el: continue
                    ng, r0, dr = struct.unpack_from(">HHH", b, a + 8); ws = b[a + 19]; sc, of = struct.unpack_from(">ff", b, a + 20)
                    cur["m"].setdefault(MOM[name], {"g": (r0, dr), "sc": sc, "of": of, "ws": ws, "rows": []})["rows"].append((i, b[a + 28:a + 28 + ng * (ws // 8)]))
                elif name == b"RAD": cur["nyq"] = struct.unpack_from(">H", b, a + 16)[0] / 100
                elif name == b"VOL" and not vol: vol.update(lat=struct.unpack_from(">f", b, a + 8)[0], lon=struct.unpack_from(">f", b, a + 12)[0], h=struct.unpack_from(">h", b, a + 16)[0], feed=struct.unpack_from(">H", b, a + 18)[0], vcp=struct.unpack_from(">H", b, a + 40)[0])
    return cuts, vol


def grid(cut, name, gates=None):
    """720 (or 360) rows in azimuth order starting at north; missing radials stay 0 (no data)."""
    m = cut["m"][name]; az = np.array(cut["az"]); na = 720 if cut["sp"] == 1 else 360; ng = gates or max(len(d) // (m["ws"] // 8) for _, d in m["rows"])
    out = np.zeros((na, ng), np.uint8 if m["ws"] == 8 else np.uint16)
    for i, d in m["rows"]:
        v = np.frombuffer(d, np.uint8 if m["ws"] == 8 else ">u2")[:ng]; out[int(az[i] * na / 360) % na, :len(v)] = v
    # a radial that landed in its neighbour's slot leaves a hole one row wide: copy the neighbour
    hole = ~out.any(1); up, dn = np.roll(out, 1, 0), np.roll(out, -1, 0); fill = hole & up.any(1) & dn.any(1); out[fill] = up[fill]; return out
