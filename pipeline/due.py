"""Is a refresh due? Prints kind=auto, page, storm, full or none for the workflow.

GitHub starts timed runs late now and then, and some not at all. So the clock only knocks, every quarter of an hour, and what is done follows from the age of
what is online: new water levels, rain and radar volumes when the last ones are 50 minutes old, 20 while a flood or storm alert is out for the shore; everything
once after each of the four times a day at which the big wave and weather runs are out. run.py auto picks which of the two it is."""
import datetime as dt, json, os, re, time, urllib.request

UTC = dt.timezone.utc; BIG = [(3, 35), (9, 35), (15, 35), (21, 35)]                      # hours and minutes, UTC
ZONES = "NJZ014,NJZ020,NJZ025,NJZ026,NJC001,NJC025,NJC029"                                 # Monmouth, Ocean and Atlantic County, the shore's own zones and the counties


def slot(now: float) -> float:
    """The last of the four times that has passed."""
    d = dt.datetime.fromtimestamp(now, UTC).replace(second=0, microsecond=0); return max(t for k in (0, 1) for h, m in BIG if (t := (d - dt.timedelta(days=k)).replace(hour=h, minute=m).timestamp()) <= now)


def stamp(s) -> float:
    try: return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except (AttributeError, ValueError): return 0.0


def due(now: float, status: dict, storm: bool) -> str:
    return "auto" if stamp(status.get("full")) < slot(now) or now - stamp(status.get("built")) > (20 if storm else 50) * 60 else "none"


def get(url: str) -> bytes:
    for k in range(3):
        try: return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "njshore-refresh/1.0"}), timeout=30).read()
        except OSError as e: print("#", url.split("?")[0], repr(e)[:120]); time.sleep(4 * (k + 1))
    return b"{}"


if __name__ == "__main__":
    ev = os.environ.get("EVENT", "schedule"); now = time.time()
    if ev == "push": kind = "page"
    elif ev == "workflow_dispatch" and os.environ.get("ASKED", "knock") != "knock": kind = os.environ["ASKED"]
    else:
        st = json.loads(get(f"{os.environ['SITE_URL']}data/status.json?{int(now)}")); al = [f["properties"]["event"] for f in json.loads(get(f"https://api.weather.gov/alerts/active?zone={ZONES}")).get("features", [])]
        wet = sorted({a for a in al if re.search("flood|storm|tornado|hurricane|tropical|surge", a, re.I)}); kind = due(now, st, bool(wet)); print("# online since", st.get("built"), "; last complete one", st.get("full"), "; alerts", wet or "none")
    print("kind=" + kind)
    if o := os.environ.get("GITHUB_OUTPUT"): open(o, "a").write(f"kind={kind}\n")
