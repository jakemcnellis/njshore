"""Refresh the viewer data.

  python -m mab_data.refresh --daily          models + buoys + tides + coastal change forecast + new satellite passes (~10 min)
  python -m mab_data.refresh --full           everything above plus the bathymetry tile pyramid (~20 min, ~115 MB)
  python -m mab_data.refresh --only nwps hrrr  just those pieces

Output goes to $MAB_DATA/web (default ./mab_build/web): copy data/ and eo/ next to index.html and republish. The elevation
tiles are written where $MAB_DEM_DIR points (the viewer's dem/ folder), else to web/dem.
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path
import os
import json
import time

from . import build_web, dem, models, obs, shoreline
from .config import PATHS

DEFAULT_MODELS = ["nwps", "gfswave", "ecwam", "hrrr", "rrfs", "gfs"]


STORM_SOURCES = [
    ("Storm surge, streets and drains", "Tide gauge readings, flood stages and forecasts", "NOAA National Weather Service (NWPS)", "8 gauges", "https://water.noaa.gov/"),
    ("Storm surge, streets and drains", "Bay water levels since 2016 (NAVD88)", "USGS New Jersey Water Science Center", "6-min", "https://waterdata.usgs.gov/nwis"),
    ("Storm surge, streets and drains", "P-ETSS storm surge ensemble", "NOAA NWS", "10%, mean, 90%", "https://slosh.nws.noaa.gov/petss/"),
    ("Storm surge, streets and drains", "Rain, gust and cloud forecast grid, alerts", "NOAA National Weather Service, Mount Holly", "2.5 km, hourly", "https://www.weather.gov/phi/"),
    ("Storm surge, streets and drains", "Rain forecast of the national rain desk (QPF)", "NOAA Weather Prediction Center", "2.5 km, 6-hourly", "https://www.wpc.ncep.noaa.gov/qpf/qpf2.shtml"),
    ("Storm surge, streets and drains", "National Blend of Models, rain", "NOAA NWS", "2.5 km", "https://vlab.noaa.gov/web/mdl/nbm"),
    ("Storm surge, streets and drains", "Rain of HRRR, RRFS, HRRRCast, GFS, GEFS, AIGFS", "NOAA", "3 km to 0.25 degrees", "https://registry.opendata.aws/collab/noaa/"),
    ("Storm surge, streets and drains", "Rain of IFS, ENS, AIFS and AIFS ENS. Contains modified ECMWF open data, CC BY 4.0", "ECMWF", "0.25 degrees", "https://www.ecmwf.int/en/forecasts/datasets/open-data"),
    ("Storm surge, streets and drains", "Rain of HRDPS and GDPS. Data source: Environment and Climate Change Canada", "Environment and Climate Change Canada", "2.5 and 15 km", "https://eccc-msc.github.io/open-data/"),
    ("Storm surge, streets and drains", "Rain of ICON. Source: Deutscher Wetterdienst", "DWD", "13 km", "https://opendata.dwd.de/"),
    ("Storm surge, streets and drains", "Rain of the Met Office global model. Contains Met Office data, CC BY-SA 4.0", "Met Office", "10 km", "https://registry.opendata.aws/met-office-global-deterministic/"),
    ("Storm surge, streets and drains", "Rain that has fallen: gauges on the tide stations", "USGS New Jersey Water Science Center", "5 gauges, 6-min", "https://waterdata.usgs.gov/nwis"),
    ("Storm surge, streets and drains", "Rain that has fallen: radar and gauges (MRMS)", "NOAA NSSL / NCEP", "1 km, hourly", "https://registry.opendata.aws/noaa-mrms-pds/"),
    ("Storm surge, streets and drains", "Daily rain gauges, for the test of the rain blend and the bay", "NOAA ACIS: CoCoRaHS volunteers, NWS stations", "46 gauges", "https://www.rcc-acis.org/"),
    ("Storm surge, streets and drains", "STOFS-2D-Global and STOFS-3D-Atlantic water levels", "NOAA Office of Coast Survey / NWS", "at the tide gauges, 6-min", "https://registry.opendata.aws/noaa-gestofs/"),
    ("Storm surge, streets and drains", "River stages and flows, National Water Model", "USGS; NOAA Office of Water Prediction", "4 gauges", "https://water.noaa.gov/"),
    ("Storm surge, streets and drains", "To fit the rivers: hourly rain since 2010 (AORC 1.1) and the land each gauge drains", "NOAA Office of Water Prediction; USGS Network-Linked Data Index", "1 km", "https://registry.opendata.aws/noaa-nws-aorc/"),
    ("Storm surge, streets and drains", "Rain of the past four months on the land of the rivers (ACIS, NRCC grid)", "NOAA Regional Climate Centers", "5 km, daily", "https://www.rcc-acis.org/"),
    ("Storm surge, streets and drains", "Official flood reports, for the check of the street model", "NOAA NCEI Storm Events Database", "since 2012", "https://www.ncdc.noaa.gov/stormevents/"),
    ("Storm surge, streets and drains", "Fire houses and first aid squads", "USGS National Structures Dataset (The National Map)", "points", "https://www.usgs.gov/programs/national-geospatial-program/national-map"),
    ("Storm surge, streets and drains", "Local storm reports", "NOAA National Weather Service, Mount Holly", "places to about a mile", "https://www.weather.gov/phi/"),
    ("Storm surge, streets and drains", "Storm drains: MS4 inlets and outfalls. " + "This map was developed using New Jersey Department of Environmental Protection Geographic Information System digital data, but this secondary product has not been verified by NJDEP and is not state-authorized or endorsed.", "NJDEP", "as filed by towns", "https://mapsdep.nj.gov/arcgis/rest/services/Applications/MS4_Map/MapServer"),
    ("Storm surge, streets and drains", "Signs and landmarks on our streets, to place a photo (CDLA-Permissive 2.0; Foursquare entries Apache 2.0, AllThePlaces CC0)", "Overture Maps Foundation, places", "December 2026", "https://docs.overturemaps.org/guides/places/"),
    ("Storm surge, streets and drains", "Road centerlines (street names and lines)", "NJ Office of Information Technology, Office of GIS", "street blocks", "https://njogis-newjersey.opendata.arcgis.com/"),
    ("Storm surge, streets and drains", "Bare-earth lidar: USGS 3DEP 2014-2018, NOAA NGS post-Sandy 2013-14", "USGS via Microsoft Planetary Computer; NOAA Digital Coast", "1 m, used at 3.7 m", "https://www.usgs.gov/3d-elevation-program"),
    ("Beach surveys", "Airborne topobathy lidar of the oceanfront, ten surveys 2010-2022", "USACE JALBTCX, NOAA NGS, USGS via NOAA Digital Coast", "1 m", "https://registry.opendata.aws/noaa-coastal-lidar/"),
    ("Sand and dunes in storms", "Dunes days before and after Hurricane Sandy: EAARL-B lidar of 26 Oct and 1 to 5 Nov 2012, Data Series 767", "USGS", "1 m", "https://pubs.usgs.gov/ds/767/"),
    ("Sand and dunes in storms", "Every storm since 1991: waves at buoys 44025 and 44009, water at the Atlantic City gauge", "NOAA NDBC and CO-OPS", "hourly", "https://www.ndbc.noaa.gov/station_history.php?station=44025"),
    ("Sand and dunes in storms", "A surf model was learnt on the Field Research Facility's beach surveys, waves and water levels at Duck, North Carolina, 2001 to 2026. It did well there and not in New Jersey, so the app shows only how it scored", "U.S. Army Corps of Engineers, Field Research Facility, Coastal and Hydraulics Laboratory", "70 lines, 21 storms tried", "https://frfdataportal.erdc.dren.mil/"),
    ("Sand and dunes in storms", "Ten years of the water's edge, every clear pass since 2017: contains modified Copernicus Sentinel data. Dates of pumped sand: the papers and the Stockton Coastal Research Center's reports, linked at each beach", "ESA Copernicus; worked out by this app", "100 m of coast, by the month", "https://registry.opendata.aws/sentinel-2-l2a-cogs/"),
    ("Sand and dunes in storms", "Where the sandbars lie, every clear pass since 2017: contains modified Copernicus Sentinel data", "ESA Copernicus; worked out by this app", "about 0.6 mile of coast, every few days", "https://registry.opendata.aws/sentinel-2-l2a-cogs/"),
    ("Sand and dunes in storms", "Methods: Storm Erosion Index (Miller and Livermont 2008; its New Jersey record and thresholds, Lemke and Miller 2021), wave runup (Stockdon and others 2006), dune attack (Larson and others 2004)", "published papers; worked out by this app", "", "https://doi.org/10.3390/jmse9121428"),
    ("3-D waves", "Aerial photo on the beachfront, spring 2025. Source: NJ Office of Information Technology, Office of GIS. A derived product, not an original NJOGIS photo: recoloured so that dry sand matches, that day's water left out, cut and recompressed by this app", "New Jersey Statewide Digital Aerial Imagery Catalog on AWS, accessed December 25, 2026", "0.15 m, used at 0.5 m", "https://registry.opendata.aws/nj-imagery"),
    ("3-D waves", "Ground of the beachfront: USGS 3DEP lidar 2018 and 2019, USACE and NOAA topobathy lidar 2010 to 2022, the newest at every spot", "USGS; USACE and NOAA NGS via NOAA Digital Coast", "1 m", "https://registry.opendata.aws/noaa-coastal-lidar/"),
    ("3-D waves", "Piers, boardwalks, walkovers, fences, walls, rides and breakwaters: Overture Maps (ODbL), cut down by this app; the cut-down copy is under the same licence", "Overture Maps Foundation; © OpenStreetMap contributors", "December 2026", "https://docs.overturemaps.org/attribution/"),
    ("3-D waves", "Groins and jetties: NOAA Continually Updated Shoreline Product, and ridges this app found in the lidar", "NOAA National Geodetic Survey", "", "https://geodesy.noaa.gov/CUSP/"),
    ("3-D waves", "The beach as it is now: water's edge and sandbars from Sentinel-2 (contains modified Copernicus Sentinel data); dune cliffs worked out from the state's storm inspections", "ESA Copernicus; NJ Department of Environmental Protection as reported by Patch and NJ 101.5", "10 m; by town", "https://nj1015.com/nj-beach-erosion-thanksgiving-storm/"),
    ("3-D waves", "House footprints: Overture Maps (ODbL), cut down by this app; the cut-down copy is under the same licence", "Overture Maps Foundation; © OpenStreetMap contributors, Microsoft and others", "18,435 buildings", "https://docs.overturemaps.org/attribution/"),
    ("3-D waves", "House heights and roof shapes: lidar height above ground, flown 2018", "USGS 3DEP via Microsoft Planetary Computer", "2 m", "https://planetarycomputer.microsoft.com/dataset/3dep-lidar-hag"),
    ("3-D waves", "Waves at the highest water of past storms: buoys 44025 (Sandy) and 44091 (the rest)", "NOAA National Data Buoy Center", "hourly", "https://www.ndbc.noaa.gov/"),
    ("3-D streets, buildings and ways out", "Aerial photo along the low streets, 2020, cut and recompressed by this app. Source: NJ Office of Information Technology, Office of GIS", "NJOGIS tile service", "0.46 m", "https://maps.nj.gov/arcgis/rest/services/Basemap/Orthos_Natural_2020_NJ_WM/MapServer"),
    ("3-D streets, buildings and ways out", "Building footprints: Overture Maps (ODbL), cut down by this app; the cut-down copy is under the same licence", "Overture Maps Foundation; © OpenStreetMap contributors, Microsoft and others", "95,089 buildings", "https://docs.overturemaps.org/attribution/"),
    ("3-D streets, buildings and ways out", "Building heights, roof shapes and trees: lidar height above ground, flown 2018", "USGS 3DEP via Microsoft Planetary Computer", "2 m", "https://planetarycomputer.microsoft.com/dataset/3dep-lidar-hag"),
    ("3-D streets, buildings and ways out", "Road network with classes, one-way flags, bridge levels and house numbers", "NJ Office of Information Technology, Office of GIS", "46,395 road pieces", "https://njogis-newjersey.opendata.arcgis.com/"),
    ("3-D streets, buildings and ways out", "Hospital positions", "Overture Maps Foundation, places", "4 hospitals", "https://docs.overturemaps.org/attribution/"),
    ("3-D streets, buildings and ways out", "Local place names", "USGS Geographic Names Information System", "285 places", "https://www.usgs.gov/us-board-on-geographic-names/domestic-names"),
    ("3-D streets, buildings and ways out", "Rain that cannot drain: bare-earth lidar, and runoff by the curve number method (TR-55)", "USGS 3DEP via Microsoft Planetary Computer; method USDA NRCS", "1.8 m", "https://www.usgs.gov/3d-elevation-program"),
]


def sources_list(model_ids):
    mm = {m: json.load(open(PATHS.web_models / f"{m}.json")) for m in model_ids if (PATHS.web_models / f"{m}.json").exists()}
    run = lambda m: (mm[m]["cycle"].replace("T", " ").replace(":00Z", "Z") + " run") if m in mm else ""
    di = json.load(open(PATHS.web_dem / "index.json")) if (PATHS.web_dem / "index.json").exists() else {"counts": {}}
    s = [
        ("Seafloor and land elevation", "CUDEM 1/9 arc-second topobathy (ncei19)", "NOAA NCEI", "~3 m", "https://www.ncei.noaa.gov/products/coastal-elevation-models"),
        ("Seafloor and land elevation", "CUDEM 1/3 arc-second (ncei13)", "NOAA NCEI", "~10 m", "https://www.ncei.noaa.gov/products/coastal-elevation-models"),
        ("Seafloor and land elevation", "Coastal Relief Model 2023", "NOAA NCEI", "1 arc-second (~30 m)", "https://www.ncei.noaa.gov/products/coastal-relief-model"),
        ("Seafloor and land elevation", "ETOPO 2022 bedrock elevation", "NOAA NCEI", "15 arc-second", "https://www.ncei.noaa.gov/products/etopo-global-relief-model"),
        ("Waves", "MAB-HR (this project): ray-traced 128 m field, buoy-corrected, fetch-limited bay chop", "GFS-Wave + NDBC 44091 + HRRR/RRFS/GFS over CUDEM/BlueTopo", "128 m", ""),
        ("Waves", "NWPS (SWAN)", "NOAA/NWS WFOs MHX, AKQ, PHI, OKX, BOX", "1.0–1.8 km", "https://polar.ncep.noaa.gov/nwps/"),
        ("Waves", "GFS-Wave (WAVEWATCH III)", "NOAA/NCEP", "0.16°", "https://registry.opendata.aws/noaa-gfs-bdp-pds/"),
        ("Waves", "GEFS-Wave ensemble (31 runs) at the buoys, with this app's tested band", "NOAA/NCEP", "3-hourly, 10 days", "https://registry.opendata.aws/noaa-gefs/"),
        ("Waves", "ECMWF IFS wave model (WAM)", "ECMWF open data", "0.25°", "https://www.ecmwf.int/en/forecasts/datasets/open-data"),
        ("Wind (short-range, convection-allowing)", "HRRR", "NOAA/NCEP", "3 km", "https://registry.opendata.aws/noaa-hrrr-pds/"),
        ("Wind (short-range, convection-allowing)", "RRFS", "NOAA/NCEP", "3 km", "https://nomads.ncep.noaa.gov/pub/data/nccf/com/rrfs/"),
        ("Wind (short-range, convection-allowing)", "GFS", "NOAA/NCEP", "0.25° (to 5 days)", "https://registry.opendata.aws/noaa-gfs-bdp-pds/"),
        ("Wind (short-range, convection-allowing)", "GEFS ensemble (31 runs) off the shore, as a chance this app has tested", "NOAA/NCEP", "0.5°, 6-hourly, 5 days", "https://registry.opendata.aws/noaa-gefs/"),
        ("Wind (short-range, convection-allowing)", "Wind readings at four places since 2021, to learn that chance from", "NOAA Integrated Surface Database (ISD), accessed January 2, 2027", "hourly", "https://registry.opendata.aws/noaa-isd/"),
        ("Surf forecast inputs", "USACE NCMP topobathy lidar 2017 / 2020 / 2022", "USACE JALBTCX via NOAA Digital Coast", "1 m", "https://registry.opendata.aws/noaa-coastal-lidar/"),
        ("Surf forecast inputs", "BlueTopo", "NOAA Office of Coast Survey", "4 m", "https://nauticalcharts.noaa.gov/data/bluetopo.html"),
        ("Surf forecast inputs", "TIGER/Line roads and places (street names)", "US Census Bureau", "2024", "https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html"),
        ("Observations", "NDBC buoys", "NOAA NDBC", "hourly", "https://www.ndbc.noaa.gov/"),
        ("Observations", "Tide gauges", "NOAA CO-OPS", "6-min, NAVD88", "https://tidesandcurrents.noaa.gov/"),
        ("Shoreline and coastal change", "Total Water Level and Coastal Change Forecast", "USGS / NOAA", "beach sites, 6 days", "https://coastal.er.usgs.gov/hurricanes/research/twlviewer/"),
        ("Shoreline and coastal change", "National Assessment of Shoreline Change", "USGS", "50 m transects", "https://pubs.usgs.gov/of/2010/1119/"),
        ("Shoreline and coastal change", "Sentinel-2 L2A satellite shorelines", "ESA Copernicus via Element 84 Earth Search", "10 m pixels", "https://earth-search.aws.element84.com/v1"),
        ("Water temperature", "MUR SST analysis v4.1 (background). These data were provided by JPL under support by NASA MEaSUREs program.", "NASA JPL via NOAA ERD ERDDAP", "0.01°, daily", "https://podaac.jpl.nasa.gov/dataset/MUR-JPL-L4-GLOB-v4.1"),
        ("Water temperature", "ACSPO L3S-LEO night SST, VIIRS + AVHRR (same-night detail). These data were provided by GHRSST and NOAA.", "NOAA NESDIS via NOAA CoastWatch ERDDAP", "0.02°, 2 passes a night", "https://coastwatch.noaa.gov/erddap/griddap/noaacwLEOACSPOSSTL3SnrtAMNight.html"),
        ("Water temperature", "Ocean surface currents from shore radars (HF radar, 6 km, hourly); not for legal use", "Rutgers University Center for Ocean Observing Leadership and MARACOOS; funded by U.S. IOOS", "6 km, hourly", "https://hfr.marine.rutgers.edu/erddap/griddap/realtime_maracoos_6km_totals_qartod.html"),
        ("Water temperature", "Glider near-surface temperature (level and checks)", "Rutgers University COOL glider team; deployments supported by NJ DEP", "top 2.5 m", "https://slocum-data.marine.rutgers.edu/erddap/"),
        ("Seafloor", "Depth from wave speed: Sentinel-2 swell crests between bands (experimental)", "ESA Copernicus via Element 84 Earth Search; NDBC 44091", "800 m windows, every 3rd street", "https://earth-search.aws.element84.com/v1"),
        ("Seafloor", "Barnegat Inlet condition survey 2026-09-29 (one-off check)", "USACE Philadelphia District, eHydro", "channel soundings", "https://ehydroprod.blob.core.usgovcloudapi.net/ehydro-surveys/CENAP/CENAP_DIS_BI_01_BIE_20260929_CS.ZIP"),
        ("Shoreline and coastal change", "Sandbars from Sentinel-2 wave-breaking foam (experimental)", "ESA Copernicus via Element 84 Earth Search; NDBC 44091", "10 m pixels, last 45 days", "https://earth-search.aws.element84.com/v1"),
    ]
    if (PATHS.web_data / "surge.json").exists():
        s += STORM_SOURCES
    if (PATHS.web_data / "nx/index.json").exists():
        s += [("Radar", "NEXRAD Level 2, Fort Dix (KDIX), Dover (KDOX) and Upton (KOKX)", "NOAA NWS, served by NSF Unidata on AWS", "250 m x 0.5 degrees", "https://registry.opendata.aws/noaa-nexrad/"),
              ("Radar", "MRMS mosaic of all radars, and rain totals", "NOAA NSSL / NCEP", "1 km, 2 min", "https://registry.opendata.aws/noaa-mrms-pds/"),
              ("Radar", "State and county lines; towns", "US Census Bureau (via us-atlas); Natural Earth", "1:10 million", "https://www.census.gov/geographies/mapping-files/time-series/geo/carto-boundary-file.html")]
    if (PATHS.web_data / "mx/index.json").exists():
        s += [("Weather models", m["name"], m["by"], m["res"], m["url"]) for m in json.load(open(PATHS.web_data / "mx/index.json"))["models"]] + [("Weather models", "Airport winds (ISD), rain gauges (GHCN-Daily) and radar rain (MRMS), for the dates and chances in this tab", "NOAA NCEI, NSSL and NCEP", "2021 to 2026", "https://registry.opendata.aws/collab/noaa/")]
    out = [dict(group=g, name=n, by=b, res=r, url=u, when="") for g, n, b, r, u in s]
    sm = mm.get("sst") or {}
    for o in out:
        if o["name"].startswith("MUR SST") and sm.get("newest_mur"):
            o["when"] = "newest " + sm["newest_mur"][:10]
        if o["name"].startswith("ACSPO") and sm.get("newest_obs"):
            o["when"] = "newest night " + sm["newest_obs"][:10]
        if o["name"].startswith("Depth from wave speed"):
            try:
                wm = json.load(open(PATHS.web_data / "wavedepth.json"))["meta"]
                o["when"] = f"{wm['passes']} passes, {wm['first'][:4]}-{wm['last'][:4]}; last {wm['last'][:4]}-{wm['last'][4:6]}-{wm['last'][6:]}"
            except Exception:  # noqa: BLE001 - not built yet
                pass
        if o["name"].startswith("Barnegat Inlet condition survey"):
            o["when"] = "surveyed 2026-09-29"
    for o in out:
        key = {"MAB-HR (this project): ray-traced 128 m field, buoy-corrected, fetch-limited bay chop": "hr", "NWPS (SWAN)": "nwps", "GFS-Wave (WAVEWATCH III)": "gfswave", "ECMWF IFS wave model (WAM)": "ecwam", "HRRR": "hrrr", "RRFS": "rrfs", "GFS": "gfs"}.get(o["name"])
        if key:
            o["when"] = run(key)
    return out + eo_sources()


def eo_sources():
    """Satellite layers and land lidar for the focus box, each with the date of what it shows (from data/eo.json)."""
    p = PATHS.web_data / "eo.json"
    if not p.exists():
        return []
    E = json.load(open(p)); pc = "https://planetarycomputer.microsoft.com/dataset/"
    hm = lambda t: t.replace("T", " ")[:16] + " UTC"; out = []
    names = {"focus": "Manasquan Inlet to Little Egg Inlet", "north": "Sea Girt to Sandy Hook", "south1": "Brigantine to Ocean City", "south2": "Ocean City to Cape May"}
    for k, B in [("focus", E)] + list((E.get("boxes") or {}).items()):     # every coast stretch, each with its own dates
        g = f"Satellite, {names.get(k, k)}"
        if B.get("photo"):
            P = B["photo"]; out.append(dict(group=g, name=f"Newest photo ({P['platform']})", by=P["src"], res=P["res"], url="https://earth-search.aws.element84.com/v1" if "Element" in P["src"] else pc + ("sentinel-2-l2a" if "Sentinel" in P["platform"] else "landsat-c2-l2"), when=hm(P["datetime"])))
        if B.get("radar"):
            R = B["radar"]; out.append(dict(group=g, name=f"Newest radar pass ({R['platform']}, {R.get('pol', 'VV')})", by=R["src"], res=R["res"], url=pc + "sentinel-1-rtc", when=hm(R["datetime"])))
        if B.get("water"):
            W = B["water"]; out.append(dict(group=g, name="Water / land mask (NDWI, with MNDWI for surf foam)", by="Sentinel-2 L2A and Landsat Collection 2 Level-2 via Microsoft Planetary Computer",
                                            res="~15 m", url=pc + "sentinel-2-l2a", when=f"{len(W['scenes'])} clear scenes, {W['first']} to {W['last']}"))
        if (B.get("water") or {}).get("fine"):
            F = B["water"]["fine"]
            out.append(dict(group=g, name=f"Beach edges close up ({F['n']} cells split into 8 x 8 parts)",
                            by=F.get("credit", "Source: NJ Office of Information Technology, Office of GIS.") + " 2025 orthophotos via the New Jersey Statewide Digital Aerial Imagery Catalog (registry.opendata.aws/nj-imagery). " + F.get("derivative", ""),
                            res="6-inch photo; parts ~1.9 m", url="https://registry.opendata.aws/nj-imagery", when="winter 2025 (flight dates not yet published)"))
        if B.get("wet") and not B["wet"].get("error"):
            Wt = B["wet"]; st = (Wt.get("tide") or {}).get("station", "Atlantic City")
            out.append(dict(group=g, name="Wet and dry sand on the ocean beach (experimental)", by=f"Sentinel-1 RTC; tide from NOAA CO-OPS {st}", res="10 m", url=pc + "sentinel-1-rtc", when=hm(Wt["datetime"])))
    try:
        lk = json.loads((PATHS.web_data / "looks.json").read_text())
        out.append(dict(group="Satellite, every day and every half hour", name="Clouds: GOES-19 GeoColor (NOAA, CIRA)", by=lk["src"], res="about 1 km", url="https://www.earthdata.nasa.gov/engage/open-data-services-software/earthdata-developer-portal/gibs-api", when=hm(lk["clouds"]["f"][-1][0])))
        out.append(dict(group="Satellite, every day and every half hour", name="The coast every day: VIIRS on NOAA-20 and NOAA-21, true colour, brightened by this app", by=lk["src"], res="250 m", url="https://www.earthdata.nasa.gov/engage/open-data-services-software/earthdata-developer-portal/gibs-api", when=lk["days"]["f"][-1][0]))
    except Exception:  # noqa: BLE001 - not built yet
        pass
    out.append(dict(group="Satellite, every pass along the beach", name="Strips and the water's edge of every Sentinel-2 pass: contains modified Copernicus Sentinel data", by="ESA Copernicus via Element 84 Earth Search; cut and worked out by this app", res="10 m", url="https://registry.opendata.aws/sentinel-2-l2a-cogs/", when="every 2 to 5 days"))
    if E.get("elev"):
        el = E["elev"]; c = el.get("copernicus") or {}
        out.append(dict(group="Seafloor and land elevation", name="USGS 3DEP lidar, bare earth, on land and dunes (Manasquan Inlet to Little Egg Inlet)", by="USGS via Microsoft Planetary Computer",
                        res="2 m, shown at ~3.7 m", url=pc + "3dep-lidar-dtm", when="; ".join(el.get("lidar_projects", []))))
        out.append(dict(group="Seafloor and land elevation", name="Copernicus GLO-30 DEM (fills only land the surveys lack)", by="ESA / Airbus via Microsoft Planetary Computer", res="30 m",
                        url=pc + "cop-dem-glo-30", when=f"2011-15 radar, released 2021; {c.get('offset_m')} m to NAVD88; {c.get('filled_px', 0)} cells filled"))
    return out


def _utc(ts=None):
    return (ts or dt.datetime.now(dt.timezone.utc)).strftime("%Y-%m-%dT%H:%MZ")


def load_checks():
    """When each refresh step last finished without error (kept outside web/, so a partial refresh keeps the others)."""
    try:
        return json.load(open(PATHS.root / "checks.json"))
    except Exception:
        return {}


def _iso(s):
    """'2026-12-14 01:40', '2026-12-14T01:40Z', '2026-12-14' -> '2026-12-14T01:40Z' (or '' when unreadable)."""
    import pandas as pd
    try:
        t = pd.Timestamp(str(s).replace("Z", ""))
        return (t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")).strftime("%Y-%m-%dT%H:%MZ")
    except Exception:
        return ""


def fresh_list(have, checks):
    """One row per live layer: what it shows (model run, newest reading, newest satellite pass) and when the pipeline last
    pulled it. Static layers (surveys, lidar, historical change) are left out: their dates are on the sources list."""
    rows = []
    add = lambda id, group, name, step, data, what: rows.append(dict(id=id, group=group, name=name, checked=checks.get(step, ""), data=_iso(data) if data else "", what=what))
    load = lambda p: json.load(open(p)) if p.exists() else None
    mm = {m: load(PATHS.web_models / f"{m}.json") for m in have}
    for m, g, n in [("hr", "Waves", "MAB-HR 128 m (this project)"), ("nwps", "Waves", "NWPS"), ("gfswave", "Waves", "GFS-Wave"), ("ecwam", "Waves", "ECMWF waves"),
                    ("hrrr", "Wind", "HRRR"), ("rrfs", "Wind", "RRFS"), ("gfs", "Wind", "GFS")]:
        if mm.get(m):
            add(m, g, n, m, mm[m].get("cycle"), "run")
    B = load(PATHS.web_data / "breaks.json")
    if B:
        add("surf", "Surf", "Street-by-street surf forecast", "surf", B["meta"].get("wave_cycle"), "wave run")
    bu = load(PATHS.web_data / "buoys.json")
    if bu:
        ts = [_iso((b.get("latest") or {}).get(k)) for b in bu for k in ("WVHT_t", "WSPD_t") if (b.get("latest") or {}).get(k)]
        add("buoys", "Observations", f"Buoys ({sum(1 for b in bu if b.get('latest'))} reporting)", "obs", max([t for t in ts if t], default=""), "newest reading")
    td = load(PATHS.web_data / "tides.json")
    if td:
        ts = [_iso(t["obs"]["time"][i]) for t in td if t.get("obs") for i in [max((k for k, v in enumerate(t["obs"]["v"]) if v is not None), default=-1)] if i >= 0]
        add("tides", "Observations", "Tide gauges", "obs", max([t for t in ts if t], default=""), "newest reading")
    tw = load(PATHS.web_data / "twl.json")
    if tw and tw.get("regions"):
        add("twl", "Shoreline", "Coastal change forecast (USGS/NOAA)", "obs", max((r.get("issued", "") for r in tw["regions"].values()), default=""), "issued")
    if mm.get("sst"):
        add("sst", "Water temperature", "Water temperature map", "sst", mm["sst"].get("newest_obs") or mm["sst"].get("cycle"), "newest satellite night")
    sat = load(PATHS.web_data / "sat_shorelines.json")
    fb = load(PATHS.web_data / "front_now.json")
    if fb and fb.get("passes"):
        add("beachfront", "Shoreline", "Beachfront in 3-D: water's edge and bars now", "beachfront", fb["passes"][-1], "newest pass")
    if sat and sat.get("dates"):
        add("shoreline", "Shoreline", "Satellite shorelines", "shoreline", sat["dates"][-1], "newest pass")
    sb = load(PATHS.web_data / "sandbars.json")
    if sb and sb.get("meta", {}).get("passes"):
        add("sandbars", "Shoreline", "Sandbars (experimental)", "sandbars", sb["meta"]["passes"][-1].get("date"), "newest pass")
    rx = load(PATHS.web_data / "nx/index.json")
    if rx and rx.get("sites"):
        t = max(f["frames"][-1]["t"] for f in rx["sites"].values()); add("nexrad", "Radar", "NEXRAD Level 2 loops", "nexrad", _utc(dt.datetime.fromtimestamp(t, dt.timezone.utc)), "newest scan")
    vx = load(PATHS.web_data / "vol/index.json")
    if vx and vx.get("sites"):
        add("volumes", "Radar", "Whole radar volumes (storms in 3-D)", "nexrad", _utc(dt.datetime.fromtimestamp(max(v["vols"][-1]["t1"] for v in vx["sites"].values()), dt.timezone.utc)), "newest volume")
    mx = load(PATHS.web_data / "mx/index.json")
    for m in (mx or {}).get("models", []):
        add("mx_" + m["id"], "Weather models", m["name"], "suite", _utc(dt.datetime.fromtimestamp(m["run"], dt.timezone.utc)), "run")
    sg = load(PATHS.web_data / "surge.json")
    if sg:
        add("surge", "Storm", "Storm surge and street flooding", "surge", (sg.get("meta") or {}).get("nws_issued"), "NWS forecast issued")
    rn = load(PATHS.web_data / "rain.json")
    if rn and rn.get("src"):
        add("rain", "Storm", f"Rain blend of {len(rn['src'])} forecasts", "surge", max(q["run"] for q in rn["src"]), "newest run in it")
    rv = load(PATHS.web_data / "rivers.json")
    if rv and rv.get("rivers"):
        add("rivers", "Storm", "River crests", "surge", _utc(dt.datetime.fromtimestamp(max(q["read"] for q in rv["rivers"]), dt.timezone.utc)), "newest reading")
    ck = load(PATHS.web_data / "sky.json")
    if ck and ck.get("built"):
        add("sky", "Surf", "Cloud forecast (the sky in 3-D)", "sky", _utc(dt.datetime.fromtimestamp(ck["built"], dt.timezone.utc)), "NWS forecast read")
    sw = load(PATHS.web_data / "sandwatch.json")
    if sw:
        add("sand", "Shoreline", "Sand watch", "sand", (sw.get("meta") or {}).get("last"), "newest pass")
    en = load(PATHS.web_data / "ensemble.json")
    if en:
        add("ensemble", "Waves", "GEFS-Wave ensemble, 31 runs", "ensemble", (en.get("meta") or {}).get("run"), "run")
    tr = load(PATHS.web_data / "trust.json")
    if tr:
        add("trust", "Wind", "How far to trust the wind, GEFS 31 runs", "trust", (tr.get("meta") or {}).get("run"), "run")
    er = load(PATHS.web_data / "erosion.json")
    if er:
        add("erosion", "Storm", "Sand and dune forecast", "erosion", (er.get("meta") or {}).get("built"), "worked out")
    tw = load(PATHS.web_data / "twin.json")
    if tw and tw.get("built"):
        add("twin", "Shoreline", "Live beach: the water's edge of this hour", "twin", tw["last"][0], "newest pass in it")
    bc = load(PATHS.web_data / "beach.json")
    if bc and (bc.get("meta") or {}).get("built"):
        add("beach", "Shoreline", "Beaches, dunes and sandbars, and the storm model", "beach", bc["meta"].get("hour") or bc["meta"]["built"], "worked out")
    cu = load(PATHS.web_data / "currents.json")
    if cu:
        add("currents", "Water temperature", "Ocean currents, shore radars", "currents", cu.get("t"), "newest hour")
    rp = load(PATHS.web_data / "reports.json")
    if rp:
        add("reports", "Storm", "NWS storm reports", "reports", _utc(dt.datetime.fromisoformat(rp["newest"])) if rp.get("newest") else rp.get("built"), "newest report bulletin")
    lk = load(PATHS.web_data / "looks.json")
    if lk and lk.get("clouds", {}).get("f"):
        add("clouds", "Satellite", "Clouds from the weather satellite", "goes", lk["clouds"]["f"][-1][0], "newest picture")
    if lk and lk.get("days", {}).get("f"):
        add("days", "Satellite", "The coast every day", "goes", lk["days"]["f"][-1][0] + "T18:00Z", "newest day")
    E = load(PATHS.web_data / "eo.json")
    if E:
        if E.get("photo"):
            add("photo", "Satellite", "Satellite photo", "passes", E["photo"].get("datetime"), "newest pass")
        if E.get("radar"):
            add("radar", "Satellite", "Radar and wet sand", "eo", E["radar"].get("datetime"), "newest pass")
        if E.get("water"):
            add("water", "Satellite", "Water / land mask", "eo", E["water"].get("last"), "newest clear scene")
        names = {"north": "Sea Girt to Sandy Hook", "south1": "Brigantine to Ocean City", "south2": "Ocean City to Cape May"}
        for k, B in (E.get("boxes") or {}).items():          # the other coast stretches: their newest pass, photo or radar
            ts = [x for x in ((B.get("photo") or {}).get("datetime"), (B.get("radar") or {}).get("datetime")) if x]
            if ts:
                add("sat_" + k, "Satellite", f"Satellite layers, {names.get(k, k)}", "eo", max(ts), "newest pass")
    return rows


def dem_step(log) -> bool:
    """The full run's elevation rebuild. NOAA's DEM service is down at times (503 all morning on 2026-12-17): then keep
    the elevation already built; a first run has none to keep, so it stops and says why. True when rebuilt."""
    try:
        dem.build_tiles(log)
        dem.beach_lidar_update(log=log)
    except Exception as e:
        if not (dem.dem_folder() / "index.json").exists():
            raise SystemExit(f"FAILED elevation: NOAA's DEM service could not be read ({repr(e)[:120]}) and there is no earlier "
                             "elevation to keep. A first full run needs it, so run it again later.")
        log("FAILED elevation rebuild, keeping the previous elevation:", repr(e)[:160])
        return False
    try:
        dem.coast_detail(log=log)            # z14/z15 along the rest of the coast (the topo step then adds the lidar)
    except Exception as e:
        log("coast detail skipped:", repr(e)[:160])
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--daily", action="store_true"); ap.add_argument("--full", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="nwps gfswave ecwam hrrr rrfs gfs obs gauges hr bars depth surf water surge reports sand ensemble trust shoreline sandbars sst currents eo passes goes twin suite rain nexrad topo ortho usgs dem")
    a = ap.parse_args(argv)
    todo = set(a.only or [])
    if a.daily or a.full:
        todo |= set(DEFAULT_MODELS) | {"obs", "shoreline", "sandbars", "sst", "hr", "bars", "depth", "surf", "eo", "suite", "nexrad"}
    if a.full:
        todo |= {"dem", "usgs", "topo", "ortho"}
    t0 = time.time(); log = lambda *x: print(f"[{time.time() - t0:6.0f}s]", *x, flush=True)
    checks = load_checks()
    if "water" in todo and not (a.daily or a.full) and (PATHS.web_data / "sat_shorelines.json").exists():
        from . import passes                     # an hourly run that finds a new satellite pass in the catalogue takes it along: water's edge, sandbars, the beach of today
        try:
            if passes.waiting(log): todo |= {"shoreline", "bars", "sand", "passes"}
        except Exception as e:  # noqa: BLE001
            log("no look into the satellite catalogue:", repr(e)[:160])
    ok = lambda step: checks.__setitem__(step, _utc())       # the step finished without error, just now
    if "dem" in todo:
        dem_step(log)
    missed = []

    def again(ids):                                          # a forecast file that was not posted yet often is a few minutes later
        for mid in [m for m in missed if m in ids]:
            try:
                models.ALL[mid](log); log(mid, "ok on the second try"); ok(mid); missed.remove(mid)
            except Exception as e:  # noqa: BLE001
                log(mid, "FAILED twice", repr(e)[:200])
    for mid in DEFAULT_MODELS:
        if mid in todo:
            try:
                models.ALL[mid](log); log(mid, "ok"); ok(mid)
            except Exception as e:  # one model failing should not stop the rest
                log(mid, "not complete yet, one more try later:", repr(e)[:200]); missed.append(mid)
            if os.environ.get("MAB_PRUNE_DOWNLOADS") == "1":   # cloud runs: the GRIB downloads are not needed after the model step
                gone = [g.unlink() for g in PATHS.cache.glob(f"{mid}_*.grib2")]
                if gone:
                    log(f"{mid}: {len(gone)} downloads removed")
    if todo & {"obs", "gauges"}:                             # gauges: buoys and tide gauges alone (15 s), for the updates during a storm
        try:
            obs.write_all(log, dunes="obs" in todo); ok("obs")
        except Exception as e:
            log("observations FAILED", repr(e)[:200])
    if "hr" in todo:
        from . import hr
        try:
            hr.forecast(log); ok("hr")
        except FileNotFoundError as e:
            log("MAB-HR skipped: static inputs missing (run python -m mab_data.hr --static once)", e)
    if "bars" in todo:      # live sandbars (livebars.py): new Sentinel-2 passes into the surf record, each street's live shifts
        from . import livebars
        try:
            livebars.run(log, refresh=True); ok("bars")
        except Exception as e:  # noqa: BLE001 - the surf forecast stands on the record it has
            log("live bars FAILED", repr(e)[:200])
    if "depth" in todo:     # depth from wave speed (wavedepth.py): new clear long-swell passes, then the composite (needs "bars" first)
        from . import wavedepth
        try:
            wavedepth.run(log, refresh=True); ok("depth")
        except Exception as e:  # noqa: BLE001 - an experimental layer; the rest of the refresh stands without it
            log("depth from wave speed FAILED", repr(e)[:200])
    if "surf" in todo:
        from . import surf
        try:
            surf.forecast(log); ok("surf")
        except FileNotFoundError as e:
            log("surf forecast skipped: static inputs missing (run python -m mab_data.surf_static once)", e)
    if "water" in todo or "surf" in todo:      # water level and flood hours (waterlevel.py): NOAA gauges, NWS, P-ETSS, our waves
        from . import waterlevel
        try:
            waterlevel.build(log); ok("water")
        except Exception as e:  # noqa: BLE001 - the rest of the refresh stands without it
            log("water levels FAILED", repr(e)[:200])
    # buoy correction of the model maps (after MAB-HR and surf, which nest in the raw NWPS and do their own directional
    # correction), then the edge weights the viewer uses to blend one model into the next
    from . import assim
    again({"nwps", "gfswave", "ecwam"})                      # before the correction, so a late wave run gets it too
    if todo & {"nwps", "gfswave", "ecwam", "obs"} and (PATHS.web_data / "buoys_obs.json").exists():
        assim.correct_models(log=log)
    assim.edge_weights(log=log)
    if "shoreline" in todo:
        try:
            shoreline.update(log=log)
            for r in ("ac",):                                    # a further stretch of coast: its passes stay in the cache, weekly.py makes the sand watch of them
                if (PATHS.cache / f"replay_{r}" / "transects.json").exists():
                    try: T, p = shoreline.second(r); shoreline.update(log=lambda *a: log(f"{r}:", *a), trans=T, path=p)
                    except Exception as e: log("satellite shorelines of", r, "FAILED", repr(e)[:200])      # noqa: BLE001
            ok("shoreline")
        except Exception as e:
            log("satellite shorelines FAILED", repr(e)[:200])
        try:                                                     # the south end: Stone Harbor Point and the Wildwoods (southend.py)
            from . import southend
            southend.build(log); ok("southend")
        except Exception as e:  # noqa: BLE001 - the last one stays, with its own date on it
            log("south end FAILED", repr(e)[:200])
    if "sst" in todo:
        from . import sst
        try:
            sst.run(log=log); ok("sst")
        except Exception as e:     # never stops the refresh
            log("water temperature skipped:", repr(e)[:160])
    if todo & {"sst", "currents"}:              # what the Rutgers and MARACOOS shore radars measured (currents.py)
        from . import currents
        try:
            currents.build(log); ok("currents")
        except Exception as e:  # noqa: BLE001 - the last map stays, with its hour on it
            log("ocean currents skipped:", repr(e)[:160])
    if "sandbars" in todo:
        from . import sandbar
        try:
            sandbar.update(log=log); ok("sandbars")
        except Exception as e:     # experimental layer: never stops the refresh
            log("sandbars skipped:", repr(e)[:160])
    if todo & {"eo", "topo"}:
        # satellite layers for the focus box: newest clear photo + NDWI water mask, newest radar pass + wet/dry sand,
        # and (with topo, after a dem rebuild) 3DEP lidar land joined to the CUDEM seafloor. Never stops the refresh.
        from . import eo
        try:
            eo.run(log=log, topo_too="topo" in todo); ok("eo")
        except Exception as e:
            log("satellite layers skipped:", repr(e)[:160])
    if todo & {"eo", "passes"}:
        # the newest look at every spot, and every pass along the beach (passes.py): after the shoreline, whose measured water's edge goes with each pass
        from . import passes
        try:
            passes.run(log=log); ok("passes")
        except Exception as e:  # noqa: BLE001 - the last look stays, with its date on it
            log("satellite passes FAILED", repr(e)[:200])
    if todo & {"eo", "passes", "water", "goes"}:
        # clouds every half hour and the whole coast every day (goes.py), from NASA's open imagery service: in every run, also the hourly one
        from . import goes
        try:
            goes.build(log); ok("goes")
        except Exception as e:  # noqa: BLE001 - the last pictures stay, each with its time on it
            log("looks from space skipped:", repr(e)[:160])
    if "ortho" in todo:
        # beach cells split from the NJOGIS 2025 aerial photos: the photos do not change, so only with --full or --only ortho
        from . import eo, ortho
        try:
            ortho.run(log=log); eo.finalize(log=log); ok("ortho")
        except Exception as e:
            log("photo detail skipped:", repr(e)[:160])
    if "usgs" in todo:
        build_web.usgs_transects()
    again(set(DEFAULT_MODELS))
    have = [m for m in ["hr"] + DEFAULT_MODELS + ["sst"] if (PATHS.web_models / f"{m}.json").exists()]
    if "suite" in todo:         # the weather-model tab (suite.py): every open model on common grids. Before the storm step, which takes the wind of all of them
        from . import suite
        try:
            suite.build(PATHS.web_data / "mx", log=log); ok("suite")
        except Exception as e:  # noqa: BLE001 - the rest of the refresh stands without it
            log("model suite FAILED", repr(e)[:200])
    if (PATHS.web_data / "buoys_obs.json").exists():
        build_web.buoys_with_models(have)
        if todo & {"water", "surf", "surge", "obs", "rain"}:            # storm mode's water levels (surge.py): needs the buoys paired with the models
            from . import rain, surge
            try:                                             # every open rain forecast, newest runs, in one (rain.py)
                RJ = rain.build(log); ok("rain")
            except Exception as e:  # noqa: BLE001 - the storm step then falls back on the NWS grid
                RJ = None; log("rain blend FAILED", repr(e)[:200])
            try:
                surge.build(log); ok("surge")
            except Exception as e:  # noqa: BLE001 - the rest of the refresh stands without it
                log("storm surge levels FAILED", repr(e)[:200])
            if RJ:
                from . import rivers
                try:
                    import numpy as np
                    z = np.load(PATHS.cache / "rain_members.npz"); rivers.build(z["t"], z["A"], z["w"], dt.datetime.now(dt.timezone.utc), log); ok("rivers")
                except Exception as e:  # noqa: BLE001
                    log("rivers FAILED", repr(e)[:200])
    if todo & {"water", "surf", "surge", "obs", "reports"} and (PATHS.web_data / "surge.json").exists():      # what people reported to the NWS on our shore (reports.py), with the water our gauges had then
        from . import reports
        try:
            reports.build(log); ok("reports")
        except Exception as e:  # noqa: BLE001
            log("storm reports FAILED", repr(e)[:200])
    if todo & {"surf", "surge", "obs", "reports", "sky"}:                                               # clouds of the coming week, for the sky in the 3-D views (sky.py)
        from . import sky
        try:
            sky.build(log); ok("sky")
        except Exception as e:  # noqa: BLE001 - the last forecast stays
            log("clouds not read:", repr(e)[:200])
    if todo & {"surf", "surge", "obs", "reports", "suite"} and (PATHS.web_data / "surge.json").exists():      # the storm warning that shows first when the app opens (threat.py)
        from . import threat
        try:
            threat.build(log); ok("threat")
        except Exception as e:  # noqa: BLE001 - the last one stays, with its own time on it
            log("storm warning FAILED", repr(e)[:200])
    if todo & {"shoreline", "bars", "sand"} and (PATHS.web_data / "sat_shorelines.json").exists():      # sand watch (weekly.py): 10/30/90-day changes with their error
        from . import weekly
        try:
            weekly.build(log); ok("sand")
        except Exception as e:  # noqa: BLE001
            log("sand watch FAILED", repr(e)[:200])
    if todo & {"gfswave", "ecwam", "surf", "ensemble"}:      # ten days of waves at the buoys with a tested band (ensemble.py): before the live beach and erosion, which take their sea and its range from it
        from . import ensemble
        try:
            ensemble.build(log); ok("ensemble")
        except Exception as e:  # noqa: BLE001
            log("wave ensemble FAILED", repr(e)[:200])
    if todo & {"gfs", "surf", "trust"}:                      # how far to trust the wind forecast: how much NOAA's 31 runs part off the shore (trust.py)
        from . import trust
        try:
            trust.build(log); ok("trust")
        except Exception as e:  # noqa: BLE001 - the last one stays, and its hours run out on the page
            log("trust in the wind FAILED", repr(e)[:200])
    if todo & {"surf", "shoreline", "bars", "sand", "twin"} and (PATHS.web_data / "sat_shorelines.json").exists() and (PATHS.web_data / "surge.json").exists():      # the live beach (twin.py): where the water's edge of every street lies at this hour
        from . import twin
        try:
            twin.build(log); ok("twin")
        except Exception as e:  # noqa: BLE001 - beachnow.py then takes the mean of the last five weeks
            log("live beach FAILED", repr(e)[:200])
    if todo & {"shoreline", "bars", "sand", "twin"} and (PATHS.cache / "beachfront/base.npz").exists():         # the beach of the 3-D view as it is now (beachnow.py): water's edge, sandbars, dune cliffs
        from . import beachnow
        try:
            if "shoreline" in todo: beachnow.passes(log, 50)
            if any((PATHS.cache / "beachfront/s2n").glob("*.npz")): beachnow.build(log); ok("beachfront")
        except Exception as e:  # noqa: BLE001 - the last one stays
            log("beach of today FAILED", repr(e)[:200])
    if todo & {"surf", "surge", "obs", "sand", "shoreline"} and all((PATHS.web_data / f"{n}.json").exists() for n in ("breaks", "surge", "survey", "sandwatch")):
        from . import erosion               # the storm ahead against every one since 1991, and wave attack on each dune (erosion.py): after surf, surge and sand
        try:
            erosion.build(log); ok("erosion")
        except Exception as e:  # noqa: BLE001
            log("sand forecast FAILED", repr(e)[:200])
    if todo & {"surf", "sand", "shoreline", "bars"} and all((PATHS.web_data / f"{n}.json").exists() for n in ("breaks", "survey", "front_now")) and (PATHS.cache / "beachfront/seats.json").exists():
        from . import sandsim               # every street's beach, dune and sandbar of today, and the storms run over them (sandsim.py, sandtrack.py): after beachnow and erosion
        try:
            sandsim.build(log); ok("beach")
        except Exception as e:  # noqa: BLE001 - the last one stays, with its own time on it
            log("beach and storm model FAILED", repr(e)[:200])
    elif "twin" in todo and (PATHS.web_data / "beach.json").exists():
        from . import sandsim               # every hour: the beach of this hour, the storm that is on or coming, the days ahead
        try:
            sandsim.hourly(log); ok("beach")
        except Exception as e:  # noqa: BLE001
            log("beach of this hour FAILED", repr(e)[:200])
    if "nexrad" in todo:        # the radar tab (radar.py), last so that its newest scan is as fresh as can be
        from . import radar
        try:
            radar.build(PATHS.web_data / "nx", log=log); ok("nexrad")
        except Exception as e:  # noqa: BLE001
            log("radar loops FAILED", repr(e)[:200])
        try:                    # whole volumes of the three radars for the 3-D storms, the slices and the storm cells (volume.py)
            from . import volume
            volume.build(PATHS.web_data / "vol", log=log); ok("volumes")
        except Exception as e:  # noqa: BLE001
            log("radar volumes FAILED", repr(e)[:200])
    dem_dir = Path(os.environ.get("MAB_DEM_DIR") or PATHS.web_dem)
    if ("dem" in todo or "topo" in todo or not (PATHS.web_data / "contours.json").exists()) and (dem_dir / "index.json").exists():
        build_web.contours_and_mhw()
    json.dump(checks, open(PATHS.root / "checks.json", "w"), indent=1)
    fresh = fresh_list(have, checks)
    build_web.manifest(have, sources_list(have), fresh)
    if todo & {"nwps", "hr", "surf"}:
        # Phase 2: keep what this run forecast (NWPS has no public archive; MAB-HR and the surf forecast are ours) so it
        # can be scored once the observations come in. Never stops the refresh.
        from . import replay
        try:
            replay.archive_live(log)
        except Exception as e:
            log("live record skipped:", repr(e)[:160])
    cut = _utc(dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=12))
    old = [f"{r['name']} ({r['checked'] or 'never'})" for r in fresh if not r["checked"] or r["checked"] < cut]
    log("data age: every live layer pulled within 12 h" if not old else "data age: OVER 12 h OLD -> " + "; ".join(old))
    log("done ->", PATHS.web)


if __name__ == "__main__":
    main()
