# NJ Shore Live

A free storm, flood, surf and radar map of the New Jersey shore, down to the street from Manasquan Inlet to Longport, Atlantic City included.

**Open it: https://jakemcnellis.github.io/njshore/**

[![The map: flooded street blocks, surf by street, fire houses and first aid squads on Long Beach Island](site/icons/preview.jpg)](https://jakemcnellis.github.io/njshore/)

> **Experimental. Not for dispatch, navigation, or deciding whether you are safe.** In danger call 911. Never walk or drive into flood water. Official warnings are at [weather.gov/phi](https://www.weather.gov/phi/), closed roads at [511nj.org](https://511nj.org/). This project is not connected with the National Weather Service, NOAA, the State of New Jersey or any town.

## What it shows

| Tab | What is in it |
|---|---|
| Today | One page for your beach: water, surf, sand, rain and wind, each opening its tab there |
| Beach | 891 streets as they are now: beach width, dune and sandbar; how exposed each dune is against 697 storms since 1991; the coming days, five storms on record or one of your own run over the sand hour by hour, in cross-section and in 3-D; and ten years of every beach: when sand was pumped, how much of it is left, whether it has ever been narrower |
| 3-D | Stand at the water's edge of any of 955 streets, with the waves, tide, sun and clouds of the hour, or on a street block as deep in water as the forecast or a storm on record puts it |
| Storm | Water level at twelve tide gauges for five days, four rivers hour by hour and when they are back in their banks, which street blocks it reaches and how deep, storm drains the bay comes up through, rain that cannot drain, ways out by road, fire houses and first aid squads that get cut off, a one-page field briefing with US National Grid positions |
| Radar | NEXRAD scans as they come in, a forecast of the next 90 minutes, storms in 3-D from whole Level 2 scans that the page unpacks in the browser |
| Surf | Breaker height, type and distance for 955 streets, checked against satellite passes |
| Waves, Wind, Water, Models | Our 128 m wave map, NOAA and ECMWF wave models, sea temperature, measured currents, 20 weather models side by side |
| Seafloor, Satellite | 1 m to 3.7 m ground and seafloor, the newest satellite photo and radar pass |

![Two pictures from the 3-D tab: the beach at Beach Haven from a drone, and a street with the water set 2 ft above an ordinary high tide](site/icons/three.jpg)

*Both drawn live by the page, in the browser. Left: Beach Haven on a morning in December 2026. The ground is from USGS, USACE and NOAA lidar, the water's edge and the sandbars from Sentinel-2 passes of that month, the photo on the ground from the state's 2025 aerial photos (source: NJ Office of Information Technology, Office of GIS; recoloured), the waves are worked out over that sand. Dune cliffs are estimated from the state's storm inspections. Right: a what-if, Carroll Avenue in Tuckerton with the bay set 2 ft above an ordinary high tide; ground from NOAA lidar, building outlines and heights © OpenStreetMap contributors and Overture Maps. Poles, wires, lamps, cars, trees' shapes and the colours of houses are made up.*

Radar, water gauges and warnings are read by the page itself from NOAA and the National Weather Service. Everything else is worked out by the programs here: water levels, rain and streets every hour (every half hour while a flood or storm alert is out for the shore), all of it four times a day. The page says how old each layer is, and the scoreboard inside it shows how right the forecasts have been, also where they were wrong.

## How it works

- `site/` is what gets served: one page (`index.html`), the map library, and the data that never change (ground, streets, buildings, photos, past storms). No server and no database.
- `pipeline/mab_data/` holds the programs that read the open data and work out the forecasts. Python, with a few small C helpers.
- `pipeline/run.py` runs them and packs the result for the page.
- `store/` holds what the programs need but do not make: lidar ground, wave transfer tables, the satellite record of sandbars, buoys and tide gauge since 1991.
- `.github/workflows/refresh.yml` runs all this on GitHub's machines and publishes the site; `pipeline/due.py` looks what is due. No key and no account is used anywhere.

To run it yourself (Linux, Python 3.13, gcc):

```
pip install -r pipeline/requirements.txt
python pipeline/run.py full        # about 40 minutes the first time
python -m http.server -d site 8000
```

After that, `python pipeline/run.py storm` takes about 6 minutes. A source that does not answer never stops a run: its layer keeps its last data.

## How good the storm model for sand is

`pipeline/mab_data/stormsand.c` planes a beach down hour by hour where the waves run, cuts the dune foot and moves the sandbar; the page runs the same code as WebAssembly. It was learnt on half of New Jersey's beaches in Hurricane Sandy (lidar of the days before and after) and tried on the other half, 374 streets: the ground is missed by 3.1 ft where "nothing changes" misses by 4.8, and the model is nearer on 93 % of them. It cuts front dunes down somewhat too often, and in ordinary storms it puts towns in order only weakly (r 0.37 against the state's inspections). Sandbars slide out in a storm by a rule learnt from satellite passes around 34 storms; on 10 later ones it missed the coast's mean move by 19 ft where "they stay" misses by 29. Experimental, and not for deciding whether to leave.

## How good the ten years of beach width are

The water's edge comes from every clear Sentinel-2 pass since January 2017 (about 640 from Manasquan to Little Egg Inlet, 590 from Brigantine to Longport), with the tide taken off and put together by the month. Looked through without knowing of any job, that record finds 12 of the 13 sand-pumping jobs reported since 2017, and 1 of its 26 finds belongs to no job we know of. Against laser surveys of 2017 to 2022 it tells how a street's beach changed from one survey to the next with a typical miss of 23 ft north of Little Egg Inlet and 37 ft around Atlantic City, where the sand is flatter. One month on one street can be off by more. Width is not volume: pumped sand that has gone into the shallows still breaks waves.

## Data and licences

Every source, with what it asks to be said, is in [CREDITS.md](CREDITS.md) and on the site's [credits page](https://jakemcnellis.github.io/njshore/credits.html). The buildings come from OpenStreetMap and Overture Maps (ODbL), and the cut-down copy here is under the same licence. The Met Office layers are CC BY-SA 4.0.

The page and the programs have no open licence yet. Until one is chosen here, all rights in them stay with the owner of this repository.

## Something wrong?

Please open an [issue](../../issues): the street, the time, what you saw and what the map said. Do not post pictures of people, and do not go into flood water for one.
