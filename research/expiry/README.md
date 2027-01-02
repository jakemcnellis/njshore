# How long a weather map is worth trusting at the Jersey Shore

Two things in the Models tab come from here: the date marked on the slider of the GFS's wind and rain maps, and the chances of rain made out of the storm model (HRRR). Both are experimental, and neither is a NOAA product.

## The dates

A map is past its date when it is half wrong: its squared miss is half of that of a map from a random day of the same season. GFS runs of every second evening since March 2021 were held against the wind at Sandy Hook, JFK, Atlantic City and Cape May airports, and against the rain gauges at Atlantic City and JFK airports.

| Days the GFS lasts at the shore | Winter | Spring | Summer | Fall |
|---|---|---|---|---|
| **Wind** (95% range) | **6.4** (5.8-6.9) | **6.6** (5.7-7.3) | **5.2** (3.9-5.6) | **6.1** (5.5-6.6) |
| runs before May 2024, then since | 6.5, 5.9 | 6.6, 5.4 | 5.2, 5.3 | 6.1, 6.2 |
| **Rain** (95% range) | **6.3** (5.8-6.9) | **6.2** (4.6-6.9) | **3.8** (2.4-4.2) | **5.4** (4.6-6.5) |
| runs before May 2024, then since | 6.4, 6.2 | 6.4, 6.0 | 3.1, 2.7 | 5.3, 5.5 |

Summer rain sits right at the line from day 3 to day 4, so its date is loose. Gusts were not tested; the page gives them the wind's date.

Nor'easters, 61 coastal lows of 1000 hPa or less, November to March:

| Days ahead | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 10 |
|---|---|---|---|---|---|---|---|---|
| The storm is on the map within 200 miles of the right place | 90% | 84% | 74% | 49% | 39% | 31% | 26% | 8% |
| A low the map shows off Jersey comes, within 300 miles | 96% | 97% | 95% | 84% | 72% | 51% | 36% | 20% |

## The chances

Against radar and gauges, detail in the HRRR's 6-hour rain is more than half wrong under a size that grows with the hours ahead: 71.3 km x hours^0.584, which is about 130 miles at 6 hours, 280 at 24 and 420 at 48. So the page does not show that detail as a fact. The chance at a spot is the share of the model's map round it that has 0.1 inch or more, weighted by a round blur of that size.

The size and the width of the blur were learnt on the seasons before June 2024. This is how the chances did on the 198 runs since (1,584 maps, all four seasons, 6 to 48 hours ahead):

| Chance said | 6% | 17% | 27% | 37% | 47% | 57% | 67% | 77% | 87% | 97% |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 inch fell, all of the map | 7% | 17% | 27% | 36% | 45% | 56% | 66% | 75% | 84% | 92% |
| 0.1 inch fell, New Jersey and its waters | 6% | 14% | 23% | 33% | 43% | 61% | 65% | 73% | 82% | 93% |

Where the plain map shows 0.1 inch over New Jersey and its waters, it fell 54% of the time (48 to 59). The Brier score of the chances is 35 to 38% better than that of the plain map read as yes or no in every season, and 27% (summer) to 57% (winter) better than saying the average every time.

Chances of an inch are made the same way and multiplied by 0.69, because the model makes too many downpours. After that 5% said was 4% and 16% was 14% (over New Jersey and its waters 27%, from few storms); higher ones are too rare to judge. They beat the plain map by 50 to 53%, but saying the average every time by only 5 to 12%: one run knows little about where an inch will fall.

## What did not work

- **The rule behind it.** In summer, wind patterns of half the size lasted about half as long. Of the tests written down beforehand that held for winds at jet level, for rain, and for ground wind in summer. It failed for ground wind in winter (0.82 a step; 0.45 to 0.65 was asked for). So the maps carry measured dates, and no rule.
- **A smoothed rain map.** Blurring the amounts cut the miss by 18% in winter and 33% in summer, on a score that takes the cube root of the rain. Part of that came from showing too little rain, a third of the radar's average in summer. It was dropped before it reached the page, and chances took its place.

[`predictions.txt`](predictions.txt) holds all 22 predictions as they were written before their numbers were computed, and how each came out: 15 held, 7 failed.

## Limits

- Only the GFS and the HRRR were tested. The other models' maps carry no date.
- A date is for an ordinary day of the season. One storm can be better or worse forecast than that.
- A chance says nothing about how hard the worst spot is hit, so it is no help with flooding.
- Within about half the blur's size of the map's edge the chance leans on a mirror image of the map.
- The wind readings end in August 2025, and 61 storms are few: the day on which half of them are in the right place could be anything from 3.6 to 5.0.

## Files

- [`shore.py`](shore.py) measures the dates and writes [`dates.csv`](dates.csv); [`storms.py`](storms.py) counts the nor'easters and writes [`storms.csv`](storms.csv); [`chance.py`](chance.py) makes and tests the chances and writes [`chance.csv`](chance.csv). [`noaa.py`](noaa.py) reads single maps out of NOAA's archives. They need numpy, pandas, scipy, requests and eccodes, no key and no account.
- The page's own copy of the chance map is `mxSix` and `mxBlur` in `site/index.html`. On the run of 2 January 2027 it agreed with `chance.py` to 0.2 points.

Data, all from AWS Open Data: NOAA GFS and HRRR. NOAA Multi-Radar/Multi-Sensor System (MRMS) was accessed on January 2, 2027 from https://registry.opendata.aws/noaa-mrms-pds. NOAA Global Historical Climatology Network Daily (GHCN-D) was accessed on January 2, 2027 from https://registry.opendata.aws/noaa-ghcn. NOAA Integrated Surface Database (ISD) was accessed on January 2, 2027 from https://registry.opendata.aws/noaa-isd. NOAA does not endorse this.
