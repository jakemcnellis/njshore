# Static in HRRRCast's jet-level winds: a 30-day check

HRRRCast is NOAA's experimental AI copy of the HRRR storm model. On 31 December 2026 and 1 January 2027 its winds at 300 hPa (about 30,000 ft) were full of fine ripples that the HRRR does not have. Two days prove little, and NOAA's public archive holds only about three days, so this folder keeps the numbers of every run at 00, 06, 12 and 18 UTC.

**The plan:** log 30 days. If the static is there on at least 25, write it up for NOAA's Global Systems Laboratory. If not, say so here and stop. A day counts when the ripples of one HRRRCast member are at least five times the HRRR's in the middle one of that day's runs.

<!--count-->
**2 of 30 days logged, static on 2.** First run 2026-12-31 00:00 UTC, last 2027-01-01 18:00 UTC, 8 runs.

| 12 hours ahead, middle run | HRRR | HRRRCast, one member | HRRRCast, average |
|---|---|---|---|
| Ripples under 40 km at 300 hPa, m/s | 0.11 | 1.91 | 0.58 |
| Wind energy at 80-160 km, times the HRRR's | 1 | 14.7 | 5.3 |
| Wind miss at 300 hPa, m/s | 4.3 | 10.8 | 10.2 |
| Wind miss at 500 hPa, m/s | 3.3 | 5.1 | 4.7 |
| Wind miss at 850 hPa, m/s | 2.6 | 3.0 | 2.6 |
| Wind miss at 10 m, m/s | 2.4 | 2.4 | 2.0 |
<!--/count-->

- [`log.csv`](log.csv): one line for each run. What the columns mean is at the top of [`check.py`](check.py).
- `.github/workflows/hrrrcast.yml` runs the check twice a day. It makes no change to the site.

This is not a verdict on HRRRCast: near the ground its average beats the HRRR. The model is experimental and may change while this runs. Not connected with NOAA. Data: NOAA GSL HRRRCast and NOAA HRRR, from AWS Open Data.
