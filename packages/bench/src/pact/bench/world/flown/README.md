# How the station flew, February to July 2026

What was measured or published then, so that the simulator can repeat it without the internet.

| File | What it is | From |
| --- | --- | --- |
| `attitude.csv` | How the station was turned: yaw, pitch and roll away from flying level, in degrees | [MAXI](https://heasarc.gsfc.nasa.gov/docs/maxi/), ISAS/JAXA, changed by us, see below |

## How `attitude.csv` came about

MAXI is an instrument on the station and publishes the station's own attitude every second. Its data
may be copied and changed if the source is named
([policy](https://www.isas.jaxa.jp/en/researchers/data-policy/)). This research has made use of MAXI
data provided by RIKEN, JAXA and the MAXI team.

We compared each attitude with level flight along an orbit that was fitted to NASA's positions, and
kept only as many moments as it takes to stay within 0.05 degrees when turning evenly from one to the
next. The longest gap in the recording is 43 minutes, on 9 February.

| | What the station did |
| --- | --- |
| Pitch | Steps between about -3 and -9 degrees that last hours to weeks. The median is -6.13. |
| Yaw | -3.5 degrees, but -7.5 from 7 to 10 May and -9.5 from 4 to 10 July |
| Roll | Swings by 0.25 degrees around 0, once per orbit |
| Other attitudes | Tail first for about a day from 24 March, 27 April and 14 July; turned for 1.5 hours on 16 March |

TAMU-SPIRIT holds the experiment 7.99 degrees nose up. `attitude.py` adds that, not this file.
