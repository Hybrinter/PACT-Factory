# How the station flew, February to July 2026

Everything that the simulated orbit needs to repeat the real flight without the internet. The padding
before and after these months is on purpose: the density of the air at one moment depends on the Sun's
radio noise up to 40 days before and after it.

| File | What it is | From |
| --- | --- | --- |
| `flight.toml` | The orbit at 48 moments, the drag after each, and five reboosts | Computed by us, see below |
| `weather.txt` | Activity of the Sun (F10.7) and of the magnetic field (Kp, ap), as measured | [GFZ Potsdam](https://kp.gfz.de/en/data), CC BY 4.0 |
| `attitude.csv` | How the station was turned: yaw, pitch and roll away from flying level, in degrees | [MAXI](https://heasarc.gsfc.nasa.gov/docs/maxi/), ISAS/JAXA, changed by us, see below |
| `earth_orientation.txt` | How the Earth was turned (UT1 and polar motion) | IERS and U.S. Naval Observatory, `finals2000A` |

In `weather.txt`, the sunspot numbers are taken out (-1), because their license forbids commercial
use. Nothing was measured of the Sun on 2026-05-09, so that day has the mean of its neighbors. The
indices of the magnetic field are by Matzka et al. (2021), <https://doi.org/10.1029/2020SW002641>.
The radio noise was measured by the Dominion Radio Astrophysical Observatory and Natural Resources
Canada, Tapping (2013), <https://doi.org/10.1002/swe.20064>.

## How `flight.toml` came about

NASA's flight control publishes where the station is every few days. The first position in each of
these files is close to a measurement, the rest is a forecast. The flight between 51 first positions
was computed with the same forces as in `orbit.py`. One drag for each part, and the strength and
direction of each reboost, were then adjusted until one flight without jumps came closest to all 51.
Four of them lie outside the six months, so that the fit holds up to both ends. The two parts that
begin after July are left out of the file.
NASA announced the times of the reboosts. Only the positions show that they took place, and how
strong they were.

Each part starts exactly where the part before it ends, as `orbit.py` computes it on an x86 computer.
ARM computers round differently and miss by about a centimeter. That is why the numbers have so many
digits: with fewer, a mission of six months would end several kilometers away. A new version of
`satkit` can have the same effect. The tests notice it.

The result stays within 100 m of NASA's positions in height and 110 m sideways. Along the orbit it is
within 1.1 km, except on 20 May (2.3 km). There NASA's own positions disagree with any steady drag.
The flight was fitted to these positions, so this is no test on unseen data.

One of NASA's files, from 10 June, begins with ten positions within one second that leave out the
reboost of that morning. The eleventh is 75 km away and fits the positions of the days after, so that
one was used.

## How `attitude.csv` came about

MAXI is an instrument on the station and publishes the station's own attitude every second. Its data
may be copied and changed if the source is named
([policy](https://www.isas.jaxa.jp/en/researchers/data-policy/)). This research has made use of MAXI
data provided by RIKEN, JAXA and the MAXI team.

We compared each attitude with level flight along the orbit of `flight.toml`, and kept only as many
moments as it takes to stay within 0.05 degrees when turning evenly from one to the next. The longest
gap in the recording is 43 minutes, on 9 February.

| | What the station did |
| --- | --- |
| Pitch | Steps between about -3 and -9 degrees that last hours to weeks. The median is -6.13. |
| Yaw | -3.5 degrees, but -7.5 from 7 to 10 May and -9.5 from 4 to 10 July |
| Roll | Swings by 0.25 degrees around 0, once per orbit |
| Other attitudes | Tail first for about a day from 24 March, 27 April and 14 July; turned for 1.5 hours on 16 March |

TAMU-SPIRIT holds the experiment 7.99 degrees nose up. `attitude.py` adds that, not this file.
