# Where these records come from

They describe the real flight of the International Space Station from 1 February to 1 August 2026
(SIM-007 to SIM-009). `pact-replay` made all of them from public files, fetched on 31 December 2026.

| Record | What it holds | Made from |
| --- | --- | --- |
| `orbit.csv` | A state for each midnight, drag, sunlight, reboosts and pushes | NASA, MAXI |
| `attitude.csv` | The attitude against level axes, thinned to 0.02 degrees | MAXI |
| `elements.csv` | Every element set (TLE) that came out from 15 January to 14 August | Space-Track |
| `space_weather.csv` | Observed solar flux and geomagnetic indices, cut to the period | CelesTrak |
| `earth_orientation.txt` | How the Earth turned, `finals2000A`, cut to the period | IERS |

`packages/bench/tests/positions.csv` holds positions that the tests compare the orbit with: some of
MAXI that were withheld from the fit, and some of NASA.

## Sources

| Source | Address | Files | SHA-256 |
| --- | --- | --- | --- |
| NASA, expected positions | `nasa-public-data.s3.amazonaws.com/iss-coords` | 52 | `57b18a4c96e714c46d703f1cdc188873ea4634fcae4fbc3c93cbffffe0aa670b` |
| MAXI, orbit (`.orb`) | `data.darts.isas.jaxa.jp/pub/maxi/mxdata/obs` | 183 | `937e0c536d3e4a69984705e5c3832d3c223511eede3c5ac59bee7532eb20b78e` |
| MAXI, attitude (`.iat`) | the same | 181 | `2a4e001748ac2edcbdf8d1b053e46cbd84a65ba352cbfe71797369634be4f4a7` |
| Space-Track, class `gp_history`, object 25544 | `www.space-track.org` | 1 | `64318d701d32a889b9f4088ef6d5b30f134f299963c4f7b30ceb235c015d60d6` |
| CelesTrak, `SW-Last5Years.csv` | `celestrak.org/SpaceData` | 1 | `0307039eeadff24fe386cd8681a535679575d95dae70e1da132216bffc1bf115` |
| IERS, `finals2000A`, rows of 2026 with margins | `datacenter.iers.org/data/9` | 1 | `bc17569576ba32c2f78e7affefbda353fb243f2548df6dbeacfc8881fdd96704` |

Each digest is that of the list which `sha256sum` prints for the files in the order of their names,
for example `sha256sum nasa/*.txt | sha256sum`.

## Credits

- NASA, for the public trajectory files of the station.
- MAXI data provided by RIKEN, JAXA and the MAXI team, through the archive DARTS at ISAS/JAXA.
- USSPACECOM and Space-Track.org, for the element sets.
- CelesTrak, for the space weather, which it collects from GFZ Potsdam, the Dominion Radio
  Astrophysical Observatory in Penticton and NOAA.
- IERS, for the orientation of the Earth.

## Making them again

Only if the records have to change. Fetching takes 1.9 GB, and the fit about a quarter of an hour on
12 processors. Space-Track wants an account, so save its JSON by hand as
`FOLDER/space_track/gp_history_25544.json`. Use a new seed: it chooses the positions that judge the
fit, and nobody may have seen their result before.

```bash
OPENBLAS_NUM_THREADS=1 uv run pact-replay FOLDER --fetch --seed NUMBER --jobs 12
```

It prints a report, and fails if the orbit misses a limit of SIM-013.
