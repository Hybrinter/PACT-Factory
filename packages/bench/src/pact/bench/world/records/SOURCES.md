# Where these records come from

- [The flight of the station](#the-flight-of-the-station)
- [Light in air](#light-in-air)

## The flight of the station

Most records describe the real flight of the International Space Station from 1 February to 1 August 2026
(SIM-007 to SIM-009). `pact-replay` made them from public files, fetched on 31 December 2026.

| Record | What it holds | Made from |
| --- | --- | --- |
| `orbit.csv` | A state for each midnight, drag, sunlight, reboosts and pushes | NASA, MAXI |
| `attitude.csv` | The attitude against level axes, thinned to 0.02 degrees | MAXI |
| `elements.csv` | Every element set (TLE) that came out from 15 January to 14 August | Space-Track |
| `space_weather.csv` | Observed solar flux and geomagnetic indices, cut to the period | CelesTrak |
| `earth_orientation.txt` | How the Earth turned, `finals2000A`, cut to the period | IERS |

`packages/bench/tests/positions.csv` holds positions that the tests compare the orbit with: some of
MAXI that were withheld from the fit, and some of NASA.

### Sources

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

### Credits

- NASA, for the public trajectory files of the station.
- MAXI data provided by RIKEN, JAXA and the MAXI team, through the archive DARTS at ISAS/JAXA.
- USSPACECOM and Space-Track.org, for the element sets.
- CelesTrak, for the space weather, which it collects from GFZ Potsdam, the Dominion Radio
  Astrophysical Observatory in Penticton and NOAA.
- IERS, for the orientation of the Earth.

### Making them again

Only if the records have to change. Fetching takes 1.9 GB, and the fit about a quarter of an hour on
12 processors. Space-Track wants an account, so save its JSON by hand as
`FOLDER/space_track/gp_history_25544.json`. Use a new seed: it chooses the positions that judge the
fit, and nobody may have seen their result before.

```bash
OPENBLAS_NUM_THREADS=1 uv run pact-replay FOLDER --fetch --seed NUMBER --jobs 12
```

It prints a report, and fails if the orbit misses a limit of SIM-013.

## Light in air

What clear and hazy air does to sunlight (SIM-004). `pact-scenery` computed both tables on 1 January
2027.

| Record | What it holds | Made with |
| --- | --- | --- |
| `air.csv` | Light that air scatters and lets through, for 9 narrow bands, 5 amounts of haze, 7 heights and 9 heights of the Sun | sasktran2 2026.11.0 |
| `gases.csv` | The share of light that water vapor, ozone and the other gases above each of the 7 heights let through | HITRAN, every line by itself |

The head of `air.csv` names what follows the first eight columns: the light that reaches the
station, for the angle between the station and straight up, a slash, and the azimuth. 0 is looking
towards the Sun. The air is that of the US Standard Atmosphere of 1976, with 300 Dobson units of
ozone and 425 ppm of carbon dioxide. The haze is an assumption of ours, of the kind that is common
over land; `scattering.py` describes it.

| Source | Downloaded from | SHA-256 |
| --- | --- | --- |
| Spectrum of the Sun, TSIS-1 HSRS version 2 | the sasktran2 database | `a6f914be04dcf68c2ef49bdfdf5347f11c3e15de5ba3d87828d7f9a458a11470` |
| Ozone, after Daumont, Brion and Malicet | the sasktran2 database | `8be10201ebeb95cccc50b0bafe22fd057f7ed1f52b634102082067e39872fcd5` |
| Lines of H2O, O2, CO2 and CH4 | `hitran.org`, 1 January 2027 | `b7538c8fd1da0edda512e6e970bbabfe1b55ea0d0f9ce8d02286e9413c9cdff8` |

The last digest is that of the list which `sha256sum *.data` prints.

Credits: the sasktran2 team of the University of Saskatchewan; the HITRAN database (Gordon et al.)
and its interface HAPI (Kochanov et al. 2016); Coddington et al. 2023 for the Sun.

To make them again, which takes about three minutes and 80 MB of downloads:

```bash
OMP_NUM_THREADS=1 uv run pact-scenery air FOLDER --jobs 6
```

## Light in droplets, smoke and dust

What a layer of particles does to light (SIM-004, SIM-016). `pact-scenery` computed both tables on
1 January 2027 with sasktran2 2026.11.0.

| Record | What it holds |
| --- | --- |
| `layers.csv` | For 4 kinds of particles, 9 narrow bands, 10 optical depths and 8 heights of the Sun: the light that gets through, the light that is sent back to where it comes from, and the light that is scattered more than once and then seen |
| `spheres.csv` | For each kind and band: how much of a depth counts, and how much light a particle turns aside by 0 to 180 degrees |

The particles are assumptions of ours, and all of them are spheres:

| Kind | Half are smaller than | Sizes spread by | Refractive index |
| --- | --- | --- | --- |
| Droplets | 5 micrometers | 1.4 | water (Segelstein 1981) |
| Smoke | 0.1 micrometers | 1.7 | 1.52 - 0.01i |
| Soot | 0.04 micrometers | 1.7 | 1.85 - 0.71i (Bond and Bergstrom 2006) |
| Dust | 0.8 micrometers | 2.0 | 1.53 - 0.002i |

The realism report compares plumes with real ones (SIM-018), and these numbers may change then.

To make them again, in about 20 minutes:

```bash
OMP_NUM_THREADS=2 uv run pact-scenery layers FOLDER
```

## Sensors of the cameras

How both cameras answer to light (SIM-004). `hardware/payload.toml` says which cameras these are.

| Record | What it holds |
| --- | --- |
| `efficiencies.csv` | The share of light that becomes electrons, by kind of pixel and wavelength |
| `responses.csv` | Made from it on 1 January 2027: electrons per joule and micrometer, for each of the narrow bands |

Neither camera is measured yet, so both curves are those of similar sensors:

| Pixels | Source | How |
| --- | --- | --- |
| Red, green and blue | EMVA 1288 report of the Teledyne FLIR BFS-U3-88S6C, which has the same sensor: `softwareservices.flir.com/BFS-U3-88S6/latest/EMVA/EMVA.html` | Read off its picture, every 10 nm, to about 0.01 |
| Infrared | Hamamatsu G12180, page 3, a diode of the same material | Read off its picture at 13 wavelengths |

The table in that report gives red pixels 0.44 at 630 nm, and its picture 0.54. We use the picture.

The scenes know only the mean light of each narrow band. With `responses.csv`, a camera gets the
same number of electrons as from the whole spectrum, within 2% for red, green and infrared pixels
over gray, green, bare and snowy ground. Blue pixels are up to 3% off there, and up to 7% over very
dark water, because the scenes do not know the light between 380 and 420 nm.

To make the table again:

```bash
uv run pact-scenery cameras FOLDER
```
