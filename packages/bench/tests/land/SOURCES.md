# A piece of real land

The Rhine and the hills beside it south of Bonn, 3.3 km wide. Tests look at it, because the ground
library for the simulated flights is too large for git.

| File | What it holds | Made from |
| --- | --- | --- |
| `ground.csv` | What the land reflects, in parts of 10,000, every 20 m: blue, green, red, 865 nm, 1610 nm, and the share of water | Sentinel-2B, scene `S2B_32ULB_20260620_0_L2A`, 20 June 2026, 10:46:48 UTC |
| `terrain.csv` | Heights above the WGS84 ellipsoid in meters, every 90 m, for a larger area | Copernicus DEM GLO-90, and the geoid EGM2008 |
| `summer.csv` | The air above it on 20 June 2026 at 10:00 and 11:00 UTC: 29 °C, dry, wind of 2 to 4 m/s | ERA5 |
| `winter.csv` | The same on 10 February 2026: 5 °C, moist, wind of 5 to 12 m/s | ERA5 |

The first two lines of `ground.csv` and `terrain.csv` place their grid. Rows run from south to north. The glitter of the
Sun on the water is taken out of the colors.

| Source | Read from |
| --- | --- |
| Sentinel-2, level 2A | `sentinel-cogs.s3.us-west-2.amazonaws.com` |
| Copernicus DEM | `copernicus-dem-90m.s3.amazonaws.com` |
| Geoid | `cdn.proj.org/us_nga_egm08_25.tif` |
| ERA5 | `gcp-public-data-arco-era5`, hourly and on 37 levels of pressure |

`test_earth.py` compares the simulated light with what the satellite measured before the air was
taken out (level 1C, `gcp-public-data-sentinel-2`). Over the middle of this land, the typical
reflectance was 0.0797 at 560 nm and 0.1460 at 1610 nm.

Credits: contains modified Copernicus Sentinel data 2026. Produced using Copernicus WorldDEM-90
© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the
European Union and ESA; all rights reserved. EGM2008 is from the US National Geospatial-Intelligence
Agency. Generated using Copernicus Climate Change Service information 2026: ERA5 by Hersbach et al.,
as copied by Google for ARCO-ERA5.

To make the land again in half a minute, and the weather in two minutes:

```bash
uv run pact-scenery land packages/bench/tests/land
uv run pact-scenery weather packages/bench/tests/land
```
