"""Tests of cutting land out of maps, on maps whose numbers follow from the place."""

import dataclasses
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import rasterio
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from rasterio.transform import from_origin
from rasterio.warp import transform

from pact.bench.scenery.patches import (
    PHOTO_BANDS,
    Area,
    grid_text,
    measured_heights,
    photographed,
    sampled,
)
from pact.bench.world.ground import Ground, read_ground
from pact.bench.world.terrain import Terrain, read_terrain
from pact.common.contracts.units import Degrees, Seconds

AREA = Area(
    south=Degrees(50.65),
    west=Degrees(7.18),
    row_spacing=Degrees(0.0002),
    column_spacing=Degrees(0.0003),
    rows=20,
    columns=30,
)
NOON = Seconds(1_781_952_408)
LAND, WATER = 4, 6

type Values = NDArray[np.float64]


def slanted(north: Values, east: Values) -> Values:
    """Give every place a number of its own."""
    numbers: Values = 2000 + 50_000 * (north - 50.65) - 70_000 * (east - 7.18)
    return numbers


def draw(path: Path, values: Values, corner: tuple[float, float], cell: float, crs: str) -> None:
    """Store a map."""
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype="float64",
        crs=crs,
        transform=from_origin(*corner, cell, cell),
    ) as target:
        target.write(values, 1)


def satellite_map(cell: float, size: int) -> tuple[Values, Values]:
    """List the places of the cells of a map in the grid of Sentinel-2, north first."""
    east, north = np.meshgrid(
        370_500 + cell * (np.arange(size) + 0.5), 5_614_500 - cell * (np.arange(size) + 0.5)
    )
    places = transform("EPSG:32632", "EPSG:4326", east.ravel(), north.ravel())
    return np.reshape(places[1], east.shape), np.reshape(places[0], east.shape)


def grid(area: Area) -> tuple[Values, Values]:
    """List the places of the points of an area."""
    north = float(area.south) + float(area.row_spacing) * np.arange(area.rows)
    east = float(area.west) + float(area.column_spacing) * np.arange(area.columns)
    return (
        np.repeat(north[:, None], area.columns, axis=1).astype(np.float64),
        np.repeat(east[None], area.rows, axis=0).astype(np.float64),
    )


@settings(max_examples=15, deadline=None)
@given(
    cell=st.sampled_from([10, 20]),
    north=st.floats(0, 0.004),
    east=st.floats(0, 0.004),
    factor=st.floats(1, 5),
)
def test_every_point_gets_the_number_of_its_place(
    cell: int, north: float, east: float, factor: float
) -> None:
    """The map lies askew to the grid, and its first row is in the north."""
    area = dataclasses.replace(AREA, south=Degrees(50.645 + north), west=Degrees(7.177 + east))
    with TemporaryDirectory() as folder:
        address = Path(folder) / "map.tif"
        draw(
            address,
            slanted(*satellite_map(cell, 3000 // cell)),
            (370_500, 5_614_500),
            cell,
            "EPSG:32632",
        )
        found = sampled(str(address), area, lambda values: factor * values)
    assert found == pytest.approx(factor * slanted(*grid(area)), abs=2.5 * factor)


@settings(max_examples=12, deadline=None)
@given(shine=st.integers(100, 900), color=st.integers(0, 90), wet=st.booleans())
def test_glitter_is_taken_off_the_water_alone(shine: int, color: int, *, wet: bool) -> None:
    """Water that reflects something at 1610 nm shows the Sun there, and in each color as well."""
    north, _ = satellite_map(20, 150)
    water = (north < 50.652) & wet
    with TemporaryDirectory() as folder:
        for number, band in enumerate(PHOTO_BANDS):
            bare = 0 if band == "B11" else color
            share = np.where(water, shine + bare, 1000.0 + number)
            draw(Path(folder) / f"{band}.tif", share, (370_500, 5_614_500), 20, "EPSG:32632")
        kinds = np.where(water, WATER, LAND) * 1.0
        draw(Path(folder) / "SCL.tif", kinds, (370_500, 5_614_500), 20, "EPSG:32632")
        ground = photographed(folder, NOON, AREA)
    assert ground.shares[-5:].reshape(-1, 6).tolist() == [[1000, 1001, 1002, 1003, 1004, 0]] * 150
    if wet:
        lake = [*[color] * 4, 0, 10_000]
        assert ground.shares[:5].reshape(-1, 6).tolist() == [lake] * 150
    assert float(ground.zenith) == pytest.approx(28.66, abs=0.05)


@settings(max_examples=10, deadline=None)
@given(st.floats(-100, 100))
def test_the_height_of_the_geoid_is_added(geoid: float) -> None:
    """Both maps are coarser than the grid, and lie along latitudes and longitudes."""
    cell = 0.001
    steps = cell * np.arange(0.5, 40, dtype=np.float64)
    north, east = 50.67 - steps, 7.17 + steps
    numbers = slanted(np.repeat(north[:, None], 40, axis=1), np.repeat(east[None], 40, axis=0))
    with TemporaryDirectory() as folder:
        model, level = Path(folder) / "model.tif", Path(folder) / "geoid.tif"
        draw(model, numbers, (7.17, 50.67), cell, "EPSG:4326")
        draw(level, np.full((40, 40), geoid), (7.17, 50.67), cell, "EPSG:4326")
        terrain = measured_heights(str(model), str(level), AREA)
    assert terrain.heights == pytest.approx(slanted(*grid(AREA)) + geoid, abs=0.5)
    assert terrain.spacings == (AREA.row_spacing, AREA.column_spacing)
    assert (terrain.south, terrain.west) == (AREA.south, AREA.west)


def test_a_map_that_ends_too_early_is_refused(tmp_path: Path) -> None:
    """The same holds for a folder without files."""
    draw(tmp_path / "small.tif", np.ones((50, 50)), (370_500, 5_614_500), 20, "EPSG:32632")
    with pytest.raises(ValueError, match="does not reach over the whole grid"):
        sampled(str(tmp_path / "small.tif"), AREA)
    for name in (*PHOTO_BANDS, "SCL"):
        draw(tmp_path / f"{name}.tif", np.ones((50, 50)), (370_500, 5_614_500), 20, "EPSG:32632")
    with pytest.raises(ValueError, match="does not reach"):
        photographed(str(tmp_path), NOON, AREA)
    with pytest.raises(ValueError, match="does not reach"):
        measured_heights(str(tmp_path / "small.tif"), str(tmp_path / "small.tif"), AREA)
    with pytest.raises(OSError, match=r"B02\.tif"):
        photographed(str(tmp_path / "missing"), NOON, AREA)
    with pytest.raises(OSError, match=r"model\.tif"):
        measured_heights(str(tmp_path / "model.tif"), str(tmp_path / "geoid.tif"), AREA)


@given(
    st.integers(2, 5),
    st.integers(2, 5),
    st.integers(0, 10_000),
    st.floats(-60, 60),
    st.floats(0, 80),
)
def test_land_comes_back_from_its_file(
    rows: int, columns: int, seed: int, corner: float, zenith: float
) -> None:
    """Heights come back to within 5 cm."""
    rng = np.random.default_rng(seed)
    where = {
        "south": Degrees(corner),
        "west": Degrees(3 * corner),
        "row_spacing": Degrees(0.000185),
        "column_spacing": Degrees(1 / 800),
    }
    shares = rng.integers(0, 65_536, (rows, columns, 6), dtype=np.uint16)
    ground = Ground(**where, shares=shares, zenith=Degrees(zenith))
    heights = rng.uniform(-400, 8800, (rows, columns)).astype(np.float32)
    terrain = Terrain(**where, heights=heights)
    same_ground, same_terrain = read_ground(grid_text(ground)), read_terrain(grid_text(terrain))
    assert same_ground.shares.tolist() == shares.tolist()
    assert same_ground.shares.flags.c_contiguous
    assert same_terrain.heights == pytest.approx(heights, abs=0.051)
    for name, value in (*where.items(), ("zenith", zenith)):
        assert float(getattr(same_ground, name)) == pytest.approx(float(value), rel=1e-9, abs=1e-9)
        if name != "zenith":
            assert getattr(same_terrain, name) == getattr(same_ground, name)
