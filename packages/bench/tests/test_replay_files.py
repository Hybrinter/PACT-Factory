"""Tests of reading what NASA, MAXI and Space-Track published. The files here are made up."""

import datetime as dt
import gzip
import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
import satkit
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.replay import download
from pact.bench.replay.command import read_history
from pact.bench.replay.download import fetch, load_address
from pact.bench.replay.fits_table import read_table
from pact.bench.replay.maxi import frame_bias, read_positions, read_turns
from pact.bench.replay.nasa import Forecast, newest_of_each, read_forecast
from pact.bench.replay.samples import Samples
from pact.bench.world.propagation import flight_settings

EPOCH = 946684795.0
START = 1775001600.0
RADIUS, RATE = 6.8e6, 1.13e-3
STATE = [6.8e6, 0.0, 0.0, 0.0, 4760.0, 6000.0]
FIRST = "1 25544U 98067A   26091.10102623  .00008862  00000-0  17059-3 0  9992"
SECOND = "2 25544  51.6334 321.5639 0006224 257.9417 102.0874 15.48690056559805"


def header(*cards: str) -> bytes:
    text = "".join(f"{card:80}" for card in (*cards, "END"))
    return f"{text:{-(-len(text) // 2880) * 2880}}".encode()


def fits(columns: dict[str, tuple[str, NDArray[np.float64]]]) -> bytes:
    """Write a table as MAXI's files have it."""
    kind = np.dtype(
        [(n, {"D": ">f8", "J": ">i4"}[f[-1]], v.shape[1:]) for n, (f, v) in columns.items()]
    )
    count = len(next(iter(columns.values()))[1])
    table = np.zeros(count, dtype=kind)
    for name, (_, values) in columns.items():
        table[name] = values
    names = [
        card
        for n, (name, (form, _)) in enumerate(columns.items(), 1)
        for card in (f"TTYPE{n}  = '{name:8}'  / a name", f"TFORM{n}  = '{form:8}'")
    ]
    head = header(
        "XTENSION= 'BINTABLE'",
        f"NAXIS1  = {kind.itemsize:20} / bytes",
        f"NAXIS2  = {count:20}",
        f"PCOUNT  = {0:20}",
        f"TFIELDS = {len(columns):20}",
        *names,
    )
    return header("SIMPLE  =                    T") + head + table.tobytes()


def orb(ticks: NDArray[np.int64], states: NDArray[np.float64]) -> bytes:
    """Write positions with times whose fraction counts ticks as if they were milliseconds."""
    times = START - EPOCH + ticks // 256 + (ticks % 256) / 1000
    names = ("X", "Y", "Z", "vX", "vY", "vZ")
    columns = {name: ("1D", states[:, n] / 1000) for n, name in enumerate(names)}
    return fits({"TIME": ("1D", times), **columns})


def circle(moments: NDArray[np.float64]) -> NDArray[np.float64]:
    phase = RATE * moments
    zero = np.zeros(len(moments))
    along = np.column_stack([-np.sin(phase), np.cos(phase), zero])
    return np.hstack(
        [RADIUS * np.column_stack([np.cos(phase), np.sin(phase), zero]), RADIUS * RATE * along]
    )


@given(rows=st.lists(st.tuples(st.floats(-1e9, 1e9), st.integers(-9, 9)), min_size=2, max_size=9))
def test_a_table_is_read_by_the_names_of_its_columns(rows: list[tuple[float, int]]) -> None:
    single = np.array([value for value, _ in rows])
    pairs = np.array([[count, 2 * count] for _, count in rows], dtype=np.float64)
    found = read_table(fits({"ONE": ("D", single), "PAIR": ("2J", pairs)}))
    assert found["ONE"].tolist() == single.tolist()
    assert found["PAIR"].tolist() == pairs.tolist()


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        (b"END ", b"EMD ", "no end"),
        (b"BINTABLE", b"IMAGE   ", "plain table"),
        (b"PCOUNT  =                    0", b"PCOUNT  =                    8", "plain table"),
        (b"'1D      '", b"'1X      '", "unknown kind"),
        (b"'1D      '", b"'2D      '", "another length"),
        (b"NAXIS2  =                    3", b"NAXIS2  =                    4", "cut off"),
    ],
)
def test_other_tables_are_refused(old: bytes, new: bytes, problem: str) -> None:
    data = fits({"ONE": ("1D", np.arange(3.0))})
    assert old in data
    with pytest.raises(ValueError, match=problem):
        read_table(data.replace(old, new))


def test_the_axes_of_j2000_are_almost_those_of_gcrf() -> None:
    bias = frame_bias()
    assert bias @ bias.T == pytest.approx(np.eye(3), abs=1e-12)
    arcs = np.degrees([bias[1, 2], bias[0, 2], bias[0, 1]]) * 3.6e6
    assert arcs == pytest.approx([6.8192, 16.617, -14.6], abs=0.1)


@given(first=st.integers(0, 60 * 256), step=st.integers(250, 262))
def test_the_clock_of_maxi_is_put_right(first: int, step: int) -> None:
    ticks = first + step * np.arange(200)
    found = read_positions(orb(ticks, circle(ticks / 256)))
    into = found.moments - START
    assert found.states @ np.kron(np.eye(2), frame_bias().T) == pytest.approx(
        circle(into), abs=1e-3
    )
    assert (into % 60 < 1.03).all()
    assert len(into) == len({at // 60 for at in into}) >= 3


def test_wrong_rows_of_maxi_are_left_out() -> None:
    ticks = 256 * np.arange(1000)
    states = circle(ticks / 256)
    states[120, :3] += 100
    states[180] = 0
    found = read_positions(orb(ticks[::-1], states[::-1]))
    assert (found.moments - START)[:5].tolist() == [0, 60, 122, 181, 240]


@pytest.mark.parametrize("error", [1.02, 0.0])
def test_positions_that_do_not_fit_their_speeds_are_refused(error: float) -> None:
    ticks = 256 * np.arange(300)
    states = circle(ticks / 256) * np.array([1, 1, 1, error, error, error])
    with pytest.raises(ValueError, match="do not fit the motion"):
        read_positions(orb(ticks, states if error else 0 * states))


@given(angles=st.lists(st.floats(-3, 3), min_size=3, max_size=6), scale=st.floats(0.9995, 1.0005))
def test_attitude_loses_its_shifted_rows(angles: list[float], scale: float) -> None:
    turns = np.array([[0, 0.6 * np.sin(a), 0.8 * np.sin(a), np.cos(a)] for a in angles])
    times = np.arange(len(angles)) + 0.5
    times[1] = 1 + 205 / 256
    turns[2] *= 1.1
    is_kept = np.arange(len(angles)) % 3 == 0
    is_kept[3:] = True
    data = fits(
        {
            "TIME": ("D", np.array(START - EPOCH + times[::-1], dtype=np.float64)),
            "QPARAM": ("4D", scale * turns[::-1]),
        }
    )
    moments, found = read_turns(data)
    assert (moments - START).tolist() == times[is_kept].tolist()
    assert found == pytest.approx(np.roll(turns, 1, axis=1)[is_kept], abs=1e-12)


def test_attitude_without_usable_rows_is_refused() -> None:
    data = fits({"TIME": ("D", np.zeros(2)), "QPARAM": ("4D", np.zeros((2, 4)))})
    with pytest.raises(ValueError, match="no usable row"):
        read_turns(data)


def oem(start: float, jump: float = 0, created: str = "2026-04-01T00:00:00.000") -> str:
    """Write four rows of a forecast, of which the last may be off."""
    first = dt.datetime.fromtimestamp(start, dt.UTC)
    state = np.array(STATE)
    rows: list[str] = []
    for number in range(4):
        shown = state + (number == 3) * np.array([0, jump, 0, 0, 0, 0])
        moment = first + dt.timedelta(minutes=4 * number)
        numbers = " ".join(f"{value / 1000:.9f}" for value in shown)
        rows.append(f"{moment:%Y-%m-%dT%H:%M:%S.%f} {numbers}")
        begin, end = (satkit.time.from_unixtime(start + 240 * (number + n)) for n in (0, 1))
        state = satkit.propagate(state, begin, end, propsettings=flight_settings()).state_end
    head = [
        f"CREATION_DATE  = {created}",
        "OBJECT_ID = 1998-067-A",
        "REF_FRAME = EME2000",
        "TIME_SYSTEM = UTC",
    ]
    return "\n".join([*head, *rows])


@given(minutes=st.integers(0, 10000))
def test_a_forecast_is_read_on_gcrf_axes(minutes: int) -> None:
    start = START + 60.0 * minutes
    forecast = read_forecast(oem(start))
    assert forecast.made_at == "2026-04-01T00:00:00.000"
    assert (forecast.flight.moments - start).tolist() == [0, 240, 480, 720]
    turned = np.array(STATE).reshape(2, 3) @ frame_bias()
    assert forecast.flight.states[0] == pytest.approx(turned.ravel(), abs=1e-5)


def test_ten_wrong_rows_of_one_file_are_left_out() -> None:
    text = oem(START, created="2026-06-10T16:58:36.675")
    first = next(line for line in text.splitlines() if line.startswith("20"))
    wrong = "\n".join(f"{first[:20]}0000{n:02d} 1 2 3 4 5 6" for n in range(10))
    found = read_forecast(text.replace(first, f"{wrong}\n{first}"))
    assert len(found.flight.moments) == 4


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        (oem(START, jump=25), "jump"),
        (oem(START).replace("1998-067-A", "1998-067-B"), "about the station"),
        (oem(START).replace("EME2000", "GCRF"), "about the station"),
        (oem(START).replace("TIME_SYSTEM", "CLOCK"), "about the station"),
    ],
)
def test_other_forecasts_are_refused(text: str, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        read_forecast(text)


def test_a_small_jump_is_allowed() -> None:
    assert len(read_forecast(oem(START, jump=15)).flight.moments) == 4


@given(files=st.lists(st.tuples(st.integers(0, 5), st.integers(0, 10**6)), unique=True, max_size=9))
def test_the_newest_file_of_each_start_counts(files: list[tuple[int, int]]) -> None:
    forecasts = [
        Forecast(
            made_at=f"{made:07d}",
            flight=Samples(moments=np.array([float(start)]), states=np.zeros((1, 6))),
        )
        for start, made in files
    ]
    found = [(int(f.flight.moments[0]), int(f.made_at)) for f in newest_of_each(forecasts)]
    assert found == sorted(dict(sorted(files)).items())


@given(numbers=st.lists(st.integers(1, 10**9), max_size=5), hours=st.integers(0, 10**4))
def test_published_sets_are_put_in_order(numbers: list[int], hours: int) -> None:
    start = dt.datetime(2026, 1, 15, tzinfo=dt.UTC)
    created = [start + dt.timedelta(hours=hours * (number % 3)) for number in numbers]
    rows = [
        {
            "GP_ID": str(number),
            "CREATION_DATE": f"{at:%Y-%m-%dT%H:%M:%S}",
            "TLE_LINE1": FIRST,
            "TLE_LINE2": SECOND,
        }
        for number, at in zip(numbers, created, strict=True)
    ]
    found = read_history(json.dumps(rows))
    assert [(one.created_at, one.number) for one in found] == sorted(
        {(at.timestamp(), number) for number, at in zip(numbers, created, strict=True)}
    )
    assert all(one.orbit.first_line == FIRST for one in found)


def test_a_damaged_set_is_refused() -> None:
    row = {
        "GP_ID": "1",
        "CREATION_DATE": "2026-01-15T00:00:00",
        "TLE_LINE1": FIRST,
        "TLE_LINE2": SECOND.replace("51.6334", "51.6335"),
    }
    with pytest.raises(ValueError, match="damaged"):
        read_history(json.dumps([row]))


def answer(address: str) -> bytes:
    """Stand in for the network."""
    if "list-type" in address:
        dates = ("2026-01-26", "2026-01-27", "2026-08-05", "2026-08-06")
        return "".join(f"<Prefix>iss-coords/{date}/</Prefix>" for date in dates).encode()
    return gzip.compress(address.encode()) if address.endswith(".gz") else address.encode()


@settings(deadline=None, max_examples=20)
@given(name=st.sampled_from(["nasa/2026-01-27.txt", "space_weather.csv"]), content=st.binary())
def test_only_missing_files_are_fetched(name: str, content: bytes) -> None:
    with tempfile.TemporaryDirectory() as place:
        folder = Path(place)
        (folder / name).parent.mkdir(exist_ok=True)
        (folder / name).write_bytes(content)
        new = fetch(folder, answer)
        assert (folder / name).read_bytes() == content
        assert len(new) == 2 + 183 + 181 + 2 - 1
        assert name not in new
        assert (
            (folder / "nasa/2026-08-05.txt")
            .read_text(encoding="utf-8")
            .endswith("amazonaws.com/iss-coords/2026-08-05/ISS_OEM/ISS.OEM_J2K_EPH.txt")
        )
        assert gzip.decompress((folder / "maxi/61072.iat.gz").read_bytes()).endswith(
            b"/obs/MJD61000/MJD61072/auxil/mx_mjd61072.iat.gz"
        )
        assert fetch(folder, answer) == []


def test_a_damaged_file_is_not_kept(tmp_path: Path) -> None:
    with pytest.raises(OSError, match="gzip"):
        fetch(tmp_path, lambda address: answer(address)[:-20] if "list" in address else b"broken")
    assert not (tmp_path / "maxi").exists()


@given(address=st.text().filter(lambda text: not text.startswith("https://")))
def test_only_safe_addresses_are_read(address: str) -> None:
    with pytest.raises(ValueError, match="only https"):
        load_address(address)


@dataclass
class StandInConnection:
    """Answers like the server of a public file."""

    host: str
    timeout: int
    asked: list[str] = field(default_factory=list[str])

    def request(self, method: str, path: str, headers: dict[str, str]) -> None:
        self.asked += [method, self.host, path, *headers.values()]

    def getresponse(self) -> "StandInConnection":
        return self

    @property
    def status(self) -> int:
        return 404 if "missing" in self.asked[2] else 200

    def read(self) -> bytes:
        return " ".join(self.asked).encode()

    def close(self) -> None:
        self.asked.append("closed")


def test_a_file_is_asked_for_by_its_address(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(download, "HTTPSConnection", StandInConnection)
    found = load_address("https://example.org/a/b?c=d")
    assert found == b"GET example.org /a/b?c=d pact-replay"
    with pytest.raises(OSError, match="answered 404"):
        load_address("https://example.org/missing")
