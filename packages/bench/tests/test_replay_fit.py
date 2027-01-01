"""Tests of fitting the orbit and judging it, on two made-up days with a simple law of motion.

Here, the Earth pulls like a spring. This makes circles too, and can be computed at once.
"""

import dataclasses
import gzip
import json
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path
from types import TracebackType
from typing import Self
from unittest.mock import Mock

import numpy as np
import pytest
import satkit
from hypothesis import example, given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.replay import command, fit, judge, prepare
from pact.bench.replay import evidence as evidence_module
from pact.bench.replay.evidence import REBOOSTS, choose_evidence, is_withheld, usable_rows
from pact.bench.replay.fit import Evidence, fit_orbit
from pact.bench.replay.maxi import read_positions
from pact.bench.replay.nasa import Forecast
from pact.bench.replay.samples import Samples, misses, orbit_axes
from pact.bench.world.attitude import recorded_turns
from pact.bench.world.flight_records import (
    ElementSet,
    Push,
    RecordedAttitude,
    RecordedOrbit,
    read_attitude,
    read_orbit,
    write_orbit,
)
from pact.common.contracts.orbit import read_orbit_data
from pact.common.contracts.units import Meters, MetersPerSecond, Seconds

DAY = 86400.0
START = 1776211200.0
RADIUS, RATE = 6.8e6, 1.13e-3
GAINS = (-0.05, 0.25, 0.02)
BURN = REBOOSTS[2]
TURN = 40000
FIRST = "1 25544U 98067A   26091.10102623  .00008862  00000-0  17059-3 0  9992"
SECOND = "2 25544  51.6334 321.5639 0006224 257.9417 102.0874 15.48690056559805"


def simple_states(
    orbit: RecordedOrbit, day: int, moments: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Move the station as if a spring pulled it, plus what drag, sunlight and pushes do."""
    begin = float(orbit.starts_at) + day * DAY
    into = (moments - begin)[:, None]
    assert ((into >= 0) & (into <= DAY)).all()
    phase, state = RATE * into, orbit.states[day]
    places = np.cos(phase) * state[:3] + np.sin(phase) * state[3:] / RATE
    speeds = np.cos(phase) * state[3:] - np.sin(phase) * state[:3] * RATE
    kicks = [
        (float(push.starts_at) - begin, [push.radial, push.along, push.across])
        for push in orbit.pushes
        if 0 <= float(push.starts_at) - begin < DAY
    ]
    kicks += [(21600.0 * n, [0, -50 * drag, 0]) for n, drag in enumerate(orbit.drag[day])]
    kicks += [(0.0, [0, 0, 100 * orbit.sunlight])]
    for starts_at, strength in kicks:
        since, kick = into - starts_at, np.array(strength, dtype=np.float64)
        places += (since > 0) * kick * np.sin(RATE * since) / RATE
        speeds += (since > 0) * kick * np.cos(RATE * since)
    return np.hstack([places, speeds])


def in_order[Task, Result](
    function: Callable[[Task], Result], tasks: Iterable[Task], /
) -> list[Result]:
    """Stand in for a pool of processes, which would not know the simple motion."""
    return [function(task) for task in tasks]


def packed(moments: NDArray[np.float64], values: NDArray[np.float64]) -> bytes:
    return gzip.compress(np.column_stack([moments, values]).tobytes())


def unpacked(data: bytes, width: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    rows = np.frombuffer(data).reshape(-1, width)
    return rows[:, 0].copy(), rows[:, 1:].copy()


def positions_of(data: bytes) -> Samples:
    at, states = unpacked(data, 7)
    return Samples(moments=at, states=states)


def turns_of(data: bytes) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    return unpacked(data, 5)


def forecast_of(text: str) -> Forecast:
    made_at, at, states = json.loads(text)
    return Forecast(made_at=made_at, flight=Samples(moments=np.array(at), states=np.array(states)))


@pytest.fixture(autouse=True)
def _simple_motion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Move simply, and read files of a simple kind. How real ones are read is tested elsewhere."""
    for module in (fit, prepare, judge):
        monkeypatch.setattr(module, "day_states", simple_states)
    monkeypatch.setattr(prepare, "read_positions", positions_of)
    monkeypatch.setattr(prepare, "read_turns", turns_of)
    monkeypatch.setattr(prepare, "read_forecast", forecast_of)


def push(starts_at: float, seconds: float, gains: tuple[float, float, float]) -> Push:
    radial, along, across = (MetersPerSecond(gain) for gain in gains)
    return Push(
        starts_at=Seconds(starts_at),
        ends_at=Seconds(starts_at + seconds),
        radial=radial,
        along=along,
        across=across,
    )


def true_orbit(seed: int = 3) -> RecordedOrbit:
    """Two days, with a turn on the first and a reboost on the second."""
    tilt = np.array([[1, 0, 0], [0, 0.6, 0.8]])
    orbit = RecordedOrbit(
        seed=seed,
        sunlight=0.004,
        starts_at=Seconds(START),
        states=np.vstack([(np.array([[RADIUS], [RADIUS * RATE]]) * tilt).ravel()] * 2),
        drag=np.full((2, 4), 0.008),
        pushes=(
            push(START + TURN - 300, 600, (0.01, -0.02, 0.03)),
            push(float(BURN.starts_at), 290, GAINS),
        ),
    )
    end = simple_states(orbit, 0, np.array([START + DAY]))[0]
    return dataclasses.replace(orbit, states=np.vstack([orbit.states[0], end]))


def flown(orbit: RecordedOrbit, step: float) -> Samples:
    """Sample both days."""
    grid = np.arange(0, DAY, step)
    states = [simple_states(orbit, day, START + day * DAY + grid) for day in (0, 1)]
    return Samples(moments=START + np.concatenate([grid, DAY + grid]), states=np.vstack(states))


def guess(orbit: RecordedOrbit) -> RecordedOrbit:
    """Forget what a fit has to find."""
    return dataclasses.replace(
        orbit,
        sunlight=0.005,
        states=orbit.states + np.array([500, -300, 200, 0.3, 0.2, -0.4]),
        drag=np.full((2, 4), 0.006),
        pushes=(push(START + TURN - 300, 600, (0, 0, 0)), BURN),
    )


def test_a_fit_finds_the_orbit_and_drops_what_does_not_belong() -> None:
    truth, measured = true_orbit(), flown(true_orbit(), 60)
    evidence = choose_evidence(guess(truth), [], measured)
    evidence.points[100] += 3000
    found = fit_orbit(guess(truth), evidence)
    assert np.nonzero(found.is_dropped)[0].tolist() == [100]
    assert found.evidence is evidence
    assert (found.orbit.states == read_orbit(write_orbit(found.orbit)).states).all()
    assert float(found.largest_join) <= 0.2
    assert float(found.largest_speed_join) <= 2e-4
    assert found.orbit.states == pytest.approx(truth.states, abs=8)
    assert found.orbit.drag == pytest.approx(truth.drag, abs=3e-4)
    assert found.orbit.sunlight == pytest.approx(truth.sunlight, abs=2e-4)
    for mine, true in zip(found.orbit.pushes, truth.pushes, strict=True):
        for name in ("radial", "along", "across"):
            assert getattr(mine, name) == pytest.approx(getattr(true, name), abs=8e-3)


@pytest.mark.parametrize(("drag", "bound"), [(0.05, 0.03), (-0.01, 2e-4)])
def test_drag_stays_within_its_bounds(drag: float, bound: float) -> None:
    truth = dataclasses.replace(true_orbit(), drag=np.full((2, 4), drag))
    end = simple_states(truth, 0, np.array([START + DAY]))
    truth = dataclasses.replace(truth, states=np.vstack([truth.states[:1], end]))
    evidence = choose_evidence(guess(truth), [], flown(truth, 60))
    evidence = dataclasses.replace(evidence, scatter=evidence.scatter * 10)
    found = fit_orbit(guess(truth), evidence)
    assert found.orbit.drag == pytest.approx(np.full((2, 4), bound), abs=1e-9)


@pytest.mark.parametrize("sunlight", [-0.01, 0.05])
def test_sunlight_at_a_bound_is_an_error(sunlight: float) -> None:
    truth = dataclasses.replace(true_orbit(), sunlight=sunlight)
    end = simple_states(truth, 0, np.array([START + DAY]))
    truth = dataclasses.replace(truth, states=np.vstack([truth.states[:1], end]))
    with pytest.raises(ValueError, match="lies at a bound"):
        fit_orbit(guess(truth), choose_evidence(guess(truth), [], flown(truth, 60)))


def test_days_that_never_join_are_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = choose_evidence(guess(true_orbit()), [], flown(true_orbit(), 600))
    noise = np.random.default_rng(1)

    def restless(
        orbit: RecordedOrbit, day: int, moments: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        states = simple_states(orbit, day, moments)
        return states + noise.normal(size=states.shape)

    monkeypatch.setattr(fit, "day_states", restless)
    with pytest.raises(ValueError, match="do not join after 16"):
        fit_orbit(guess(true_orbit()), evidence)


@given(days=st.floats(0, 100), is_early=st.booleans())
def test_positions_outside_the_days_are_refused(days: float, *, is_early: bool) -> None:
    moment = START - 1 - days * DAY if is_early else START + (2 + days) * DAY
    evidence = Evidence(
        moments=np.array([moment]),
        points=np.zeros((1, 3)),
        scatter=np.ones((1, 3)),
        is_measured=np.array([True]),
        gain_doubt=np.ones((2, 3)),
        drag_doubt=np.inf,
        sunlight_doubt=np.inf,
    )
    with pytest.raises(ValueError, match="outside the days"):
        fit_orbit(true_orbit(), evidence)


@given(seed=st.integers(0, 10**8))
def test_ten_minutes_of_each_hour_are_withheld_except_near_pushes(seed: int) -> None:
    orbit = true_orbit(seed)
    moments = np.array([START + 60.0 * n for n in range(2880)])
    withheld = is_withheld(orbit, moments)
    assert (is_withheld(orbit, moments[500:900]) == withheld[500:900]).all()
    lonely = is_withheld(dataclasses.replace(orbit, pushes=()), moments)
    assert (lonely.reshape(48, 60).sum(axis=1) == 10).all()
    changes = np.abs(np.diff(lonely.reshape(48, 60).astype(int), axis=1)).sum(axis=1)
    assert (changes <= 2).all()
    is_near = np.zeros(2880, dtype=np.bool_)
    for near in orbit.pushes:
        since = moments - float(near.starts_at)
        is_near |= (since > -900) & (since < float(near.ends_at - near.starts_at) + 900)
    assert (withheld == (lonely & ~is_near)).all()
    assert (is_withheld(true_orbit(seed + 1), moments) != withheld).any()


def forecast(start: float, orbit: RecordedOrbit) -> Forecast:
    """Expect the true flight, for as long as it is known."""
    every = flown(orbit, 240)
    is_later = every.moments >= start
    return Forecast(
        made_at="",
        flight=Samples(moments=every.moments[is_later], states=every.states[is_later]),
    )


@given(second=st.integers(1, 360), age=st.floats(100, 2 * DAY))
def test_rows_count_until_a_newer_file_or_a_reboost(second: int, age: float) -> None:
    starts = (START, START + 240.0 * second)
    files = [forecast(start, true_orbit()) for start in starts]
    burn = float(BURN.starts_at)
    ends = (min(starts[1], burn), burn if starts[1] < burn else np.inf)
    for file, start, end, usable in zip(
        files, starts, ends, usable_rows(files, Seconds(age)), strict=True
    ):
        moments = file.flight.moments
        assert usable.tolist() == ((moments <= start + age) & (moments < end)).tolist()


@settings(deadline=None)
@given(second=st.integers(100, 300))
def test_evidence_is_chosen_by_source_and_age(second: int) -> None:
    truth = true_orbit()
    start = START + 240.0 * second
    files = [forecast(START, truth), forecast(start, truth)]
    measured = flown(truth, 60)
    evidence = choose_evidence(truth, files, measured)
    assert (np.diff(evidence.moments) >= 0).all()
    parts = [evidence.moments[evidence.moments // DAY == START / DAY + day] for day in (0, 1)]
    states = np.vstack([simple_states(truth, day, part) for day, part in enumerate(parts)])
    assert np.abs(misses(states, evidence.points)).max() < 1e-3
    is_measured = evidence.is_measured
    assert not is_withheld(truth, evidence.moments[is_measured]).any()
    assert (np.diff(evidence.moments[is_measured] // 300) >= 1).all()
    assert is_measured.sum() > 480
    assert (evidence.scatter[is_measured] == [60, 200, 60]).all()
    expected = evidence.moments[~is_measured]
    begins = np.where(expected < start, START, start)
    assert (((expected - begins) % 960) == 0).all()
    assert len(expected) == np.ceil(240 * second / 960) + len(
        np.arange(start, min(float(BURN.starts_at), start + 1.5 * DAY + 1), 960)
    )
    age = (expected - begins) / DAY
    wanted = np.column_stack([30 + 30 * age, 60 + 250 * age**2, 60 + 10 * age])
    assert evidence.scatter[~is_measured] == pytest.approx(wanted)
    assert evidence.gain_doubt == pytest.approx(
        np.array([[0.06, 0.06, 0.06], [0.029, 0.145, 0.029]])
    )


@dataclasses.dataclass(frozen=True)
class SameProcess:
    """Works like a pool of processes, but in this one."""

    jobs: int

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Nothing has to be closed."""

    map = staticmethod(in_order)


def times(first: list[float], second: list[float]) -> list[float]:
    """Turn by the second quaternion, then by the first."""
    a, b, c, d = first
    e, f, g, h = second
    return [
        a * e - b * f - c * g - d * h,
        a * f + b * e + c * h - d * g,
        a * g - b * h + c * e + d * f,
        a * h + b * g - c * f + d * e,
    ]


def station_turn(moment: float) -> list[float]:
    """Fly level, with the nose 0.1 rad to starboard, and tail first after the turn."""
    tilt, phase = np.arccos(0.6) / 2, RATE * (moment - START) / 2
    yaw = (3.0 if moment > START + TURN else 0.1) / 2
    plane = times([np.cos(tilt), np.sin(tilt), 0, 0], [np.cos(phase), 0, 0, np.sin(phase)])
    return times(times(plane, [0.5, -0.5, -0.5, 0.5]), [np.cos(yaw), 0, 0, np.sin(yaw)])


@pytest.fixture
def raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Fill a folder with made-up files, and let the command write next to it."""
    truth = true_orbit()
    for name in ("raw/maxi", "raw/nasa", "raw/space_track", "records"):
        (tmp_path / name).mkdir(parents=True)
    folder = tmp_path / "raw"
    measured = flown(truth, 60)
    for day in (0, 1):
        half = slice(1440 * day, 1440 * (day + 1))
        content = packed(measured.moments[half], measured.states[half])
        (folder / f"maxi/{day}.orb.gz").write_bytes(content)
    moments = START + np.array([4.0 * n for n in range(21600) if not 5000 <= n < 5100])
    turns = np.array([station_turn(moment) for moment in moments.tolist()])
    for name, rows in (("0", slice(9001)), ("1", slice(9000, 15000)), ("2", slice(15010, None))):
        content = packed(moments[rows], turns[rows])
        (folder / f"maxi/{name}.iat.gz").write_bytes(content)
    for start in (0, 30000):
        flight = forecast(START + start, truth).flight
        text = json.dumps([str(start), flight.moments.tolist(), flight.states.tolist()])
        (folder / f"nasa/{start}.txt").write_text(text, encoding="utf-8")
    row = {"GP_ID": "5", "CREATION_DATE": "2026-04-01T09:00:00"}
    history = json.dumps([row | {"TLE_LINE1": FIRST, "TLE_LINE2": SECOND}])
    (folder / "space_track/gp_history_25544.json").write_text(history, encoding="utf-8")
    (folder / "earth_orientation.txt").write_text(
        "".join(f"{'':7}{day:8.2f} day\n" for day in (61009, 61010, 61284, 61285)), encoding="utf-8"
    )
    (folder / "space_weather.csv").write_text(
        "DATE,KP\r\n2025-11-30,1\n2025-12-01,2\n2026-09-01,3\n2026-09-02,4\n", encoding="utf-8"
    )
    monkeypatch.setattr(command, "ProcessPoolExecutor", SameProcess)
    monkeypatch.setattr(command, "RECORDS", tmp_path / "records")
    monkeypatch.setattr(command, "POSITIONS", tmp_path / "positions.csv")
    monkeypatch.setattr("sys.argv", ["pact-replay", str(folder), "--seed", "3"])
    return folder


def test_the_command_makes_all_records(raw: Path, capsys: pytest.CaptureFixture[str]) -> None:
    command.main()
    report = capsys.readouterr().out
    records = {path.name: path.read_text(encoding="utf-8") for path in raw.parent.glob("records/*")}
    truth, orbit = true_orbit(), read_orbit(records["orbit.csv"])
    assert (orbit.seed, orbit.starts_at) == (3, START)
    assert orbit.states == pytest.approx(truth.states, abs=8)
    assert [(p.starts_at, p.ends_at) for p in orbit.pushes] == [
        (p.starts_at, p.ends_at) for p in truth.pushes
    ]
    attitude = read_attitude(records["attitude.csv"])
    is_after = attitude.moments > START + TURN
    for is_part, yaw in ((~is_after, 0.1), (is_after, 3.0)):
        wanted = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        assert np.abs(attitude.turns[is_part] @ wanted) == pytest.approx(1, abs=1e-6)
    assert attitude.moments[[0, -1]].tolist() == [START, START + DAY - 4]
    assert attitude.moments[attitude.is_unseen].tolist() == [
        START + 4 * 4999,
        START + 4 * 15099,
    ]
    assert START + 4 * 9100 in attitude.moments
    assert records["elements.csv"] == f"1775034000,5,{FIRST},{SECOND}\n"
    assert records["earth_orientation.txt"] == "        61010.00 day\n       61284.00 day\n"[1:]
    assert records["space_weather.csv"] == "DATE,KP\n2025-12-01,2\n2026-09-01,3\n"
    positions = [
        line.split(",") for line in (raw.parent / "positions.csv").read_text("utf-8").splitlines()
    ]
    assert {name for name, *_ in positions} == {"maxi", "nasa"}
    for name, at, *place in positions:
        day = int((float(at) - START) // DAY)
        state = simple_states(truth, day, np.array([float(at)]))[0]
        assert [float(value) for value in place] == pytest.approx(state[:3], abs=0.06), name
        assert name == "nasa" or is_withheld(orbit, np.array([float(at)]))[0]
    lines = report.splitlines()
    assert sum(line.startswith("- met: ") for line in lines) == 3
    assert "- Seed: 3" in lines
    table = {line.split(" | ")[0]: line.split(" | ")[1:] for line in lines if line.startswith("| ")}
    assert 300 < int(table["| MAXI, withheld from the fit"][0]) < 480
    assert int(table["| NASA, first six hours of each file"][0]) == 91 + 91
    assert float(table["| MAXI, withheld from the fit"][3]) < 20
    burn = [float(value) for value in table["| 2026-04-16 02:34:20"][0].split(", ")]
    assert burn == pytest.approx(GAINS, abs=8e-3)
    assert table["| 14"][0] == "1"
    assert "1 gaps over a minute" in report
    assert "- 2026-04-15 05:33:16: 7 min" in lines
    assert "Dropped, as more than 5 sigma off: 0 of " in report


def test_an_orbit_that_misses_a_limit_is_an_error(
    raw: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = raw / "nasa/30000.txt"
    made_at, at, states = json.loads(path.read_text(encoding="utf-8"))
    moved = (np.array(states) + np.array([0, 0, 2000, 0, 0, 0])).tolist()
    path.write_text(json.dumps([made_at, at, moved]), encoding="utf-8")
    with pytest.raises(SystemExit, match="misses a limit"):
        command.main()
    report = capsys.readouterr().out
    assert "**MISSED**: 95% of NASA" in report
    assert report.count("**MISSED**") == 1
    assert " of NASA" in report.partition("Dropped")[2]


def test_missing_files_are_fetched_or_named(raw: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetched: list[Path] = []
    monkeypatch.setattr(command, "fetch", fetched.append)
    monkeypatch.setattr("sys.argv", ["pact-replay", str(raw), "--seed", "3", "--fetch"])
    for path in raw.glob("maxi/*.iat.gz"):
        path.unlink()
    with pytest.raises(SystemExit, match="does not hold the files"):
        command.main()
    assert fetched == [raw]


def test_nothing_is_fetched_unasked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetch = Mock()
    monkeypatch.setattr(command, "fetch", fetch)
    monkeypatch.setattr(command, "ProcessPoolExecutor", SameProcess)
    monkeypatch.setattr("sys.argv", ["pact-replay", str(tmp_path), "--seed", "3"])
    with pytest.raises(SystemExit, match="no records"):
        command.main()
    fetch.assert_not_called()


def test_the_command_explains_itself(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["somewhere.py", "--help"])
    with pytest.raises(SystemExit):
        command.main()
    words = " ".join(capsys.readouterr().out.split())
    assert words.startswith("usage: pact-replay [-h] [--fetch] --seed SEED [--jobs JOBS] raw ")
    assert "raw Make the flight records. positional arguments:" in words
    assert "raw the folder of the downloaded files, 1.9 GB options:" in words
    assert "--fetch first download what is missing --seed SEED" in words
    assert "SEED chooses what judges the fit --jobs JOBS" in words
    assert words.endswith("JOBS how many days to fly side by side")


def doubt(
    orbit: RecordedOrbit, first: RecordedOrbit, evidence: Evidence, change: NDArray[np.float64]
) -> float:
    """Add up how unlikely an orbit is after a change of its first state, drag, pushes and light."""
    drag = orbit.drag + change[6:14].reshape(2, 4)
    pushes = tuple(
        push(
            float(old.starts_at),
            float(old.ends_at - old.starts_at),
            (float(old.radial) + gain[0], float(old.along) + gain[1], float(old.across) + gain[2]),
        )
        for old, gain in zip(orbit.pushes, change[14:20].reshape(2, 3).tolist(), strict=True)
    )
    moved = dataclasses.replace(
        orbit, drag=drag, pushes=pushes, sunlight=orbit.sunlight + float(change[20])
    )
    state = orbit.states[0] + change[:6]
    total = 0.0
    for day in (0, 1):
        moved = dataclasses.replace(moved, states=np.array([state, state]))
        is_today = evidence.moments // DAY == START / DAY + day
        states = simple_states(moved, day, evidence.moments[is_today])
        off = misses(states, evidence.points[is_today]) / evidence.scatter[is_today]
        total += float((off**2).sum())
        state = simple_states(moved, day, np.array([START + (day + 1) * DAY]))[0]
    gains = [
        [
            float(new.radial - old.radial),
            float(new.along - old.along),
            float(new.across - old.across),
        ]
        for new, old in zip(pushes, first.pushes, strict=True)
    ]
    beliefs = (
        np.diff(drag.ravel()) / 6e-4,
        (drag - first.drag) / evidence.drag_doubt,
        np.array(gains) / evidence.gain_doubt,
        (moved.sunlight - first.sunlight) / evidence.sunlight_doubt,
    )
    return total + sum(float((belief**2).sum()) for belief in map(np.asarray, beliefs))


@settings(deadline=None, max_examples=20)
@given(
    seed=st.integers(0, 10**6),
    drag_doubt=st.floats(5e-4, 5e-3),
    sunlight_doubt=st.floats(1e-4, 1e-3),
    piece=st.integers(0, 7),
    excess=st.sampled_from([0, 0.03, -0.015]),
)
def test_no_small_change_makes_a_fit_better(
    seed: int, drag_doubt: float, sunlight_doubt: float, piece: int, excess: float
) -> None:
    truth = true_orbit()
    truth.drag[piece // 4, piece % 4] += excess
    end = simple_states(truth, 0, np.array([START + DAY]))[0]
    truth = dataclasses.replace(truth, states=np.vstack([truth.states[0], end]))
    noise = np.random.default_rng(seed)
    evidence = choose_evidence(guess(truth), [], flown(truth, 600))
    evidence = dataclasses.replace(
        evidence,
        points=evidence.points + noise.normal(scale=60, size=evidence.points.shape),
        gain_doubt=noise.uniform(0.02, 0.2, size=(2, 3)),
        drag_doubt=drag_doubt,
        sunlight_doubt=sunlight_doubt,
    )
    best = fit_orbit(guess(truth), evidence, in_order)
    evidence = dataclasses.replace(
        evidence, scatter=np.where(best.is_dropped[:, None], np.inf, evidence.scatter)
    )
    found = best.orbit
    drag = found.drag.ravel()
    assert ((drag >= 2e-4) & (drag <= 0.03)).all()
    steps = np.array([5.0] * 3 + [5e-3] * 3 + [2e-4] * 8 + [3e-3] * 6 + [1e-4])
    for number, step in enumerate(steps):
        change = np.zeros(21)
        change[number] = step
        less, now, more = (
            doubt(found, guess(truth), evidence, sign * change) for sign in (-1, 0, 1)
        )
        slope = (more - less) / np.sqrt(8 * (more + less - 2 * now))
        is_least, is_most = (
            6 <= number < 14 and drag[number - 6] == bound for bound in (2e-4, 0.03)
        )
        assert is_most or slope > -0.05, number
        assert is_least or slope < 0.05, number


@settings(deadline=None)
@example(seed=100464, count=8)
@example(seed=500464, count=8)
@example(seed=400019, count=8)
@given(seed=st.integers(0, 10**9), count=st.integers(1, 8))
def test_a_solution_within_bounds_is_the_best_one(seed: int, count: int) -> None:
    random = np.random.default_rng(seed)
    rows = random.normal(size=(2 * count + 2, count + 1))
    rows[:, :-1] = rows[:, :-1] * 10 ** random.uniform(-2, 2, count) + 3 * rows[:, :1]
    triangle = np.linalg.qr(rows, mode="r")[:count]
    least, most = -random.uniform(0, 0.3, count), random.uniform(0, 0.3, count)
    solved = fit._within_bounds(triangle, least, most)
    assert ((solved >= least) & (solved <= most)).all()
    slopes, right = triangle[:, :-1], triangle[:, -1]
    pull = slopes.T @ (right - slopes @ solved)
    pull /= np.linalg.norm(slopes, axis=0) * np.linalg.norm(right)
    is_inside = (solved > least) & (solved < most)
    assert np.abs(pull[is_inside]).max(initial=0) < 1e-9
    assert (pull[solved == least] < 1e-9).all()
    assert (pull[solved == most] > -1e-9).all()


def test_a_solution_that_no_bound_stops_takes_one_step(monkeypatch: pytest.MonkeyPatch) -> None:
    solve = Mock(side_effect=np.linalg.lstsq)
    monkeypatch.setattr(np.linalg, "lstsq", solve)
    solved = fit._within_bounds(np.array([[1.0, 0.5]]), np.array([-1.0]), np.array([1.0]))
    assert solved.tolist() == [0.5]
    assert solve.call_count == 1


@given(gaps=st.lists(st.floats(1, 700), min_size=2, max_size=60))
def test_the_rows_nearest_to_each_16th_minute_are_picked(gaps: list[float]) -> None:
    moments = START + np.cumsum(gaps)
    picked = set[float]()
    wanted = [moments[0] + 960 * n for n in range(50) if moments[0] + 960 * n < moments[-1]]
    for at in wanted:
        nearest = min(moments.tolist(), key=lambda moment, at=at: abs(moment - at))
        picked |= {nearest} if abs(nearest - at) <= 120 else set()
    assert set(moments[evidence_module._every_16_minutes(moments)].tolist()) == picked


@settings(deadline=None, max_examples=15)
@given(
    gains=st.tuples(*[st.floats(-0.3, 0.3)] * 3),
    begins=st.integers(8 * 3600, 20 * 3600).filter(lambda at: 600 <= at % 21600 <= 21000),
)
def test_a_reboost_is_measured_alone(gains: tuple[float, float, float], begins: int) -> None:
    """Here, drag is a kick every six hours. Nothing tells it from a reboost in the same minutes."""
    calm = dataclasses.replace(true_orbit(), pushes=())
    burn = push(START + DAY + begins // 60 * 60, 300, gains)
    truth = dataclasses.replace(calm, pushes=(burn,))
    believed = push(float(burn.starts_at), 300, (0, 0, 0))
    found = prepare.fit_reboost(calm, flown(truth, 60), believed)
    assert (found.starts_at, found.ends_at) == (burn.starts_at, burn.ends_at)
    expected = prepare.fit_reboost(calm, flown(calm, 60), believed)
    for name, gain in zip(("radial", "along", "across"), gains, strict=True):
        assert float(getattr(expected, name)) == pytest.approx(0, abs=1e-3)
        assert float(getattr(found, name)) == pytest.approx(gain, abs=3e-2)


@settings(deadline=None)
@given(cut=st.integers(1, 99), repeated=st.integers(0, 5))
def test_files_are_read_and_joined(cut: int, repeated: int) -> None:
    every = flown(true_orbit(), 1800)
    parts = (slice(cut), slice(max(0, cut - repeated), None))
    if cut >= len(every.moments):
        parts = (slice(None), slice(-1, None))
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        for kind in ("maxi", "nasa"):
            (folder / kind).mkdir()
        for number, part in enumerate(parts):
            content = packed(every.moments[part], every.states[part])
            (folder / f"maxi/{number}.orb.gz").write_bytes(content)
            (folder / f"maxi/{number}.iat.gz").write_bytes(b"")
            text = json.dumps([str(number), [START + cut * number], [[0.0] * 6]])
            (folder / f"nasa/{number}.txt").write_text(text, encoding="utf-8")
        sources = prepare.read_sources(folder, in_order)
        assert sources.turn_files == [folder / "maxi/0.iat.gz", folder / "maxi/1.iat.gz"]
    assert (sources.measured.moments == every.moments).all()
    assert (sources.measured.states == every.states).all()
    assert [one.made_at for one in sources.forecasts] == ["0", "1"]


@pytest.fixture(scope="module")
def turn_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Fly level for a day, about once a second for the coarse look at it."""
    path = tmp_path_factory.mktemp("maxi") / "0.iat.gz"
    moments = START + np.arange(0, DAY, 40)
    path.write_bytes(packed(moments, np.array([station_turn(at) for at in moments.tolist()])))
    return path


@settings(deadline=None, max_examples=12)
@given(seed=st.integers(0, 10**8))
def test_the_fit_of_the_period_never_sees_what_is_withheld(turn_file: Path, seed: int) -> None:
    truth = true_orbit()
    sources = prepare.Sources(
        forecasts=[forecast(START, truth)], measured=flown(truth, 60), turn_files=[turn_file]
    )
    found = prepare.fit_period(sources, seed, in_order)
    seen = found.evidence.moments[found.evidence.is_measured]
    assert not is_withheld(found.orbit, seen).any()
    assert len(seen) > 400
    assert found.orbit.seed == seed
    assert found.orbit.states == pytest.approx(truth.states, abs=20)
    assert len(found.orbit.pushes) == 2


def test_a_midnight_without_positions_is_an_error(turn_file: Path) -> None:
    every = flown(true_orbit(), 60)
    is_kept = np.abs(every.moments - START - DAY) > 3600
    measured = Samples(moments=every.moments[is_kept], states=every.states[is_kept])
    sources = prepare.Sources(forecasts=[], measured=measured, turn_files=[turn_file])
    with pytest.raises(ValueError, match="no position within an hour of 1776297600"):
        prepare.fit_period(sources, 1, in_order)


@settings(deadline=None, max_examples=15)
@given(gap=st.floats(-60, 60), yaw=st.floats(-3, 3))
def test_the_days_of_attitude_are_joined(gap: float, yaw: float) -> None:
    orbit = dataclasses.replace(
        true_orbit(), sunlight=0.0, drag=np.zeros((3, 4)), pushes=(), states=np.zeros((3, 6))
    )
    orbit.states[0] = true_orbit().states[0]
    for day in (0, 1):
        orbit.states[day + 1] = simple_states(orbit, day, np.array([START + (day + 1) * DAY]))
    nose = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    start = START + DAY + gap
    files = [np.arange(START + DAY - 1800, START + DAY + 1, 4), np.arange(start, start + 1800, 4)]
    with tempfile.TemporaryDirectory() as name:
        paths = [Path(name) / f"{number}.iat.gz" for number in (0, 1)]
        for path, moments in zip(paths, files, strict=True):
            turns = [times(station_turn(at - 1e-9), nose) for at in moments.tolist()]
            path.write_bytes(packed(moments, np.array(turns)))
        sources = prepare.Sources(forecasts=[], measured=flown(orbit, 3600), turn_files=paths)
        found = prepare.thin_period(sources, orbit, in_order)
    assert (np.diff(found.moments) > 0).all()
    assert found.moments[0] == files[0][0]
    assert found.moments[-1] == files[1][-1]
    earlier = files[0][files[0] < start]
    is_gap = start - earlier[-1] > 5
    assert found.moments[found.is_unseen].tolist() == ([earlier[-1]] if is_gap else [])
    every = np.concatenate([earlier, files[1]])
    wanted = times([np.cos(1.5), 0, 0, np.sin(1.5)], nose)
    assert np.abs(recorded_turns(found, every) @ wanted) == pytest.approx(1, abs=1e-7)


@given(moments=st.sets(st.integers(0, 2 * 86400 - 1), min_size=1), up=st.floats(-900, 900))
def test_distances_are_told_for_each_position(moments: set[int], up: float) -> None:
    orbit = true_orbit()
    at = START + np.array(sorted(moments), dtype=np.float64)
    days = ((at - START) // DAY).astype(int)
    states = np.vstack([simple_states(orbit, day, at[days == day]) for day in (0, 1)])
    ahead = np.arange(len(at)) * 1.0
    most = float(len(at))
    axes = orbit_axes(states)
    states[:, :3] += up * axes[:, 0] + ahead[:, None] * axes[:, 1]
    found = judge.distances(orbit, Samples(moments=at, states=states), in_order)
    assert found[:, 0] == pytest.approx(np.full(len(at), up), abs=1 + most**2 / 1e6)
    assert found[:, 1] == pytest.approx(ahead, abs=0.1 + 2e-4 * most)
    assert found[:, 2] == pytest.approx(0, abs=1e-3)


@given(seed=st.integers(0, 10**8), begins=st.sampled_from([1769817600.0, 1785456000.0]))
def test_only_withheld_positions_of_the_period_judge(seed: int, begins: float) -> None:
    orbit = dataclasses.replace(true_orbit(seed), starts_at=Seconds(begins), pushes=())
    moments = begins + np.arange(0, 2 * DAY, 60)
    states = np.arange(6.0 * len(moments)).reshape(-1, 6)
    found = judge.withheld_positions(orbit, Samples(moments=moments, states=states))
    is_inside = (moments >= 1769904000) & (moments < 1785542400)
    is_wanted = is_inside & is_withheld(orbit, moments)
    assert found.moments.tolist() == moments[is_wanted].tolist()
    assert (found.states == states[is_wanted]).all()


@given(hours=st.floats(-9, 1), end=st.sampled_from([1769904000.0, 1785542400.0]))
def test_six_hours_of_each_forecast_judge(hours: float, end: float) -> None:
    starts = [end + 3600 * hours - 2 * DAY * later for later in (1, 0)]
    flights = [
        Samples(moments=start + np.arange(0, DAY, 240), states=np.full((360, 6), start))
        for start in starts
    ]
    found = judge.fresh_positions([Forecast(made_at="", flight=flight) for flight in flights])
    every = np.concatenate([start + np.arange(0, 21601, 240) for start in starts])
    is_wanted = (every >= 1769904000) & (every < 1785542400)
    assert found.moments.tolist() == every[is_wanted].tolist()
    assert (found.states[:, 0] == np.repeat(starts, 91)[is_wanted]).all()


def element_set(day: float) -> ElementSet:
    """Move the epoch of the example to a day of 2026."""
    line = f"{FIRST[:20]}{day:012.8f}{FIRST[32:68]}"
    digits = sum(int(sign) if sign.isdigit() else sign == "-" for sign in line)
    data = read_orbit_data(f"{line}{digits % 10}\n{SECOND}")
    return ElementSet(created_at=data.epoch_at, number=1, orbit=data)


def test_a_line_sums_up_all_distances() -> None:
    off = np.zeros((201, 3))
    off[:, 1] = np.arange(0, 1001, 5)[::-1]
    assert judge._summary("some", off) == "| some | 201 | 500 | 950 | 1000 | 50.25% |"


def test_element_sets_are_judged_by_their_age() -> None:
    orbit = true_orbit()
    sets = tuple(element_set(day) for day in (102, 105, 105.25, 105.75, 107))
    rows = []
    for age, chosen in ((0, sets[1:4]), (1, sets[1:4]), (3, sets[:1])):
        lengths = []
        for one in chosen:
            moment = float(one.orbit.epoch_at) + age * DAY
            at = satkit.time.from_unixtime(moment)
            tle = satkit.TLE.from_lines([one.orbit.first_line, one.orbit.second_line])
            turn = satkit.frametransform.rotation(satkit.frame.TEME, satkit.frame.GCRF, at)
            place = turn * np.ravel(satkit.sgp4(tle, at)[0])
            day = int((moment - START) // DAY)
            state = simple_states(orbit, day, np.array([moment]))
            lengths.append(float(np.linalg.norm(misses(state, place[None]))) / 1000)
        middle, most = np.median(lengths), np.percentile(lengths, 95)
        rows.append(f"| {age} | {len(chosen)} | {middle:.2f} | {most:.2f} | {max(lengths):.2f} |")
    assert judge._age_lines(orbit, sets, in_order) == rows


@settings(deadline=None)
@example(seed=1, share=0.0, late=0.0, error=0.03)
@example(seed=1, share=0.0, late=0.0, error=-0.03)
@example(seed=1, share=0.05, late=0.05, error=0.0)
@given(
    seed=st.integers(0, 10**8),
    share=st.floats(0, 0.1),
    late=st.floats(0, 0.1),
    error=st.floats(-0.06, 0.06),
)
def test_the_report_tells_everything(seed: int, share: float, late: float, error: float) -> None:
    truth = true_orbit(seed)
    measured, expected = flown(truth, 60), forecast(START, truth).flight
    for flight, part in ((measured, share), (expected, late)):
        is_bad = np.random.default_rng(1).uniform(size=len(flight.moments)) < part
        flight.states[is_bad, :3] *= 1 + 2000 / RADIUS
    sources = prepare.Sources(
        forecasts=[Forecast(made_at="", flight=expected)], measured=measured, turn_files=[]
    )
    evidence = Evidence(
        moments=START + np.array([1, DAY + 2, 3, 4, 5]),
        points=np.zeros((5, 3)),
        scatter=np.ones((5, 3)),
        is_measured=np.array([True, False, True, True, True]),
        gain_doubt=np.ones((2, 3)),
        drag_doubt=np.inf,
        sunlight_doubt=np.inf,
    )
    found = fit.Fit(
        orbit=truth,
        evidence=evidence,
        is_dropped=np.array([True, True, True, True, False]),
        largest_join=Meters(0.125),
        largest_speed_join=MetersPerSecond(0.00015),
    )
    attitude = RecordedAttitude(
        moments=START + np.array([0, 10, 160, 220, 400.0]),
        turns=np.tile([1.0, 0, 0, 0], (5, 1)),
        is_unseen=np.array([False, True, True, False, False]),
    )
    alone = dataclasses.replace(truth.pushes[1], along=MetersPerSecond(GAINS[1] + error))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(judge, "fit_reboost", Mock(return_value=alone))
        judgment = judge.judge(sources, found, attitude, (element_set(105.5),), in_order)
    withheld = judge.withheld_positions(truth, measured)
    off = judge.distances(truth, withheld, in_order)
    fresh = judge.distances(truth, judge.fresh_positions(sources.forecasts), in_order)
    is_near = np.abs(withheld.moments - float(BURN.starts_at)) < DAY
    measured_along = float(alone.along)
    is_met = [
        np.percentile(np.linalg.norm(off, axis=1), 95) <= 500,
        np.percentile(np.linalg.norm(fresh, axis=1), 95) <= 500,
        abs(measured_along - GAINS[1]) <= 0.03,
    ]
    words = ["met" if met else "**MISSED**" for met in is_met]
    assert judgment.is_good == all(is_met)
    assert judgment.report == "\n".join(
        [
            "# How well the replayed flight agrees with what was measured",
            "",
            f"- {words[0]}: 95% of MAXI's withheld positions within 500 m",
            f"- {words[1]}: 95% of NASA's fresh positions within 500 m",
            f"- {words[2]}: each reboost within 0.03 m/s of its own fit",
            "- Largest join at midnight: 0.125 m",
            "- Largest join of the speed: 0.150 mm/s",
            f"- Seed: {seed}",
            "- Sunlight factor: 0.00400 m2/kg",
            "- Drag factors: 0.00800 to 0.00800 m2/kg",
            "",
            "| Positions | Number | Median, m | 95% within, m | Largest, m | Within 500 m |",
            "| --- | --- | --- | --- | --- | --- |",
            judge._summary("MAXI, withheld from the fit", off),
            judge._summary("the same within a day of a reboost", off[is_near]),
            judge._summary("NASA, first six hours of each file", fresh),
            "",
            "| Reboost | Gain in the orbit: radial, along, across, m/s | Fitted alone |",
            "| --- | --- | --- |",
            f"| 2026-04-16 02:34:20 | -0.050, 0.250, 0.020 | -0.050, {measured_along:.3f}, 0.020 |",
            "",
            "| Age of an element set, days | Number | Median, km | 95% within, km | Largest, km |",
            "| --- | --- | --- | --- | --- |",
            *judge._age_lines(truth, (element_set(105.5),), in_order),
            "",
            "Dropped, as more than 5 sigma off: 4 of 5.",
            "",
            "- 2026-04-15: 3 of MAXI",
            "- 2026-04-16: 1 of NASA",
            "",
            "The attitude has 5 points and 1 gaps over a minute.",
            "A turn there and back would not show in them:",
            "",
            "- 2026-04-15 00:00:10: 2 min",
            "",
        ]
    )


def test_a_damaged_file_stops_the_reading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(prepare, "read_positions", read_positions)
    for name in ("maxi/1.orb.gz", "maxi/1.iat.gz", "nasa/1.txt"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(gzip.compress(b"no table"))
    with pytest.raises(ValueError, match="FITS"):
        prepare.read_sources(tmp_path, in_order)
