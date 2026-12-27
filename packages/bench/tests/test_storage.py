"""Tests of the drive in memory."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.bench.world.storage import SimulatedDrive
from pact.common.contracts.devices import DeviceError

FILES = st.dictionaries(st.text(min_size=1), st.binary(max_size=20), max_size=10)


@given(FILES, st.integers(0, 1000))
def test_it_gives_back_what_was_written(files: dict[str, bytes], room: int) -> None:
    used = sum(map(len, files.values()))
    drive = SimulatedDrive(used + room)
    for name, data in files.items():
        drive.write(name, data)
    assert drive.names() == tuple(sorted(files))
    assert {name: drive.read(name) for name in files} == files
    assert drive.free_bytes() == room
    for name in files:
        drive.delete(name)
    assert drive.names() == ()
    assert drive.free_bytes() == used + room


def test_replacing_a_file_needs_room_for_both() -> None:
    drive = SimulatedDrive(100)
    drive.write("image", b"a" * 60)
    with pytest.raises(DeviceError, match="image"):
        drive.write("image", b"b" * 41)
    assert drive.read("image") == b"a" * 60
    drive.write("image", b"b" * 40)
    assert drive.read("image") == b"b" * 40
    assert drive.free_bytes() == 60


def test_a_missing_file_can_be_neither_read_nor_deleted() -> None:
    drive = SimulatedDrive(10)
    with pytest.raises(FileNotFoundError, match="image"):
        drive.read("image")
    with pytest.raises(FileNotFoundError, match="image"):
        drive.delete("image")
