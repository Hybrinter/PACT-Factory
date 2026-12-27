"""A drive in memory, which outlasts a simulated power cut and can fill up."""

from typing import override

from pact.common.contracts.devices import DeviceError, Storage


class SimulatedDrive(Storage):
    """Holds files until the simulation ends.

    Like a real drive, it keeps the former file until the new one of that name is complete, so there
    must be room for both.
    """

    def __init__(self, capacity: int) -> None:
        """Start with an empty drive.

        Args:
            capacity: In bytes. A small one shows quickly what happens when it is full.
        """
        self._capacity = capacity
        self._files: dict[str, bytes] = {}

    @override
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._files))

    @override
    def read(self, name: str) -> bytes:
        if name not in self._files:
            raise FileNotFoundError(name)
        return self._files[name]

    @override
    def write(self, name: str, data: bytes) -> None:
        if len(data) > self.free_bytes():
            raise DeviceError(f"the drive has no room for {name}, which has {len(data)} bytes")
        self._files[name] = data

    @override
    def delete(self, name: str) -> None:
        if name not in self._files:
            raise FileNotFoundError(name)
        del self._files[name]

    @override
    def free_bytes(self) -> int:
        return self._capacity - sum(len(data) for data in self._files.values())
