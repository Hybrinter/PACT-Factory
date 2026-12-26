"""A drive in memory, which outlasts a simulated power cut and can fill up."""

from typing import override

from pact.common.contracts.devices import Storage


class SimulatedDrive(Storage):
    """Holds files until the simulation ends."""

    def __init__(self, capacity: int) -> None:
        """Start with an empty drive.

        Args:
            capacity: In bytes. A small one shows quickly what happens when it is full.
        """
        raise NotImplementedError

    @override
    def names(self) -> tuple[str, ...]:
        raise NotImplementedError

    @override
    def read(self, name: str) -> bytes:
        raise NotImplementedError

    @override
    def write(self, name: str, data: bytes) -> None:
        raise NotImplementedError

    @override
    def delete(self, name: str) -> None:
        raise NotImplementedError

    @override
    def free_bytes(self) -> int:
        raise NotImplementedError
