"""Named files in an ordinary folder, on the payload's drives and on the ground alike."""

from pathlib import Path
from typing import override

from pact.common.contracts.devices import Storage


class Folder(Storage):
    """One folder of a real drive."""

    def __init__(self, path: Path) -> None:
        """Remove what a power cut left half written.

        Args:
            path: An existing folder that nothing else writes to.

        Raises:
            DeviceError: If the folder is missing or cannot be written.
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
