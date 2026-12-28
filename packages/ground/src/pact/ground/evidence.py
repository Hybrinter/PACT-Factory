"""Signed results of hardware tests, which are the evidence that a card is ready to fly (DAT-013).

A result names the exact card, software and tests by their digests, so that it cannot pass for that
of another. The owner signs it on the bench computer with `ssh-keygen` (DAT-018).
"""

import hashlib
import json
import re
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

SIGNER = "pact-bench"
PURPOSE = "pact-hardware-result"
TESTS = "tests/acceptance/hardware/"
JUDGES = (
    "packages/bench/src/",
    "packages/ground/src/pact/ground/checkout.py",
    "packages/ground/src/pact/ground/evidence.py",
    "packages/ground/src/pact/ground/software.py",
    TESTS,
)
DIGEST = "[0-9a-f]{64}"


class Level(StrEnum):
    """What the tests ran on.

    `SIL` is an ordinary computer and counts for nothing but a rehearsal. `PIL` is a real Jetson
    with a simulated stage and cameras, and `HIL` has the real ones too.
    """

    SIL = "sil"
    PIL = "pil"
    HIL = "hil"


@dataclass(frozen=True, slots=True, kw_only=True)
class HardwareResult:
    """What one run of the hardware tests showed.

    Attributes:
        level: What the tests ran on.
        date: The day of the run, such as `2027-03-01`.
        commit: The version of the repository on the bench computer.
        card: The digest of the settings card that the payload used.
        software: The digest that the payload reported for its own software (DAT-016).
        system: The payload's operating system and GPU libraries, as it reported them.
        model: The digest of the model that the payload loaded, or empty if none.
        calibration: The digest of the calibration that the payload loaded, or empty if none.
        bench: The digest of the tests, the simulator and the program that ran them.
        report: The digest of the detailed report, which stays outside the repository.
        tests: Whether each test passed, by file and name.
    """

    level: Level
    date: str
    commit: str
    card: str
    software: str
    system: str
    model: str
    calibration: str
    bench: str
    report: str
    tests: Mapping[str, bool]


def write_result(result: HardwareResult) -> bytes:
    """Write a result down, always in the same way.

    Args:
        result: Any.

    Returns:
        JSON, which `read_result` reads.
    """
    return (json.dumps(asdict(result), indent=2, sort_keys=True) + "\n").encode()


def read_result(data: bytes) -> HardwareResult:
    """Read a result, and refuse anything that `write_result` would not write.

    Args:
        data: The whole file.

    Returns:
        The result. Nothing is said yet about its signature, or whether the tests passed.

    Raises:
        ValueError: If a field is missing, unknown, there twice or of the wrong kind, or if there
            are no tests.
    """
    try:
        fields = cast("dict[str, Any]", json.loads(data))
        fields["level"] = Level(fields["level"])
        result = HardwareResult(**fields)
        same = write_result(result) == data
    except (KeyError, RecursionError, TypeError, ValueError) as error:
        raise ValueError(f"this is not a hardware result: {error}") from error
    digests = (result.card, result.software, result.bench, result.report)
    loaded = (result.model, result.calibration)
    texts = (*digests, *loaded, result.date, result.commit, result.system)
    if not same or not all(isinstance(text, str) for text in texts):
        raise ValueError("this is not a hardware result, or somebody edited it")
    if not all(re.fullmatch(DIGEST, digest) for digest in (*digests, *filter(None, loaded))):
        raise ValueError("a digest has 64 digits from 0 to f")
    if not result.tests or not all(type(passed) is bool for passed in result.tests.values()):
        raise ValueError("every test has to say whether it passed")
    return result


def bench_digest(repository: Mapping[str, bytes]) -> str:
    """Name what judges the payload: the tests, the simulator and the program that runs them.

    Args:
        repository: The content of its files by path. The others do not count.

    Returns:
        A SHA-256 as 64 hexadecimal digits. The kind of line endings does not count, and neither
        does ground software that has no part in the tests.
    """
    contents = {
        path: hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()
        for path, content in repository.items()
        if path.startswith(JUDGES)
    }
    return hashlib.sha256(json.dumps(contents, sort_keys=True).encode()).hexdigest()


def is_signed(data: bytes, signature: bytes, signers: bytes) -> bool:
    """Tell whether somebody with an accepted key signed exactly these bytes as a hardware result.

    Args:
        data: The whole result.
        signature: What `ssh-keygen -Y sign` wrote.
        signers: The accepted public keys, each on a line that begins with `pact-bench`.

    Returns:
        False also if the signature is damaged, or was made for another purpose.

    Raises:
        OSError: If `ssh-keygen` is not installed.
    """
    with tempfile.TemporaryDirectory() as place:
        keys, signed = Path(place) / "signers", Path(place) / "signature"
        keys.write_bytes(signers)
        signed.write_bytes(signature)
        command = ["ssh-keygen", "-Y", "verify", "-f", str(keys), "-I", SIGNER, "-n", PURPOSE]
        command += ["-s", str(signed)]
        return subprocess.run(command, input=data, check=False, capture_output=True).returncode == 0
