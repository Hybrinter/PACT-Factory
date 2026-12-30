"""Running the hardware tests with one settings card, and signing what they showed (DAT-013).

`uv run pact-bench CARD --key KEY` is all that has to be typed. The tests are every function in
tests/acceptance/hardware/, so none can be left out. Today they run against a stand-in.
"""

import argparse
import datetime as dt
import hashlib
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

from pact.bench.payloads import PayloadUnderTest, SoftwareOnlyPayload
from pact.ground.checkout import Checkout, read_checkout
from pact.ground.evidence import (
    PURPOSE,
    TESTS,
    HardwareResult,
    bench_digest,
    interchangeable,
    parts_digest,
    real_parts,
    write_result,
)
from pact.ground.software import expected_software

FOLDER = Path("build/results")
REPORT = "report.xml"
PHASES = 3


class _Recorder:
    """A pytest plugin that gives the tests their payload, and notes what became of each."""

    def __init__(self, payload: PayloadUnderTest, card: bytes) -> None:
        """Start with nothing noted."""
        self._payload = payload
        self._card = card
        self.phases: defaultdict[str, list[str]] = defaultdict(list)

    @pytest.fixture
    def payload(self) -> PayloadUnderTest:
        """Give a test the payload."""
        return self._payload

    @pytest.fixture
    def card(self) -> bytes:
        """Give a test the card that the payload has been told to use."""
        return self._card

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        """Note every test that has to run, so that one that never does is missed."""
        for item in session.items:
            self.phases[item.nodeid] = []

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        """Note how one phase of one test ended: its preparation, the test or the tidying up."""
        self.phases[report.nodeid].append(report.outcome)


def run_tests(
    payload: PayloadUnderTest, card: bytes, folder: Path, report: Path
) -> dict[str, bool]:
    """Run every hardware test of a folder.

    Args:
        payload: Has the card in use already.
        card: The same card, for the tests to compare with.
        folder: Every test in it that is marked `hardware` runs. Nothing outside can change them.
        report: Where to write the details, as JUnit XML.

    Returns:
        Whether each test passed, by file and name. One with several inputs passed only if it did
        with each. One that was skipped or did not finish has not passed.

    Raises:
        ValueError: If no test was found, or a file could not be read.
    """
    recorder = _Recorder(payload, card)
    options = ["-q", "-m", "hardware", "-p", "no:cacheprovider", "--import-mode=importlib"]
    options += ["-W", "ignore::pytest.PytestAssertRewriteWarning"]
    options += ["--junitxml", str(report), "--confcutdir", str(folder)]
    code = pytest.main([str(folder), *options], plugins=[recorder])
    if code not in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED) or not recorder.phases:
        raise ValueError(f"the hardware tests could not run: {pytest.ExitCode(code).name}")
    passed = {test: phases == ["passed"] * PHASES for test, phases in recorder.phases.items()}
    failed = {test.partition("[")[0] for test, good in passed.items() if not good}
    return {name: name not in failed for name in (test.partition("[")[0] for test in passed)}


def _examine(
    payload: PayloadUnderTest, card: bytes, checkout: Checkout, report: Path
) -> HardwareResult:
    """Run everything, write the detailed report and return the result."""
    software = payload.software()
    if software != expected_software(checkout.files):
        raise ValueError("the payload has other software than this checkout; install it first")
    parts = real_parts(checkout.files, payload.level)
    if unknown := interchangeable(parts):
        raise ValueError(f"note the serial number or revision of these first: {', '.join(unknown)}")
    payload.use_card(card)
    tests = run_tests(payload, card, Path(TESTS), report)
    loaded = payload.loaded()
    if loaded.card != hashlib.sha256(card).hexdigest() or payload.software() != software:
        raise ValueError("the payload no longer has the card or software that was tested")
    return HardwareResult(
        level=payload.level,
        date=dt.datetime.now(dt.UTC).date().isoformat(),
        commit=checkout.commit,
        card=loaded.card,
        software=software,
        system=payload.system(),
        model=loaded.model,
        calibration=loaded.calibration,
        parts=parts_digest(parts),
        bench=bench_digest(checkout.files),
        report=hashlib.sha256(report.read_bytes()).hexdigest(),
        tests=tests,
    )


def _run(card: bytes, key: Path) -> tuple[Path, HardwareResult]:
    """Test a card, save what the tests showed, and have it signed if all of them passed."""
    checkout = read_checkout(Path())
    FOLDER.mkdir(parents=True, exist_ok=True)
    report = FOLDER / REPORT
    result = _examine(SoftwareOnlyPayload(), card, checkout, report)
    written = write_result(result)
    name = f"{result.card[:8]}-{hashlib.sha256(written).hexdigest()[:8]}"
    path = FOLDER / f"{name}.json"
    path.write_bytes(written)
    report.replace(path.with_suffix(".xml"))
    if failed := [test for test, passed in result.tests.items() if not passed]:
        raise ValueError(f"nothing is signed, because these failed: {', '.join(failed)}")
    command = ["ssh-keygen", "-Y", "sign", "-f", str(key), "-n", PURPOSE, str(path)]
    subprocess.run(command, check=True)
    return path, result


def main() -> None:
    """Run `pact-bench`, which ends by asking for the passphrase of the key.

    Raises:
        SystemExit: If there is no signed result, with the reason. A failed test is one.
    """
    parser = argparse.ArgumentParser(prog="pact-bench", description="Test a card on the bench.")
    parser.add_argument("card", type=Path, help="the settings card")
    parser.add_argument("--key", type=Path, required=True, help="the private key that signs")
    given = parser.parse_args()
    try:
        path, result = _run(given.card.read_bytes(), given.key)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"no signed result: {error}") from error
    sys.stdout.write(f"signed at the level {result.level.upper()}: {path.as_posix()}\n")
