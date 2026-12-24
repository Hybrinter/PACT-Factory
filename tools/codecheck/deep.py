"""Run every test, with many more random inputs than usual and with new ones each time.

    python tools/codecheck/deep.py [ROOT]
        --examples N    How many inputs each property test tries.
        --seed N        Repeat an earlier run. Without it, the inputs are new.
        --jobs N        How many processes to use.

A test that sets its own `max_examples` keeps it. The exit code is that of pytest: 0 when every
test passed.
"""

import argparse
import os
import secrets
import sys
from pathlib import Path

# `python -P` leaves out this file's own directory, so that nothing there can hide a library.
sys.path.append(str(Path(__file__).resolve().parents[1]))

import hypothesis
import pytest

SECONDS_PER_EXAMPLE = 0.6  # the usual limit for a test is 60 seconds, for 100 examples


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the option that carries the number of inputs to every process."""
    parser.addoption("--examples", type=int, default=100)


def pytest_configure(config: pytest.Config) -> None:
    """Prepare Hypothesis before any test file is read."""
    hypothesis.settings.register_profile(
        "deep",
        max_examples=config.getoption("--examples"),
        # In CI, and so in the factory, Hypothesis would otherwise ignore the seed and try the
        # same inputs every time.
        derandomize=False,
        database=None,
        deadline=None,
        suppress_health_check=[hypothesis.HealthCheck.too_slow],
    )
    hypothesis.settings.load_profile("deep")


def main(arguments: list[str]) -> int:
    """Run the tests and return the exit code."""
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--examples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=secrets.randbelow(2**31))
    parser.add_argument("--jobs", type=int, default=2)
    given = parser.parse_args(arguments)
    os.chdir(given.root)
    code = pytest.main(
        [
            "-q",
            *("-p", "codecheck.deep", "-p", "no:cacheprovider"),
            *("-m", "not hardware"),
            # This process has already imported Hypothesis, which is harmless here.
            *("-W", "ignore::pytest.PytestAssertRewriteWarning"),
            *("-n", str(given.jobs)),
            f"--timeout={max(60, given.examples * SECONDS_PER_EXAMPLE):.0f}",
            f"--examples={given.examples}",
            f"--hypothesis-seed={given.seed}",
            f"--randomly-seed={given.seed}",
        ]
    )
    print(f"to repeat this run, add: --examples {given.examples} --seed {given.seed}")
    return int(code)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
