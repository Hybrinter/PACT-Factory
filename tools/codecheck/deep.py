"""Run every test, with many more random inputs than usual and with new ones each time.

    python tools/codecheck/deep.py [ROOT]
        --examples N    How many inputs each property test tries.
        --seed N        Repeat an earlier run. Without it, the inputs are new.
        --jobs N        How many processes to use.
        --shard K/N     Run only the K-th of N shares of the tests. Together, N runs run them all.

A test that sets its own `max_examples` gets as many times more as the others do: with 50,000
instead of the usual 100, a limit of 15 becomes 7,500. The exit code is that of pytest: 0 when
every test passed.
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

from codecheck.strength import read_shard

USUAL_EXAMPLES = 100  # what Hypothesis tries when nothing else is said
SETTINGS = "_hypothesis_internal_use_settings"  # Hypothesis has no public way to change them later
LONGEST_TEST = 7200  # seconds, so that a test that hangs is named before GitHub stops the job
SECONDS_PER_EXAMPLE = 0.6  # the usual limit for a test is 60 seconds, for 100 examples


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the options that carry the number of inputs and the shard to every process."""
    parser.addoption("--examples", type=int, default=USUAL_EXAMPLES)
    parser.addoption("--shard", type=read_shard, default=(1, 1))


def pytest_configure(config: pytest.Config) -> None:
    """Prepare Hypothesis before any test file is read."""
    hypothesis.settings.register_profile(
        "deep",
        max_examples=config.getoption("--examples"),
        # In CI, Hypothesis would otherwise ignore the seed and try the same inputs every time.
        derandomize=False,
        database=None,
        deadline=None,
        suppress_health_check=[hypothesis.HealthCheck.too_slow],
    )
    hypothesis.settings.load_profile("deep")


def raise_limits(items: list[pytest.Item], examples: int) -> None:
    """Raise the limit of every test that sets its own, by as much as that of the others."""
    for function in {getattr(item, "function", None) for item in items}:
        own = getattr(function, SETTINGS, None)
        if own is not None and own.max_examples != examples:
            more = max(own.max_examples, own.max_examples * examples // USUAL_EXAMPLES)
            setattr(function, SETTINGS, hypothesis.settings(own, max_examples=more))


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Raise the limits, and keep only the tests of this shard.

    The order of the tests is random, so they are dealt out by name. Neighbors, which often take
    about as long, go to different shards.
    """
    raise_limits(items, config.getoption("--examples"))
    place, count = config.getoption("--shard")
    mine = set(sorted(item.nodeid for item in items)[place - 1 :: count])
    config.hook.pytest_deselected(items=[item for item in items if item.nodeid not in mine])
    items[:] = [item for item in items if item.nodeid in mine]


def main(arguments: list[str]) -> int:
    """Run the tests and return the exit code."""
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--examples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=secrets.randbelow(2**31))
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--shard", type=read_shard, default=(1, 1))
    given = parser.parse_args(arguments)
    shard = "{}/{}".format(*given.shard)
    again = f"--examples {given.examples} --shard {shard} --seed {given.seed}"
    print(f"options of this run: {again}", flush=True)
    os.chdir(given.root)
    code = pytest.main(
        [
            "-q",
            *("-p", "codecheck.deep", "-p", "no:cacheprovider"),
            *("-m", "not hardware"),
            # This process has already imported Hypothesis, which is harmless here.
            *("-W", "ignore::pytest.PytestAssertRewriteWarning"),
            # Short tests must not wait behind a long one while another process has nothing to do.
            *("-n", str(given.jobs), "--dist", "worksteal"),
            f"--timeout={min(LONGEST_TEST, max(60, given.examples * SECONDS_PER_EXAMPLE)):.0f}",
            f"--examples={given.examples}",
            f"--shard={shard}",
            f"--hypothesis-seed={given.seed}",
            f"--randomly-seed={given.seed}",
        ]
    )
    print(f"to repeat this run, add: {again}")
    return int(code)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
