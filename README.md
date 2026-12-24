# PACT-Factory

Software for PACT, an autonomous plume-tracking payload for the ISS. The repository is managed
with [software-factory](https://github.com/Hybrinter/software-factory).

## Setup

Install [uv](https://docs.astral.sh/uv/) 0.11.3 or newer, then run `uv sync`. It installs Python
3.14, every package in the workspace and all developer tools, at the versions in `uv.lock`.

Then run `git config core.hooksPath .githooks` once in each clone. Every commit will then fix the
Python files in it first, and stop if that changed anything so that you can stage the result. Claude
Code does both steps by itself when a session starts.

## Checks

`uv run tools/fix.py` repairs what can be repaired automatically. `uv run tools/check.py` runs the
checks below, except the lock file and vulnerabilities, and shows only what failed.

| Check | Command |
| --- | --- |
| Lock file is current | `uv lock --check` |
| Lint | `uv run ruff check` |
| Format | `uv run ruff format --check` |
| Types | `uv run pyrefly check` |
| Code rules: no comments, `while` loops, recursion or copied functions | `uv run python -P tools/codecheck/rules.py` |
| Docstrings are complete and numbers have a unit type | `uv run python -P tools/codecheck/specs.py` |
| No check is weaker than on `main` | `uv run python -P tools/codecheck/guard.py` |
| Import rules | `uv run lint-imports` |
| Declared dependencies | `uv run deptry packages/flight/src --config packages/flight/pyproject.toml` |
| Spelling | `uv run codespell` |
| Tests and coverage | `uv run pytest --cov` (add `-n auto` to run in parallel) |
| Tests the owner approved, by themselves | `uv run pytest tests/acceptance` |
| Critical functions meet their approved proofs for every input | `uv run python -P tools/codecheck/proof.py` |
| Tests notice when a function is broken | `uv run python -P tools/codecheck/strength.py` |
| Known vulnerabilities | `uv export -q --no-emit-workspace -o audit.txt && uv run pip-audit --disable-pip -r audit.txt` |

[CI](.github/workflows/ci.yml) runs all of these on every pull request and daily, with the tests on
Linux x86, Linux ARM and Windows. It also installs each built package by itself. The comparison with
`main` has [its own workflow](.github/workflows/guard.yml). If it fails on a change you want, add the
label `weaker-checks-approved` before you approve the pull request.

The factory also runs every test with many more random inputs: 1,000 for each property test before a
finished feature is offered for `main`, and 10,000 every night. A nightly failure opens an issue.
To repeat such a run, use the options it prints last:
`uv run python -P tools/codecheck/deep.py --examples 10000 --seed <seed>`.

[docs/checks/design.md](docs/checks/design.md) explains what the checks are for and what comes next.

Build a package with `uv build --package pact-flight`. Write its software bill of materials with
`uv export --package pact-flight --no-dev --format cyclonedx1.5`.

## Layout

Each directory under `packages/` is a separately built package that shares the `pact` namespace,
so `packages/flight` is imported as `pact.flight`. [docs/design.md](docs/design.md) explains the split.

| Package | For | Flies |
| --- | --- | --- |
| `contracts` | Units, records, messages, configuration and device interfaces | Yes |
| `imaging` | Calibrating, aligning, checking and compressing images | Yes |
| `vision` | Running the model and finding plumes in its output | Yes |
| `tracking` | Following a plume and working out where to point | Yes |
| `flight` | Modes, storage, communications and main loops | Yes |
| `drivers` | Real cameras, gimbal and Jetson services | Yes |
| `ground` | Commands, and the data that comes down | No |
| `training` | Datasets, training and export of models | No |
| `bench` | Simulated payload, and SIL, PIL and HIL tests | No |

To add one:

1. Run `uv run tools/new_package.py <name>`. It creates `packages/<name>/` and registers it in the
   root `pyproject.toml`. A test fails if a package is not registered. Do not create
   `src/pact/__init__.py`.
2. Choose its place in the `package-layers` contract in the root `pyproject.toml`. A new package
   starts at the top: it may import every other package, and none may import it.
3. Run `uv sync`, then add code and tests.

`guard` reports the changed layers, so the pull request needs the label `weaker-checks-approved`.

## License

MIT. See [LICENSE](LICENSE).
