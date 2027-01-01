# PACT-Factory

Software for PACT, an autonomous plume-tracking payload for the ISS.

## Setup

Install [uv](https://docs.astral.sh/uv/) 0.11.3 or newer, then run `uv sync`. It installs Python
3.12, every package in the workspace and all developer tools, at the versions in `uv.lock`.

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
| No retired names | `uv run python -P tools/codecheck/vocabulary.py` |
| Code rules: no comments, `while` loops, recursion or copied functions | `uv run python -P tools/codecheck/rules.py` |
| Docstrings are complete and numbers have a unit type | `uv run python -P tools/codecheck/specs.py` |
| Nothing protected changed since `main` | `uv run python -P tools/codecheck/guard.py` |
| Decisions are short and complete | `uv run python -P tools/codecheck/decisions.py` |
| Import rules | `uv run lint-imports` |
| Declared dependencies | `uv run deptry packages/flight/src --config packages/flight/pyproject.toml` |
| Spelling | `uv run codespell` |
| No security mistakes in the workflows | `uv run zizmor --offline --min-severity medium --config .github/zizmor.yml .github/workflows` |
| No controlled documents (CUI) | `uv run python -P tools/codecheck/cui.py` |
| Tests and coverage | `uv run pytest --cov` (add `-n auto` to run in parallel) |
| Tests the owner approved, by themselves | `uv run pytest tests/acceptance` |
| Critical functions meet their approved proofs for every input | `uv run python -P tools/codecheck/proof.py` |
| Tests notice when a function is broken | `uv run python -P tools/codecheck/strength.py` |
| Known vulnerabilities | `uv export -q --all-packages --all-extras --no-emit-workspace -o audit.txt && uv run pip-audit --disable-pip -r audit.txt` |

[CI](.github/workflows/ci.yml) runs all of these on every pull request and daily, with the tests on
Linux x86 and Linux ARM. It also installs each built package by itself. The comparison with
`main` has [its own workflow](.github/workflows/guard.yml). It blocks merge if a pull request
changes something protected, until you add the label for it: `checker-change`, `decision-change`,
`vocabulary-change`, `unit-change`, `acceptance-change`, `settings-change`, `flight-card-change`,
`hardware-change`, `carrier-change` or `facility-change`. The status `guard` says which ones are
missing. A label holds until that part changes again. You still have to approve the pull request.

To submit a change, push a branch, open a pull request and run `gh pr merge --auto --merge`. It merges
once Hybrinter has approved it and the checks pass. Agents do this as `Quoraxial`, which cannot
approve or change workflows. [More about the two accounts](docs/checks/design.md#2-the-checks).

Every night, [a workflow of its own](.github/workflows/deep.yml) runs every test with 50,000 new random
inputs. To repeat a run, give `uv run python -P tools/codecheck/deep.py` the options that it printed,
such as `--examples 50000 --shard 1/2 --seed <seed>`.

[docs/checks/design.md](docs/checks/design.md) explains what the checks are for and what comes next.

Build a package with `uv build --package pact-flight`. Write its software bill of materials with
`uv export --package pact-flight --no-dev --format cyclonedx1.5`.

## Names

[docs/vocabulary.toml](docs/vocabulary.toml) gives each idea one name and lists the names it must no
longer be called. `uv run tools/rename.py OLD NEW` renames an idea in every file at once and retires
the old name. Technical acronyms and hardware command tokens that `codespell` flags go in
[docs/spelling.txt](docs/spelling.txt).

## Layout

Each directory under `packages/` is a separately built package that shares the `pact` namespace,
so `packages/flight` is imported as `pact.flight`. [docs/design.md](docs/design.md) explains the split.

| Package | For | Contains |
| --- | --- | --- |
| `common` | What at least two of the others use | `contracts`, `imaging`, `vision` |
| `flight` | The payload | `tracking`, `observer`, `motion`, `courier`, `drivers` |
| `ground` | Commands, and the data that comes down | |
| `training` | Datasets, training and export of models | |
| `bench` | Simulated payload, and SIL, PIL and HIL tests | `world` |

To add one:

1. Run `uv run tools/new_package.py <name>`. It creates `packages/<name>/` and registers it in the
   root `pyproject.toml`. A test fails if a package is not registered. Do not create
   `src/pact/__init__.py`.
2. Choose its place in the `package-layers` contract in the root `pyproject.toml`. A new package
   starts at the top: it may import every other package, and none may import it.
3. Run `uv sync`, then add code and tests.

`guard` reports the new settings, so the pull request needs the label `checker-change`.

## Decisions

[docs/decisions/](docs/decisions) says what was decided and why, in one file for each area. A decision
is `settled`, `provisional` or `open`. It belongs there if it is costly or unsafe to reverse, or if
the code cannot show the reason for it. Tuning values and file layout do not.

Each text has a limit, so that a decision takes a few seconds to read:

| Field | Characters | Holds |
| --- | --- | --- |
| `title` | 72 | The decision in one line |
| `decision` | 320 | What holds from now on |
| `question` | 240 | What has to be found out, if the status is `open` |
| `why` | 240 | The reason that mattered most |
| `revisit` | 140 | What would change it |

`code` and `tests` list what carries the decision out. The check fails if one of them is gone.

## License

MIT. See [LICENSE](LICENSE).
