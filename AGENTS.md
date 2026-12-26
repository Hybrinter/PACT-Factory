# Working in this repository

Run `uv run tools/fix.py`, then `uv run tools/check.py`, before you finish. Every check must pass.

| Check | What it tests |
| --- | --- |
| `lint`, `format`, `spelling` | Style, naming, docstrings and line length |
| `types` | Types match, and every case is handled |
| `rules` | No comments, `while` loops, recursion or copied functions |
| `specs` | Docstrings state inputs, outputs and errors; numbers have a unit type |
| `decisions` | Decisions are short, complete and name code that exists |
| `imports`, `dependencies` | Packages import only what they may and declare what they use |
| `guard` | No check is weaker than on `main` |
| `acceptance` | Tests that the owner approved, which nobody may change afterwards |
| `proof` | Critical functions meet their approved proofs for every input |
| `tests` | Behavior, with at least 90% of branches covered |
| `strength` | Tests notice when a function is broken |

- `fix` cannot shorten long strings or docstrings. Wrap those yourself.
- Never weaken a check or work around it. If one seems wrong, say so and stop.
- Read the decisions for your area in `docs/decisions/` first. Only the owner changes a settled one.
- Do not change `tools/`, `.factory/` or any tool's settings unless the task is about them.
