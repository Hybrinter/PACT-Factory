# Working in this repository

Run `uv run tools/fix.py`, then `uv run tools/check.py`, before you finish. Every check must pass.

| Check | What it tests |
| --- | --- |
| `lint`, `format`, `spelling` | Style, naming, docstrings and line length |
| `types` | Types match, and every case is handled |
| `vocabulary` | One name for each idea; no retired name anywhere |
| `rules` | No comments, `while` loops, recursion or copied functions |
| `specs` | Docstrings state inputs, outputs and errors; numbers have a unit type |
| `decisions` | Decisions are short, complete and name code that exists |
| `imports`, `dependencies` | Packages import only what they may and declare what they use |
| `guard` | The checks are the same as on `main` |
| `cui` | No controlled document, and no file that cannot be checked for markings |
| `acceptance` | Tests that the owner approved, which nobody may change afterwards |
| `proof` | Critical functions meet their approved proofs for every input |
| `tests` | Behavior, with at least 90% of branches covered |
| `strength` | Tests notice when a function is broken |

- `fix` cannot shorten long strings or docstrings. Wrap those yourself.
- Use the names in `docs/vocabulary.toml`. Rename only with `uv run tools/rename.py OLD NEW`.
- Never weaken a check or work around it. If one seems wrong, say so and stop.
- Read the decisions for your area in `docs/decisions/` first. Only the owner changes a settled one.
- Do not change `tools/`, `.factory/` or any tool's settings unless the task is about them. Then
  `guard` fails, even if a check becomes stricter, until the owner accepts the change. Keep it in a
  pull request of its own.
- Unless the factory runs you, submit a change by pushing a branch, opening a pull request and
  running `gh pr merge --auto --merge`. The owner approves it. You cannot push changes to
  `.github/workflows/`: give the owner the exact edit.
- This repository is public. Never put controlled information (CUI) in it, its issues or its pull
  requests: neither a document, nor details taken from one. If you are not sure, ask.
