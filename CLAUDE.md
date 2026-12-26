# Working in this repository

Run `uv run tools/fix.py`, then `uv run tools/check.py`, before you finish. Every check must pass.

| Check | What it tests |
| --- | --- |
| `lint`, `format`, `spelling` | Style, naming, docstrings and line length |
| `types` | Types match, and every case is handled |
| `rules` | No comments, `while` loops, recursion or copied functions |
| `specs` | Docstrings state inputs, outputs and errors; numbers have a unit type |
| `imports`, `dependencies` | Packages import only what they may and declare what they use |
| `guard` | No check is weaker than on `main` |
| `cui` | No controlled document, and no file that cannot be checked for markings |
| `acceptance` | Tests that the owner approved, which nobody may change afterwards |
| `proof` | Critical functions meet their approved proofs for every input |
| `tests` | Behavior, with at least 90% of branches covered |
| `strength` | Tests notice when a function is broken |

- `fix` cannot shorten long strings or docstrings. Wrap those yourself.
- Never weaken a check or work around it. If one seems wrong, say so and stop.
- Do not change `tools/`, `.factory/` or any tool's settings unless the task is about them.
- This repository is public. Never put controlled information (CUI) in it, its issues or its pull
  requests: neither a document, nor details taken from one. If you are not sure, ask.
