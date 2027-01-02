# Working in this repository

Run `uv run tools/fix.py`, then `uv run tools/check.py`, before you finish. Every check must pass.

**Before you grep for or open a Python function or class, run `pact-graph explore NAME`.** For its
callers, run `pact-graph callers NAME`. To list what a Python file or folder defines, run
`pact-graph outline PATH`. All three read your current checkout, edits included.

- Give exact names, several at once: `pact-graph explore limits open_conflicts` (covers functions,
  classes, type aliases and constants; up to 5 files by default, widen with `--max-files 12`).
  Add `--path DIRECTORY` only when querying another checkout.
- `callers` matches names, so it can miss aliases and dynamic calls. Confirm what you rely on.
- If it is not installed or finds nothing, search as usual. Never run `spannercg sync`.

| Check | What it tests |
| --- | --- |
| `lint`, `format`, `spelling` | Style, naming, docstrings and line length |
| `types` | Types match, and every case is handled |
| `vocabulary` | One name for each idea; no retired name anywhere |
| `rules` | No comments, `while` loops, recursion or copied functions |
| `specs` | Docstrings state inputs, outputs and errors; numbers have a unit type |
| `decisions` | Decisions are short, complete and name code that exists |
| `settings` | Every setting in `config/` is explained, with its unit, status and source |
| `hardware` | Code, settings and the carrier and facility limits agree with the records in `hardware/` |
| `imports`, `dependencies` | Packages import only what they may and declare what they use |
| `guard` | Nothing protected changed since `main`, such as the checks or the decisions, and new flight cards are ready |
| `workflows` | GitHub workflows have no known security mistakes |
| `cui` | No controlled document, and no file that cannot be checked for markings |
| `acceptance` | Tests that the owner approved, which nobody may change afterwards |
| `proof` | Critical functions meet their approved proofs for every input |
| `tests` | Behavior, with at least 90% of branches covered |
| `strength` | Tests notice when a function is broken |

- Start with a fast known answer and boundary cases. Generate small, diverse inputs and check an
  independent result. Keep realistic physics comparisons. Test rejection before expensive work at
  input boundaries. Count observed outcomes, not guard clauses. See [test guidance](docs/checks/tests.md).
- Read the strength timings. Investigate slow tests and hangs before adding shards. Never shorten a
  timeout to make a fault count as caught.
- `fix` cannot shorten long strings or docstrings. Wrap those yourself.
- Read known lines, docs, decisions, hardware records and settings directly.
- Use the names in `docs/vocabulary.toml`. Rename only with `uv run tools/rename.py OLD NEW`.
- Never weaken a check or work around it. If one seems wrong, say so and stop.
- Read the decisions for your area in `docs/decisions/` first. Only the owner changes a settled one.
- Before you use a number about a part, the carrier or the facility, read its entry in `hardware/`.
  If you learn something else, change the entry first. Do not take numbers from other documents.
- Do not change `tools/`, any tool's settings, a decision, the vocabulary, a unit, a record in
  `hardware/` or an approved test unless the task is about it. Then `guard` waits on GitHub, even
  if a check becomes stricter, until the owner adds the matching label. Keep changes to the guard,
  workflows, or anything that loosens a check in a pull request of their own; small supporting
  tooling or dependency changes may travel with the pull request that needs them.
- Each kind of protected change has a guard and a label of its own. If the owner accepts one and not
  another, undo only what the failing guard lists. Never add or remove these labels yourself.
- Submit a change by pushing a branch, opening a pull request and running
  `gh pr merge --auto --merge`. The owner approves it. You cannot push changes to
  `.github/workflows/`: give the owner the exact edit.
- Put technical acronyms or hardware command words that `codespell` flags in `docs/spelling.txt`
  (one lowercase word per line; guarded by `vocabulary-change`) instead of splitting strings in code.
- To show the owner a diagram, screenshot or report, publish it in the **Artifacts** tab of your
  pull request. Set up once with `gh extension install github/gh-pr-artifact`. Then:
  - A page: `gh pr-artifact publish NUMBER page.html`. Its images have to be inside the file.
  - Markdown with images: `gh pr-artifact publish NUMBER report.md --attach image.png`, where the
    report shows `![What it is](image.png)`.
  - The same file name replaces your earlier version. Publish again after each push, because the tab
    shows what belongs to the newest commit. `--commit ''` keeps it there for all commits.
  - Artifacts are as public as the repository, and no check reads them for CUI. Look first.
- This repository is public. Never put controlled information (CUI) in it, its issues or its pull
  requests: neither a document, nor details taken from one. If you are not sure, ask.
