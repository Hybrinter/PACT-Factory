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
| `settings` | Every setting in `config/` is explained, with its unit, status and source |
| `hardware` | Code, settings and the carrier's limits agree with the records in `hardware/` |
| `imports`, `dependencies` | Packages import only what they may and declare what they use |
| `guard` | Nothing protected changed since `main`, such as the checks or the decisions, and new flight cards are ready |
| `cui` | No controlled document, and no file that cannot be checked for markings |
| `acceptance` | Tests that the owner approved, which nobody may change afterwards |
| `proof` | Critical functions meet their approved proofs for every input |
| `tests` | Behavior, with at least 90% of branches covered |
| `strength` | Tests notice when a function is broken |

- `fix` cannot shorten long strings or docstrings. Wrap those yourself.
- Before reading many files or searching broadly, use SpannerCG to get exact line-numbered source,
  call paths and blast radius in fewer tokens (MCP tool `spannercg_explore` when available, or CLI):
  - `spannercg explore "<query>"` — relevant symbols' verbatim source, callers and tests.
  - `spannercg node <symbol>` — one symbol's source and caller/callee trail.
  - `spannercg callers <symbol>`, `spannercg callees <symbol>`, `spannercg impact <symbol>` —
    dependencies and blast radius.
  - `spannercg affected [files...]` — tests affected by changed source files.
  - `spannercg sync` — update the local index after editing files.
- Use the names in `docs/vocabulary.toml`. Rename only with `uv run tools/rename.py OLD NEW`.
- Never weaken a check or work around it. If one seems wrong, say so and stop.
- Read the decisions for your area in `docs/decisions/` first. Only the owner changes a settled one.
- Before you use a number about a part or the carrier, read its entry in `hardware/`. If you learn
  something else, change the entry first. Do not take numbers from other documents.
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
- Never open the controlled documents about the carrier. A local model reads them and gives you only
  answers: follow `docs/documents.md`, and look into the answers there first.
- This repository is public. Never put controlled information (CUI) in it, its issues or its pull
  requests: neither a document, nor details taken from one. If you are not sure, ask.
