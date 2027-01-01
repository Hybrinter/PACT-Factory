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
| `hardware` | Code, settings and the carrier and facility limits agree with the records in `hardware/` |
| `imports`, `dependencies` | Packages import only what they may and declare what they use |
| `guard` | Nothing protected changed since `main`, such as the checks or the decisions, and new flight cards are ready |
| `cui` | No controlled document, and no file that cannot be checked for markings |
| `acceptance` | Tests that the owner approved, which nobody may change afterwards |
| `proof` | Critical functions meet their approved proofs for every input |
| `tests` | Behavior, with at least 90% of branches covered |
| `strength` | Tests notice when a function is broken |

- `fix` cannot shorten long strings or docstrings. Wrap those yourself.
- Read known lines, docs, decisions, hardware records and settings directly.
- Before broad code searches, query the target worktree. On the agent host use
  `pact-graph explore SYMBOL CALLER --path "$PWD"` or MCP `spannercg_explore` with
  `projectPath` set to the absolute target directory. Pass the other checkout's path
  when reviewing another branch. Check the returned root and commit.
- Use exact Python function or class names. Start with one file and widen with
  `--max-files 3` or `maxFiles: 3`. Reuse returned lines. Read missing details locally.
  For direct callers use `pact-graph callers SYMBOL` or MCP mode `callers`.
  Name matches can miss aliases and dynamic calls. Confirm cited tests and definitions.
- For broader context use `pact-graph graph SYMBOL` or MCP mode `graph`. This uses shared
  SpannerCG when Python files match verified main and local definitions otherwise.
  Native `spannercg impact SYMBOL --repo hybrinter/pact-factory` and `affected FILE`
  describe main only. Never sync a worktree. If the adapter is unavailable, use targeted
  local searches. Keep all required checks.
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
