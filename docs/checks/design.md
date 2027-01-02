# Checks that shape what agents write

Date: 2026-12-23 (updated 2026-12-29: `software-factory` retired; development runs through T3 Code agents and pull requests reviewed by the owner). Status: approved by the owner. Section 8 says what is built.

Merged by Claude Opus 5.6 (chair) from two rounds of designs by Claude Opus 5.6 and Gemini Neon, six research reports, and the owner's decisions of the same day. "Tested" means the chair ran it. "Reported" means a designer ran it and the chair did not repeat it. Everything else is judgment.

## 1. The idea

Rules about how code looks can be satisfied without fixing anything. One question is hard to fake: **if this function were wrong, would a test notice?** The main check asks that of every function, by breaking it on purpose and running its tests. A short list of static rules supports it.

The starting point (tested): a deliberately bad 112-line module passed all seven current checks with 95% coverage. Eight deliberate faults were then put in its code, and its tests noticed none.

## 2. The checks

| Check | Runs | What it requires |
| --- | --- | --- |
| Ruff, pyrefly, import, dependency and spelling checks | Every component | Style, types, layering, and that every `match` handles every case |
| `vocabulary` | Every component | No file uses a name that `docs/vocabulary.toml` retired. It cannot see that two new names stand for one idea |
| `rules`, `specs` | Every component | The static rules in section 3: `specs` has `SPEC`, `STUB` and `UNIT`, `rules` has the others |
| `tests` | Every component | Tests pass and cover 90% of branches. The tests of the checkers run only in `tests-all` and CI. Once the repository is large: only tests of changed modules and of the modules that import them directly |
| `decisions` | Every component | Every decision in `docs/decisions/` has the fields that its status needs, stays within the length limits and names code and tests that exist. It cannot tell whether the code follows it |
| `settings` | Every component | Every setting in the code is explained in a settings book, `config/books/*.json`, with its value, unit, status, source and reason. Each text has a length limit, each setting has one possible unit, and each meaning is that of the docstring, which `tools/fix.py` copies. The fixed book, `config/fixed.json`, holds exactly the values that `tools/flight/fixed.toml` lists, none under a name that a settings card has too, and the module that the software imports is what `tools/fix.py` makes from it. A few values, listed in the check, are settled only by a measurement with a report in this repository (DAT-021). It cannot tell whether a source really says so |
| `hardware` | Every component | `hardware/payload.toml` says what our hardware is, `hardware/carrier.toml` what Aegis's pallet carrier allows and `hardware/facility.toml` what the facility allows. Each fact has a value, unit, status, source and date, or a question. A constant in the code that a fact names is the same number. What exceeds a limit of the carrier or facility names an open decision, which every run prints. A retired model name is used nowhere. `settings` compares a setting that names a fact as its source. Neither can tell whether a fact is true |
| `acceptance` | Every component | The acceptance tests approved in the brief, run alone in their own container |
| `strength` | Every component, on what changed and its direct importers | The tests notice when a function is broken (section 4) |
| `proof` | Every component | Critical logic meets approved proofs, and code that uses a powerful call has one (section 5) |
| `guard` | Every pull request, in CI | Nothing protected changed, unless the owner accepts it (below) |
| `workflows` | Every component | `zizmor` finds no security mistake of medium or high severity in `.github/workflows/`. `.github/zizmor.yml` allows one thing: the `pull_request_target` of `guard.yml`, which only reads a pull request |
| `cui` | Every component, and every commit | No file carries a marking for controlled information (CUI), and every file is plain text, so that this can be checked. It cannot recognize unmarked information |

**A finished feature,** before it is offered for `main`, runs every required check above on everything it changed, and `tests-all`: every test in the repository, with 1,000 random inputs for each property test instead of 100.

**Every night,** on `main`, two workflows run. `.github/workflows/deep.yml` runs every test with 50,000 inputs, split over several machines; to go faster, add a number to its list of shards. The daily run of `ci.yml` has `strength` judge the whole repository. A failure blocks nothing. GitHub mails whoever last changed the schedule in the workflow, so the owner should.

- **New inputs each time.** The per-component checks try the same inputs on every run, so that a builder never fails by bad luck. `tests-all` and the nightly run use a new seed, and print the command options that repeat the run. They can therefore find an old fault that the change did not cause.
- **The daily `strength` uses the usual inputs.** With more, the tests would notice more faults, so it would be more lenient than the check on each component. With new ones, a function close to the limit would pass one night and fail the next.
- A slow test sets its own, lower `max_examples`. The nightly run raises it as much as it raises the others, 500 times, so a limit of 15 becomes 7,500.

**`guard`: only the owner accepts a protected change.** It compares a pull request with its target, `main` or a release branch, and sorts what it finds under ten guards. Each has a label of its own, so the owner can accept a decision and send back a change to a check that came with it.

| Guard | Label | Protects |
| --- | --- | --- |
| `checker-guard` | `checker-change` | What the checks consist of or depend on, the instructions for agents, and everything below that fits no other guard |
| `decision-guard` | `decision-change` | `docs/decisions/*.toml` |
| `vocabulary-guard` | `vocabulary-change` | `docs/vocabulary.toml` and `docs/spelling.txt` |
| `unit-guard` | `unit-change` | An existing `units.py`. A new one belongs to `checker-guard`, because `specs` exempts files of that name |
| `acceptance-guard` | `acceptance-change` | Every file in `tests/acceptance/`: new, changed or removed |
| `settings-guard` | `settings-change` | Every file in `config/` outside `config/cards/`, the code that says what the settings mean, in which range they may lie and how they are read, `fixed_values.py`, and every number that code gives a name, such as `LIMIT = 5`, in `common`, `flight`, `ground` or `training` |
| `flight-card-guard` | `flight-card-change` | `config/cards/`: new flight cards and results, and withdrawals. Only the next use of a card in `log.toml` needs no label |
| `hardware-guard` | `hardware-change` | `hardware/payload.toml`: what our hardware is |
| `carrier-guard` | `carrier-change` | `hardware/carrier.toml`: what Aegis's pallet carrier offers, allows and demands |
| `facility-guard` | `facility-change` | `hardware/facility.toml`: what the facility offers, allows and demands |

A change to the checks counts also if it looks stricter. Until 2026-12-26 additions passed. That was wrong: a new file in `tools/codecheck/` could end every checker with a success code, and one line added to a test file could remove the tests above it (tested).

- **What it reports:** any change in `tools/`, `.github/`, `.githooks/`, `.claude/`, the instructions for agents, `units.py`, the vocabulary and `docs/spelling.txt`, the decisions, the settings, `hardware/` and `tests/acceptance/`; tool settings, tool versions and build steps in any `pyproject.toml` or `uv.lock`; and a package that does not come from PyPI.
- **What the checks would not see:** Python outside `src/pact/`, `tests/` and `tools/`, compiled files, stubs, notebooks, links, files that ruff skips, names that only Windows reads as a tool's settings, code to ship in a directory named `tests`, and new exceptions such as `noqa`.
- **What passes:** code, tests, documents and libraries from PyPI. Every file in `tests/acceptance/` — new, changed or removed — requires `acceptance-change`.
- **A check cannot be half added.** Tests require each checker to be in `tools/check.py` and the contract, to have tests of its own, and every CI job to count. CI runs whatever `tools/check.py` lists, so a new checker needs no edit of a workflow. No label switches these off.
- **To accept a change,** the owner adds the label of its guard, and approves the pull request. The status `guard` sums up the others and is the only one that `main` requires, so a new guard needs just a label.
- **An acceptance covers exactly what the owner saw.** It holds a fingerprint of the pull request and of the files on both sides (or, for `docs/decisions/*.toml`, each changed decision entry with its file mode and header verified, so merging an unrelated decision from `main` keeps an accepted `decision-change` label intact). It survives a push that leaves them alone, also a rebase. If one of them changes, or the target changed it too, the guard waits again and takes its label off. A single display-only sticky comment summarizes the active guards, details, notes and undo commands on pull requests that touch guarded files, while commit statuses remain the sole acceptance store.
- **Agents cannot accept anything.** `Quoraxial` can add labels and write statuses, but a label counts only when an approver added it, and a status only when GitHub Actions wrote it. Anyone can take a label off, which withdraws the acceptance.
- **Two milder labels can loosen a check:** a name that is no longer retired is allowed again, and `specs` relies on the types in `units.py`. The guard says so when it lists the change.
- **A setting is shown with its old and new value.** `settings-guard` also says if the number changed but its source did not, and names the source of a value that becomes settled. It counts the settled values that rest on a guess or a simulation, so that they do not pile up before launch. A setting can name its decision, but a decision lists no settings: it holds the rule, and the settings book holds the number. Only numbers that protect hardware or people stay in code, so the guard also reports a named number there that is new, changed or gone. It cannot see a number written straight into a function.
- **A fact about the hardware is shown in the same way.** If its value changed but its source did not, the guard says so, also when the source is that of the whole part. It lists what exceeds a limit of the carrier or facility for now. It does not print a value that is withheld.
- **No label accepts a flight card that is not ready.** `flight_ready.py` makes the card again from the settings book, and checks its signed result, its level, its tested parts and its digests with the rules and public keys in `tools/flight/`. All of these are those of the release branch, so a pull request that brings a card may change only `config/books/flight_settings.json` and `config/cards/`. No new card is accepted while the payload exceeds a limit of the carrier or facility, or while a fixed value is missing or not settled. Cards and results are never changed or removed. While there is no public key, no card can be ready. The status `guard` then says "No label accepts this". After launch, it also refuses a change of the software in orbit.
- **It judges itself safely.** CI runs the version on the target branch, and only reads the pull request.
- **A status names its branch.** GitHub attaches a status to a commit, and one commit can be in several pull requests. A success for one branch must not count for another, so a release branch has `guard (release/1.0)` and `CI passed (release/1.0)`. A pull request whose target changes needs a push before it can merge.
- **It depends on three GitHub settings.** The ten labels exist, the `main-ci` ruleset requires the status `guard`, and an Actions policy (Settings > Actions > Policies) lets `guard.yml` use `pull_request_target`, which GitHub blocks on public repositories by default. The policy covers that one file and only the accounts it lists: `Hybrinter`, `Quoraxial` and the factory's bot. A pull request from any other account gets no `guard` status and cannot merge.
- **It is not in the factory's gate,** which has no older version to compare with. The factory's builders cannot change the checkers at all, so this is mainly for agents working in chat.
- **Its limits:** a new library from PyPI can run its own code during the checks, and `guard` does not look inside it. A workflow could report `guard` as passed itself, so agents cannot push workflows (below).

**Nothing reaches `main` without the owner.** GitHub enforces this, not a file in this repository. The rulesets on `main` require an approval by `Hybrinter`, as the code owner of every file, and the statuses `CI passed` and `guard`. Nobody can bypass them, and a push that changes the pull request withdraws the approval.

- **Two accounts.** `Hybrinter` approves. Every agent uses `Quoraxial`, which can push branches and open pull requests, but is not an administrator or an approver.
- **To submit a change,** push a branch, open a pull request and turn on auto-merge (`gh pr merge --auto --merge`). GitHub merges it once the owner has approved and the required checks pass.
- **Workflows are the owner's.** The login of `Quoraxial` has no `workflow` permission, so GitHub refuses its pushes that change `.github/workflows/`. The owner makes such an edit in the browser, on the branch of the pull request, and then approves. A new check does not need one; a new job or a newer action does.
- **`release/` branches are the owner's** (DAT-015). Only the owner creates one, and gives it the rules of `main` with the names of its own statuses. Work for it starts from it, and the checks then compare with it. A known vulnerability is reported there but blocks nothing, because software in orbit cannot be updated. The daily run covers only `main`.
- **`feature/` branches are the factory's.** Only its bot can create one, because the factory takes a plan it finds there as approved. Its gate still decides what merges into them. `factory/gate` is not required on `main`; on an ordinary pull request it only says that it is waiting for the owner.
- **Agents run as a Linux user of their own,** which cannot read the factory, its keys or the owner's browser.

**Formatting is automatic, so agents do not spend attempts on it.** `tools/fix.py` runs after each edit in Claude Code (layout and import order only), before each commit, and in the factory just before it commits a build. It cannot shorten long strings or docstrings. Files in `specs/` are left out: ruff also formats Python samples in Markdown, and no builder may edit a brief.

**Claude Code is reminded of `pact-graph`.** When it searches by hand for a function or class of this repository, `tools/remind.py` names the lookup that answers it. It never stops the search, and says nothing where `pact-graph` is not installed.

**Instructions stay short.** `AGENTS.md` says how to run the fixer and the checks, with one line for each check. `CLAUDE.md` imports it with `@AGENTS.md`, and a test enforces that pointer.

Two changes to the factory support this: it formats before it commits, and it tells checks which files changed.

## 3. Static rules

Each message says how to fix the problem. The rules cover `packages/` and `tests/`, but not the checkers in `tools/`, which never fly and have to walk code nested to any depth.

| Rule | Requires | Known way around it |
| --- | --- | --- |
| `SPEC` | Docstrings written as specs (below) | Padded prose |
| `TEXT` | No comments, and no bare strings used as comments | Longer docstrings |
| `LOOP` | No `while`, endless iterators or absurdly large literal bounds | A huge bound held in a variable |
| `RECUR` | No direct or mutual recursion | Calls through a lookup table; `strength` catches these if a test triggers them |
| `COPY` | No function that copies another with names changed | A small edit to the copy |
| `STUB` | `raise NotImplementedError` is the whole body of a function that is not written yet, apart from its docstring. The coverage floor and `strength` leave such functions out, and nothing else may use this error | Leaving a function unfinished. List them with `git grep NotImplementedError packages` |
| `UNIT` | No type mentions a bare `float`: not in inputs, outputs, fields or variables, of private functions too, nor behind a new name | Labelling a real unit `Unitless`, or counting it in whole numbers as an `int` |

**Docstrings as specs.** Tests need none.

| Item | Required sections |
| --- | --- |
| Public function | Summary; `Args:` with every parameter in order; `Returns:` unless it returns nothing; `Raises:` for every exception raised in the body |
| Public dataclass | Summary; `Attributes:` with every field in order |
| Other public class | Summary |
| Any function, private ones included, that substitutes a value when data is missing or an error is caught | `Defaults:` saying what is substituted, when, and how a caller can tell |

A description that only repeats the name is rejected. No check can tell whether the prose is true. `strength` compares the documented exceptions with those that tests see (section 4).

**Naming.** Ruff already enforces the standard Python cases: PascalCase for classes, snake_case for functions and variables, upper case for constants. camelCase is rejected. Nothing needs adding.

**Units.** `packages/flight/src/pact/flight/units.py` gives each unit its own type, such as `Radians` or `Seconds`, so that a reader sees what each number is. A rate times a time gives an angle or a distance, so ordinary math keeps its units. A true ratio is `Unitless`. Only the owner adds units; an agent that needs a missing one asks for it. An array with mixed units describes them in its docstring. The types cost nothing at run time. Pyrefly then rejects `Radians(degrees + radians)` (tested). `Radians(float(a) + float(b))` still passes (tested), and units inside NumPy arrays are not checked.

**Loops.** Waiting, retries and convergence use `for _ in range(limit)` and raise if the limit is reached. The main loop runs a set number of ticks and exits cleanly, and the service manager restarts it. "Forever" then lives in one reviewed configuration line, and the ban needs no exception.

## 4. Test strength and property tests

For every public function, `strength` requires:

1. a Hypothesis property test that reaches it with at least 10 different inputs;
2. that a property test fails when the function's body is replaced by a stub;
3. that the tests catch at least 80% of the small faults put into it (one may always survive), including every removed `raise`.

A function whose inputs are all enums or booleans, or that has no inputs, may use ordinary tests that try every combination instead. A private function needs no property test of its own, but its tests must notice a stub and the small faults.

It also compares exceptions with the docstrings (`RAISES`). A test must see every exception a function documents, and a public function may not let out one that it does not document. Documenting a class covers its subclasses. An exception raised inside a `with` block is not blamed on the context manager, and a class that a test made up counts as the class it is based on. An undocumented exception is found only if some test triggers it, and a method marked `@override` is not asked to document what it lets out.

A function that returns a unit is replaced by one that returns 0.0 or 1.0, so a test that only checks that some number comes back is not enough.

It also reports a function that is called again while still running (`RECUR`), and tests that no longer pass once the faults are gone (`STATE`), which means a module keeps state between tests. It refuses to judge if a test fails, ends the run early or is written but never run.

**What it checks:** the modules a change touches and the modules that import those directly, with the tests that import any of them. A change to shared settings, a `conftest.py` or the checkers themselves makes it check everything.

See [writing and timing tests](tests.md) for examples and provisional targets.

**What it prints:** for a function that fails because of small faults, every fault that went unnoticed. A function that passes has none listed, only counted. A note names every fault that hung or crashed the tests, also if the check passes.

**How it can be split:** `--shard K/N` judges one of N shares of the functions, so that N machines can work side by side. Together they find what one run finds, except that `STATE` depends on which faults share a process. Each still runs every selected test, because a test can reach a function that it does not import. More shards divide the faults, but not that preparation. If a shard takes over 15 minutes, add one; if over half of its time passes before the first fault, make the tests faster instead. A fault that hangs costs its time limit and a new preparation, so write a quick test that notices it.

**What would make it faster but lose findings (tested):** judging fewer functions when only a test changed, stopping once the verdict on a function is certain, running only the tests that reach a changed line, sharing what the tests did between processes, and looking for `RECUR` only up to the test function.

**What it does not see:** module-level constants, functions kept in a table as a `lambda`, and answers that a module remembers in a dictionary of its own. Answers remembered with `functools.cache` are cleared before each test.

What it showed (tested):

- It failed a module written to follow the letter of the rules while proving nothing. The alternative, which only required property tests to *run* each function, passed that module.
- It found untested behavior in the other designer's own Kalman filter.
- On a good module (Kalman filter, bounded loop, mode table) it caught all 117 faults in 7 seconds on Windows.

**For a Kalman filter,** the factory's builder tests that covariance stays symmetric and positive semi-definite, that two short predictions equal one long one, and that updates agree with a second formula. The acceptance author, from the other vendor, tests long runs, dropouts, angle wrap-around, and whether the error matches the stated uncertainty.

**It can be forged.** A test that deliberately tampers with the test runner can make `strength` report success (tested). The separate `acceptance` run still caught that forgery (tested), because it never loads the builder's tests. This is why acceptance tests run alone.

## 5. Critical logic

Mode changes, command limits, interlocks, and deletion of science data. The Kalman filter does not belong here; property tests suit it better. There is no special folder: the code stays where the design puts it. A function is critical in either of two cases:

- **An approved proof names it.** If the function is renamed or removed, the proof fails.
- **It uses something on a short, protected list of powerful calls,** such as moving the gimbal, changing mode or deleting data. It must then have a proof (`POWER`), so an agent cannot leave critical code unproven by not mentioning it. The list is `powerful` in `pyproject.toml`. It is empty until the first such function exists, and `guard` reports any change to it.

A proof is a function named `prove_...` that takes the inputs as parameters and raises an error if a claim is broken. The start of `tools/codecheck/proof.py` has an example.

- **Mode logic:** if every input is an enum or a boolean, the check tries every combination on the real function.
- **Numeric limits:** otherwise CrossHair must confirm the claim for every value the types allow (`PROOF`). "Not confirmed" counts as a failure. A limit on one or two decimal numbers takes 3 to 5 seconds. A claim about three took 49 of the 60 seconds allowed, and the same claim about whole numbers 0.1, so logic that compares several values should use whole numbers (all tested). This corrects the earlier report that decimals could never be confirmed. `nan` and infinity are included.
- **Code that acts:** the function gets the gimbal or the storage as a parameter, and the proof passes a stand-in that records the calls. The check blocks real side effects such as writing files.
- **Who writes the proofs:** the acceptance author, in `tests/acceptance/proofs/`, approved by the owner with the brief.
- **A proof must also fail when the function does nothing** (`IDLE`). "The gimbal never moves in safe mode" is also true of code that never moves it, so a proof has to say when it does move.

**What a proof does not cover:** what earlier calls left behind in a module; time; and whether the claim is the right one, which only the owner can judge. A `True` passed as a whole number is not tried. Any method with the same name as a powerful one counts as powerful, because an object's type cannot be read from the text.

**How far to trust CrossHair (tested):** of about 50 claims, it wrongly confirmed two, both of the kinds just named: a list kept in a module, and `True` as a number. It found one wrong value hidden among all whole numbers, in a table and behind a cache.

## 6. Contract

The contract is [.factory/repo.yaml](../../.factory/repo.yaml). The checker code lives in `tools/codecheck/`, protected from the factory. It knows nothing about PACT, so moving it out later means moving one folder.

Every per-component check must pass before anything merges, whatever `needs` lists. Tests do not need `test`, because no check of that kind covers them: with the tests deleted, `tests` would fail without proving anything. `strength` covers them.

**Before source and test changes stopped waiting for the owner,** three things had to be true. All were by 2026-12-24:

1. `rules`, `strength` and `acceptance` pass on `main` in the factory's own container, and `factory doctor` flags none of them.
2. The bad module and the rule-dodging module are test fixtures, and both fail.
3. One real feature has been built with every check on and the owner still reviewing. This was the trial in step 7 of section 8.

## 7. Consequences

**For the owner**

- Routine component reviews go away. The brief still needs approval. Since 2026-12-24 a finished feature lands without one when every required check passes, unless the gate finds a reason to ask.
- **The acceptance table becomes the most important thing to read.** It is the main defense against code and tests that agree on the same wrong idea.
- New units, new dependencies, proofs and any weakening of a check still come to the owner.
- About 3,300 lines of checker code to maintain, not counting their tests.

**For the agents**

- More attempts per component at first, mostly on `strength`. The factory stops after five attempts, so some components will come back as decisions. The effect on quota has not been measured.
- Docstrings were about 40% of the good module's lines (reported). That is why the size limit goes from 400 to 600.
- Numerical work reads differently: explicit iteration limits, `covariance` instead of `P`, and no note beside a dense line of math.

**As the repository grows**

- Testing everything on every component would take an estimated 5 to 6 minutes at 10,000 lines and about an hour at 100,000 (extrapolated). Testing only what changed and its direct importers avoids that.
- The cost: a change can break something two or more imports away, and only the finished feature's full run or the nightly run will show it.

**What still gets through**

- A wrong formula that the tests repeat, if no acceptance test covers it.
- Missing data replaced by a default, once documented. It becomes visible, not impossible.
- Pointless wrappers and factories, modes kept as plain strings, and shared module-level state. Banning these was left out on purpose.
- Wrong units inside arrays, timing, concurrency, performance and hardware behavior.
- Production code that deliberately attacks the test runner. Only the reviewer can catch it.

**When to remove a rule:** when more than one report in ten leads to no useful change, or when agents answer it with padding. The repeated-name test and `COPY` are the likeliest to go.

## 8. Order of work

Each step is useful alone. All of it is done by the owner with agents in chat, never by the factory.

1. **Built.** `rules` with `TEXT`, `LOOP`, `RECUR` and `COPY`; a `match` that misses a case is an error; `tools/fix.py` and `tools/check.py`; the edit and commit hooks; `AGENTS.md` and `CLAUDE.md`; 600 lines per component.
2. **Built, in the factory.** Format before commit, which this repository's contract turns on, the list of changed files, and five attempts.
3. **Built.** `guard`, required on `main`.
4. **Built.** `strength`, required in the factory, in CI and in `tools/check.py`. CI splits it over the machines in the strength matrix. A pull request may take 30 minutes for it there and a component 20 in the factory. The daily CI run checks everything and may take 4 hours.
5. **Built,** and enforced from the start: `specs` with `SPEC` and `UNIT`, and `units.py`. `strength` then gained `RAISES` and plain numbers as stubs for functions that return a unit.
6. **Built.** The finished-feature and nightly runs.
7. **Built.** `acceptance`. One test in `tests/acceptance/` stays on `main`, so that the check always has something to run. One real feature was built with the owner still reviewing: the measurement update of a Kalman filter, a trial that was kept out of `main`. It passed every check.
8. **Built.** Components merge into a feature once every required check passes. The owner approves the brief and the finished feature (`landing: approve` in the contract, since 2026-12-26).
9. **Built,** before steps 7 and 8 were finished: `proof` and the list of powerful calls. It passes while nothing needs a proof. It is in place before the first mode table or command limit, because a brief can only ask for a proof if the contract has the check. That feature then adds the first entry to the list.

**Still partly open:** a test file that ends the test run early with a success code makes `tests` pass although a test fails (tested). `strength` refuses such a file if it imports a module that is being judged, but not if it imports none of our code (tested). `acceptance` and `strength` still run their own tests then, so a component could only hide failures elsewhere. It cannot reach `main`: `tests-all` and CI split the tests over several processes, where ending early is an error (tested).

## 9. Rejected

| Idea | Why |
| --- | --- |
| Tight limits on function length | Every function in the bad module was short |
| Checking unit arithmetic from variable names | Rejected correct physics: metres + metres × radians (tested) |
| Property tests that only have to run the code | Passed tests that prove almost nothing (tested) |
| Breaking a random sample of the code | The verdict changed with the seed (reported) |
| Running the strength check only in GitHub CI | The gate gets only pass or fail, so the builder cannot see what to repair. It runs in the factory as well |
| A supervisor around pytest to detect faked runs | Beaten by a test that reads its secret (tested). `strength` stops the simple tricks (reported), and `acceptance` covers forgery |
| Unused-code detection per component | Flags new functions whose callers are not built yet (tested) |
