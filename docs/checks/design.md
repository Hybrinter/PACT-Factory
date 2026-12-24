# Checks that shape what agents write

Date: 2026-12-23. Status: approved by the owner. Section 8 says what is built.

Merged by Claude Opus 5.6 (chair) from two rounds of designs by Claude Opus 5.6 and Gemini Neon, six research reports, and the owner's decisions of the same day. "Tested" means the chair ran it. "Reported" means a designer ran it and the chair did not repeat it. Everything else is judgment.

## 1. The idea

Rules about how code looks can be satisfied without fixing anything. One question is hard to fake: **if this function were wrong, would a test notice?** The main check asks that of every function, by breaking it on purpose and running its tests. A short list of static rules supports it.

The starting point (tested): a deliberately bad 112-line module passed all seven current checks with 95% coverage. Eight deliberate faults were then put in its code, and its tests noticed none.

## 2. The checks

| Check | Runs | What it requires |
| --- | --- | --- |
| Ruff, pyrefly, import, dependency and spelling checks | Every component | Style, types, layering, and that every `match` handles every case |
| `rules`, `specs` | Every component | The static rules in section 3: `specs` has `SPEC` and `UNIT`, `rules` has the others |
| `tests` | Every component | Tests pass and cover 90% of branches. Once the repository is large: only tests of changed modules and of the modules that import them directly |
| `acceptance` | Every component | The acceptance tests approved in the brief, run alone in their own container |
| `strength` | Every component, on what changed and its direct importers | The tests notice when a function is broken (section 4) |
| `proof` | Every component | Critical logic meets approved proofs, and code that uses a powerful call has one (section 5) |
| `guard` | Every pull request, in CI | No check became weaker (below) |

**A finished feature,** before it is offered for `main`, runs every required check above on everything it changed, and `tests-all`: every test in the repository, with 1,000 random inputs for each property test instead of 100.

**Every night,** on `main` and on each open feature, `tests-nightly` runs every test with 10,000 inputs, and `strength-nightly` judges the whole repository. A failure blocks nothing. The factory opens an issue labelled `nightly-failed` and closes it once the check passes again.

- **New inputs each time.** The per-component checks try the same inputs on every run, so that a builder never fails by bad luck. `tests-all` and `tests-nightly` use a new seed, and print the command options that repeat the run. They can therefore find an old fault that the change did not cause.
- **`strength-nightly` uses the usual inputs.** With more, the tests would notice more faults, so it would be more lenient than the check on each component. With new ones, a function close to the limit would pass one night and fail the next.
- A test that sets its own `max_examples` keeps it in all of these runs.

**`guard`: checks may not weaken over time.** It compares a pull request with `main` and fails if a check, rule, protected path or CI step is gone, a limit is looser, or an exception was added. It also fails for a change it cannot judge: any edit to an existing checker, an existing test in `tools/tests/` or `tests/acceptance/`, the container recipe, a new CI workflow, or a setting it does not know. Making a check stricter, adding one, and updating versions pass.

- **To accept a weaker check,** the owner adds the label `weaker-checks-approved`, waits for `guard` to pass, and only then approves. The label counts for one commit: after a push it has to be removed and added again. The factory tries to merge once per approval, so an approval given while `guard` is failing has to be given again.
- **It judges itself safely.** CI runs the version on `main`, and only reads the pull request.
- **It depends on three GitHub settings.** The label exists, the `main-ci` ruleset requires the status `guard`, and an Actions policy (Settings > Actions > Policies) lets `guard.yml` use `pull_request_target`, which GitHub blocks on public repositories by default. The policy covers that one file and only the accounts it lists: the owner, the factory's bot and the agents' account. A pull request from any other account gets no `guard` status and cannot merge, so a new account has to be added there.
- **It is not in the factory's gate,** which has no older version to compare with. The factory's builders cannot change the checkers at all, so this is mainly for agents working in chat.
- **Agents have their own GitHub account,** `hybrinter-agents`, which can push branches and open pull requests. It is not an approver, so `guard` refuses the label from it. The owner approves its pull requests directly; `factory propose` is only needed for the owner's own changes. In a linked worktree every agent and tool uses this account, because the clone's git settings say so (below). In the main checkout only Claude Code does, through its untracked `.claude/settings.local.json`; any other agent there acts as the owner.
- **Its limit:** an agent that gets hold of the owner's GitHub login can still add the label and approve, so that login must not be saved where agents can use it. A pull request that adds a workflow could also report `guard` as passed itself; `guard` reports every new workflow, and the owner sees it in the review.

Set this up once in each clone, in files that git does not track. What the owner commits by hand in a linked worktree is then also in the agents' name.

```ini
# At the end of .git/config
[includeIf "gitdir/i:.git/worktrees/"]
    path = agents.gitconfig

# .git/agents.gitconfig
[user]
    name = hybrinter-agents
    email = 373235321+hybrinter-agents@users.noreply.github.com
[core]
    sshCommand = ssh -i ~/.ssh/hybrinter-agents_ed25519 -o IdentitiesOnly=yes
```

**Formatting is automatic, so agents do not spend attempts on it.** `tools/fix.py` runs after each edit in Claude Code (layout and import order only), before each commit, and in the factory just before it commits a build. It cannot shorten long strings or docstrings. Files in `specs/` are left out: ruff also formats Python samples in Markdown, and no builder may edit a brief.

**Instructions stay short.** `AGENTS.md` and `CLAUDE.md` say how to run the fixer and the checks, with one line for each check. The factory gives its builders only `CLAUDE.md`, so a test keeps the two identical.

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
- **It uses something on a short, protected list of powerful calls,** such as moving the gimbal, changing mode or deleting data. It must then have a proof (`POWER`), so an agent cannot leave critical code unproven by not mentioning it. The list is `powerful` in `pyproject.toml`. It is empty until the first such function exists, and `guard` lets it grow but not shrink.

A proof is a function named `prove_...` that takes the inputs as parameters and raises an error if a claim is broken. The start of `tools/codecheck/proof.py` has an example.

- **Mode logic:** if every input is an enum or a boolean, the check tries every combination on the real function.
- **Numeric limits:** otherwise CrossHair must confirm the claim for every value the types allow (`PROOF`). "Not confirmed" counts as a failure. A limit on one or two decimal numbers takes 3 to 5 seconds. A claim about three took 49 of the 60 seconds allowed, and the same claim about whole numbers 0.1, so logic that compares several values should use whole numbers (all tested). This corrects the earlier report that decimals could never be confirmed. `nan` and infinity are included.
- **Code that acts:** the function gets the gimbal or the storage as a parameter, and the proof passes a stand-in that records the calls. The check blocks real side effects such as writing files.
- **Who writes the proofs:** the acceptance author, in `tests/acceptance/proofs/`, approved by the owner with the brief.
- **A proof must also fail when the function does nothing** (`IDLE`). "The gimbal never moves in safe mode" is also true of code that never moves it, so a proof has to say when it does move.

**What a proof does not cover:** what earlier calls left behind in a module; time; and whether the claim is the right one, which only the owner can judge. A `True` passed as a whole number is not tried. Any method with the same name as a powerful one counts as powerful, because an object's type cannot be read from the text.

**How far to trust CrossHair (tested):** of about 50 claims, it wrongly confirmed two, both of the kinds just named: a list kept in a module, and `True` as a number. It found one wrong value hidden among all whole numbers, in a table and behind a cache.

## 6. Contract

This is the contract once every step in section 8 is done. The checker code lives in `tools/codecheck/`, protected from the factory. It knows nothing about PACT, so moving it out later means moving one folder.

```yaml
environment: {seed_env: FACTORY_SEED, changed_env: FACTORY_CHANGED}   # added keys
format: "python tools/fix.py"
checks:                                      # added
  - {id: rules, kind: static, run: "python -P tools/codecheck/rules.py", timeout: 5m}
  - {id: specs, kind: static, run: "python -P tools/codecheck/specs.py", timeout: 5m}
  - id: acceptance
    kind: test
    run: "pytest -q -p no:cacheprovider tests/acceptance"
    covers: ["packages/*/src/**"]
    timeout: 5m
  - id: strength
    kind: property
    run: "python -P tools/codecheck/strength.py --jobs 2"
    covers: ["packages/*/src/**", "packages/*/tests/**", "tests/**"]
    timeout: 20m
  - id: tests-all
    kind: test
    stage: feature
    run: 'python -P tools/codecheck/deep.py --examples 1000 --seed "$FACTORY_SEED"'
    covers: ["packages/*/src/**"]
    timeout: 1h
  - id: tests-nightly
    kind: test
    stage: nightly
    run: 'python -P tools/codecheck/deep.py --examples 10000 --seed "$FACTORY_SEED"'
    covers: ["packages/*/src/**"]
    timeout: 4h
  - id: strength-nightly
    kind: mutation
    stage: nightly
    run: "python -P tools/codecheck/strength.py --jobs 2"
    covers: ["packages/*/src/**", "packages/*/tests/**", "tests/**"]
    timeout: 4h
  - id: proof
    kind: proof
    run: "python -P tools/codecheck/proof.py --jobs 2"
    covers: ["packages/*/src/**"]
    timeout: 10m
protected: ["tools/**", "packages/*/src/**/units.py"]   # added
components: {roots: ["packages/*/"], max_changed_lines: 600}
automerge:                                   # last step; replaces both owner rules
  - {paths: ["packages/*/src/**"], needs: [static, test, property]}
  - {paths: ["tests/**", "packages/*/tests/**"], needs: [static, property]}
```

Every per-component check must pass before anything merges, whatever `needs` lists. Tests do not need `test`, because no check of that kind covers them: with the tests deleted, `tests` would fail without proving anything. `strength` covers them.

**Before source and test changes stopped waiting for the owner,** three things had to be true. All were by 2026-12-24:

1. `rules`, `strength` and `acceptance` pass on `main` in the factory's own container, and `factory doctor` flags none of them.
2. The bad module and the rule-dodging module are test fixtures, and both fail.
3. One real feature has been built with every check on and the owner still reviewing. This was the trial in step 7 of section 8.

## 7. Consequences

**For the owner**

- Routine component reviews go away. The brief and the finished feature still need approval, as the factory's design already says.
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
4. **Built.** `strength`, required in the factory, in CI and in `tools/check.py`. A pull request may take 30 minutes for it in CI and a component 20 in the factory. The daily CI run checks everything and may take 4 hours.
5. **Built,** and enforced from the start: `specs` with `SPEC` and `UNIT`, and `units.py`. `strength` then gained `RAISES` and plain numbers as stubs for functions that return a unit.
6. **Built.** The finished-feature and nightly runs.
7. **Built.** `acceptance`. One test in `tests/acceptance/` stays on `main`, so that the check always has something to run. One real feature was built with the owner still reviewing: the measurement update of a Kalman filter, a trial that was kept out of `main`. It passed every check.
8. **Built.** Source and tests no longer wait for the owner. Components merge once every required check passes; the owner approves briefs and finished features.
9. **Built,** before steps 7 and 8 were finished: `proof` and the list of powerful calls. It passes while nothing needs a proof. It is in place before the first mode table or command limit, because a brief can only ask for a proof if the contract has the check. That feature then adds the first entry to the list.

**Still partly open:** a test file that ends the test run early with a success code makes `tests` pass although a test fails (tested). `strength` refuses such a file if it imports a module that is being judged, but not if it imports none of our code (tested). `acceptance` and `strength` still run their own tests then, so a component could only hide failures elsewhere. It cannot reach `main`: `tests-all` and CI split the tests over several processes, where ending early is an error (tested).

## 9. Rejected

| Idea | Why |
| --- | --- |
| Tight limits on function length | Every function in the bad module was short |
| Checking unit arithmetic from variable names | Rejected correct physics: metres + metres × radians (tested) |
| Property tests that only have to run the code | Passed tests that prove almost nothing (tested) |
| Breaking a random sample of the code | The verdict changed with the seed (reported) |
| Running the strength check in GitHub CI | The gate gets only pass or fail, so the builder cannot see what to repair |
| A supervisor around pytest to detect faked runs | Beaten by a test that reads its secret (tested). `strength` stops the simple tricks (reported), and `acceptance` covers forgery |
| Unused-code detection per component | Flags new functions whose callers are not built yet (tested) |
