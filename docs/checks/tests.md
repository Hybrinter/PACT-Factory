# Writing tests that find mistakes quickly

Start with a small example whose answer you can work out independently. Pick numbers that
distinguish the axes, signs and units. Try the exact boundary and the closest representable
value on each relevant side. Keep a realistic comparison with an independent source for the
physics (SIM-001). A calculation copied from the implementation can agree with the same error.

For example, in `packages/bench/tests/test_scattering.py`, the geometry test intercepts the grid
before the expensive solver. Just below 950 m the next level is 1000 m. At 950 m that gap is
exactly 50 m and the next level must be 1250 m. A single floating-point step distinguishes
dropping too many levels from admitting an unsafe gap. The separate thin-air test checks the
real solver against Rayleigh scattering. Neither test can replace the other.

## Which guards matter?

A minimum number per function rewards redundant branches. One array operation can validate
many elements, and a trusted helper may need none. Review the contract at the point where
data enters the program.

- For each documented rejection, start with valid data and change one thing. Check the specific
  error and prove that expensive work never starts. For example, replace the solver at its lookup
  site with a mock, use `pytest.raises(ValueError)` around the bad input, then call
  `solver.assert_not_called()`. Run a valid neighbor that reaches the solver to check the setup.
  An unrelated error after a large allocation would otherwise look like success.
- Consider empty, mismatched and transposed arrays, missing rows, NaN, infinities, extremes
  and products of dimensions. Check sizes before allocating when the contract requires it.
  For example, `read_air` uses reshape to catch missing combinations. Shape alone cannot
  prove that values are finite. Do not impose a new range or reject a supported input in a test.
- State internal preconditions and test that callers meet them. Use assertions in tests to
  verify results. Production rejection needs an explicit error that survives optimized Python.
  For iterative work, exercise convergence and the documented failure path with a controlled
  residual or step function. Assert a bound on calls where one is promised, independent of CPU
  speed. Check cold, warm and changed inputs in the same test for a cache, including every key
  field that changes the answer. Strength clears discovered caches between tests.

## Properties and cost

Generate valid cases directly, for example a small vector and a second vector of the same
length. Vary the dimensions and values independently. Check an analytic limit, conservation
law or a small reference calculation. Test malformed data separately. Avoid generating huge
arrays just to find out that their shapes disagree. Keep large realistic cases deterministic
where possible. Deep multiplies even a local example budget by 500.

The [enforced rules](design.md#4-test-strength-and-property-tests) include branch coverage,
distinct property inputs, stub detection, fault detection and exception checks. Ten examples
may yield fewer than ten distinct function inputs. Check what reaches the function. Coverage
and mutation scores cannot establish that the physical reference is independent, an invalid
case fails early or a tolerance is justified. Review those choices explicitly.

Run `uv run pytest -q PATH --durations=10` at the usual example count. As provisional review
targets, aim for a second per property and three seconds for a numerical test. Investigate
anything over ten seconds and every new hang or crash. On a local run of the scattering file,
the thin-air property took 0.75 s, the most expensive property 1.38 s and the grid test under
5 ms. Repeat on the same machine before drawing conclusions. These are prompts for review,
never pass criteria or exemptions.

Strength prints the scope and a progress line every 30 seconds. Baseline includes tracing.
The shard time is elapsed time. Worker totals overlap, and replacement preparation and baseline
are already included. Function time covers attempts including interrupted ones. Pairs sum
completed test runs on returned attempts, so a killed attempt has no pair breakdown. Look for
a cheap discriminating example for a costly pair. A timeout still counts as detection, including
by a property. Changing that timeout would change the verdict.

Aim for 10–15 minutes per PR shard. Earlier four-shard runs took roughly 9–15 minutes.
The matrix divides faults across machines. Every worker still runs all selected tests before
mutations and again for STATE. If preparation dominates, adding machines repeats the cost.
