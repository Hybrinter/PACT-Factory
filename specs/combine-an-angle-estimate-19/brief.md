# Brief: Combine an angle estimate with one measurement

Request #19. Kind: feature.

One new module, `pact.flight.angle_estimate`, will hold an estimate of one angle (its most likely value and standard deviation, in radians) and one function, `combine`, that merges it with an independent measurement of the same angle. The result is the inverse-variance weighted mean and its smaller deviation. Values that are not finite, and deviations that are not above zero, raise `ValueError`.

It uses the standard library only and changes no existing file. Left out: prediction over time, several angles at once, outlier rejection and wrap-around; the docstring will say that the angle does not wrap. Six acceptance rows, all judged by `acceptance`, compare the result with exact fractions, including deviations up to 600 orders of magnitude apart.

## Acceptance

Each row is something that will be true when the work is done. Approving this pull request approves the rows, their numbers and the checks that encode them. The last column is what a second model, shown only the check's code, says the check asserts.

| ID | Statement | Kind | Threshold and where it comes from | What the check asserts |
| --- | --- | --- | --- | --- |
| A1 | A case that can be checked by hand: an estimate of 0.1 rad with deviation 0.03, combined with a measurement of 0.2 rad with deviation 0.04, gives 0.136 rad with deviation 0.024. Swapping the two gives the same numbers. | tolerance | 1e-14 relative, for both angle and deviation (The request's formulas worked by hand: weights 16/25 and 9/25, deviation 0.03*0.04/0.05. The tolerance is a default: about 45 rounding steps of a float.) | Combining AngleEstimate(0.1, 0.03) and AngleEstimate(0.2, 0.04) in both orders yields angle and deviation with maximum relative error against 0.136 and 0.024 at most 1e-14. |
| A2 | The angle and deviation agree with an exact fraction reference for deviations from 1e-12 to 1e12 rad, and angles that are zero or from 1e-9 to 1e6 rad in size with either sign. Covered: all 25 ordered pairs of deviations 1e-12, 1e-6, 1, 1e6 and 1e12, and at least 500 generated cases. | tolerance | Deviation: 1e-14 relative. Angle: 1e-14 times the same weighted mean of the two angles' absolute values (Default. Rounding in a sound formula stays below 1e-15 in a trial; the common (1 - gain) form fails this row.) | Asserts 25 table deviation pairs (×49 angle pairs) and >=500 generated cases (deviations 1e-12 to 1e12, angles 0 or ±[1e-9, 1e6]) give angle_estimate.combine exact-Fraction inverse-variance angle error <=1e-14 times weighted mean \|angle\|, and positive deviation with \|deviation²(1/d₁²+1/d₂²)-1\|/2 <=1e-14. |
| A3 | The result stays correct where squaring a deviation would underflow or overflow: angles of 1.0 and 2.0 rad with all 25 ordered pairs of deviations 1e-300, 1e-150, 1, 1e150 and 1e300 agree with the exact fraction reference and raise no error. | tolerance | 1e-14 relative, for both angle and deviation (The request asks for deviations many orders of magnitude apart; the range 1e-300 to 1e300 is a default, close to the limits of a float.) | Across all 25 deviation pairs from (1e-300, 1e-150, 1.0, 1e150, 1e300) with angles 1.0 and 2.0, combine's relative angle error from the exact-Fraction weighted mean and abs(d*\|d\|*total-1)/2 deviation error are at most 1e-14. |
| A4 | Bad values are refused with a ValueError when an AngleEstimate is made: an angle that is NaN, +infinity or -infinity (message names the angle), and a deviation that is NaN, +infinity, -infinity, 0.0, -0.0 or -1.0 (message names the deviation). | exact | exact: all 9 cases raise ValueError (The request; the message texts are a default given in the interfaces.) | Constructing AngleEstimate with angle in (nan, inf, -inf) and deviation 0.1, or angle 0.5 and deviation in (nan, inf, -inf, 0.0, -0.0, -1.0), raises ValueError containing 'angle' or 'deviation' respectively for all 9 cases. |
| A5 | The angle does not wrap. With equal deviations of 0.1 rad, 3.1 and -3.1 rad combine to 0 rad (not pi), and 7.0 and 9.0 rad combine to 8.0 rad (not reduced by a full turn). | tolerance | 1e-13 rad absolute (The request leaves out wrap-around. The tolerance is a default, slightly looser than A2 at these angles.) | Combining angles (3.1, -3.1) and (7.0, 9.0), each with deviation 0.1, produces result angles whose maximum absolute errors from 0.0 and 8.0 are at most 1e-13. |
| A6 | Repeated use adds no noticeable error: feeding 100 measurements in one at a time, each result becoming the next estimate, gives the same angle and deviation as one exact weighted mean of the starting estimate and all 100, in the given order and in reverse. Angles lie within 3 rad of zero and deviations span 1e-6 to 1 rad. | invariant | Angle: 1e-12 rad absolute. Deviation: 1e-12 relative (Property of the method: the least-variance combination does not depend on order. The tolerance is a default: 100 updates at 1e-14 each.) | Reducing combine from (0.5, 1e-3) over 100 deterministic measurements (angles in [-3.0, 2.94], deviations in [1e-6, 1.0]) in forward and reversed order yields exact-Fraction absolute angle error and abs(d*\|d\|*total-1)/2 deviation error at most 1e-12. |

## Assumptions

- The measurement has the same type as the estimate, `AngleEstimate`, because both are an angle with a deviation. Validation then lives in one place, and bad values are refused at construction, before `combine` is called.
- The names `angle_estimate`, `AngleEstimate`, `combine`, `angle` and `deviation` are defaults chosen in the style of the package.
- The new names are not re-exported from `pact.flight`, so that `__init__.py` stays untouched and the work is one new module and its tests.
- Accuracy is not promised for angles beyond 1e6 rad or deviations outside 1e-300 to 1e300, although such finite values are accepted.
- The builder's own tests include Hypothesis property tests for `combine` and tests of both errors, so that the `strength` check, which is only reported for now, has something to judge.

## Interfaces

### Module `packages/flight/src/pact/flight/angle_estimate.py`

Imported as `from pact.flight.angle_estimate import AngleEstimate, combine`. It is not re-exported from `pact.flight`.

```python
@dataclass(frozen=True)
class AngleEstimate:
    angle: Radians
    deviation: Radians


def combine(estimate: AngleEstimate, measurement: AngleEstimate) -> AngleEstimate: ...
```

**`AngleEstimate`** describes both the estimate and the measurement. Fields can be given by position, in this order, or by name, and are stored unchanged. `Radians` is a plain `float` at run time. The class docstring says that the angle does not wrap at a full turn.

**Errors** are raised when an `AngleEstimate` is constructed (in `__post_init__`), so `combine` never receives a bad value. The angle is checked first.

| Case | Error |
| --- | --- |
| `angle` is NaN or infinite | `ValueError("angle must be finite")` |
| `deviation` is NaN, infinite, zero (also `-0.0`) or negative | `ValueError("deviation must be finite and above zero")` |

Every other pair of floats is accepted: negative angles and angles beyond a full turn are valid.

**`combine`** returns a new `AngleEstimate` and leaves its arguments unchanged. With `a1, s1` from `estimate` and `a2, s2` from `measurement`:

- `p1 = 1/s1²`, `p2 = 1/s2²`
- `angle = (p1·a1 + p2·a2) / (p1 + p2)`
- `deviation = 1 / sqrt(p1 + p2)`

These define the result, not the way to compute it. Squaring a deviation of 1e-300 or 1e300 underflows or overflows, and `(1 - gain)·variance` loses all digits when `s1` is much larger than `s2`. Working from the ratio of the smaller deviation to the larger one avoids both.

**Accuracy promised** for deviations from 1e-300 to 1e300 and angles up to 1e6 rad in size, unless rounding to the smallest floats prevents it (rows A2 and A3 state the ranges tested):

- angle error at most `1e-14 · (p1·|a1| + p2·|a2|) / (p1 + p2)`. This is a relative error of 1e-14 when both angles have the same sign.
- deviation error at most 1e-14, relative.

### For whoever writes the acceptance checks

- The `rules` check bans comments in test files too. Put the row's ID in the name of the test function, such as `test_a1_...`, never in a comment. Docstrings are allowed; `while` loops and recursion are not.
- Compute the exact reference with `fractions.Fraction` from the floats actually passed in, never with `combine`. To judge a deviation without a square root, check that `abs(Fraction(deviation)**2 * (p1 + p2) - 1) <= Fraction(2, 10**14)`, which is a relative error of 1e-14 in the deviation.
- `ruff` rejects `pytest.raises(ValueError)` without `match`. Use `match="angle"` or `match="deviation"`.
- `ruff` also rejects the `random` module in tests (S311). Use fixed tables or Hypothesis, which is already installed.
- Wrap numbers in `Radians(...)`, and annotate test functions fully, as existing tests do.

## Blast radius

- Deleted or rewritten: nothing
- New dependencies: nothing
- Existing tests that will change: nothing

Only new files are added. No protected file needs to change: `Radians` in `units.py` is enough, and the acceptance files are written by the check author. Both of the component's paths wait for the owner's review under the current `automerge` rules.

## Components

| Name | What it is | Paths | Rows | Depends on |
| --- | --- | --- | --- | --- |
| angle-estimate | The `AngleEstimate` record with its validation, the `combine` function, and their unit and property tests. | `packages/flight/src/pact/flight/angle_estimate.py`, `packages/flight/tests/test_angle_estimate.py` | A1, A2, A3, A4, A5, A6 | nothing |
