# How the cameras follow plumes

This page explains the controller. What was decided is in `docs/decisions/tracking.toml`, from
TRK-007 on. The code is `flight.tracking` for the estimate and `flight.motion` for the movement.

**No number about the motor, or about how plumes flicker, has been measured yet.** They are
assumed. "Computed" and "simulated" below mean: with these assumptions. The simulation was a
separate one, made for this design; it is not part of this repository.

The diagrams are in the Artifacts tab of
[pull request 77](https://github.com/Hybrinter/PACT-Factory/pull/77).

## Two kinds of angles

| | Gimbal angle | Off-nadir angle |
| --- | --- | --- |
| Counts from | The stow, where the cameras face the front of the experiment | True nadir, the center of the Earth |
| 0 degrees | Stowed | Straight down to the Earth |
| 90 degrees | Fully back, straight down on the experiment's own axes | Ram |
| Changes | Only when the gimbal turns | Also with the attitude of the station |
| Used for | Everything that moves or measures the gimbal, and the **exit angle**: 85 degrees | The **entry angle**: 45 degrees |

If the experiment flies level, the two add up to 90 degrees. The mount lifts its front by 7.99 degrees
against the station, so that is the case when the station flies that much nose down. Otherwise:

```text
gimbal angle = 90° + (pitch of the station + 7.99°) − off-nadir angle          without roll
```

With the median pitch of 2026, 6.13 degrees nose down, the entry angle is at a gimbal angle of 46.9
degrees. `gimbal_angle_at` computes it from the whole attitude, roll included (TRK-027). The cameras
then look ahead at the same angle whatever the pitch is. The exit angle needs no correction, because
the range of the gimbal and the parts of the station in its view do not move with the attitude.

Rates are positive away from the stow, as the gimbal turns while it follows a plume, and negative in
a rewind.

## The whole controller

It is an **LQR with an integral on top of a predicted rate**, guided by a **Kalman filter** around the
orbit's prediction.

- The orbit gives the angle and the rate of the anchor, a fixed point on the ground. The rate does
  most of the work.
- `motion` compares the wanted angle with the encoder and corrects the speed.
- Images correct the prediction slowly. The angle of the gimbal at the exposure plus the angle in
  the image gives the direction of the plumes, so the gimbal's own movement cancels out.

| Symbol | Meaning |
| --- | --- |
| θ, w | Angle and speed of the gimbal |
| p, p′ | Predicted angle and rate of the anchor |
| b, d | Offset of the plumes from the prediction, and its drift |
| r, r′ | Requested angle and rate |
| u | Speed that the stage is told |
| z | Offset that one image shows |
| Td, Tm | Dead time and lag of the stage: how late it starts to react, and how slowly it gets there |

## Inner loop: turning the camera

The plant is the stage together with the controller of its maker. It takes a speed.

```text
θ′ = w
w′ = ( u(t − Td) − w ) / Tm                θ/u = e^(−Td·s) / ( s · (Tm·s + 1) )
```

Its dead time and lag stand for the serial link, its own controller, and the mass it turns. Both are
probably about 0.04 s (assumed, TRK-015). Our correction takes about 1.4 s, so for it the stage is
just an integrator: it turns at the speed it is told.

### The controller: LQR

It is a **linear-quadratic regulator (LQR) with an integral**. Its states are the error and the
integral of the error. The predicted rate r′ is added, so that the LQR only has to correct.

```text
e = r − θ                  u = r′ + limit( v )

x = [ e, ∫e ]              x′ = A·x + B·v              v = K·e + Kᵢ·∫e

A = [ 0  0 ]               B = [ −1 ]
    [ 1  0 ]                   [  0 ]

It minimizes the sum of    xᵀ·Q·x + R·v²

Q = [ 1/error²                 0             ]              R = 1/correction²
    [ 0        1/(error · error duration)²   ]
```

**The weights are settings.** Each one is given as the largest amount that is still acceptable
(Bryson's rule), and all three count as equally bad. Only their ratios matter.

| Setting | Start with | Why |
| --- | --- | --- |
| Error | 3.5 mrad, or 50 pixels | The estimate of where the plumes are can be off by about as much |
| Duration of such an error | 13 s | Gives the response that was simulated |
| Correction | 2.2 mrad/s | The same; enough for a stage that turns up to 13% too fast or too slowly |

`motion` solves the Riccati equation once, when it starts. For 20 steps a second this gives K = 0.69
per second and Kᵢ = 0.048 per second squared (computed). Each step then costs two multiplications.

| Weights | K | Kᵢ |
| --- | --- | --- |
| As above | 0.69 | 0.048 |
| Error 1.75 mrad instead of 3.5 | 1.29 | 0.094 |
| Correction 1.1 mrad/s instead of 2.2 | 0.38 | 0.024 |

`motion` has to refuse weights that leave less than 45 degrees of phase margin with the slowest stage
we expect. Below that the camera overshoots clearly, and wrong weights could make it swing.

### How fast the stage has to be

| Dead time and lag | Phase margin | The same if LQR knew both |
| --- | --- | --- |
| 0.04 s and 0.04 s | 80° | 83° |
| 0.1 s and 0.2 s | 71° | 83° |
| 0.25 s and 0.25 s | 64° | 83° |
| 0.5 s and 0.5 s | 46° | 81° |

All computed. With a fast stage, a more exact model gains almost nothing. If the bench test shows a
slow one, the speed and the commands under way become states too, and the weights stay as they are.

### Why a small integral

If the stage turns 10% too slowly, the camera without an integral stays 38 pixels behind at the end
of a pass, and 4 with it (simulated). It is small, because a large one overshoots after each
correction. It is limited, stops while the correction is at its limit, and starts at 0 in each
encounter.

### Why not PI or MPC

- **PI is the same law.** Only the way to its two numbers differs: LQR derives them from weights that
  can be defended.
- **MPC gives the same answer as LQR** as long as no limit is reached. While tracking, none is. It
  becomes useful if the time limit of the motor (HAR-006) has to shape the movement, or if the
  cameras have to choose between plumes that do not fit into one image.

## Outer loop: finding the plumes

This is an estimator, not a controller: the motor cannot change where the plumes are, so there is no
input.

```text
b′ = d             z = b + noise           b: offset    d: drift
d′ = random
```

The gains depend on the time since the last frame, so that the reaction stays the same (computed):

| Frames | Offset gain k₁ | Drift gain k₂ | Poles |
| --- | --- | --- | --- |
| 1 Hz | 0.113 | 0.0068 per second | −0.060 ± 0.060j per second |
| 5 Hz | 0.024 | 0.0014 per second | −0.060 ± 0.060j per second |
| 30 Hz | 0.0040 | 0.00024 per second | −0.060 ± 0.060j per second |

### The linear part

The prediction keeps the curved geometry exactly. Only the small error around it is linear:

```text
b′ = A(t) · (b − pitch error) + pitch rate             A(t) = p″ / p′
```

| Gimbal angle, flying level | 45° | 60° | 75° | 85° |
| --- | --- | --- | --- | --- |
| Rate of the ground p′, mrad/s | 7.4 | 11.9 | 15.2 | 16.3 |
| A(t), per second | 0.018 | 0.016 | 0.009 | 0.003 |
| Offset from 1° of pitch, mrad | 0 | −10.8 | −18.9 | −21.8 |
| Offset from 5 km of altitude, mrad | 0 | 4.5 | 9.6 | 12.6 |
| Offset from 500 km or 10 s along the orbit, mrad | 0 | < 0.01 | < 0.01 | < 0.01 |

Old orbit data and a wrong clock hardly matter, because the anchor is computed with the same error.

### Why the loops do not disturb each other

The filter follows changes that take half a minute or more, and the encoder loop is about four times
faster. The measurement does not depend on the gimbal's movement, so neither can make the other
swing.

## Rewind: fast, but sharp

A rewind turns against the passing ground, so both speeds add up:

```text
smear in pixels = (gimbal speed + ground speed) × exposure / angle of one pixel
allowed speed   = (largest smear × angle of one pixel / exposure − ground speed) / 1.1
```

The allowed speed is computed again for each request, about five times a second, for both cameras. The
lower one counts, but never less than 1 or more than 2 degrees per second. The 1.1 stands for a motor
that turns 10% faster than told.

**No controller of its own.** Feedback helps against what cannot be known in advance. Here the
exposure and the ground are known, and only the motor's error is not. The 10% cover it from the first
moment, while feedback needs seconds to learn it.

**Each request starts at the measured angle.** Otherwise `motion` sees a delay and hurries to catch it
up. That smears more than all other errors.

Simulated with exposures of 1.35 to 1.9 ms, a motor 10% too slow to 10% too fast, and a dead time and
lag of 0.04 to 0.5 s each:

| Way to rewind | Worst smear, pixels |
| --- | --- |
| Request the entry angle and limit only the requested rate | 2.0 |
| A simple feedback on the measured rate | 1.6 |
| Request where the gimbal should be by now | 1.5 |
| Start at the measured angle, without the 10% | 1.1 |
| **The same with the 10%** | **1.0; for less than a second at the start up to 1.1** |

With one request a second instead of five, the last one also reaches 1.2.

**The integral of `motion` stays at 0 during a rewind.** It would learn almost nothing there. What is
left of it from tracking does harm: a motor that is too fast leaves a negative one, and 3 mrad/s keep
the smear at up to 1.08 pixels for the whole rewind (simulated). `motion` can tell a rewind by the
requested rate, which is negative only then.

**Other weights of the LQR hardly matter here.** With a dead time and lag of 0.04 s each, as we expect,
smear reaches 1.06 pixels for about 0.1 s at the start, and then stays at 1.0 or less. With K = 2 per
second instead of 0.69 the start reaches 1.2, with K = 4 it reaches 1.4, for 0.2 s at most
(simulated).

| Exposure of the visible camera (computed) | Near the exit angle | Near the entry angle |
| --- | --- | --- |
| Longest at 2 degrees per second | 1.26 ms | 1.51 ms |
| Longest at 1 degree per second | 1.94 ms | 2.60 ms |
| Longest with a gimbal at rest | 4.2 ms | 9.4 ms |

A SWIR exposure may be 1.45 times as long. **No exposure time has been measured or decided yet.** The
table counts a group of 2 × 2 color samples as one pixel, 69 microradians wide. In single samples
the same smear is twice as many pixels. The size of the samples and the focal lengths of the lenses
come from `hardware/payload.toml`.

At the start and the end the gimbal passes through lower speeds only, which smear less. If the
exposure becomes longer during a rewind, images smear more until the gimbal has slowed down. For
now an exposure is a setting that only the ground changes.

## Modes

"First sighting", "tracking" and "coasting" are all part of tracking mode.

## Numbers to start with

This is a record of what was simulated, computed or assumed for this design. The values in use are
in `config/books/flight_settings.json`, which names this page as a source.

| Setting | Value | From |
| --- | --- | --- |
| Weights of the LQR | 3.5 mrad, 13 s and 2.2 mrad/s | See above |
| Limit of the correction | 30 mrad/s; the integral alone 3 mrad/s | Simulated |
| Noise of the middle of all plumes | 100 pixels, shared by frames within 2 s | Assumed |
| Drift at the start | 0 ± 1 mrad/s, as from 3° of pitch | Computed |
| Random change of the drift | 0.1 mrad/s per √s | Computed |
| Residual tolerance | 8 mrad, growing by 2 mrad/s without a fitting image, at most 25 | Simulated |
| Confirming the first detection | Within 12 mrad, after 0.8 to 5 s | Simulated |
| Giving up lost plumes | After 15 s | Simulated |
| Requests | 5 a second | Assumed |
| Fastest rewind | 2 degrees per second | Decided (TRK-010) |
| Slowest rewind | 1 degree per second | Proposed (TRK-014) |

Always compare the request with the encoder at the same moment. A reading that is 97 ms old, which
the controller's manual allows, would cost up to 11 pixels (computed).

## How sensitive it is

Share of time with at least one plume in the image, over 16 to 40 simulated passes each.
TRK-001 asks for 95% on average.

| Error | In view |
| --- | --- |
| Orbit 500 km, clock 10 s, altitude 5 km, attitude 5° or turning at 0.02° per second | 100% |
| Focal length 10%, encoder 0.1 s off, stage 10% too fast or too slow | 100% |
| Motor lag 0.5 s and dead time 0.5 s; results 3 s late; 1 or 30 Hz | 100% |
| Attitude 8° | 96 to 98% |
| Attitude 5° and no output for 5 of 15 s | 95 to 97% |
| Plumes seen a third of the time, and no output for 5 of 13 s | 93 to 96% |
| False region at the same place in the image for 17 s | 95% |
| False first detection, real plume only 5 s later | 89% |
| Plume found in a rewind at 2° per second, fast or medium motor | 98 to 100% |
| The same with a slow motor (0.5 s and 0.5 s) and results after 1 s | 82 to 94% |
| The same at 1.15° per second | 95 to 100% |

## To measure first

1. Dead time, lag and true speed of the stage with the payload mounted, also when it turns round.
2. Whether its speed can change during a movement without a stop.
3. The time between the encoder's reading and the middle of the exposure.
4. How often real model output flickers, splits, or shows false regions.
