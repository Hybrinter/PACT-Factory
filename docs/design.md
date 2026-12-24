# How the repository is organized

This page explains the packages and the rules between them. It covers structure only: how each
part works is designed when it is built.

## Layers

A package may import those in lower rows, never those above it or beside it.

| Layer | Packages |
| --- | --- |
| 5 | `bench` |
| 4 | `drivers`, `ground`, `training` |
| 3 | `flight` |
| 2 | `imaging`, `tracking`, `vision` |
| 1 | `contracts` |

## Why each package is separate

| Package | What would go wrong without it |
| --- | --- |
| `contracts` | Ground and flight would describe the same data differently |
| `imaging` | Training and flight would prepare images differently, or labeling tools would need the model |
| `vision` | A model could pass on the ground and fail in orbit, because different code judged it |
| `tracking` | Pointing could not be tested or replayed without the rest of the payload |
| `flight` | The payload's logic could not run on an ordinary PC |
| `drivers` | Camera and gimbal libraries would be needed to test that logic |
| `ground` | Operators would need PyTorch or the flight software |
| `training` | PyTorch could end up on the payload |
| `bench` | Simulated faults could end up on the payload |

`flight` has two parts, one for each process. `observer` owns the cameras, the gimbal and the modes.
`courier` owns the link, so that a crash in a camera or GPU library cannot cut off the ground.

## More rules

`[tool.importlinter]` in the root `pyproject.toml` enforces these as well:

- `ground` and `training` do not import `flight`, and `bench` does not import `training`.
- `bench.world`, the simulated truth, imports only `contracts`. If it shared geometry with flight, a
  wrong sign would be in both, and every test would pass.
- `flight.courier` imports neither `vision` nor `flight.observer`, and importing `flight` itself
  loads neither.
- `contracts`, `imaging`, `tracking`, `vision`, `flight` and `bench.world` do not read clocks or draw
  random numbers. Both are passed in, so that a simulated run can be repeated exactly. This also
  rules out `datetime`, so times are plain numbers there.
- Only `training` imports a machine-learning training framework.

## Where things go

- **Device interfaces** go in `contracts`, real devices in `drivers`, and simulated ones in `bench`.
- **The link to the carrier** is confidential and has its own private repository. Only an invented
  stand-in belongs here.
- **Images, datasets, trained models and test evidence** stay out of git.
- **Dependencies** are added with the first code that uses them. A package that imports a sibling
  also lists it under `dependencies` and under `DEP002`, as `packages/flight/pyproject.toml` does.
  A test fails if the first is missing. The factory cannot change `pyproject.toml`, so the owner
  adds dependencies before a feature starts. Every package already has `contracts`.

## Python versions

The payload runs Python 3.12, and the checkers need 3.14. Packages therefore support both, and CI
runs their tests on both.
