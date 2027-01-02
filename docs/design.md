# How the repository is organized

This page explains the packages and the rules between them. It covers structure only: how each
part works is designed when it is built. How the cameras follow plumes is explained in
`docs/tracking/design.md`.

## Packages

There is one package for each thing we would hand over, install or export by itself, and one for
what they share.

| Package | Folder | Holds |
| --- | --- | --- |
| `common` | `contracts` | Units, records, messages, configuration and device interfaces |
| | `imaging` | Calibrating, aligning, checking and compressing images |
| | `vision` | Running the model, and finding plumes in its output |
| | `transfers.py` | Sending and receiving parcels, on the payload and the ground |
| | `folder.py` | Named files in a folder, for the payload's drives and the ground |
| | `settings_file.py` | Making a settings card from a book, and reading it |
| | `software.py` | Naming exactly the software that flies |
| `flight` | `tracking` | Following a plume and working out where to point |
| | `observer` | The process that owns the cameras and the model, and obeys the mode |
| | `motion` | The process that alone commands the gimbal, decides the mode and carries out a stow |
| | `courier` | The process that owns the link, commands and transfers |
| | `drivers` | Real cameras, gimbal and Jetson services, and the program that flies |
| `ground` | | Commands, and the data that comes down |
| `training` | | Datasets, training and export of models |
| `bench` | `world` | The simulated truth |
| | `replay` | Makes the records of the station's real flight from public files, `uv run pact-replay` |
| | `scenery` | Prepares light, land and particles for the simulated scenes, `uv run pact-scenery` |
| | | The runner for SIL, PIL and HIL tests, `uv run pact-bench` |

**To export a part,** take its package and `common`. `bench` also needs `flight` and
`ground`, because it runs both.
For example, `uv build --package pact-flight` and `uv build --package pact-common` build everything
of ours that flies.

**Something belongs in `common` only if at least two packages use it.** Training and flight must
prepare images and judge models with the same code, or a model could pass on the ground and fail in
orbit.

## Rules

`[tool.importlinter]` in the root `pyproject.toml` enforces these:

- `flight`, `ground` and `training` do not import each other. `common` imports none of the others.
- `bench` may import `flight` and `ground`, but not `training`.
- `bench.world` imports only `common.contracts` of our code. If it shared geometry with flight, a
  wrong sign would be in both, and every test would pass.
- `flight.observer`, `flight.motion` and `flight.courier` import neither each other nor
  `flight.drivers`. Flight logic therefore runs on an ordinary PC, and a crash in one process leaves
  the others alone.
- `flight.courier` and `flight.motion` do not import `common.vision`, so that a crash in the GPU
  library can neither cut off the ground nor block a stow (SAF-005).
- Only `flight.motion` changes the payload's mode. `tests/acceptance/proofs/modes.toml` says what
  follows from every event in every mode. `motion` also holds the deadman timer and allows no
  movement in safe mode, so it must know the mode even while the model hangs.
  The others follow its reports, and the observer stops imaging when these stop. While observing,
  the observer itself switches between search, tracking and rewind mode. No tool enforces this yet.
- `common`, `bench.world` and `flight`, except `flight.drivers`, do not read clocks or draw random
  numbers. Both are passed in, so that a simulated run can be repeated exactly. This also rules out
  `datetime`, so times are plain numbers there.
- Only `training` imports a machine-learning training framework.

## Where things go

- **Each flight process** is a class with a method `step`, in its `loop.py`. It gets its devices and
  messages from outside, so the bench runs the same class as the payload. `flight.drivers.program`
  repeats the step.
- **What the hardware is** stands in `hardware/`: our parts in `payload.toml`, what the carrier
  offers and allows in `carrier.toml`, and what the facility offers and allows in `facility.toml`
  (HAR-001). Settings and code that repeat a value name it there, and the check `hardware` or
  `settings` compares them.
- **Decisions** are functions without devices or memory, such as `motion.loop.decide`, so that they
  can be proven for every input.
- **Device interfaces**, our hardware abstraction layer (HAL, HAR-027), go in `common.contracts`, real
  devices in `flight.drivers`, and simulated ones in `bench`.
- **The link to the carrier** is confidential and has its own private repository. Only an invented
  stand-in belongs here.
- **Whatever has to arrive complete** travels between payload and ground as a parcel, one file with its
  metadata (DAT-026). How each kind of data becomes one is still open (DAT-025).
- **Images, datasets, trained models and test evidence** stay out of git.
- **Dependencies** are declared by the package that imports them. Changing a package's tool
  settings or `uv.lock` tool versions triggers `checker-change`. The initial set comes from the
  earlier PACT repository and may change.
- **`DEP002`** in a package's `pyproject.toml` lists what `deptry` must not report as unused: sibling
  packages, whose use it cannot see, and libraries of the initial set that no code uses yet. Take a
  library off the list with its first use, and remove any that turns out not to be needed.
- **Device libraries, the model runner and PyTorch** are optional extras, so that a PC or a ground tool
  does not need them. The model runner has not been chosen yet. `uv sync` installs every extra except
  PyTorch, which takes several gigabytes.

## Settings

- **A settings book explains every value** (DAT-012). `config/books/flight_settings.json` is for
  everything that can change in orbit, `ground_settings.json` for the ground and
  `training_settings.json` for the next model. The code has no defaults. Each setting has a unit, a
  status, a source and a reason. Its meaning comes from the docstring; `tools/fix.py` copies it.
- **Three statuses.** `open`: nobody has a value, and `bench_value` may hold a stand-in for tests.
  `provisional`: the best guess so far. `settled`: the owner accepts it for flight. The source says
  how well the number is supported.
- **A settings card is what programs read.** `make_card` writes names and numbers, with angles in
  radians. `uv run pact-card` makes a test card in `build/` and shows its SHA-256. A short code for
  all names and units makes the payload refuse a card for other software.
- **A card is ready to fly** once its exact bytes have passed every test (DAT-013), at the level that
  is required today, with the software, parts and keys of today (DAT-017). `pact.ground.readiness`
  judges this for the guard of a release branch and before a card is sent. While the payload exceeds
  a limit of the carrier or facility, no new card is accepted or sent (HAR-016).
- **`uv run pact-bench CARD --key KEY` runs the hardware tests,** which are all functions in
  `tests/acceptance/hardware/`, and signs a result if all pass. Until there is a Jetson it uses a
  stand-in, takes test cards and signs for the level `sil`, which never counts for flight. On real
  parts, it first asks for the serial number or revision of each in `hardware/payload.toml`.
- **Going back to an earlier card** needs no new test if it passed with the same software. The book
  has to go back too, or the next card would bring the bad values back.
- **The code that uses a setting takes it as an argument,** in the records of
  `common.contracts.configuration`. Tests build records of their own, so that
  tuning a value does not break a calculation by hand; a few tests read the real books.
- **The fixed book explains what no card may change** (DAT-011): `config/books/fixed_values.json`
  holds the limits that protect hardware or people, and facts about how the payload is built.
  `tools/fix.py` makes `pact.common.fixed_values` from it, which is part of the software. The payload
  never reads the book. An open value gives no constant, and no flight card is accepted before every
  one is settled. Numbers of a protocol stay beside the code that speaks it.
- **A name says bound, subject and quantity:** `max_gimbal_stow_rate`.
  - Bounds are `min_` and `max_`, never `longest_` or `smallest_`. `_timeout` and `_threshold` are
    bounds already.
  - In a settings book, the group may be the subject: `tracking.max_rewind_rate`. A fixed value always
    names its subject, because its constant stands alone.
  - The last word says what kind of number it is: `_angle`, `_rate`, `_duration`, `_interval`,
    `_delay`, `_timeout`, `_age`, `_tolerance`, `_margin`, `_share` (from 0 to 1), `_factor`,
    `_threshold`, `_weight`, `_noise`, `_uncertainty` or `_code`.
  - Units belong to the type. Only whole numbers carry one: `_bytes` and `_pixels`.
  - `lqr_` marks the weights of the controller (TRK-009), which are no bounds.
- **A setting names its decision,** never the other way round.

## Python version

Everything runs on Python 3.12, the version that the payload uses. Local environments and CI
therefore test the code as it flies.
