"""A record of the hardware must be complete, and nothing may contradict it unnoticed."""

from pathlib import Path

import pytest

from codecheck import hardware

CODE = 'TURN = 129_600\nRATE: int = 5\nNAME = "x"\nSUM = 1 + 1\n\n\ndef act() -> None: ...\n'
DECISIONS = '[HAR-001]\nstatus = "settled"\n[HAR-002]\nstatus = "open"\n'
CARRIER = """
[volume]
what = "Room for us"
status = "settled"
source = "document: guide, 2.1"
date = 2026-12-28

[volume.width]
value = 200
unit = "mm"

[volume.voltage]
min = 5
max = 32
unit = "V"

[volume.share]
status = "open"
question = "How much is ours?"
"""
FACILITY = """
[volume]
what = "Facility clearance"
status = "settled"
source = "document: guide, 2.2"
date = 2026-12-28

[volume.width]
value = 180
unit = "mm"
"""
PART = """
[stage]
what = "Turns the cameras"
status = "settled"
source = "datasheet: maker, V4.0"
date = 2026-12-28
{part}

[stage.fact]
{fact}
"""
LONG = "\n" + "\n".join(["x" * 49] * 5)
GOOD = 'value = 150\nunit = "mm"\n'


def build(root: Path, payload: str, carrier: str = CARRIER, facility: str = FACILITY) -> Path:
    for name, text in {
        "hardware/payload.toml": payload,
        "hardware/carrier.toml": carrier,
        "hardware/facility.toml": facility,
        "docs/decisions/hardware.toml": DECISIONS,
        "docs/report.md": "",
        "packages/flight/src/pact/flight/drive.py": CODE,
    }.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def messages(root: Path, fact: str = GOOD, part: str = "") -> list[str]:
    found = hardware.check(build(root, PART.format(part=part, fact=fact)))
    return [f"{one.rule} {one.message}" for one in found]


@pytest.mark.parametrize(
    "fact",
    [
        GOOD,
        'value = "Ethernet"\nunit = "none"\n',
        'value = true\nunit = "none"\n',
        'min = -40\nmax = 71.5\nunit = "degC"\n',
        'status = "open"\nquestion = "How much?"\n',
        'withheld = true\nreason = "Ask the owner."\n',
        GOOD + 'status = "provisional"\nrevisit = "It is measured."\n',
        GOOD + 'source = "measured: docs/report.md#table 2"\nreason = "HAR-001 needs it."\n',
        GOOD + 'source = "document: https://example.org/a/b"\nrated = 140\n',
        GOOD + 'other = [{ value = 9, source = "owner: earlier", why = "Too low" }]\n',
        'value = 129600\nunit = "count"\ncode = ["pact.flight.drive.TURN"]\n',
        'value = 5\nunit = "count"\ncode = ["pact.flight.drive.RATE"]\n',
        GOOD + 'within = "hardware/carrier.toml#volume.width"\n',
        'value = 200\nunit = "mm"\nwithin = "hardware/carrier.toml#volume.width"\n',
        'value = 180\nunit = "mm"\nwithin = "hardware/facility.toml#volume.width"\n',
        'min = 5\nmax = 28\nunit = "V"\nwithin = "hardware/carrier.toml#volume.voltage"\n',
        (
            'value = 201\nunit = "mm"\n'
            'within = "hardware/carrier.toml#volume.width"\nconflict = "HAR-002"\n'
        ),
        (
            'value = 185\nunit = "mm"\n'
            'within = "hardware/facility.toml#volume.width"\nconflict = "HAR-002"\n'
        ),
    ],
)
def test_what_a_fact_may_say(tmp_path: Path, fact: str) -> None:
    assert messages(tmp_path, fact) == []


@pytest.mark.parametrize(
    ("fact", "said"),
    [
        (GOOD + 'note = "x"\n', "SHAPE stage.fact: `note` is not a field of a fact"),
        (GOOD + "on_hand = 1\n", "SHAPE stage.fact: `on_hand` is not a field of a fact"),
        (GOOD + 'status = "sure"\n', "SHAPE stage.fact: `status` has to be one of open,"),
        (GOOD + 'status = "provisional"\n', "SHAPE stage.fact: what is provisional needs"),
        (GOOD + 'question = "Why?"\n', "SHAPE stage.fact: what is open needs a `question`"),
        ('status = "open"\n', "SHAPE stage.fact: what is open needs a `question`"),
        (GOOD + 'source = "assumed"\n', "SHAPE stage.fact: a guess cannot be settled"),
        (GOOD + 'reason = " "\n', "SHAPE stage.fact: `reason` has to be text"),
        (GOOD + 'code = "a"\n', "SHAPE stage.fact: `code` has to be a list of names"),
        (GOOD + 'date = "2026-12-28"\n', "SHAPE stage.fact: write `date` as 2026-12-31"),
        ("withheld = true\n", "SHAPE stage.fact: what is withheld needs a `reason`"),
        (GOOD + "withheld = false\nreason = 'x'\n", "SHAPE stage.fact: `withheld` can only be"),
        (GOOD + f'reason = """{LONG}"""\n', "LONG stage.fact: `reason` has 249 characters"),
        (
            GOOD + f'other = [{{ value = 1, source = "owner: x", why = """{LONG}""" }}]\n',
            "LONG stage.fact: `why` has 249 characters; 140 are allowed",
        ),
        ('withheld = true\nreason = "x"\nvalue = 3\n', "VALUE stage.fact: what is withheld has no"),
        ('unit = "mm"\n', "VALUE stage.fact: a fact has either `value`, or `min` and `max`"),
        (GOOD + "min = 1\n", "VALUE stage.fact: a fact has either `value`, or `min` and `max`"),
        ('min = 1\nunit = "mm"\n', "VALUE stage.fact: a fact has either `value`, or"),
        ('min = 3\nmax = 1\nunit = "mm"\n', "VALUE stage.fact: `min` is above `max`"),
        ('min = "a"\nmax = 1\nunit = "mm"\n', "VALUE stage.fact: `min` has to be a number"),
        ('value = nan\nunit = "mm"\n', "VALUE stage.fact: `value` has to be a finite number"),
        ("value = 1\n", "VALUE stage.fact: `unit` has to be one of"),
        ('value = 1\nunit = "inch"\n', "VALUE stage.fact: `unit` has to be one of"),
        ('value = "x"\nunit = "mm"\n', "VALUE stage.fact: only a number has a unit"),
        ('value = true\nunit = "mm"\n', "VALUE stage.fact: only a number has a unit"),
        (GOOD + "other = [{ value = 1 }]\n", "VALUE stage.fact: `other` holds at most 3 entries"),
        (GOOD + "other = 3\n", "VALUE stage.fact: `other` holds at most 3 entries"),
        (GOOD + 'source = "the maker"\n', "SOURCE stage.fact: `source` has to start with one of"),
        (GOOD + 'source = "owner:"\n', "SOURCE stage.fact: `source` has to say where to find it"),
        (GOOD + 'source = "measured: docs/no.md"\n', "SOURCE stage.fact: there is no file `docs/"),
        (GOOD + 'reason = "See HAR-009."\n', "SOURCE stage.fact: there is no decision HAR-009"),
        (GOOD + 'code = ["pact.flight.drive.TURN"]\n', "CODE stage.fact: `pact.flight.drive.TURN`"),
        (GOOD + 'code = ["pact.flight.drive.NAME"]\n', "CODE stage.fact: `pact.flight.drive.NAME`"),
        (GOOD + 'code = ["pact.flight.drive.SUM"]\n', "CODE stage.fact: `pact.flight.drive.SUM`"),
        (GOOD + 'code = ["pact.flight.drive.act"]\n', "CODE stage.fact: `pact.flight.drive.act`"),
        (GOOD + 'code = ["pact.flight.x.A"]\n', "CODE stage.fact: `pact.flight.x.A` is no plain"),
        (GOOD + 'conflict = "HAR-002"\n', "LIMIT stage.fact: `conflict` needs the limit"),
        (
            GOOD + 'within = "volume.width"\n',
            "LIMIT stage.fact: `within` has to name a fact of hardware/carrier.toml or",
        ),
        (
            GOOD + 'within = "hardware/carrier.toml#volume"\n',
            "LIMIT stage.fact: `within` has to name a fact of hardware/carrier.toml or",
        ),
        (
            GOOD + 'within = "hardware/carrier.toml#volume.x"\n',
            "LIMIT stage.fact: `within` has to name a fact of hardware/carrier.toml or",
        ),
        (
            GOOD + 'within = "hardware/payload.toml#stage.fact"\n',
            "LIMIT stage.fact: `within` has to name a fact of hardware/carrier.toml or",
        ),
        (
            GOOD + 'within = "hardware/carrier.toml#volume.share"\n',
            "LIMIT stage.fact: `within` cannot use `hardware/carrier.toml#volume.share`",
        ),
        (
            GOOD + 'within = "hardware/carrier.toml#volume.voltage"\n',
            "LIMIT stage.fact: `within` cannot use `hardware/carrier.toml#volume.voltage`",
        ),
        (
            GOOD + 'within = "hardware/carrier.toml#volume.width"\nconflict = "HAR-002"\n',
            "LIMIT stage.fact: this keeps to `hardware/carrier.toml#volume.width`, so remove",
        ),
    ],
)
def test_what_a_fact_may_not_say(tmp_path: Path, fact: str, said: str) -> None:
    found = messages(tmp_path, fact)
    assert len(found) == 1
    assert found[0].startswith(said)


@pytest.mark.parametrize(
    ("fact", "said"),
    [
        (
            'value = 200.1\nunit = "mm"\nwithin = "hardware/carrier.toml#volume.width"\n',
            "this exceeds `hardware/carrier.toml#volume.width`;",
        ),
        (
            'value = 181\nunit = "mm"\nwithin = "hardware/facility.toml#volume.width"\n',
            "this exceeds `hardware/facility.toml#volume.width`;",
        ),
        (
            'min = 4\nmax = 28\nunit = "V"\nwithin = "hardware/carrier.toml#volume.voltage"\n',
            "this exceeds",
        ),
        (
            'min = 6\nmax = 33\nunit = "V"\nwithin = "hardware/carrier.toml#volume.voltage"\n',
            "this exceeds",
        ),
        (
            (
                'value = 201\nunit = "mm"\n'
                'within = "hardware/carrier.toml#volume.width"\nconflict = "HAR-001"\n'
            ),
            "HAR-001 is not open, so this has to keep to `hardware/carrier.toml#volume.width`",
        ),
    ],
)
def test_a_limit_is_exceeded_only_with_an_open_decision(
    tmp_path: Path, fact: str, said: str
) -> None:
    found = messages(tmp_path, fact)
    assert len(found) == 1
    assert found[0].startswith(f"LIMIT stage.fact: {said}")
    assert "of carrier.toml" not in found[0]


def test_limits_and_conflicts_belong_only_in_payload(tmp_path: Path) -> None:
    bad_carrier = CARRIER + '\n[volume.extra]\nvalue = 1\nunit = "mm"\nconflict = "HAR-002"\n'
    bad_facility = (
        FACILITY
        + '\n[volume.extra]\nvalue = 1\nunit = "mm"\n'
        + 'within = "hardware/carrier.toml#volume.width"\n'
    )
    root = build(tmp_path, PART.format(part="", fact=GOOD), bad_carrier, bad_facility)
    found = [(one.path, one.rule, one.message) for one in hardware.check(root)]
    assert found == [
        (
            "hardware/carrier.toml",
            "LIMIT",
            "volume.extra: `within` and `conflict` belong only in hardware/payload.toml",
        ),
        (
            "hardware/facility.toml",
            "LIMIT",
            "volume.extra: `within` and `conflict` belong only in hardware/payload.toml",
        ),
    ]


def test_malformed_limit_and_conflict_report_findings_without_crashing(tmp_path: Path) -> None:
    bad_min = CARRIER + '\n[volume.bad_min]\nmin = "a"\nmax = 10\nunit = "V"\n'
    bad_order = FACILITY + '\n[volume.bad_order]\nmin = 10\nmax = 5\nunit = "V"\n'
    payload = (
        PART.format(
            part="",
            fact='value = 5\nunit = "V"\nwithin = "hardware/carrier.toml#volume.bad_min"\n',
        )
        + '\n[stage.other]\nvalue = 5\nunit = "V"\n'
        + 'within = "hardware/facility.toml#volume.bad_order"\n'
        + '\n[stage.bad_conflict]\nvalue = 201\nunit = "mm"\n'
        + 'within = "hardware/carrier.toml#volume.width"\nconflict = ["HAR-002"]\n'
    )
    root = build(tmp_path, payload, bad_min, bad_order)
    found = [f"{one.path} {one.rule} {one.message}" for one in hardware.check(root)]
    assert (
        "hardware/payload.toml LIMIT stage.fact: `within` cannot use "
        "`hardware/carrier.toml#volume.bad_min`: only numbers can be compared"
    ) in found
    assert (
        "hardware/payload.toml LIMIT stage.other: `within` cannot use "
        "`hardware/facility.toml#volume.bad_order`: the limit has `min` above `max`"
    ) in found
    assert "hardware/payload.toml SHAPE stage.bad_conflict: `conflict` has to be text" in found
    assert any("LIMIT stage.bad_conflict:" in line and "is not open" in line for line in found)


@pytest.mark.parametrize(
    ("part", "said"),
    [
        ('model = "A"\nserial = "7"\nrevision = "B"\non_hand = 1\nin_tests = ["hil", "pil"]\n', ""),
        ('serial = ["7", "8"]\non_hand = 2\nretired = ["A-1"]\n', ""),
        ("on_hand = -1\n", "`on_hand` has to be how many we have"),
        ("on_hand = true\n", "`on_hand` has to be how many we have"),
        ('in_tests = ["sil"]\n', "`in_tests` lists only hil and pil"),
        ("serial = 7\n", "`serial` has to be text, or a list if we have several"),
        ('serial = ""\n', "`serial` has to be text, or a list if we have several"),
        ('unit = "mm"\n', "`unit` is not a field of a part"),
    ],
)
def test_what_a_part_says_about_itself(tmp_path: Path, part: str, said: str) -> None:
    assert messages(tmp_path, part=part) == ([f"SHAPE stage: {said}"] if said else [])


def test_a_part_needs_the_fields_that_its_facts_take_from_it(tmp_path: Path) -> None:
    found = hardware.check(build(tmp_path, f"[stage]\nwhat = 'x'\n[stage.Fact]\n{GOOD}"))
    assert [one.message for one in found] == [
        "stage: `status` has to be one of open, provisional, settled",
        "stage: a part needs `date`",
        "stage: a part needs `source`",
        "stage: a part needs `status`",
        "stage.Fact: `status` has to be one of open, provisional, settled",
        "stage.Fact: write the name in lower case, with underscores",
    ]


def test_a_fact_is_as_uncertain_as_its_part(tmp_path: Path) -> None:
    text = PART.replace('"settled"', '"provisional"\nrevisit = "Later."')
    found = hardware.check(build(tmp_path, text.format(part="", fact=GOOD)))
    assert [one.message for one in found] == ["stage.fact: what is provisional needs `revisit`"]


def test_a_finding_names_the_line_of_its_fact(tmp_path: Path) -> None:
    text = PART.format(part="", fact="value = 1\n")
    found = hardware.check(build(tmp_path, text))
    assert [text.splitlines()[one.line - 1] for one in found] == ["[stage.fact]"]


@pytest.mark.parametrize("text", ["[", "a = 1\n", "[a]\n[a]\n"])
def test_a_file_that_misleads_is_refused(tmp_path: Path, text: str) -> None:
    found = hardware.check(build(tmp_path, text))
    assert [(one.rule, one.path) for one in found] == [("READ", hardware.PAYLOAD)]


def test_a_long_line_and_another_file_are_reported(tmp_path: Path) -> None:
    root = build(tmp_path, PART.format(part="", fact=GOOD + "#" + " " * 99 + "x"))
    (root / "hardware/notes.md").touch()
    found = hardware.check(root)
    assert [(one.path, one.rule) for one in found] == [
        ("hardware/notes.md", "READ"),
        ("hardware/payload.toml", "READ"),
    ]
    expected = (
        "only hardware/payload.toml, hardware/carrier.toml and hardware/facility.toml belong here"
    )
    assert found[0].message == expected


@pytest.mark.parametrize(
    ("path", "text", "lines"),
    [
        ("docs/design.md", "The\nXRT-60-109 turns.", [2]),
        ("docs/design.md", "an xrt-60-109-HV", [1]),
        ("docs/design.md", "XRT-60-1090 and MY-XRT-60-109", []),
        ("docs/decisions/data.toml", "# XRT-60-109", []),
        ("specs/a.md", "XRT-60-109", []),
    ],
)
def test_a_retired_model_is_used_nowhere(
    tmp_path: Path, path: str, text: str, lines: list[int]
) -> None:
    root = build(tmp_path, PART.format(part='retired = ["XRT-60-109"]', fact=GOOD))
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text(text, encoding="utf-8")
    found = hardware.check(root)
    assert [(one.path, one.line, one.rule) for one in found] == [
        (path, line, "RETIRED") for line in lines
    ]


def test_the_exit_code_tells_a_missing_record_from_problems(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert hardware.main([str(tmp_path)]) == 2
    wide = (
        'value = 201\nunit = "mm"\n'
        'within = "hardware/carrier.toml#volume.width"\nconflict = "HAR-002"\n'
    )
    root = build(tmp_path, PART.format(part="", fact=wide))
    assert hardware.main([str(root)]) == 0
    said = "note: stage.fact exceeds hardware/carrier.toml#volume.width: HAR-002\n"
    assert capsys.readouterr().out.endswith(said)
    assert messages(root, "value = 1\n") != []
    assert hardware.main([str(root)]) == 1
    (root / hardware.FACILITY).unlink()
    assert hardware.main([str(root)]) == 2
    (root / hardware.FACILITY).write_text("", encoding="utf-8")
    (root / hardware.CARRIER).unlink()
    assert hardware.main([str(root)]) == 2
