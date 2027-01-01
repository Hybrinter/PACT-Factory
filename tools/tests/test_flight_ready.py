"""Only a card with evidence may reach a release branch, and no label can change that."""

import hashlib
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

from codecheck import flight_ready
from pact.common.contracts.configuration import read_flight_settings
from pact.common.settings_file import CardPurpose, make_card, read_card
from pact.common.software import LIBRARIES
from pact.ground.evidence import (
    PARTS,
    PURPOSE,
    SIGNER,
    HardwareResult,
    Level,
    bench_digest,
    parts_digest,
    real_parts,
    write_result,
)
from pact.ground.readiness import (
    FIXED_BOOK,
    FIXED_VALUES,
    RULES,
    SIGNERS,
    card_path,
    read_rules,
)
from pact.ground.software import expected_software

ROOT = Path(__file__).resolve().parents[2]
BRANCH = "release/1.0"
SOURCE = "packages/common/src/pact/common/a.py"
TEST = "tests/acceptance/hardware/test_a.py"
NOTE = "docs/note.md"
LOG = "config/cards/log.toml"

type Files = dict[str, bytes]
type Edit = Callable[[Files], object]


def settled(entry: dict[str, object]) -> dict[str, object]:
    """Pretend that every setting is settled."""
    if "status" in entry:
        value = entry["bench_value"] if entry["value"] is None else entry["value"]
        entry |= {"status": "settled", "value": value}
    return entry


def provisional(entry: dict[str, object]) -> dict[str, object]:
    """Pretend that no setting is settled."""
    return entry | {"status": "provisional"} if "status" in entry else entry


BOOK = json.dumps(json.loads((ROOT / flight_ready.BOOK).read_bytes(), object_hook=settled)).encode()
OPEN = json.dumps(json.loads(BOOK, object_hook=provisional)).encode()
CARD = make_card(BOOK, read_flight_settings, CardPurpose.FLIGHT)
DIGEST = hashlib.sha256(CARD).hexdigest()
PATH = card_path(DIGEST)
RESULT = "RESULT"  # stands for the path of the result
OTHER = "0" * 64
STAGE = b'[stage]\nmodel = "A"\nserial = "7"\nin_tests = ["hil"]\n'
TOO_WIDE = STAGE + b'[stage.width]\nvalue = 9\nconflict = "HAR-017"\n'


def fixed(status: str) -> bytes:
    return json.dumps({"gimbal": {"rate": {"value": 1, "status": status}}}).encode()


def rules(software: str = "") -> bytes:
    return f'required_level = "hil"\nsoftware_in_orbit = "{software}"\n'.encode()


@pytest.fixture(scope="module")
def own_key(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("key") / "key"
    command = ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(path)]
    subprocess.run(command, check=True)
    return path


@pytest.fixture(scope="module")
def before(own_key: Path) -> Files:
    """A release branch without cards."""
    locked = [f'[[package]]\nname = "{name}"\nversion = "2"\n' for name in LIBRARIES]
    return {
        flight_ready.BOOK: OPEN,
        SOURCE: b"",
        "uv.lock": "".join(locked).encode(),
        TEST: b"def test_a(): ...\n",
        PARTS: STAGE,
        FIXED_BOOK: fixed("settled"),
        FIXED_VALUES: b'[gimbal]\nrate = "Seconds"\n',
        RULES: rules(),
        SIGNERS: f"{SIGNER} {own_key.with_suffix('.pub').read_text()}".encode(),
    }


@pytest.fixture(scope="module")
def evidence(own_key: Path, before: Files) -> Files:
    """A result of the card with its signature."""
    wanted = read_card(CARD, read_flight_settings, allow_test=False)
    result = HardwareResult(
        level=Level.HIL,
        date="2027-05-01",
        commit="2" * 40,
        card=DIGEST,
        software=expected_software(before),
        system="Linux",
        model=wanted.model.sha256,
        calibration=wanted.calibration.sha256,
        parts=parts_digest(real_parts(before, Level.HIL)),
        bench=bench_digest(before),
        report="f" * 64,
        tests={f"{TEST}::test_a": True},
    )
    data = write_result(result)
    command = ["ssh-keygen", "-Y", "sign", "-f", str(own_key), "-n", PURPOSE]
    signature = subprocess.run(command, input=data, check=True, capture_output=True).stdout
    path = f"config/cards/{DIGEST[:8]}-{hashlib.sha256(data).hexdigest()[:8]}.json"
    return {path: data, f"{path}.sig": signature}


@pytest.fixture(scope="module")
def after(before: Files, evidence: Files) -> Files:
    """The same branch with the card and all it needs."""
    return before | {flight_ready.BOOK: BOOK, PATH: CARD} | evidence


def entry(kind: str, card: str = DIGEST, more: str = 'why = "it shook"') -> bytes:
    day = "since" if kind == "used" else "date"
    more = f'commit = "{"3" * 40}"' if kind == "used" else more
    return f'[[{kind}]]\ncard = "{card}"\n{day} = 2027-06-01\n{more}\n'.encode()


def test_a_card_with_its_evidence_may_come(before: Files, after: Files) -> None:
    assert flight_ready.refusals(BRANCH, before, before, after) == []


def test_ordinary_work_on_a_release_branch_passes(before: Files, after: Files) -> None:
    for files in (before, after):
        changed = files | {SOURCE: b"a = 1\n", TEST: b"def test_b(): ...\n"}
        assert flight_ready.refusals(BRANCH, files, files, changed) == []


@pytest.mark.parametrize("target", ["main", "agent/release/1.0"])
def test_elsewhere_there_are_no_cards(target: str, before: Files, after: Files) -> None:
    assert flight_ready.refusals(target, before, before, before | {NOTE: b""}) == []
    (said,) = flight_ready.refusals(target, before, before, after)
    assert "only on release branches" in said


def drop(name: str, suffix: str = "") -> Edit:
    return lambda files: files.pop(found(files) + suffix if name == RESULT else name)


def put(name: str, data: bytes, suffix: str = "") -> Edit:
    return lambda files: files.update({(found(files) if name == RESULT else name) + suffix: data})


def found(files: Files) -> str:
    return next(path for path in files if flight_ready.RESULT.fullmatch(path))


@pytest.mark.parametrize(
    ("edit", "said"),
    [
        (put(SIGNERS, b"mine"), f"may change only that and {flight_ready.BOOK}, not {SIGNERS}"),
        (put(FIXED_BOOK, b"{}"), f"not {FIXED_BOOK}"),
        (put("config/books/ground_settings.json", b""), "not config/books/ground_settings.json"),
        (put(NOTE, b""), f"not {NOTE}"),
        (put(flight_ready.BOOK, OPEN), "gives no flight card: not settled: "),
        (put(flight_ready.BOOK, b"{"), "gives no flight card: Expecting"),
        (put(flight_ready.BOOK, b'{"a": 1}'), "gives no flight card: argument"),
        (
            put(flight_ready.BOOK, BOOK.replace(b"0.5", b"0.25")),
            "is not what config/books/flight_settings.json",
        ),
        (put(PATH, CARD + b"\n"), "is not what config/books/flight_settings.json gives"),
        (drop(RESULT, ".sig"), "no key that is accepted today has signed it"),
        (put(RESULT, b"", ".sig"), "json: no key that is accepted today has signed it"),
        (put(RESULT, b"{}"), "not a hardware result"),
        (drop(RESULT), "its result is missing"),
        (put("config/cards/notes.md", b""), r"notes\.md: this is neither a card"),
        (put("config/cards/a.sig", b""), r"a\.sig: this is neither a card"),
        (drop(PATH), "its card is not in config/cards/"),
        (put(LOG, b"["), "cannot be read"),
        (put(LOG, entry("withdrawn")), "is withdrawn, but was no card before"),
        (put(LOG, entry("used", OTHER)), "00000000 was used, but is not in config/cards/"),
    ],
)
def test_a_card_that_is_not_ready_is_refused(
    edit: Edit, said: str, before: Files, after: Files
) -> None:
    head = dict(after)
    edit(head)
    refused = "\n".join(flight_ready.refusals(BRANCH, before, before, head))
    with pytest.raises(ValueError, match=said):
        raise ValueError(refused)


@pytest.mark.parametrize(
    ("edit", "said"),
    [
        (put(PATH, b"{}"), "is ever changed or removed"),
        (drop(PATH), "no card and no result"),
        (put(RESULT, b"{}"), "no result is ever changed"),
        (drop(RESULT, ".sig"), ".sig: no card and no result"),
        (put(LOG, entry("used")), "a withdrawal is final"),
        (put(LOG, entry("withdrawn", more='why = "never mind"')), "so its entry stays"),
        (drop(LOG), f"{LOG}: a withdrawal"),
    ],
)
def test_what_is_there_stays(edit: Edit, said: str, after: Files) -> None:
    old = after | {LOG: entry("withdrawn")}
    head = dict(old)
    edit(head)
    (refused,) = flight_ready.refusals(BRANCH, old, old, head)
    assert said in refused


def test_a_card_in_the_log_was_there_before(after: Files) -> None:
    for kind in ("used", "withdrawn"):
        head = after | {LOG: entry(kind)}
        assert flight_ready.refusals(BRANCH, after, after, head) == []


def test_the_newest_version_of_the_branch_judges(before: Files, after: Files) -> None:
    for newer in ({SIGNERS: b""}, {SOURCE: b"a = 2\n"}, {TEST: b"def test_c(): ...\n"}):
        assert flight_ready.refusals(BRANCH, before | newer, before, after)
    gone = {path: data for path, data in before.items() if path != RULES}
    (said,) = flight_ready.refusals(BRANCH, gone, gone, {**gone, **after, RULES: rules()})
    assert f"not {RULES}" in said
    without = {path: data for path, data in after.items() if path != RULES}
    (said,) = flight_ready.refusals(BRANCH, gone, gone, without)
    assert f"there is no {RULES}" in said


def test_no_new_card_comes_while_the_payload_exceeds_a_limit(before: Files, after: Files) -> None:
    wide = {PARTS: TOO_WIDE}
    (said,) = flight_ready.refusals(BRANCH, before | wide, before | wide, after | wide)
    assert said == f"{PATH}: stage.width exceeds a limit of the carrier or facility (HAR-017)"
    old = after | wide
    assert flight_ready.refusals(BRANCH, old, old, old | {LOG: entry("used")}) == []


def test_software_in_orbit_stays(before: Files, after: Files) -> None:
    orbit = before | {RULES: rules(expected_software(before))}
    assert flight_ready.refusals(BRANCH, orbit, orbit, after | {RULES: orbit[RULES]}) == []
    assert flight_ready.refusals(BRANCH, orbit, orbit, orbit | {NOTE: b""}) == []
    (said,) = flight_ready.refusals(BRANCH, orbit, orbit, orbit | {SOURCE: b"a = 1\n"})
    assert "keeps its own" in said
    unlocked = orbit | {SOURCE: b"a = 1\n", RULES: rules()}
    assert flight_ready.refusals(BRANCH, orbit, orbit, unlocked) == [said]


def test_the_owner_accepts_a_withdrawal_but_not_the_next_use() -> None:
    old, use = entry("used").decode(), entry("used", OTHER).decode()
    gone = entry("withdrawn").decode()
    assert list(flight_ready.log_changes("", old)) == []
    assert list(flight_ready.log_changes(old, old + use)) == []
    assert list(flight_ready.log_changes(old, old + gone)) == [
        f"withdraws `{DIGEST}` for good: it shook"
    ]
    assert list(flight_ready.log_changes(old, use)) == [
        "an earlier entry about the use of a card changed"
    ]
    assert list(flight_ready.log_changes(gone, "")) == ["an earlier withdrawal changed"]
    (said,) = flight_ready.log_changes(old, "[")
    assert "cannot be read" in said


def test_the_rules_and_keys_of_this_repository_can_be_read() -> None:
    read_rules((ROOT / RULES).read_bytes())
    lines = (ROOT / SIGNERS).read_text(encoding="utf-8").splitlines()
    assert all(line.startswith(("#", f"{SIGNER} ssh-")) for line in lines)


def test_it_needs_no_package_of_ours_installed() -> None:
    code = "import sys; sys.path.append('tools'); from codecheck import flight_ready"
    command = [sys.executable, "-S", "-c", code]
    done = subprocess.run(command, cwd=ROOT, check=False, capture_output=True, text=True)
    assert done.stderr == ""
    assert done.returncode == 0


def test_no_new_card_comes_before_every_fixed_value_is_settled(before: Files, after: Files) -> None:
    provisional = {FIXED_BOOK: fixed("provisional")}
    (said,) = flight_ready.refusals(
        BRANCH, before | provisional, before | provisional, after | provisional
    )
    assert said == f"{PATH}: the fixed value gimbal.rate is provisional, not settled"
