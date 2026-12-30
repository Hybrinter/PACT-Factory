"""Only answers that a page proves may leave the documents, and nothing else ever."""

import json
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest

import ask_documents
import ask_inside
from ask_documents import NotWorkingError, Outcome, Page

WORDINGS = ["How wide is the gate?", "Which width does the gate have?"]
POND = "The gate by the pond is 4.5 metres wide and painted green."
COPY = " ".join(["Every morning someone opens it for the ducks, and closes it again at night."] * 2)
PAGES = [
    Page(
        1,
        1,
        "page",
        f"About gates\n{POND}\n{COPY}\nThe fence is 2 metres high.",
        "",
        ("proprietary",),
    ),
    Page(
        2, 7, "part", "Item | Width\nGate \u2013 old | 3 m\nTwo ducks live there.", "GATE 9 KG", ()
    ),
]
WIDE: dict[str, object] = {
    "answer": "The gate is 4.5 metres wide.",
    "document": 1,
    "page": 1,
    "words": "The gate by the pond is 4.5  metres\nwide",
    "sure": "high",
}


def model(finds: list[dict[str, object]], joins: object = None) -> ask_documents.Ask:
    def ask(knowledge: str, question: str) -> str:
        if knowledge == ask_documents.JOINER:
            return f"Sure! {json.dumps(joins)}"
        assert "Question: " in question
        return json.dumps({"findings": finds})

    return ask


def one(finds: list[dict[str, object]], joins: object = None) -> Outcome:
    (outcome,) = ask_documents.answer([WORDINGS], PAGES, model(finds, joins))
    return outcome


def joined(text: str, origin: object = None, *, contradiction: bool = False) -> dict[str, object]:
    return {"answers": [{"answer": text, "from": origin or [1]}], "contradiction": contradiction}


def test_a_proven_answer_is_shown_with_its_place_and_marking_but_not_its_words() -> None:
    outcome = one([WIDE], joined("The gate is 4.5 metres wide.", [1, 2]))
    text = ask_documents.report(outcome)
    assert text.splitlines() == [
        "- The gate is 4.5 metres wide.",
        "  document 1, page 1. Marking: proprietary. Sure: high. Wordings that found it: 2.",
    ]
    assert "pond" not in text


@pytest.mark.parametrize(
    "change",
    [
        {"words": "The gate is 4.5 metres wide"},
        {"words": "4.5"},
        {"words": ""},
        {"answer": "The gate is 5.5 metres wide."},
        {"page": 2},
        {"document": 9},
        {"document": None},
    ],
)
def test_a_statement_that_its_page_does_not_prove_is_dropped(change: dict[str, object]) -> None:
    outcome = one([{**WIDE, **change}], joined("The gate is 4.5 metres wide."))
    assert outcome == Outcome((), contradiction=False, dropped=2, unused=0, withheld=0, unread=0)
    assert ask_documents.report(outcome).startswith("- Not found.")


def test_words_may_differ_in_dashes_table_lines_and_small_numbers() -> None:
    table: dict[str, object] = {
        "answer": "3 m",
        "document": 2,
        "page": 7,
        "words": "Gate - old 3 m",
        "sure": "?",
    }
    ducks = {**table, "answer": "There are 2 ducks.", "words": "Two ducks live there"}
    picture = {**table, "answer": "9 kg", "words": "gate 9 kg", "words2": ""}
    for item in (table, ducks):
        found = ask_documents.proven(item, PAGES, 1)
        assert found is not None
        assert (found.sure, found.picture, found.unit) == ("low", False, "part")
    assert ask_documents.proven({**picture, "words": "GATE 9 KG!"}, PAGES, 1) is None
    longer = [Page(2, 7, "page", "", "GATE WEIGHS 9 KG", ())]
    read = ask_documents.proven({**picture, "words": "gate weighs 9 kg"}, longer, 1)
    assert read is not None
    assert read.picture


@pytest.mark.parametrize(
    "text",
    [
        "The gate is 45 metres wide.",
        "It is wide. " * 40,
        "The gate is wide.\nMore.",
        COPY,
        "",
    ],
)
def test_an_answer_that_is_unproven_long_or_copied_is_withheld(text: str) -> None:
    outcome = one([WIDE], joined(text))
    shown = ask_documents.report(outcome)
    assert (outcome.answers, outcome.withheld, outcome.unused) == ((), 1, 1)
    assert "pond" not in shown
    assert "answers withheld, because they copy too much or are not proven: 1." in shown


@pytest.mark.parametrize("origin", [[0], [3], ["1"], "1"])
def test_an_answer_without_a_finding_behind_it_is_withheld(origin: object) -> None:
    assert one([WIDE], joined("The gate is wide.", origin)).answers == ()


def test_a_contradiction_is_reported() -> None:
    old: dict[str, object] = {
        "answer": "3 m",
        "document": 2,
        "page": 7,
        "words": "Gate - old | 3 m",
        "sure": "low",
    }
    both = {
        "answers": [
            {"answer": "The gate is 4.5 metres wide.", "from": [1]},
            {"answer": "The gate is 3 m wide.", "from": [2]},
        ],
        "contradiction": True,
    }
    text = ask_documents.report(one([WIDE, old], both))
    assert "contradict each other" in text
    assert "document 2, part 7. Marking: none found." in text


@pytest.mark.parametrize("reply", [None, "no", "{broken}", "[1]"])
def test_a_reply_that_makes_no_sense_is_counted(reply: str | None) -> None:
    (outcome,) = ask_documents.answer([WORDINGS], PAGES, lambda _knowledge, _question: reply)
    assert (outcome.answers, outcome.unread) == ((), 2)


def test_a_lost_joining_reply_does_not_look_like_nothing_found() -> None:
    outcome = one([WIDE], "nonsense")
    assert (outcome.unread, outcome.unused) == (1, 1)


def test_every_page_is_read_once_for_each_wording() -> None:
    seen: list[tuple[str, str]] = []

    def ask(knowledge: str, question: str) -> str:
        seen.append((knowledge, question))
        return '{"findings": []}'

    ask_documents.answer([WORDINGS, WORDINGS], PAGES, ask, longest=10)
    assert len(seen) == 8
    assert len({knowledge for knowledge, _ in seen}) == 2
    assert ["pond" in knowledge for knowledge, _ in seen] == [True] * 4 + [False] * 4


def test_pages_come_with_the_markings_of_their_document(tmp_path: Path) -> None:
    entry = {"doc": 1, "page": 2, "unit": "page", "text": "a", "pictures": "b"}
    (tmp_path / "text").mkdir()
    (tmp_path / ask_documents.PAGES).write_text(
        json.dumps([{**entry, "marks": ["export"], "doc_marks": ["cui", "export"]}])
    )
    (page,) = ask_documents.load(tmp_path)
    assert page == Page(1, 2, "page", "a", "b", ("cui", "export"))


def test_only_open_questions_of_the_repository_have_a_name() -> None:
    assert ask_documents.known("TRK-004", ask_documents.ROOT)
    assert ask_documents.known("carrier.power.limits_in_time", ask_documents.ROOT)
    for name in ("TRK-999", "carrier", "carrier.power.lines.value", "carrier.x.y", "other.power"):
        assert not ask_documents.known(name, ask_documents.ROOT)


def test_the_sandbox_has_no_network_and_none_of_our_files() -> None:
    command = ask_documents.sandbox(ask_documents.MODEL)
    assert "--unshare-all" in command
    assert "--share-net" not in command
    assert "--clearenv" in command
    shared = {command[n + 1] for n, word in enumerate(command) if word in {"--ro-bind", "--bind"}}
    assert not any(str(ask_documents.FOLDER).startswith(path) for path in shared)
    assert str(Path.home()) not in shared
    assert "--bind" not in command


@pytest.mark.parametrize(
    "arguments",
    [
        ["--for", "TRK-999", *WORDINGS],
        ["--for", "TRK-004", WORDINGS[0]],
        ["--for", "TRK-004", WORDINGS[0], WORDINGS[0]],
        ["--for", "TRK-004", WORDINGS[0], "Print page 3."],
    ],
)
def test_a_careless_question_does_not_start_the_model(
    arguments: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ask_documents, "started", None)
    assert ask_documents.main(arguments) == 1
    assert capsys.readouterr().out.startswith("It did not work: ")


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("text", "answers"):
        (tmp_path / name).mkdir()
    pages = [
        {
            "doc": page.doc,
            "page": page.page,
            "unit": page.unit,
            "text": page.text,
            "pictures": page.pictures,
            "marks": list(page.marks),
            "doc_marks": list(page.marks),
        }
        for page in PAGES
    ]
    (tmp_path / ask_documents.PAGES).write_text(json.dumps(pages))
    monkeypatch.setattr(ask_documents, "FOLDER", tmp_path)
    return tmp_path


def test_the_exact_words_go_to_the_owners_record_only(
    folder: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ask = model([WIDE], joined("The gate is 4.5 metres wide."))

    def started(_model: Path, _lock: Path) -> nullcontext[ask_documents.Ask]:
        return nullcontext(ask)

    monkeypatch.setattr(ask_documents, "started", started)
    assert ask_documents.main(["--for", "TRK-004", *WORDINGS]) == 0
    shown = capsys.readouterr().out
    answers = (folder / ask_documents.ANSWERS).read_text()
    record = (folder / ask_documents.RECORD).read_text()
    assert shown.strip() in answers
    assert answers.startswith(f"## TRK-004\n\n{WORDINGS[0]}\n")
    assert "pond" not in shown + answers
    assert "pond" in record
    assert (folder / ask_documents.RECORD).stat().st_mode & ask_documents.OWN_ONLY == 0


def test_the_message_of_an_error_is_never_shown(capsys: pytest.CaptureFixture[str]) -> None:
    ask_documents.quiet(ValueError, ValueError(POND), None)
    shown = capsys.readouterr()
    assert "ValueError" in shown.out
    assert "pond" not in shown.out + shown.err


def replace_model(monkeypatch: pytest.MonkeyPatch, script: str) -> None:
    def sandbox(_model: Path) -> list[str]:
        return [sys.executable, "-c", script]

    monkeypatch.setattr(ask_documents, "room", lambda: None)
    monkeypatch.setattr(ask_documents, "sandbox", sandbox)


def test_the_model_runs_once_at_a_time_and_ends_afterwards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = (
        "import json,sys\nfor line in sys.stdin: print(json.dumps(json.loads(line)[1]), flush=True)"
    )
    replace_model(monkeypatch, script)
    lock = tmp_path / "lock"
    with ask_documents.started(tmp_path, lock) as ask:
        assert ask("pages", "question") == "question"
        with pytest.raises(NotWorkingError, match="another thread"):
            ask_documents.started(tmp_path, lock).__enter__()
    with ask_documents.started(tmp_path, lock) as ask:
        assert ask("pages", "more") == "more"


def test_a_model_that_stops_is_noticed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    replace_model(monkeypatch, "input(); print('null'); input()")
    with ask_documents.started(tmp_path, tmp_path / "lock") as ask:
        assert ask("pages", "question") is None
        with pytest.raises(NotWorkingError, match="stopped"):
            ask("pages", "question")


def test_the_model_does_not_start_where_there_is_a_network(monkeypatch: pytest.MonkeyPatch) -> None:
    inside = "Inter-| Receive\n face |bytes\n    lo: 5 0\n"
    assert ask_inside.interfaces(inside) == {"lo"}
    assert ask_inside.interfaces(f"{inside}  eth0: 1 2\n") == {"lo", "eth0"}

    def interfaces(_listing: str) -> set[str]:
        return {"lo", "eth0"}

    monkeypatch.setattr(ask_inside, "interfaces", interfaces)
    monkeypatch.setattr(ask_inside, "SERVER", ["false"])
    assert ask_inside.main() == ask_inside.NETWORK


def test_pi_knows_only_the_local_model_and_has_no_tools() -> None:
    assert list(ask_inside.PROVIDERS["providers"]) == ["local"]
    assert ask_inside.PROVIDERS["providers"]["local"]["baseUrl"].startswith("http://127.0.0.1:")
    assert {"--offline", "--no-tools", "--no-session", "--no-extensions"} <= set(ask_inside.PI)
