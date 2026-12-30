"""Ask the controlled documents a question through the local model, and print only the answer.

    uv run tools/ask_documents.py --for TRK-004 "QUESTION?" "THE SAME IN OTHER WORDS?"

No cloud model may read the documents, but the owner lets one read answers. So this prints nothing
else: no page, no quotation, no name of a file and no message of an error, which could hold any of
them. docs/documents.md explains the rules and how the documents and the model were set up.

`--for` names the open question that needs the answer: a decision, or an entry of the hardware
record such as `carrier.attitude.remaining`.

The model reads every page, once for each wording. It has to copy the words that prove an answer. An
answer counts only if these words stand on the page that it names and hold every number in it. What
fails this is counted, but never shown. The record with the exact words is for the owner only.

The exit code is 0 when the model read every page, whether it found an answer or not, and 1 when
something did not work.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import tomllib
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from types import TracebackType

ROOT = Path(__file__).resolve().parent.parent
FOLDER = Path("/home/agents/private/pact")
MODEL = Path("/home/agents/.local/share/local-model")
INSIDE = Path(__file__).resolve().parent / "ask_inside.py"
PAGES = "text/pages.json"
RECORD = "answers/record.jsonl"
ANSWERS = "answers/answers.md"
OWN_ONLY = 0o077
LONGEST_PIECE = 60_000  # characters that the model reads at once; 90_000 lost nothing in a test
LONGEST_ANSWER = 400
LONGEST_COPY = 25  # words in a row; one plain fact often has more than ten
SHORTEST_PROOF = 10  # characters
FEWEST_WORDINGS = 2
HOME = "/run/ask"  # a folder in memory, which only the sandbox has and which ends with it
MOST_ANSWERS = 4
MOST_MEMORY = "4G"
FREE_MEMORY = 3_500_000  # kB
FREE_GRAPHICS = 6500  # MiB
SURE = ("low", "medium", "high")
WORDED = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
DASHES = {**dict.fromkeys((0x2010, 0x2011, 0x2013, 0x2014, 0x2212), "-"), 0x2019: "'"}
QUOTES = dict.fromkeys((0x201C, 0x201D), '"')

READ = """\
You find facts in documents. You reply with JSON and nothing else.

These pages come from documents about a carrier on the space station, where our experiment is
mounted. "Our", "we" and "the payload" in a question mean that experiment.

{pages}"""

FIND = """\
Question: {question}

Find every statement on the pages that answers the question, or a part of it. Do not guess, and do
not use what you know from elsewhere. Statements about something else do not count, even if they are
similar: a limit for power does not answer a question about heat. If two statements contradict each
other, give both. Often no page answers the question: then `findings` is empty.

Reply with JSON only:
{{"findings": [{{"answer": "one or two short sentences of your own, with number and unit",
"document": 1, "page": 1, "words": "the exact words on that page that prove it, copied unchanged",
"sure": "low, medium or high"}}]}}"""

JOIN = """\
Question: {question}

These statements were found:
{findings}

Drop each one that answers another question, even a similar one. Join those that say the same. Keep
those that contradict each other apart. Write at most {most} answers, the most direct one first,
each in one or two short sentences of your own, with number and unit. Leave out what the question
did not ask.

Reply with JSON only:
{{"answers": [{{"answer": "...", "from": [1]}}], "contradiction": false}}"""
JOINER = "You join statements about facts. You reply with JSON and nothing else."


class NotWorkingError(Exception):
    """Something failed. The message is safe to print."""


type Ask = Callable[[str, str], str | None]


@dataclass(frozen=True)
class Page:
    """One page of a document, or one part of a document without pages."""

    doc: int
    page: int
    unit: str
    text: str
    pictures: str
    marks: tuple[str, ...]


@dataclass(frozen=True)
class Finding:
    """One statement that the model found, with the words that prove it."""

    answer: str
    doc: int
    page: int
    unit: str
    words: str
    sure: str
    marks: tuple[str, ...]
    picture: bool
    wording: int


@dataclass(frozen=True)
class Answer:
    """One answer that may be shown, and the findings behind it."""

    text: str
    findings: tuple[Finding, ...]


@dataclass(frozen=True)
class Outcome:
    """Everything that came of one question."""

    answers: tuple[Answer, ...]
    contradiction: bool
    dropped: int  # statements that no page proves
    unused: int  # statements that a page proves, but that no answer uses
    withheld: int  # answers that must not be shown
    unread: int  # replies that make no sense


NOTHING = Outcome((), contradiction=False, dropped=0, unused=0, withheld=0, unread=0)


def flat(text: str) -> str:
    """Write a text so that line breaks, dashes and quotation marks no longer matter."""
    return " ".join(text.translate(DASHES | QUOTES).replace("|", " ").casefold().split())


def numbers(text: str) -> set[float]:
    """Find every number in a text, also the small ones written as words."""
    written = {float(WORDED.index(word)) for word in flat(text).split() if word in WORDED}
    digits = re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", text)
    return written | {float(number.replace(",", "")) for number in digits}


def load(folder: Path) -> list[Page]:
    """Read the pages, with the markings of each page and of its document."""
    entries = json.loads((folder / PAGES).read_text(encoding="utf-8"))
    return [
        Page(
            entry["doc"],
            entry["page"],
            entry["unit"],
            entry["text"],
            entry["pictures"],
            tuple(sorted({*entry["marks"], *entry["doc_marks"]})),
        )
        for entry in entries
    ]


def show(page: Page) -> str:
    """Write one page for the model."""
    pictures = f"\n[Text in pictures on this page]\n{page.pictures}" if page.pictures else ""
    return f"=== Document {page.doc}, page {page.page} ===\n{page.text}{pictures}"


def pieces(pages: list[Page], longest: int) -> list[str]:
    """Divide the pages into pieces that the model can read at once, without cutting a page."""
    found = [""]
    for page in pages:
        text = show(page)
        if found[-1] and len(found[-1]) + len(text) > longest:
            found.append("")
        found[-1] += text + "\n\n"
    return found


def parsed(reply: str | None) -> dict[str, object] | None:
    """Read the JSON object in a reply, or return nothing if there is none."""
    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    try:
        value = json.loads(match[0]) if match else None
    except json.JSONDecodeError:
        return None
    return cast("dict[str, object]", value) if isinstance(value, dict) else None


def items(value: object) -> list[dict[str, object]]:
    """Keep the JSON objects of a list."""
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def proven(item: dict[str, object], pages: list[Page], wording: int) -> Finding | None:
    """Check a statement against its page; return nothing if the page does not prove it."""
    answer, words = str(item.get("answer", "")), str(item.get("words", ""))
    needle = flat(words)
    for page in pages:
        if (page.doc, page.page) != (item.get("document"), item.get("page")):
            continue
        written = needle in flat(page.text)
        if len(needle) < SHORTEST_PROOF or not (written or needle in flat(page.pictures)):
            return None
        if not numbers(answer) <= numbers(words):
            return None
        sure = str(item.get("sure"))
        sure = sure if sure in SURE else SURE[0]
        place = (page.doc, page.page, page.unit)
        return Finding(answer, *place, words, sure, page.marks, not written, wording)
    return None


def proof_of(finding: Finding) -> tuple[int, int, str]:
    """Name the place and the words behind a statement, which both wordings may have found."""
    return finding.doc, finding.page, flat(finding.words)


def copied(answer: str, pages: list[Page]) -> bool:
    """Tell whether an answer repeats a long passage of the documents."""
    words = flat(answer).split()
    whole = " ".join(flat(page.text) for page in pages)
    runs = range(len(words) - LONGEST_COPY + 1)
    return any(" ".join(words[start : start + LONGEST_COPY]) in whole for start in runs)


def join(question: str, findings: list[Finding], pages: list[Page], ask: Ask) -> Outcome:
    """Let the model join its findings, and keep only the answers that may be shown."""
    listed = "\n".join(
        f"[{number}] document {finding.doc}: {finding.answer} (Words: {finding.words})"
        for number, finding in enumerate(findings, 1)
    )
    prompt = JOIN.format(question=question, findings=listed, most=MOST_ANSWERS)
    reply = parsed(ask(JOINER, prompt))
    proposed = items((reply or {}).get("answers"))
    answers: list[Answer] = []
    for item in proposed[:MOST_ANSWERS]:
        text, origin = str(item.get("answer", "")), item.get("from")
        chosen = tuple(
            findings[number - 1]
            for number in (origin if isinstance(origin, list) else [])
            if isinstance(number, int) and 0 < number <= len(findings)
        )
        proof = {number for finding in chosen for number in numbers(finding.words)}
        short = 0 < len(text) <= LONGEST_ANSWER and "\n" not in text
        if chosen and short and numbers(text) <= proof and not copied(text, pages):
            answers.append(Answer(text, chosen))
    used = {proof_of(finding) for found in answers for finding in found.findings}
    return Outcome(
        answers=tuple(answers),
        contradiction=(reply or {}).get("contradiction") is True,
        dropped=0,
        unused=len({proof_of(finding) for finding in findings} - used),
        withheld=len(proposed) - len(answers),
        unread=int(reply is None),
    )


def answer(
    questions: list[list[str]], pages: list[Page], ask: Ask, longest: int = LONGEST_PIECE
) -> list[Outcome]:
    """Ask every wording of every question on every page, check what comes back, and join it."""
    findings: list[list[Finding]] = [[] for _ in questions]
    dropped, unread = [0] * len(questions), [0] * len(questions)
    for piece in pieces(pages, longest):
        knowledge = READ.format(pages=piece)
        for place, wordings in enumerate(questions):
            for number, wording in enumerate(wordings, 1):
                reply = parsed(ask(knowledge, FIND.format(question=wording)))
                unread[place] += reply is None
                for item in items((reply or {}).get("findings")):
                    finding = proven(item, pages, number)
                    findings[place] += [finding] if finding else []
                    dropped[place] += not finding
    outcomes: list[Outcome] = []
    for wordings, found, lost, missed in zip(questions, findings, dropped, unread, strict=True):
        joined = join(wordings[0], found, pages, ask) if found else NOTHING
        outcomes.append(replace(joined, dropped=lost, unread=joined.unread + missed))
    return outcomes


def report(outcome: Outcome) -> str:
    """Write what may be shown: the answers and where they stand, without the exact words."""
    lines: list[str] = []
    for found in outcome.answers:
        places = {
            (f.doc, f.page): f"document {f.doc}, {f.unit} {f.page}"
            + (" (read from a picture)" if f.picture else "")
            for f in found.findings
        }
        marks = sorted({mark for f in found.findings for mark in f.marks}) or ["none found"]
        sure = max((f.sure for f in found.findings), key=SURE.index)
        asked = len({f.wording for f in found.findings})
        details = f"Marking: {', '.join(marks)}. Sure: {sure}. Wordings that found it: {asked}."
        where = "; ".join(places[place] for place in sorted(places))
        lines += [f"- {found.text}", f"  {where}. {details}"]
    if outcome.contradiction:
        lines.append("- These answers contradict each other. Ask the owner which one holds.")
    if not outcome.answers:
        hidden = outcome.withheld or outcome.unread
        lines.append("- No answer can be shown." if hidden else "- Not found.")
    counts = {
        "statements dropped, because no page proves them": outcome.dropped,
        "proven statements that answer something else": outcome.unused,
        "answers withheld, because they copy too much or are not proven": outcome.withheld,
        "replies that could not be read, so ask again": outcome.unread,
    }
    lines += [f"- {what}: {count}." for what, count in counts.items() if count]
    return "\n".join(lines)


def known(name: str, root: Path) -> bool:
    """Tell whether a name is that of a decision or of an entry in the hardware record."""
    for path in sorted((root / "docs/decisions").glob("*.toml")):
        if name in tomllib.loads(path.read_text(encoding="utf-8")):
            return True
    book, *keys = name.split(".")
    if book not in {"carrier", "payload"} or not keys:
        return False
    value: object = tomllib.loads((root / f"hardware/{book}.toml").read_text(encoding="utf-8"))
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    return isinstance(value, dict)


def sandbox(model: Path) -> list[str]:
    """Build the command that runs the model without a network and without anyone's files."""
    node = (Path.home() / ".local/bin/node").resolve().parent.parent
    pythons = (model / "venv/bin/python").resolve().parent.parent.parent
    readable = [
        *("/usr", "/etc/ld.so.cache", "/etc/alternatives", "/sys"),
        *(str(model / name) for name in ("venv", "weights", "pi")),
        *(str(node), str(pythons)),
    ]
    devices = [f"/dev/nvidia{name}" for name in ("0", "ctl", "-uvm", "-uvm-tools")]
    variables = {
        "PATH": f"{model}/venv/bin:{model}/pi/node_modules/.bin:{node}/bin:/usr/bin",
        "HOME": HOME,
        "TMPDIR": HOME,
        "FERMION_HOME": f"{HOME}/fermion",
        "FERMION_MODEL_DIR": f"{model}/weights",
        "FERMION_CONV_CACHE_SLOTS": "none",
        "FERMION_CONV_SPILL_GB": "0",
        "FERMION_SYS_SLOT_HOLD_S": "0",
        "FERMION_DESKTOP_COMPACT": "0",
        "HF_HUB_OFFLINE": "1",
        "PI_OFFLINE": "1",
        "PI_CODING_AGENT_DIR": f"{HOME}/pi",
    }
    return [
        *("systemd-run", "--user", "--scope", "--quiet"),
        *("--property", f"MemoryMax={MOST_MEMORY}", "--property", "MemorySwapMax=0"),
        *("bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"),
        *("--proc", "/proc", "--dev", "/dev", "--tmpfs", "/home", "--tmpfs", HOME),
        *("--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib"),
        *("--symlink", "usr/lib64", "/lib64"),
        *(word for path in readable for word in ("--ro-bind", path, path)),
        *(word for path in devices for word in ("--dev-bind", path, path)),
        *("--ro-bind", str(INSIDE), f"{HOME}/inside.py"),
        *(word for name, value in variables.items() for word in ("--setenv", name, value)),
        *(f"{model}/venv/bin/python", "-I", f"{HOME}/inside.py"),
    ]


def room() -> None:
    """Refuse to start if the model would take memory that other work needs."""
    meminfo = Path("/proc/meminfo").read_text(encoding="utf-8")
    free = re.search(r"MemAvailable:\s+(\d+)", meminfo)
    query = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
    graphics = subprocess.run(query, capture_output=True, text=True, check=False).stdout
    if not free or int(free[1]) < FREE_MEMORY:
        raise NotWorkingError("too little free memory on this computer; try again later")
    if not graphics.strip().isdigit() or int(graphics) < FREE_GRAPHICS:
        raise NotWorkingError("too little free graphics memory; try again later")


@contextmanager
def started(model: Path, lock: Path) -> Generator[Ask]:
    """Run the model as long as it is needed, only once at a time, and stop it afterwards."""
    with lock.open("w", encoding="utf-8") as held:
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise NotWorkingError("another thread is using the model; try again later") from None
        room()
        with subprocess.Popen(
            sandbox(model),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
        ) as process:
            sent, received = process.stdin, process.stdout
            if sent is None or received is None:
                raise NotWorkingError("the model cannot be reached")

            def ask(knowledge: str, question: str) -> str | None:
                sent.write(json.dumps([knowledge, question]) + "\n")
                sent.flush()
                line = received.readline()
                if not line:
                    raise NotWorkingError("the model stopped")
                return cast("str | None", json.loads(line))

            try:
                yield ask
            finally:
                sent.close()
                process.wait(20)


def save(folder: Path, name: str, wordings: list[str], outcome: Outcome) -> None:
    """Add the exact words to the owner's record, and the answers to the file for everyone."""
    entry = {"for": name, "wordings": wordings, **asdict(outcome)}
    with (folder / RECORD).open("a", encoding="utf-8") as record:
        record.write(json.dumps(entry, ensure_ascii=False) + "\n")
    with (folder / ANSWERS).open("a", encoding="utf-8") as answers:
        answers.write(f"## {name}\n\n{wordings[0]}\n\n{report(outcome)}\n\n")


def quiet(kind: type[BaseException], _error: BaseException, _trace: TracebackType | None) -> None:
    """Report an error without its message, which could hold a part of a document."""
    print(f"It did not work: {kind.__name__}, without details, as they may be controlled")


def main(arguments: list[str]) -> int:
    """Ask the question and print the answer; return the exit code."""
    parser = argparse.ArgumentParser(description="Ask the controlled documents a question.")
    parser.add_argument("--for", dest="name", required=True, help="the open question it is for")
    parser.add_argument("wordings", nargs="+", metavar="QUESTION", help="the same, twice or more")
    options = parser.parse_args(arguments)
    name, wordings = cast("str", options.name), cast("list[str]", options.wordings)
    os.umask(OWN_ONLY)
    fault = None
    if not known(name, ROOT):
        fault = f"{name} is neither a decision nor in the hardware record"
    if len(set(wordings)) < FEWEST_WORDINGS or not all(w.endswith("?") for w in wordings):
        fault = "give the question in at least two wordings, each with a `?`"
    if fault:
        print(f"It did not work: {fault}")
        return 1
    try:
        with started(MODEL, FOLDER / "lock") as ask:
            (outcome,) = answer([wordings], load(FOLDER), ask)
    except NotWorkingError as error:
        print(f"It did not work: {error}")
        return 1
    save(FOLDER, name, wordings, outcome)
    print(report(outcome))
    return 0


if __name__ == "__main__":
    sys.excepthook = quiet
    sys.exit(main(sys.argv[1:]))
