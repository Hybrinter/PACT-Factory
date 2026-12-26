"""Keep controlled documents out of this public repository.

    python tools/codecheck/cui.py [ROOT]

MARK  No file carries a marking for controlled unclassified information (CUI) or for export
      control, in its text or in its name.
KIND  Every file is plain text. Nothing here can look for a marking in a PDF, an Office document
      or an image, and those are the usual form of a controlled document.

It cannot recognize controlled information that carries no marking, or that someone retyped. Git
keeps whatever was once pushed, so the commit hook runs this as well.

The exit code is 0 when nothing was found, 1 when something was, and 2 when there was nothing to
check.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

# `python -P` leaves out this file's own directory, so that nothing there can hide a library.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from codecheck import files
from codecheck.rules import Finding

# Talking about CUI is fine. These are the forms in which a document says that it is some. None of
# them matches its own spelling here.
MARKINGS = [
    re.compile(r"\bCUI//"),
    re.compile(r"^[\W_]*CUI[\W_]*$", re.MULTILINE),
    re.compile(r"^[\s>*#-]*\(CUI\)\s+\S", re.MULTILINE),
    re.compile(r"\bCUI\s+(?:Category|Categories|Designation)\b", re.IGNORECASE),
    re.compile(r"^\W*CONTROLLED\s+UNCLASSIFIED\s+INFORMATION\W*$", re.MULTILINE),
    re.compile(r"\bLimited\s+Dissemination\s+Control\s*:", re.IGNORECASE),
    re.compile(r"\bDISTRIBUTION\s+STATEMENT\s+[B-F]\b", re.IGNORECASE),
    re.compile(r"\b(?:EXPORT|ITAR|EAR)[\s-]+CONTROLLED\b", re.IGNORECASE),
    re.compile(r"\bWARNING\W+This\s+document\s+contains\s+technical\s+data\b", re.IGNORECASE),
]
NAMED = re.compile(r"(?<![A-Za-z])(?:CUI|ITAR)(?![A-Za-z])")
ADVICE = "do not commit or push it; ask the owner where it belongs"


def check(root: Path) -> tuple[list[Finding], int]:
    """Look at every file below the root; return the findings and the number of files."""
    found: list[Finding] = []
    names = files.tracked(root)
    for name in names:
        if NAMED.search(name):
            found.append(Finding(name, 1, "MARK", f"the name says it is controlled; {ADVICE}"))
        text = files.read(root / name)
        if text is None:
            message = "this is not plain text, so its markings cannot be checked; keep it elsewhere"
            found.append(Finding(name, 1, "KIND", message))
            continue
        for marking in MARKINGS:
            if match := marking.search(text):
                line = text.count("\n", 0, match.start()) + 1
                found.append(Finding(name, line, "MARK", f"this marks controlled text; {ADVICE}"))
    return sorted(set(found)), len(names)


def main(arguments: list[str]) -> int:
    """Print every finding and return the exit code."""
    found, count = check(Path(arguments[0] if arguments else ".").resolve())
    for finding in found:
        print(finding)
    print(f"{len(found)} problems in {count} files")
    if not count:
        return 2
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
