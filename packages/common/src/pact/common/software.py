"""Naming exactly the software that flies, on the ground and on the payload (DAT-016).

The payload works its digest out from the files and libraries that are really installed. The ground
works out the same from a checkout of the repository. Results of tests count only if both agree.
"""

import hashlib
import json
from collections.abc import Mapping
from importlib import metadata, resources
from pathlib import Path

PACKAGES = ("pact.common", "pact.flight")
LIBRARIES = (
    "annotated-types",
    "numpy",
    "pydantic",
    "pydantic-core",
    "pyserial",
    "scipy",
    "structlog",
    "typing-extensions",
    "typing-inspection",
)
MADE_BY_PYTHON = "__pycache__"


def software_digest(files: Mapping[str, bytes], libraries: Mapping[str, str]) -> str:
    """Name a version of the software.

    Args:
        files: The content of each file of ours that flies, by a path such as
            `pact/flight/hello.py`. All of it is text, and the kind of line endings does not count.
        libraries: The version of each library in `LIBRARIES`.

    Returns:
        A SHA-256 as 64 hexadecimal digits. It changes with any file, path or version.

    Raises:
        ValueError: If there are no files, or not exactly the libraries that fly.
    """
    if not files:
        raise ValueError("there is no software")
    if libraries.keys() != set(LIBRARIES):
        wrong = ", ".join(sorted(libraries.keys() ^ set(LIBRARIES)))
        raise ValueError(f"these libraries are missing or do not fly: {wrong}")
    contents = {
        path: hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest()
        for path, content in files.items()
    }
    whole = json.dumps([contents, dict(libraries)], sort_keys=True)
    return hashlib.sha256(whole.encode()).hexdigest()


def installed_software() -> str:
    """Name the software that is installed where this runs.

    Returns:
        The digest of the files and libraries as they are now, whatever was meant to be installed.

    Raises:
        ValueError: If a library is missing.
    """
    files: dict[str, bytes] = {}
    for package in PACKAGES:
        folder = Path(str(resources.files(package)))
        above = package.replace(".", "/")
        files |= {
            f"{above}/{path.relative_to(folder).as_posix()}": path.read_bytes()
            for path in folder.rglob("*")
            if path.is_file() and MADE_BY_PYTHON not in path.relative_to(folder).parts
        }
    try:
        libraries = {name: metadata.version(name) for name in LIBRARIES}
    except metadata.PackageNotFoundError as error:
        raise ValueError(f"a library is not installed: {error.name}") from error
    return software_digest(files, libraries)
