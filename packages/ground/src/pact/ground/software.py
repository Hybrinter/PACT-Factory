"""Working out from the repository which software digest a payload has to report (DAT-016)."""

import tomllib
from collections.abc import Mapping
from typing import cast

from pact.common.software import LIBRARIES, PACKAGES, software_digest

LOCK = "uv.lock"


def expected_software(repository: Mapping[str, bytes]) -> str:
    """Name the software that a version of this repository installs on the payload.

    Args:
        repository: The content of its files by path. Only the source of `common` and `flight` and
            uv.lock count; the others may be there or not.

    Returns:
        What `installed_software` finds on a payload with this software.

    Raises:
        ValueError: If uv.lock is missing or damaged, does not have exactly one version of a library
            that flies, or if there is no source.
    """
    if LOCK not in repository:
        raise ValueError(f"there is no {LOCK}")
    files: dict[str, bytes] = {}
    for package in PACKAGES:
        name = package.rpartition(".")[2]
        source = f"packages/{name}/src/"
        inside = f"{source}{package.replace('.', '/')}/"
        files |= {
            path.removeprefix(source): content
            for path, content in repository.items()
            if path.startswith(inside)
        }
    lock = tomllib.loads(repository[LOCK].decode())
    if "package" not in lock:
        raise ValueError(f"{LOCK} lists no packages")
    packages = cast("list[dict[str, object]]", lock["package"])
    flying = [package for package in packages if package["name"] in LIBRARIES]
    libraries = {str(package["name"]): str(package["version"]) for package in flying}
    if len(libraries) < len(flying):
        raise ValueError("uv.lock has several versions of a library that flies")
    return software_digest(files, libraries)
