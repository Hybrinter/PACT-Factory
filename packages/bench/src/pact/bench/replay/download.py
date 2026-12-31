"""Getting the public files from which the records are made."""

import gzip
import re
from collections.abc import Callable
from http import HTTPStatus
from http.client import HTTPSConnection
from pathlib import Path

NASA = "https://nasa-public-data.s3.amazonaws.com"
MAXI = "https://data.darts.isas.jaxa.jp/pub/maxi/mxdata/obs"
TIMEOUT = 300
ATTITUDE_DAYS = range(61072, 61253)
ORBIT_DAYS = range(61071, 61254)
FIRST_FORECAST, LAST_FORECAST = "2026-01-27", "2026-08-05"
OTHERS = {
    "earth_orientation.txt": "https://datacenter.iers.org/data/9/finals2000A.all",
    "space_weather.csv": "https://celestrak.org/SpaceData/SW-Last5Years.csv",
}

type Load = Callable[[str], bytes]


def load_address(address: str) -> bytes:
    """Read a public file from the network.

    Args:
        address: Begins with https.

    Returns:
        Its bytes, as they are on the server; a compressed file stays compressed.

    Raises:
        ValueError: If the address does not begin with https.
        OSError: If the server cannot be reached, or does not give the file.
    """
    if not address.startswith("https://"):
        raise ValueError(f"only https is allowed, not {address}")
    host, _, path = address.removeprefix("https://").partition("/")
    connection = HTTPSConnection(host, timeout=TIMEOUT)
    try:
        connection.request("GET", f"/{path}", headers={"User-Agent": "pact-replay"})
        answer = connection.getresponse()
        content = answer.read()
    finally:
        connection.close()
    if answer.status != HTTPStatus.OK:
        raise OSError(f"{address} answered {answer.status}")
    return content


def _addresses(load: Load) -> dict[str, str]:
    """List every file with its address. NASA's dates are taken from its own list."""
    listing = load(f"{NASA}/?list-type=2&prefix=iss-coords/2026-&delimiter=/").decode()
    dates = re.findall(r"<Prefix>iss-coords/(2026-\d\d-\d\d)/</Prefix>", listing)
    files = {
        f"nasa/{date}.txt": f"{NASA}/iss-coords/{date}/ISS_OEM/ISS.OEM_J2K_EPH.txt"
        for date in dates
        if FIRST_FORECAST <= date <= LAST_FORECAST
    }
    for kind, days in (("orb", ORBIT_DAYS), ("iat", ATTITUDE_DAYS)):
        files |= {
            f"maxi/{day}.{kind}.gz": f"{MAXI}/MJD{day // 1000 * 1000}/MJD{day}/auxil/"
            f"mx_mjd{day}.{kind}.gz"
            for day in days
        }
    return files | OTHERS


def fetch(folder: Path, load: Load = load_address) -> list[str]:
    """Store every public file that is not there yet, 1.9 GB in all.

    The element sets are not among them. Space-Track wants an account, so they are put there by
    hand.

    Args:
        folder: Where the files go.
        load: Gives the content of an address.

    Returns:
        The names of the files that are new.

    Raises:
        OSError: If a file cannot be reached, or a compressed one is damaged. What came before it
            stays, so that another try goes on from there.
    """
    new = []
    for name, address in _addresses(load).items():
        path = folder / name
        if path.exists():
            continue
        content = load(address)
        if path.suffix == ".gz":
            gzip.decompress(content)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        new.append(name)
    return new
