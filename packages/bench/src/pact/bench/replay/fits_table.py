"""Reading the tables in FITS files, as MAXI publishes them. Only plain columns are understood."""

import re

import numpy as np
from numpy.typing import NDArray

BLOCK = 2880
CARD = 80
CARD_FORM = re.compile(r"([A-Z0-9_-]+) *= *(?:'([^']*)'|([^ /]+))")
KINDS = {"D": ">f8", "E": ">f4", "J": ">i4", "I": ">i2", "B": "u1"}


def _header(data: bytes, start: int) -> tuple[dict[str, str], int]:
    """Read the header that begins at a byte, and find where it ends."""
    cards = [data[at : at + CARD].decode("latin-1") for at in range(start, len(data), CARD)]
    count = next((n for n, card in enumerate(cards) if card.rstrip() == "END"), None)
    if count is None:
        raise ValueError("a header in the FITS file has no end")
    found = [CARD_FORM.match(card) for card in cards[:count]]
    values = {card[1]: (card[2] or card[3] or "").strip() for card in found if card}
    return values, start + -(-(count + 1) * CARD // BLOCK) * BLOCK


def read_table(data: bytes) -> dict[str, NDArray[np.float64]]:
    """Read the first table of a FITS file.

    Args:
        data: The whole file, no longer compressed.

    Returns:
        Each column by its name in the file, with one row for each row of the table. A column with
        several numbers in each row has two dimensions.

    Raises:
        ValueError: If the file is cut off, or holds no table that this can read.
    """
    _, start = _header(data, 0)
    header, start = _header(data, start)
    if header.get("XTENSION") != "BINTABLE" or header.get("PCOUNT") != "0":
        raise ValueError("the FITS file does not begin with a plain table")
    names = [header[f"TTYPE{n + 1}"] for n in range(int(header["TFIELDS"]))]
    forms = [header[f"TFORM{n + 1}"] for n in range(len(names))]
    if not all(form[-1:] in KINDS for form in forms):
        raise ValueError(f"the FITS table has columns of an unknown kind: {forms}")
    kind = np.dtype(
        [
            (name, KINDS[form[-1]], (int(form[:-1] or 1),))
            for name, form in zip(names, forms, strict=True)
        ]
    )
    rows, width = int(header["NAXIS2"]), int(header["NAXIS1"])
    if width != kind.itemsize or start + rows * width > len(data):
        raise ValueError("the FITS table is cut off, or its rows have another length")
    table = np.frombuffer(data, kind, rows, start)
    columns = {name: table[name].astype(np.float64) for name in names}
    return {
        name: np.squeeze(column, axis=tuple(range(1, column.ndim)))
        if column.size == len(column)
        else column
        for name, column in columns.items()
    }
