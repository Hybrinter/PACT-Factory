"""Making the settings card for the payload from config/books/flight_settings.json."""

import argparse
import hashlib
import sys
from pathlib import Path

from pact.common.contracts.configuration import read_flight_settings
from pact.common.settings_file import CardPurpose, make_card

BOOK = Path("config/books/flight_settings.json")
FOLDER = Path("build")


def save_card(book: Path, folder: Path, purpose: CardPurpose) -> Path:
    """Make a card and save it under a name that tells its purpose and its digest.

    Args:
        book: The settings book.
        folder: Created if it does not exist.
        purpose: Whether the card is for a test or for flight.

    Returns:
        The file, such as `build/test-1a2b3c4d.json`, with the first 8 digits of its SHA-256.

    Raises:
        ValueError: If a value may not be used for this purpose, or makes no sense.
        OSError: If the book cannot be read, or the card cannot be written.
    """
    card = make_card(book.read_bytes(), read_flight_settings, purpose)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{purpose}-{hashlib.sha256(card).hexdigest()[:8]}.json"
    path.write_bytes(card)
    return path


def main() -> None:
    """Run `pact-card`, and show the card's file and SHA-256 as `sha256sum` does.

    Raises:
        SystemExit: If there is no card, with the reason.
    """
    parser = argparse.ArgumentParser(prog="pact-card", description="Make a settings card.")
    parser.add_argument("--flight", action="store_true", help="refuse values that are not settled")
    purpose = CardPurpose.FLIGHT if parser.parse_args().flight else CardPurpose.TEST
    try:
        path = save_card(BOOK, FOLDER, purpose)
    except (OSError, ValueError) as error:
        raise SystemExit(f"no card: {error}") from error
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    sys.stdout.write(f"{digest}  {path.as_posix()}\n")
