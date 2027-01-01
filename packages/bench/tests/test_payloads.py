"""Unit tests for pact.bench.payloads."""

import hashlib
import json
import platform
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pact.bench.payloads import Loaded, SoftwareOnlyPayload
from pact.common.contracts.configuration import read_flight_settings
from pact.common.settings_file import CardPurpose, make_card
from pact.common.software import installed_software
from pact.ground.evidence import Level

BOOK = json.loads((Path(__file__).parents[3] / "config/books/flight_settings.json").read_bytes())
NOTHING = Loaded(card="", model="", calibration="")


@settings(deadline=None, max_examples=15)
@given(gain=st.floats(0.1, 100))
def test_the_stand_in_uses_the_card_that_it_gets(gain: float) -> None:
    BOOK["imaging"]["visible"]["gain_factor"]["value"] = gain
    card = make_card(json.dumps(BOOK).encode(), read_flight_settings, CardPurpose.TEST)
    payload = SoftwareOnlyPayload()
    assert payload.loaded() == NOTHING
    with pytest.raises(ValueError, match="delimiter"):
        payload.use_card(card[:-9])
    assert payload.loaded() == NOTHING
    payload.use_card(card)
    assert payload.loaded().card == hashlib.sha256(card).hexdigest()
    assert payload.level is Level.SIL
    assert payload.software() == installed_software()
    assert payload.system() == f"stand-in on {platform.system()} {platform.machine()}"
