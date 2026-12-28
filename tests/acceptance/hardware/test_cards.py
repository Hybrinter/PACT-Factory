"""Hardware tests of settings cards. `pact-bench` gives them the payload and the card."""

import hashlib
import json

import pytest

from pact.bench.payloads import PayloadUnderTest

pytestmark = pytest.mark.hardware


def test_the_payload_uses_exactly_the_card_that_was_sent(
    payload: PayloadUnderTest, card: bytes
) -> None:
    assert payload.loaded().card == hashlib.sha256(card).hexdigest()


def test_a_refused_card_changes_nothing(payload: PayloadUnderTest, card: bytes) -> None:
    before = payload.loaded()
    other_software = json.dumps(json.loads(card) | {"layout": "0" * 12}).encode()
    for wrong in (b"", card[: len(card) // 2], other_software):
        with pytest.raises(ValueError, match=r"."):
            payload.use_card(wrong)
        assert payload.loaded() == before
