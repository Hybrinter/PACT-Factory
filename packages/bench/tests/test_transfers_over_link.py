"""Tests of parcels that travel as real messages over the simulated link, in both directions."""

import hashlib
from collections.abc import Callable
from functools import partial

from hypothesis import given, settings
from hypothesis import strategies as st

from pact.bench.world.clock import SimulatedClock
from pact.bench.world.link import Conditions, LinkEnd, simulated_link
from pact.bench.world.storage import SimulatedDrive
from pact.common.contracts.link import (
    GroundMessage,
    PayloadMessage,
    read_ground_message,
    read_payload_message,
    write_message,
)
from pact.common.contracts.parcels import Parcel
from pact.common.contracts.units import Seconds
from pact.common.transfers import ParcelMessage, TransferLimits, Transfers

LIMITS = TransferLimits(
    piece_bytes=500,
    question_interval=Seconds(30.0),
    gaps_per_parcel=20,
    parcels_per_answer=50,
    largest_parcel=100_000,
    spare_bytes=0,
    longest_silence=Seconds(100_000.0),
)
NOON = Seconds(1_800_000_000.0)


def parcel(kind: str, size: int) -> Parcel:
    data = hashlib.shake_256(kind.encode()).digest(size)
    return Parcel(kind=kind, created_at=NOON, metadata=b'{"made": "by hand"}', file=data)


def offer(
    link: LinkEnd, envelope: type[GroundMessage] | type[PayloadMessage], message: ParcelMessage
) -> bool:
    return link.send(write_message(envelope(number=1, sent_at=NOON, body=message)))


def read(
    link: LinkEnd, reader: Callable[[bytes], GroundMessage | PayloadMessage]
) -> list[ParcelMessage]:
    """Take what has arrived, and drop what was damaged on its way."""
    found: list[ParcelMessage] = []
    for _ in range(1000):
        data = link.receive()
        if data is None:
            break
        try:
            body = reader(data).body
        except ValueError:
            continue
        assert isinstance(body, ParcelMessage.__value__)
        found.append(body)
    return found


@settings(deadline=None, max_examples=30)
@given(
    st.integers(0, 2**32),
    st.sampled_from([0.0, 0.1, 0.4]),
    st.sampled_from([0.0, 0.1, 0.4]),
    st.sampled_from([0.5, 100.0]),
)
def test_a_model_goes_up_while_images_come_down(
    seed: int, lost: float, damaged: float, delay: float
) -> None:
    clock = SimulatedClock(NOON, Seconds(0.0))
    conditions = Conditions(
        delay=Seconds(delay),
        bytes_per_second=2000,
        queue_bytes=4000,
        lost=lost,
        damaged=damaged,
        seed=seed,
    )
    links = simulated_link(conditions, clock)
    drives = SimulatedDrive(10**6), SimulatedDrive(10**6)
    payload, ground = (Transfers(drive, drive, LIMITS) for drive in drives)
    images = {payload.send(image): image for image in (parcel("image", 9000), parcel("log", 1))}
    model = parcel("model", 20_000)
    model_id = ground.send(model)
    links[0].interrupt(Seconds(20.0))
    for _ in range(10_000):
        clock.advance(Seconds(1.0))
        for message in read(links[0], read_ground_message):
            payload.take(message, clock.uptime())
        for message in read(links[1], read_payload_message):
            ground.take(message, clock.uptime())
        payload.step(clock.uptime(), partial(offer, links[0], PayloadMessage))
        ground.step(clock.uptime(), partial(offer, links[1], GroundMessage))
        if len(payload.confirmed()) == len(images) and ground.confirmed():
            break
    assert set(payload.confirmed()) == set(ground.arrived()) == images.keys()
    assert {parcel_id: ground.open(parcel_id) for parcel_id in images} == images
    assert ground.confirmed() == payload.arrived() == (model_id,)
    assert payload.open(model_id) == model
