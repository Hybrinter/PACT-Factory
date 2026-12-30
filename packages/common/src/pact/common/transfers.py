"""Sending parcels and receiving them, over days and across restarts, on the payload and the ground.

The sender sends all pieces of a parcel without waiting, and then asks what is missing until the
answer is "stored". The receiver saves every piece and answers when it is asked. Both sides keep all
that they need on their drives, so a restart costs little.

Names of files on the drives, where ID is that of a parcel and all else is counted in bytes:

- `leaving.ID.SIZE`: a sealed parcel to send. `position.ID` holds how far it has been sent once.
- `piece.ID.SIZE.START.END`: bytes that have arrived, behind their SHA-256.
- `arrived.ID`: a complete sealed parcel. `done.ID` stays when the receiver has released it.
"""

import hashlib
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import batched

from pact.common.contracts.devices import Storage
from pact.common.contracts.parcels import (
    Answer,
    Gap,
    Missing,
    Parcel,
    Piece,
    Question,
    Refusal,
    identify,
    open_parcel,
    seal_parcel,
)
from pact.common.contracts.units import Seconds

type ParcelMessage = Piece | Question | Answer


@dataclass(frozen=True, slots=True, kw_only=True)
class TransferLimits:
    """How large and how frequent the messages about parcels are, and what they may use.

    Attributes:
        piece_bytes: The most bytes of a parcel in one message; at least 1.
        question_interval: How long to wait for an answer before asking again; above 0. Longer than
            an answer usually takes, because each question costs an answer.
        gaps_per_parcel: The most gaps that an answer lists for one parcel; at least 1.
        parcels_per_answer: The most parcels in one answer; at least 1.
        largest_parcel: The most bytes of a sealed parcel that can be sent or received; at least 1.
            It has to fit into memory.
        spare_bytes: How much of the drive to leave free for others; not negative.
        longest_silence: When space is short, the pieces of a parcel that nothing was heard of for
            so long are deleted; not negative. The sender still has the parcel.
    """

    piece_bytes: int
    question_interval: Seconds
    gaps_per_parcel: int
    parcels_per_answer: int
    largest_parcel: int
    spare_bytes: int
    longest_silence: Seconds

    def __post_init__(self) -> None:
        """Refuse limits with which no parcel could travel.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        counts = (
            self.piece_bytes,
            self.gaps_per_parcel,
            self.parcels_per_answer,
            self.largest_parcel,
        )
        if min(counts) < 1 or self.spare_bytes < 0:
            raise ValueError("a size or number is too small for any parcel")
        if not (float(self.question_interval) > 0 and float(self.longest_silence) >= 0):
            raise ValueError("a time is too short for any answer")


def find_gaps(size: int, saved: Mapping[int, int], most: int) -> tuple[Gap, ...]:
    """Work out which bytes of a parcel are still missing.

    Args:
        size: The length of the sealed parcel in bytes; at least 1.
        saved: The end of each range that is there, by its start. Ranges may overlap.
        most: How many gaps to list; at least 1.

    Returns:
        The first gaps in ascending order, or an empty tuple once every byte is there.
    """
    gaps: list[Gap] = []
    reached = 0
    for start, end in sorted(saved.items()):
        if start > reached:
            gaps.append(Gap(start=reached, end=start))
        reached = max(reached, end)
    if reached < size:
        gaps.append(Gap(start=reached, end=size))
    return tuple(gaps[:most])


def _listed(names: Iterable[str], kind: str, count: int) -> Iterator[tuple[str, tuple[int, ...]]]:
    """Find the files of one kind, with the id and the numbers in their names."""
    pattern = re.compile(rf"{kind}\.([0-9a-f]{{64}})((?:\.[0-9]+){{{count}}})")
    for name in names:
        if (found := pattern.fullmatch(name)) is not None:
            yield found[1], tuple(int(number) for number in found[2].split(".")[1:])


class _Leaving:
    """How far a parcel to send has come. Every byte before `position` was sent at least once."""

    def __init__(self, size: int, position: int) -> None:
        """Send everything from a position on."""
        self.size = size
        self.position = position
        self.gaps: tuple[Gap, ...] = ()
        if position < size:
            self.gaps = (Gap(start=position, end=size),)
        self.asked_at: Seconds | None = None
        self.refusal: Refusal | None = None
        self.is_stored = False
        self.is_damaged = False


class _Sender:
    """Sees every parcel through until the other side has stored it."""

    def __init__(self, storage: Storage, limits: TransferLimits) -> None:
        """Go on with what the drive holds."""
        self._storage = storage
        self._limits = limits
        self._loaded: tuple[str, bytes] | None = None
        self.parcels: dict[str, _Leaving] = {}
        names = storage.names()
        positions = {parcel_id for parcel_id, _ in _listed(names, "position", 0)}
        for parcel_id, (size,) in _listed(names, "leaving", 1):
            position = self._read_position(parcel_id, size) if parcel_id in positions else 0
            self.parcels[parcel_id] = _Leaving(size, position)
        for parcel_id in positions - self.parcels.keys():
            storage.delete(f"position.{parcel_id}")

    def _read_position(self, parcel_id: str, size: int) -> int:
        """Find out how far the first pass came. Begin anew if the note is damaged."""
        note = self._storage.read(f"position.{parcel_id}")
        position = int(note) if re.fullmatch(rb"[0-9]{1,18}", note) else 0
        return position if position <= size else 0

    def add(self, sealed: bytes) -> str:
        """Save a parcel before anything of it is sent."""
        parcel_id = identify(sealed)
        if parcel_id not in self.parcels:
            self._storage.write(f"leaving.{parcel_id}.{len(sealed)}", sealed)
            self.parcels[parcel_id] = _Leaving(len(sealed), 0)
        return parcel_id

    def forget(self, parcel_id: str) -> None:
        """Delete all that is known about a parcel."""
        parcel = self.parcels[parcel_id]
        self._loaded = None
        self._storage.delete(f"leaving.{parcel_id}.{parcel.size}")
        del self.parcels[parcel_id]
        if parcel.position > 0:
            self._storage.delete(f"position.{parcel_id}")

    def listen(self, answer: Answer, now: Seconds) -> None:
        """Take note of an answer. What it says about unknown parcels is out of date."""
        for parcel_id in self.parcels.keys() & set(answer.stored):
            self.parcels[parcel_id].is_stored = True
        for missing in answer.missing:
            parcel = self.parcels.get(missing.parcel_id)
            if parcel is not None and (parcel.refusal is not None or not parcel.gaps):
                parcel.gaps = tuple(gap for gap in missing.gaps if gap.end <= parcel.size)
                parcel.refusal = None
        for refusal in answer.refused:
            parcel = self.parcels.get(refusal.parcel_id)
            if parcel is not None:
                parcel.refusal = refusal
                parcel.asked_at = now

    def step(
        self, now: Seconds, offer: Callable[[ParcelMessage], bool], first: Sequence[str]
    ) -> None:
        """Send until the link takes no more or nothing is left to say."""
        for parcel_id in dict.fromkeys((*first, *self.parcels)):
            parcel = self.parcels.get(parcel_id)
            if parcel is None or parcel.is_stored:
                continue
            if parcel.refusal is None and not self._send_pieces(parcel_id, parcel, offer):
                return
            if not (parcel.is_damaged or self._ask(parcel_id, parcel, now, offer)):
                return

    def _ask(
        self,
        parcel_id: str,
        parcel: _Leaving,
        now: Seconds,
        offer: Callable[[ParcelMessage], bool],
    ) -> bool:
        """Ask at once after the last piece, and then at intervals. False if the link is full."""
        interval = self._limits.question_interval
        if parcel.asked_at is not None and now - parcel.asked_at < interval:
            return True
        if not offer(Question(parcel_id=parcel_id, size=parcel.size)):
            return False
        parcel.asked_at = now
        return True

    def _load(self, parcel_id: str, parcel: _Leaving) -> bytes | None:
        """Keep the parcel that is being sent in memory, if it is undamaged."""
        if self._loaded is None or self._loaded[0] != parcel_id:
            self._loaded = (parcel_id, self._storage.read(f"leaving.{parcel_id}.{parcel.size}"))
            parcel.is_damaged = identify(self._loaded[1]) != parcel_id
        return None if parcel.is_damaged else self._loaded[1]

    def _send_pieces(
        self, parcel_id: str, parcel: _Leaving, offer: Callable[[ParcelMessage], bool]
    ) -> bool:
        """Send what the other side lacks. False if the link is full."""
        sealed = self._load(parcel_id, parcel) if parcel.gaps else None
        if sealed is None:
            return True
        position, refused_at = parcel.position, None
        for start, end in self._cuts(parcel.gaps):
            data = sealed[start:end]
            if not offer(Piece(parcel_id=parcel_id, size=parcel.size, start=start, data=data)):
                refused_at = start
                break
            if start <= position < end:
                position = end
        parcel.gaps = () if refused_at is None else _after(parcel.gaps, refused_at)
        parcel.asked_at = None
        if refused_at is None:
            self._loaded = None
        if position != parcel.position:
            self._storage.write(f"position.{parcel_id}", str(position).encode())
            parcel.position = position
        return refused_at is None

    def _cuts(self, gaps: Iterable[Gap]) -> Iterator[tuple[int, int]]:
        """Cut what is missing into the ranges of single pieces."""
        step = self._limits.piece_bytes
        for gap in gaps:
            for start in range(gap.start, gap.end, step):
                yield start, min(start + step, gap.end)


def _after(gaps: Iterable[Gap], reached: int) -> tuple[Gap, ...]:
    """Leave out what lies before a place."""
    return tuple(
        Gap(start=max(gap.start, reached), end=gap.end) for gap in gaps if gap.end > reached
    )


class _Arriving:
    """What is there of a parcel: the end of each saved range, by its start."""

    def __init__(self, size: int) -> None:
        """Begin with nothing."""
        self.size = size
        self.heard_at: Seconds | None = None
        self.saved: dict[int, int] = {}

    def bytes_needed(self, piece_bytes: int) -> int:
        """Count what is still to come with its checksums, and the room to join the pieces."""
        there = sum(end - start for start, end in self.saved.items())
        to_come = max(0, self.size - there)
        pieces = 1 + math.ceil(to_come / piece_bytes)
        return self.size + to_come + pieces * hashlib.sha256().digest_size


class _Receiver:
    """Saves pieces, joins them and says how things stand."""

    def __init__(self, storage: Storage, limits: TransferLimits) -> None:
        """Go on with what the drive holds, and finish what a power cut interrupted."""
        self._storage = storage
        self._limits = limits
        self._due: dict[str, int] = {}
        self._told: set[str] = set()
        self._arriving: dict[str, _Arriving] = {}
        names = storage.names()
        self._done = {parcel_id for parcel_id, _ in _listed(names, "done", 0)}
        self.arrived = {parcel_id: None for parcel_id, _ in _listed(names, "arrived", 0)}
        for parcel_id in self._done & self.arrived.keys():
            storage.delete(f"arrived.{parcel_id}")
            del self.arrived[parcel_id]
        for parcel_id, (size, start, end) in _listed(names, "piece", 3):
            if self._is_finished(parcel_id):
                storage.delete(f"piece.{parcel_id}.{size}.{start}.{end}")
            else:
                self._note(parcel_id, size, start, end)

    def _is_finished(self, parcel_id: str) -> bool:
        """Tell whether the whole parcel is or was here."""
        return parcel_id in self.arrived or parcel_id in self._done

    def _note(self, parcel_id: str, size: int, start: int, end: int) -> _Arriving:
        """Count a saved piece. Of two that begin alike, only the longer one stays."""
        parcel = self._arriving.setdefault(parcel_id, _Arriving(size))
        known = parcel.saved.get(start)
        parcel.saved[start] = end if known is None else max(known, end)
        if known is not None and known != end:
            self._storage.delete(f"piece.{parcel_id}.{size}.{start}.{min(known, end)}")
        return parcel

    def _progress(self, parcel_id: str, size: int) -> _Arriving:
        """Look up what is there of a parcel, which is nothing for a new one."""
        if parcel_id in self._arriving:
            return self._arriving[parcel_id]
        return _Arriving(size)

    def _hear(self, parcel_id: str, size: int, now: Seconds) -> None:
        """Remember when a parcel was last heard of, and refuse a size that cannot be true."""
        parcel = self._arriving.get(parcel_id)
        if parcel is None:
            return
        if parcel.size != size:
            raise ValueError(f"the parcel {parcel_id} has {parcel.size} bytes, not {size}")
        parcel.heard_at = now

    def ask(self, question: Question, now: Seconds) -> None:
        """Remember to answer. How things stand is worked out when the answer leaves."""
        self._hear(question.parcel_id, question.size, now)
        self._told.discard(question.parcel_id)
        self._due[question.parcel_id] = question.size

    def keep(self, piece: Piece, now: Seconds) -> None:
        """Save a piece unless it is here already. If there is no room, say so once."""
        self._hear(piece.parcel_id, piece.size, now)
        known = self._progress(piece.parcel_id, piece.size).saved.get(piece.start)
        end = piece.start + len(piece.data)
        is_known = known is not None and known >= end
        if is_known or not piece.data or self._is_finished(piece.parcel_id):
            return
        if self._refuse(piece.parcel_id, piece.size, now) is not None:
            if piece.parcel_id not in self._told:
                self._told.add(piece.parcel_id)
                self._due[piece.parcel_id] = piece.size
            return
        name = f"piece.{piece.parcel_id}.{piece.size}.{piece.start}.{end}"
        self._storage.write(name, hashlib.sha256(piece.data).digest() + piece.data)
        self._note(piece.parcel_id, piece.size, piece.start, end).heard_at = now

    def answer(self, now: Seconds, offer: Callable[[ParcelMessage], bool]) -> bool:
        """Answer all questions. False if the link is full."""
        for ids in batched(tuple(self._due), self._limits.parcels_per_answer):
            judged = [self._judge(parcel_id, self._due[parcel_id], now) for parcel_id in ids]
            answer = Answer(
                stored=tuple(ids[at] for at, state in enumerate(judged) if state is None),
                missing=tuple(state for state in judged if isinstance(state, Missing)),
                refused=tuple(state for state in judged if isinstance(state, Refusal)),
            )
            if not offer(answer):
                return False
            for parcel_id in ids:
                del self._due[parcel_id]
        return True

    def _judge(self, parcel_id: str, size: int, now: Seconds) -> Missing | Refusal | None:
        """Say what stands in the way of a parcel; nothing if it is stored."""
        if self._is_finished(parcel_id):
            return None
        if (refusal := self._refuse(parcel_id, size, now)) is not None:
            return refusal
        most = self._limits.gaps_per_parcel
        parcel = self._progress(parcel_id, size)
        if not find_gaps(size, parcel.saved, most) and self._join(parcel_id, parcel):
            return None
        return Missing(parcel_id=parcel_id, gaps=find_gaps(size, parcel.saved, most))

    def _join(self, parcel_id: str, parcel: _Arriving) -> bool:
        """Put the pieces together. Those that the drive has damaged have to come again."""
        sealed = bytearray(parcel.size)
        for start, end in tuple(parcel.saved.items()):
            kept = self._storage.read(f"piece.{parcel_id}.{parcel.size}.{start}.{end}")
            data = kept[hashlib.sha256().digest_size :]
            if hashlib.sha256(data).digest() + data == kept and len(data) == end - start:
                sealed[start:end] = data
            else:
                self._drop(parcel_id, parcel, (start,))
        if find_gaps(parcel.size, parcel.saved, 1):
            return False
        is_intact = identify(bytes(sealed)) == parcel_id
        if is_intact:
            self._storage.write(f"arrived.{parcel_id}", bytes(sealed))
            self.arrived[parcel_id] = None
        self._drop(parcel_id, parcel, tuple(parcel.saved))
        return is_intact

    def _drop(self, parcel_id: str, parcel: _Arriving, starts: Iterable[int]) -> None:
        """Delete pieces, and forget a parcel of which nothing is left."""
        for start in starts:
            self._storage.delete(f"piece.{parcel_id}.{parcel.size}.{start}.{parcel.saved[start]}")
            del parcel.saved[start]
        if not parcel.saved:
            del self._arriving[parcel_id]

    def _refuse(self, parcel_id: str, size: int, now: Seconds) -> Refusal | None:
        """Say why a parcel cannot be taken now, if so, but first try to make room.

        Pieces are never the only copy, so they may go: those of silent parcels, and those of
        parcels that began later. The first one can therefore always go on, and none waits for ever.
        """
        if size > self._limits.largest_parcel:
            return Refusal(parcel_id=parcel_id, reason="it is larger than this side accepts")
        is_later = parcel_id in self._arriving
        for other_id, other in reversed(tuple(self._arriving.items())):
            if self._has_room(parcel_id, size):
                return None
            other.heard_at = now if other.heard_at is None else other.heard_at
            if other_id == parcel_id:
                is_later = False
            elif is_later or now - other.heard_at >= self._limits.longest_silence:
                self._drop(other_id, other, tuple(other.saved))
        if self._has_room(parcel_id, size):
            return None
        return Refusal(parcel_id=parcel_id, reason="there is no room on the drive")

    def _has_room(self, parcel_id: str, size: int) -> bool:
        """Compare the free space with what is needed. A new parcel must not stop the others."""
        parcels = [self._progress(parcel_id, size)]
        if parcel_id not in self._arriving:
            parcels += self._arriving.values()
        needed = sum(parcel.bytes_needed(self._limits.piece_bytes) for parcel in parcels)
        return self._storage.free_bytes() - self._limits.spare_bytes >= needed

    def open(self, parcel_id: str) -> Parcel:
        """Read a complete parcel, and compare it with its id."""
        sealed = self._storage.read(f"arrived.{parcel_id}")
        if identify(sealed) != parcel_id:
            raise ValueError(f"the drive has damaged the parcel {parcel_id}")
        return open_parcel(sealed)

    def release(self, parcel_id: str) -> None:
        """Delete a parcel, but remember that it was here."""
        self._storage.write(f"done.{parcel_id}", b"")
        self._done.add(parcel_id)
        self._storage.delete(f"arrived.{parcel_id}")
        del self.arrived[parcel_id]


class Transfers:
    """All parcels on their way, in both directions. The payload and the ground use it alike."""

    def __init__(self, leaving: Storage, arriving: Storage, limits: TransferLimits) -> None:
        """Pick up where the last run ended, from what is on the drives.

        Args:
            leaving: Keeps the parcels to send. Files with other names in it are left alone.
            arriving: Keeps what comes in. It may be the same drive.
            limits: May differ from those of the last run and of the other side.

        Raises:
            DeviceError: If a drive cannot be read or written.
        """
        self._limits = limits
        self._sender = _Sender(leaving, limits)
        self._receiver = _Receiver(arriving, limits)

    def send(self, parcel: Parcel) -> str:
        """Save a parcel and send it in the next steps, until the other side has stored it.

        Args:
            parcel: Of any kind. One that is on its way already is not sent twice.

        Returns:
            The parcel's id.

        Raises:
            ValueError: If the parcel cannot be sealed or is larger than allowed.
            DeviceError: If the drive is full or cannot be written.
        """
        sealed = seal_parcel(parcel)
        if len(sealed) > self._limits.largest_parcel:
            raise ValueError(f"a parcel of {len(sealed)} bytes is larger than allowed")
        return self._sender.add(sealed)

    def confirmed(self) -> tuple[str, ...]:
        """List the parcels that the other side has stored, until they are released.

        Returns:
            Their ids. Only now may an original be deleted (DAT-002). After a power cut, one that
            was released just before can appear once more.
        """
        parcels = self._sender.parcels.items()
        return tuple(parcel_id for parcel_id, parcel in parcels if parcel.is_stored)

    def refused(self) -> tuple[Refusal, ...]:
        """List the parcels that the other side cannot take now. They are offered again.

        Returns:
            The last refusal of each.
        """
        parcels = self._sender.parcels.values()
        return tuple(p.refusal for p in parcels if p.refusal is not None and not p.is_stored)

    def damaged(self) -> tuple[str, ...]:
        """List the parcels whose copy to send was damaged by the drive.

        Returns:
            Their ids. They are not sent any further: send a new parcel, then cancel this one.
        """
        parcels = self._sender.parcels.items()
        return tuple(i for i, parcel in parcels if parcel.is_damaged and not parcel.is_stored)

    def arrived(self) -> tuple[str, ...]:
        """List the parcels that came in complete and undamaged, until they are released.

        Returns:
            Their ids.
        """
        return tuple(self._receiver.arrived)

    def open(self, parcel_id: str) -> Parcel:
        """Read a parcel that has arrived.

        Args:
            parcel_id: One of `arrived`.

        Returns:
            The file and its metadata, as they were sent.

        Raises:
            ValueError: If there is no such parcel, the drive has damaged it or its format is
                unknown.
            DeviceError: If the drive cannot be read.
        """
        if parcel_id not in self._receiver.arrived:
            raise ValueError(f"no parcel {parcel_id} has arrived")
        return self._receiver.open(parcel_id)

    def release(self, parcel_id: str) -> None:
        """Say that a parcel is dealt with, which deletes it here.

        Args:
            parcel_id: One of `arrived`, after its contents were filed elsewhere, or one of
                `confirmed`, after its original was deleted.

        Raises:
            ValueError: If it is neither.
            DeviceError: If the drive cannot be written.
        """
        if parcel_id in self._receiver.arrived:
            self._receiver.release(parcel_id)
        elif parcel_id in self.confirmed():
            self._sender.forget(parcel_id)
        else:
            raise ValueError(f"the parcel {parcel_id} is neither here nor confirmed")

    def cancel(self, parcel_id: str) -> None:
        """Give up sending a parcel. The other side deletes its pieces when it needs the space.

        Args:
            parcel_id: As `send` gave it.

        Raises:
            ValueError: If no such parcel is being sent.
            DeviceError: If the drive cannot be written.
        """
        if parcel_id not in self._sender.parcels:
            raise ValueError(f"no parcel {parcel_id} is being sent")
        self._sender.forget(parcel_id)

    def take(self, message: ParcelMessage, now: Seconds) -> None:
        """Deal with a message from the other side. It may come late or repeatedly.

        Args:
            message: Undamaged.
            now: The uptime.

        Raises:
            ValueError: If it contradicts what is known about the parcel; it then changes nothing.
            DeviceError: If a drive cannot be read or written.
        """
        match message:
            case Piece():
                self._receiver.keep(message, now)
            case Question():
                self._receiver.ask(message, now)
            case Answer():
                self._sender.listen(message, now)

    def step(
        self, now: Seconds, offer: Callable[[ParcelMessage], bool], first: Sequence[str] = ()
    ) -> None:
        """Send answers, then pieces and questions, until the link takes no more.

        Args:
            now: The uptime.
            offer: Hands one message to the link and returns whether it was taken. If not, it is
                offered again in a later step.
            first: The parcels to send before all others, most important first. Unknown ids do no
                harm.

        Raises:
            DeviceError: If a drive cannot be read or written.
        """
        if self._receiver.answer(now, offer):
            self._sender.step(now, offer, first)
