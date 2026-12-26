"""The process bus: every shared-memory segment of one run, created by the supervisor.

Topology (each ring has exactly one producer; consumers keep their own cursor):

    ticks       market   -> math workers, engine          fixed TICK records (trades, curve states)
    events      market   -> everyone                       new tokens, migrations, tiers, audits, scans
    signals[i]  math i   -> engine, trainer                entry signals (bot list + features)
    fills       engine   -> trainer, brain, ui             positions, fills, simulations
    ai          brain    -> math workers, trainer          AI triage / X-search verdicts
    commands[r] engine / brain / trainer -> market & co.   watch/unwatch, pause/resume, genome updates
    table       math     -> everyone                       per-token feature state (seqlock slots)
    counters    everyone -> everyone                       credits, spend, heartbeats

Messages are orjson dicts; ``Cursor`` turns a ring into a stream of (kind, ts_ns, dict).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

import orjson

from ipc.shm_counters import SharedCounters
from ipc.shm_ring import MessageRing, MessageTooLarge, SegmentSpec, SeqlockRing, TokenStateTable, unique_segment_name

COMMAND_ROLES: tuple[str, ...] = ("engine", "brain", "trainer", "ui")
PROCESS_ROLES_BASE: tuple[str, ...] = ("supervisor", "market", "engine", "brain", "trainer", "ui", "social")


class MsgKind(IntEnum):
    # market -> *
    NEW_TOKEN = 1
    MIGRATION = 2
    TIER = 3
    AUDIT = 4
    DEX_SNAPSHOT = 5
    WALLET_TRADE = 6
    MENTION = 7
    GRAD_SAMPLE = 8  # a graduated coin's PumpSwap pool reserves at fixed seconds after graduation
    TESTED_SALE = 9  # somebody tried out a big sale without sending it (yet)
    MASS_DUMP = 12  # many wallets sold one coin in one block: a crash crew's wallets, in pieces (streams/crowd.py)
    CROWD = 11  # who is behind a coin: how many of its wallets ever sold, its biggest holder (streams/crowd.py)
    LAUNCH_RIDE = 13  # what riding a launch would have made, by the amount its creator put in (streams/operators.py)
    GRAD_FACTS = 14  # what a coin looked like at the moment it graduated (streams/graduates.py)
    # math -> *
    SIGNAL = 10
    # commands
    WATCH = 20
    UNWATCH = 21
    TRACK_WALLETS = 22
    PAUSE = 23
    RESUME = 24
    GENOMES_UPDATED = 25
    AUDIT_REQUEST = 26
    ACTION = 27  # app buttons: run evolution / refit / import wallets / write memory / pause or resume one bot
    # engine -> *
    POSITION = 30
    FILL = 31
    SIM_EVENT = 32
    # brain -> *
    AI_RESULT = 40
    ALERT = 41
    # math -> trainer (rug-model training data)
    FEATURE_SNAPSHOT = 50
    # math / engine -> trainer: the decision log behind the desktop app's Thinking view
    DECISION = 51


@dataclass(frozen=True, slots=True)
class BusLayout:
    ticks: SegmentSpec
    events: SegmentSpec
    fills: SegmentSpec
    ai: SegmentSpec
    signals: tuple[SegmentSpec, ...]
    commands: tuple[SegmentSpec, ...]
    table: SegmentSpec
    table_writers: int
    counters_name: str
    process_roles: tuple[str, ...] = field(default_factory=tuple)

    @property
    def n_math(self) -> int:
        return len(self.signals)


def create_layout(n_math_workers: int, *, tick_capacity: int = 1 << 15, msg_capacity: int = 1 << 12, table_capacity: int = 4096) -> BusLayout:
    n = max(1, n_math_workers)
    roles = (*PROCESS_ROLES_BASE, *(f"math{i}" for i in range(n)))
    return BusLayout(
        ticks=SegmentSpec(unique_segment_name("ticks"), tick_capacity, "tick"),
        events=SegmentSpec(unique_segment_name("events"), msg_capacity, "message"),
        fills=SegmentSpec(unique_segment_name("fills"), msg_capacity, "message"),
        ai=SegmentSpec(unique_segment_name("ai"), 1 << 10, "message"),
        signals=tuple(SegmentSpec(unique_segment_name(f"sig{i}"), 1 << 10, "message") for i in range(n)),
        commands=tuple(SegmentSpec(unique_segment_name(f"cmd_{r}"), 1 << 10, "message") for r in COMMAND_ROLES),
        table=SegmentSpec(unique_segment_name("table"), table_capacity, "token_state"),
        table_writers=n,
        counters_name=unique_segment_name("counters"),
        process_roles=roles,
    )


def layout_to_dict(layout: BusLayout) -> dict[str, Any]:
    def spec(s: SegmentSpec) -> list[Any]:
        return [s.name, s.capacity, s.dtype_name]

    return {
        "ticks": spec(layout.ticks), "events": spec(layout.events), "fills": spec(layout.fills), "ai": spec(layout.ai),
        "signals": [spec(s) for s in layout.signals], "commands": [spec(s) for s in layout.commands], "table": spec(layout.table),
        "table_writers": layout.table_writers, "counters_name": layout.counters_name, "process_roles": list(layout.process_roles),
    }


def layout_from_dict(data: dict[str, Any]) -> BusLayout:
    def spec(v: list[Any]) -> SegmentSpec:
        return SegmentSpec(str(v[0]), int(v[1]), str(v[2]))

    return BusLayout(
        ticks=spec(data["ticks"]), events=spec(data["events"]), fills=spec(data["fills"]), ai=spec(data["ai"]),
        signals=tuple(spec(s) for s in data["signals"]), commands=tuple(spec(s) for s in data["commands"]), table=spec(data["table"]),
        table_writers=int(data["table_writers"]), counters_name=str(data["counters_name"]), process_roles=tuple(data["process_roles"]),
    )


class Bus:
    """Handles to every segment. ``create`` (supervisor) owns them; ``attach`` (children) borrows them."""

    def __init__(self, layout: BusLayout, *, create: bool) -> None:
        self.layout = layout
        self.ticks = SeqlockRing(layout.ticks, create=create)
        self.events = MessageRing(layout.events, create=create)
        self.fills = MessageRing(layout.fills, create=create)
        self.ai = MessageRing(layout.ai, create=create)
        self.signals = [MessageRing(spec, create=create) for spec in layout.signals]
        self.commands = {role: MessageRing(spec, create=create) for role, spec in zip(COMMAND_ROLES, layout.commands, strict=True)}
        self.table = TokenStateTable(layout.table, n_writers=layout.table_writers, create=create)
        self.counters = SharedCounters(layout.counters_name, layout.process_roles, create=create)

    @classmethod
    def create(cls, layout: BusLayout) -> Bus:
        return cls(layout, create=True)

    @classmethod
    def attach(cls, layout: BusLayout) -> Bus:
        return cls(layout, create=False)

    def close(self) -> None:
        for ring in (self.ticks, self.events, self.fills, self.ai, *self.signals, *self.commands.values()):
            ring.close()
        self.table.close()
        self.counters.close()


def publish(ring: MessageRing, kind: MsgKind, payload: dict[str, Any]) -> int | None:
    """Encode and publish; oversized messages are trimmed of their optional ``detail`` field once."""
    data = orjson.dumps(payload)
    try:
        return ring.publish(int(kind), data)
    except MessageTooLarge:
        if "detail" in payload:
            slim = {k: v for k, v in payload.items() if k != "detail"}
            return ring.publish(int(kind), orjson.dumps(slim))
        raise


class Cursor:
    """Read position in one message ring. ``from_start`` replays everything still in the ring."""

    def __init__(self, ring: MessageRing, *, from_start: bool = False) -> None:
        self.ring = ring
        self.last = 0 if from_start else ring.head
        self.lost = 0

    def poll(self, max_records: int = 512) -> list[tuple[MsgKind | int, int, dict[str, Any]]]:
        self.last, records, lost = self.ring.read_since(self.last, max_records=max_records)
        self.lost += lost
        out: list[tuple[MsgKind | int, int, dict[str, Any]]] = []
        for kind, ts_ns, raw in records:
            try:
                body = orjson.loads(raw)
            except orjson.JSONDecodeError:
                continue
            try:
                kind_value: MsgKind | int = MsgKind(kind)
            except ValueError:
                kind_value = kind
            out.append((kind_value, ts_ns, body))
        return out


class MultiCursor:
    """Cursors over several rings (e.g. every signal ring, or every command ring)."""

    def __init__(self, rings: Iterable[MessageRing], *, from_start: bool = False) -> None:
        self.cursors = [Cursor(ring, from_start=from_start) for ring in rings]

    def poll(self, max_records: int = 512) -> list[tuple[MsgKind | int, int, dict[str, Any]]]:
        out: list[tuple[MsgKind | int, int, dict[str, Any]]] = []
        for cursor in self.cursors:
            out.extend(cursor.poll(max_records))
        out.sort(key=lambda item: item[1])
        return out
