"""Lock-free shared-memory rings and tables (seqlock protocol) for multi-process Python.

Layout of every segment::

    [ header: 64 bytes ][ versions: u64 x capacity ][ payload: dtype x capacity ]

Header: magic (u64), capacity (u64), record size (u64), head sequence (u64), rest reserved.

Seqlock protocol (one writer per slot, any number of readers):

* writer, publishing sequence ``s`` into slot ``i = s & (capacity - 1)``::

      versions[i] = 2*s - 1          # odd  -> "being written"
      payload[i]  = record           # one numpy memcpy
      versions[i] = 2*s              # even -> committed, identifies which sequence lives here
      head        = s                # publish

* reader of sequence ``s``: ``v1 = versions[i]``; copy payload; ``v2 = versions[i]``. The copy is
  valid only if ``v1 == v2 == 2*s``. Any overwrite (ring lapped) or concurrent write changes the
  version, so a torn record is detected and never returned.

Why it is safe here: x86-64 (Ryzen) is TSO - stores become visible in program order and loads are
not reordered with other loads - and each step above is a separate numpy operation, so neither the
CPU nor the interpreter can move the payload write outside its version brackets.

Fixes vs the blueprint's reference ring: the old reader checked ``seq_id`` only *before* copying
(torn reads possible) and relied on ``SharedMemory.unlink()``, which is a no-op on Windows (a
segment lives exactly as long as some process keeps a handle open). Here the supervisor creates
and owns every segment for the lifetime of the run and passes names to child processes.

Multiple producers: each producer gets its *own* ring (e.g. one signal ring per math worker) and
consumers poll all of them, which keeps every ring single-writer and lock-free.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from dataclasses import dataclass
from multiprocessing import shared_memory

import numpy as np

MAGIC = 0x54524E43485F5631  # "TRNCH_V1"
HEADER_BYTES = 64
_HEAD_INDEX = 3  # header u64 slot holding the last published sequence

# ------------------------------------------------------------------------------------- record types

SRC_PUMPPORTAL = 1
SRC_HELIUS_LOGS = 2
SRC_HELIUS_ACCOUNT = 3
SRC_POLLER = 4
SRC_SIM = 5

TICK_IS_BUY = 1 << 0
TICK_NEW_MINT = 1 << 1
TICK_MIGRATION = 1 << 2
TICK_TRACKED_WALLET = 1 << 3
TICK_DEV_WALLET = 1 << 4
TICK_MAYHEM = 1 << 5
TICK_STATE_ONLY = 1 << 6  # reserves update without a trade (accountSubscribe / poller)
TICK_HISTORY = 1 << 7  # a trade fetched afterwards: for the recording only, the present must not jump back to it

TICK_DTYPE = np.dtype(
    [
        ("ts_ns", "<u8"),  # local arrival time (time.perf_counter_ns)
        ("slot", "<u8"),
        ("mint", "V32"),  # raw 32-byte pubkey (exact, half the size of base58 text)
        ("trader", "V32"),
        ("v_sol", "<u8"),
        ("v_tok", "<u8"),
        ("real_sol", "<u8"),
        ("real_tok", "<u8"),
        ("sol_amount", "<u8"),
        ("token_amount", "<u8"),
        ("flags", "<u2"),
        ("source", "u1"),
        ("_pad", "V5"),
    ]
)
assert TICK_DTYPE.itemsize == 136

TOKEN_STATE_DTYPE = np.dtype(
    [
        ("mint", "V32"),
        ("updated_ns", "<u8"),
        ("slot", "<u8"),
        ("created_ts", "<u8"),
        ("v_sol", "<u8"),
        ("v_tok", "<u8"),
        ("real_sol", "<u8"),
        ("real_tok", "<u8"),
        ("progress_pct", "<f8"),
        ("mcap_sol", "<f8"),
        ("buy_sol", "<f8", (4,)),  # rolling 10s / 30s / 60s / 300s
        ("sell_sol", "<f8", (4,)),
        ("buys_60s", "<u4"),
        ("sells_60s", "<u4"),
        ("unique_buyers_60s", "<u4"),
        ("flags", "<u4"),
        ("signer_ratio", "<f4"),
        ("trade_gini", "<f4"),
        ("inter_arrival_cv", "<f4"),
        ("slot0_bundler_pct", "<f4"),
        ("top10_pct", "<f4"),
        ("dev_pct", "<f4"),
        ("p_rug", "<f4"),
        ("ai_score", "<f4"),
        ("velocity_sol_s", "<f4"),
        ("accel_sol_s2", "<f4"),
        ("observed_s", "<f4"),
        ("max_sell_pct_60", "<f4"),
        ("absorption", "<f4"),
        ("dev_sold_pct", "<f4"),
        ("unique_buyer_ratio_60", "<f4"),
        ("tracked_buyers_90", "<u4"),
        ("trades_seen", "<u4"),
        ("last_trade_ns", "<u8"),
    ]
)

STATE_AUDITED = 1 << 0
STATE_AUTH_OK = 1 << 1
STATE_CRITICAL_EXT = 1 << 2
STATE_TRADE_DATA = 1 << 3
STATE_MIGRATED = 1 << 4
STATE_MAYHEM = 1 << 5
STATE_SIGNALLED = 1 << 6

MESSAGE_PAYLOAD_BYTES = 2032
MESSAGE_DTYPE = np.dtype(
    [
        ("ts_ns", "<u8"),
        ("kind", "<u2"),
        ("length", "<u2"),
        ("_pad", "V4"),
        ("payload", f"V{MESSAGE_PAYLOAD_BYTES}"),  # orjson-encoded dict
    ]
)
assert MESSAGE_DTYPE.itemsize == 2048


def _segment_bytes(capacity: int, dtype: np.dtype) -> int:
    return HEADER_BYTES + capacity * 8 + capacity * dtype.itemsize


def unique_segment_name(base: str) -> str:
    """Per-run names (pid + time) so a crashed run can never collide with a fresh one on Windows."""
    return f"trench_{base}_{os.getpid()}_{time.time_ns() & 0xFFFFFFFF:08x}"


@dataclass(frozen=True, slots=True)
class SegmentSpec:
    name: str
    capacity: int
    dtype_name: str  # "tick" | "token_state" | "signal"


_DTYPES: dict[str, np.dtype] = {"tick": TICK_DTYPE, "token_state": TOKEN_STATE_DTYPE, "message": MESSAGE_DTYPE}


class _Segment:
    def __init__(self, spec: SegmentSpec, *, create: bool) -> None:
        if spec.capacity <= 0 or spec.capacity & (spec.capacity - 1):
            raise ValueError("capacity must be a power of two")
        self.spec = spec
        self.dtype = _DTYPES[spec.dtype_name]
        size = _segment_bytes(spec.capacity, self.dtype)
        self.owner = create
        self.shm = shared_memory.SharedMemory(name=spec.name, create=create, size=size if create else 0)
        buf = self.shm.buf
        self.header = np.ndarray((8,), dtype="<u8", buffer=buf, offset=0)
        self.versions = np.ndarray((spec.capacity,), dtype="<u8", buffer=buf, offset=HEADER_BYTES)
        self.payload = np.ndarray((spec.capacity,), dtype=self.dtype, buffer=buf, offset=HEADER_BYTES + spec.capacity * 8)
        self.mask = spec.capacity - 1
        if create:
            buf[:size] = bytes(size)
            self.header[0] = MAGIC
            self.header[1] = spec.capacity
            self.header[2] = self.dtype.itemsize
        elif int(self.header[0]) != MAGIC or int(self.header[2]) != self.dtype.itemsize:
            raise RuntimeError(f"shared segment {spec.name} has an unexpected layout")

    def close(self) -> None:
        # Drop numpy views first, otherwise SharedMemory.close() raises BufferError.
        del self.header, self.versions, self.payload
        self.shm.close()
        if self.owner:
            try:
                self.shm.unlink()  # no-op on Windows; frees the name on POSIX
            except FileNotFoundError:
                pass


class SeqlockRing:
    """Single-producer / multi-consumer ring of fixed-size records."""

    def __init__(self, spec: SegmentSpec, *, create: bool = False) -> None:
        self._seg = _Segment(spec, create=create)
        self.capacity = spec.capacity
        self.dtype = self._seg.dtype
        self._next_seq = int(self._seg.header[_HEAD_INDEX]) + 1

    @property
    def head(self) -> int:
        return int(self._seg.header[_HEAD_INDEX])

    def publish(self, record: np.void | tuple) -> int:
        """Write one record (single producer only). Returns its sequence number."""
        seq = self._next_seq
        idx = seq & self._seg.mask
        self._seg.versions[idx] = 2 * seq - 1
        self._seg.payload[idx] = record
        self._seg.versions[idx] = 2 * seq
        self._seg.header[_HEAD_INDEX] = seq
        self._next_seq = seq + 1
        return seq

    def read(self, seq: int) -> np.void | None:
        """Copy of record ``seq`` if it is still in the ring and was not torn, else ``None``."""
        idx = seq & self._seg.mask
        expected = 2 * seq
        v1 = int(self._seg.versions[idx])
        if v1 != expected:
            return None
        record = self._seg.payload[idx].copy()
        v2 = int(self._seg.versions[idx])
        return record if v2 == expected else None

    def read_since(self, last_seen: int, *, max_records: int = 4096) -> tuple[int, list[np.void], int]:
        """Records after ``last_seen``. Returns (new_last_seen, records, lost) - ``lost`` counts lapped records."""
        head = self.head
        if head <= last_seen:
            return last_seen, [], 0
        start = max(last_seen + 1, head - self.capacity + 1)
        lost = start - (last_seen + 1)
        stop = min(head, start + max_records - 1)
        out: list[np.void] = []
        for seq in range(start, stop + 1):
            record = self.read(seq)
            if record is None:  # overwritten while we read: the writer lapped us
                lost += 1
                continue
            out.append(record)
        return stop, out, lost

    def close(self) -> None:
        self._seg.close()


class MessageTooLarge(ValueError):
    """Raised when an encoded message does not fit one ring slot."""


class MessageRing:
    """Single-producer ring of small JSON messages (signals, commands, fills, events).

    Built on :class:`SeqlockRing`, so it has the same torn-read guarantees. Payloads are orjson
    bytes up to ``MESSAGE_PAYLOAD_BYTES``; producers keep messages compact (ids, numbers, short strings).
    """

    def __init__(self, spec: SegmentSpec, *, create: bool = False) -> None:
        if spec.dtype_name != "message":
            raise ValueError("MessageRing needs a 'message' segment")
        self._ring = SeqlockRing(spec, create=create)

    @property
    def head(self) -> int:
        return self._ring.head

    def publish(self, kind: int, payload: bytes) -> int:
        if len(payload) > MESSAGE_PAYLOAD_BYTES:
            raise MessageTooLarge(f"message kind {kind} is {len(payload)} bytes (max {MESSAGE_PAYLOAD_BYTES})")
        record = np.zeros((), dtype=MESSAGE_DTYPE)
        record["ts_ns"] = time.time_ns()
        record["kind"] = kind
        record["length"] = len(payload)
        record["payload"] = payload.ljust(MESSAGE_PAYLOAD_BYTES, b"\x00")
        return self._ring.publish(record)

    def read_since(self, last_seen: int, *, max_records: int = 1024) -> tuple[int, list[tuple[int, int, bytes]], int]:
        """Returns (new_last_seen, [(kind, ts_ns, payload_bytes)], lost)."""
        last, records, lost = self._ring.read_since(last_seen, max_records=max_records)
        out = [(int(r["kind"]), int(r["ts_ns"]), bytes(r["payload"])[: int(r["length"])]) for r in records]
        return last, out, lost

    def close(self) -> None:
        self._ring.close()


class TokenStateTable:
    """Fixed-slot table of per-token state, partitioned so every slot has exactly one writer.

    Worker ``w`` of ``n`` owns slots ``[w*K, (w+1)*K)`` where ``K = capacity // n``. A token is
    owned by worker ``owner_of(mint)``; inside the region, open addressing with a deterministic
    probe sequence lets *any* process find the slot by comparing the stored mint bytes.
    """

    def __init__(self, spec: SegmentSpec, *, n_writers: int, create: bool = False) -> None:
        if spec.capacity % n_writers:
            raise ValueError("capacity must be divisible by the number of writers")
        self._seg = _Segment(spec, create=create)
        self.n_writers = n_writers
        self.region = spec.capacity // n_writers
        self._local_index: dict[bytes, int] = {}

    def owner_of(self, mint: bytes) -> int:
        return int.from_bytes(mint[:8], "little") % self.n_writers

    def _probe(self, mint: bytes) -> Iterator[int]:
        base = self.owner_of(mint) * self.region
        start = int.from_bytes(mint[8:16], "little") % self.region
        for step in range(self.region):
            yield base + (start + step) % self.region

    def find(self, mint: bytes) -> int | None:
        cached = self._local_index.get(mint)
        if cached is not None and bytes(self._seg.payload[cached]["mint"]) == mint:
            return cached
        for slot in self._probe(mint):
            if int(self._seg.versions[slot]) == 0:
                return None  # never-used slot ends the probe chain
            if bytes(self._seg.payload[slot]["mint"]) == mint:
                self._local_index[mint] = slot
                return slot
        return None

    def upsert(self, mint: bytes, record: np.void) -> int:
        """Writer side (only the owning worker may call this for ``mint``)."""
        slot = self.find(mint)
        if slot is None:
            for candidate in self._probe(mint):
                if int(self._seg.versions[candidate]) == 0 or self._is_stale(candidate):
                    slot = candidate
                    break
            if slot is None:
                raise RuntimeError("token state region is full")
            self._local_index[mint] = slot
        version = int(self._seg.versions[slot])
        odd = version + 1 if version % 2 == 0 else version + 2
        self._seg.versions[slot] = odd
        self._seg.payload[slot] = record
        self._seg.versions[slot] = odd + 1
        return slot

    def snapshot(self, slot: int) -> np.void | None:
        v1 = int(self._seg.versions[slot])
        if v1 == 0 or v1 % 2:
            return None
        record = self._seg.payload[slot].copy()
        return record if int(self._seg.versions[slot]) == v1 else None

    def get(self, mint: bytes) -> np.void | None:
        slot = self.find(mint)
        return None if slot is None else self.snapshot(slot)

    def evict(self, mint: bytes) -> None:
        """Mark a slot reusable by zeroing its timestamp (keeps the probe chain intact)."""
        slot = self.find(mint)
        if slot is None:
            return
        record = self._seg.payload[slot].copy()
        record["updated_ns"] = 0
        self.upsert(mint, record)
        self._local_index.pop(mint, None)

    def _is_stale(self, slot: int) -> bool:
        return int(self._seg.payload[slot]["updated_ns"]) == 0

    def iter_live(self) -> Iterator[np.void]:
        for slot in range(self._seg.spec.capacity):
            record = self.snapshot(slot)
            if record is not None and int(record["updated_ns"]) != 0:
                yield record

    def close(self) -> None:
        self._seg.close()


class Backoff:
    """Adaptive wait for polling consumers: spin briefly, then yield, then sleep up to ``max_sleep_s``.

    Pure spinning would pin four Ryzen cores at 100%; this keeps sub-millisecond latency while
    busy and drops to ~0% CPU when the market is quiet.
    """

    def __init__(self, spins: int = 200, max_sleep_s: float = 0.002) -> None:
        self.spins = spins
        self.max_sleep_s = max_sleep_s
        self._idle = 0

    def reset(self) -> None:
        self._idle = 0

    def wait(self) -> None:
        self._idle += 1
        if self._idle <= self.spins:
            return
        if self._idle <= self.spins + 50:
            time.sleep(0)
            return
        time.sleep(min(self.max_sleep_s, 0.0001 * (self._idle - self.spins - 50)))
