"""Two-process seqlock stress test: a writer floods the tick ring while readers hunt for torn records.

Run:  .venv\\Scripts\\python.exe -m tests.ipc_stress [--seconds 5]

Every published record is self-describing (all fields derived from its sequence number), so a
reader can prove whether a copy it accepted is internally consistent. PASS = zero inconsistent
records accepted. Also reports writer throughput and how many records readers lost to lapping.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time

import numpy as np

from ipc.cpu_topology import l3_groups, pin_current_process
from ipc.shm_ring import TICK_DTYPE, SegmentSpec, SeqlockRing, unique_segment_name

CAPACITY = 1 << 14


def _make(seq: int) -> np.void:
    rec = np.zeros((), dtype=TICK_DTYPE)
    rec["ts_ns"] = seq * 11
    rec["slot"] = seq * 13
    rec["mint"] = (seq % 251).to_bytes(1, "little") * 32
    rec["trader"] = ((seq * 7) % 251).to_bytes(1, "little") * 32
    rec["v_sol"] = seq * 3
    rec["v_tok"] = seq * 5
    rec["real_sol"] = seq * 17
    rec["real_tok"] = seq * 19
    rec["sol_amount"] = seq * 23
    rec["token_amount"] = seq * 29
    rec["flags"] = seq & 0xFFFF
    rec["source"] = seq & 0xFF
    return rec


def _consistent(rec: np.void) -> bool:
    seq = int(rec["ts_ns"]) // 11
    if seq <= 0:
        return False
    return (
        int(rec["slot"]) == seq * 13
        and bytes(rec["mint"]) == (seq % 251).to_bytes(1, "little") * 32
        and bytes(rec["trader"]) == ((seq * 7) % 251).to_bytes(1, "little") * 32
        and int(rec["v_sol"]) == seq * 3
        and int(rec["v_tok"]) == seq * 5
        and int(rec["real_sol"]) == seq * 17
        and int(rec["real_tok"]) == seq * 19
        and int(rec["sol_amount"]) == seq * 23
        and int(rec["token_amount"]) == seq * 29
        and int(rec["flags"]) == seq & 0xFFFF
        and int(rec["source"]) == seq & 0xFF
    )


def _writer(spec: SegmentSpec, seconds: float, cpus: list[int], out: mp.Queue) -> None:
    pin_current_process(cpus)
    ring = SeqlockRing(spec)
    prebuilt = [_make(s) for s in range(1, 4097)]
    end = time.perf_counter() + seconds
    written = 0
    while time.perf_counter() < end:
        for _ in range(256):
            seq = ring.head + 1
            rec = prebuilt[(seq - 1) % 4096].copy() if seq <= 4096 else _make(seq)
            ring.publish(rec)
            written += 1
    out.put(("writer", written))
    ring.close()


def _reader(spec: SegmentSpec, seconds: float, cpus: list[int], out: mp.Queue) -> None:
    pin_current_process(cpus)
    ring = SeqlockRing(spec)
    last = 0
    accepted = bad = lost_total = 0
    end = time.perf_counter() + seconds + 0.2
    while time.perf_counter() < end:
        last, records, lost = ring.read_since(last, max_records=2048)
        lost_total += lost
        for rec in records:
            accepted += 1
            if not _consistent(rec):
                bad += 1
    out.put(("reader", accepted, bad, lost_total))
    ring.close()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=5.0)
    args = parser.parse_args()
    groups = l3_groups()
    print(f"L3 groups detected: {[f'{g[0]}-{g[-1]}' for g in groups]}")
    spec = SegmentSpec(unique_segment_name("stress"), CAPACITY, "tick")
    owner = SeqlockRing(spec, create=True)  # supervisor role: owns the segment for the whole run
    out: mp.Queue = mp.Queue()
    fast = groups[0]
    procs = [
        mp.Process(target=_writer, args=(spec, args.seconds, fast[:2], out)),
        mp.Process(target=_reader, args=(spec, args.seconds, fast[2:4] or fast, out)),
        mp.Process(target=_reader, args=(spec, args.seconds, (groups[-1][:2]), out)),  # cross-CCD reader
    ]
    for proc in procs:
        proc.start()
    results = [out.get(timeout=args.seconds + 30) for _ in procs]
    for proc in procs:
        proc.join(timeout=10)
    owner.close()
    written = next(r[1] for r in results if r[0] == "writer")
    print(f"writer: {written:,} records in {args.seconds:.1f}s = {written / args.seconds:,.0f} rec/s")
    total_bad = 0
    for r in results:
        if r[0] == "reader":
            _, accepted, bad, lost = r
            total_bad += bad
            print(f"reader: accepted {accepted:,}, inconsistent {bad}, lost to lapping {lost:,}")
    print("PASS: no torn record was ever accepted" if total_bad == 0 else f"FAIL: {total_bad} torn records accepted")
    return 0 if total_bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
