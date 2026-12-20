"""CPU topology detection and process pinning.

On a Ryzen 9 7900X the two CCDs each own a 32 MB L3 cache. Pinning latency-critical processes to
one CCD and the AI/tournament processes to the other avoids cross-CCD cache traffic. Rather than
assuming Windows numbers CCD0 as logical CPUs 0-11, the L3 groups are read from the OS
(``GetLogicalProcessorInformationEx``, RelationCache). Falls back to splitting the CPUs in halves.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
from collections.abc import Sequence

import psutil

logger = logging.getLogger("trench.cpu")

_RELATION_CACHE = 2


def l3_groups() -> list[list[int]]:
    """Logical CPU indices grouped by shared L3 cache (one group per CCD on Ryzen)."""
    if sys.platform == "win32":
        try:
            groups = _windows_l3_groups()
            if groups:
                return groups
        except OSError as exc:
            logger.debug("GetLogicalProcessorInformationEx failed: %s", exc)
    count = os.cpu_count() or 1
    half = max(1, count // 2)
    return [list(range(0, half)), list(range(half, count))] if count > 1 else [[0]]


def _windows_l3_groups() -> list[list[int]]:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    length = ctypes.c_uint32(0)
    kernel32.GetLogicalProcessorInformationEx(_RELATION_CACHE, None, ctypes.byref(length))
    buffer = ctypes.create_string_buffer(length.value)
    if not kernel32.GetLogicalProcessorInformationEx(_RELATION_CACHE, buffer, ctypes.byref(length)):
        raise OSError(ctypes.get_last_error(), "GetLogicalProcessorInformationEx")
    raw = buffer.raw
    groups: list[list[int]] = []
    offset = 0
    while offset < length.value:
        relationship = int.from_bytes(raw[offset : offset + 4], "little")
        size = int.from_bytes(raw[offset + 4 : offset + 8], "little")
        if size == 0:
            break
        if relationship == _RELATION_CACHE:
            level = raw[offset + 8]
            if level == 3:
                # CACHE_RELATIONSHIP: ... Reserved[18], GroupCount(WORD) @38, GroupMask(GROUP_AFFINITY) @40
                mask = int.from_bytes(raw[offset + 40 : offset + 48], "little")
                processor_group = int.from_bytes(raw[offset + 48 : offset + 50], "little")
                cpus = [processor_group * 64 + bit for bit in range(64) if mask >> bit & 1]
                if cpus:
                    groups.append(cpus)
        offset += size
    return groups


def pin_current_process(cpus: Sequence[int]) -> list[int]:
    """Restrict this process to ``cpus`` (silently ignores CPUs that do not exist). Returns the applied set."""
    available = set(range(psutil.cpu_count(logical=True) or 1))
    chosen = [cpu for cpu in cpus if cpu in available]
    if not chosen:
        return []
    try:
        psutil.Process().cpu_affinity(chosen)
    except (psutil.Error, OSError) as exc:
        logger.warning("Could not pin process to %s: %s", chosen, exc)
        return []
    return chosen


def plan_affinity(roles: Sequence[str]) -> dict[str, list[int]]:
    """Map process roles to CPU sets: latency-critical roles on the first L3 group, the rest on the second.

    Roles: ``ingest``, ``math``, ``exec`` (latency-critical) and ``brain``, ``tournament``, ``ui``.
    """
    groups = l3_groups()
    fast = groups[0]
    slow = groups[1] if len(groups) > 1 else groups[0]
    fast_split = {"ingest": fast[: max(1, len(fast) // 6)], "exec": fast[-max(1, len(fast) // 6) :]}
    fast_split["math"] = [c for c in fast if c not in fast_split["ingest"] and c not in fast_split["exec"]] or fast
    third = max(1, len(slow) // 3)
    slow_split = {"brain": slow[:third], "tournament": slow[third : 2 * third] or slow, "ui": slow[2 * third :] or slow}
    plan = {**fast_split, **slow_split}
    return {role: plan.get(role, list(range(psutil.cpu_count() or 1))) for role in roles}
