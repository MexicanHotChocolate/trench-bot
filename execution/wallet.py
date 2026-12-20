"""The bot's paper wallet key (Solana CLI JSON keypair format: a list of 64 byte values).

Paper mode signs with it too (``simulateTransaction`` with ``sigVerify=true`` needs a real
signature and a funded fee payer), so paper and live use the identical signing path. The file
lives in ``keys/`` (git-ignored) and is never logged. Never put your main wallet here.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from solders.keypair import Keypair


def load_or_create_burner(path: Path) -> tuple[Keypair, bool]:
    """Return (keypair, created). Creates a fresh keypair file on first use."""
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list) or len(data) != 64:
            raise ValueError(f"{path} is not a 64-byte Solana keypair file")
        return Keypair.from_bytes(bytes(data)), False
    keypair = Keypair()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(list(bytes(keypair))), encoding="utf-8")
    os.replace(tmp, path)
    return keypair, True
