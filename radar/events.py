"""Trades -> the small numbers the crash radar reads. No wallet address ever gets in: it only sees how wallets behave inside this one coin.

A raw trade is (buy 0/1, SOL, slots since the trade before, who, share of its coins sold, curve progress %, slots since the launch, wallets so far,
how many of them have sold, app), where who is 0 = a wallet that is new to this coin, 1 = one that traded it before, 2 = the coin's creator, and app
is the program the trade went through (0 = unknown). Real people use trading apps, somebody with 200 wallets mostly does not.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np

RAW = ("buy", "sol", "gap", "who", "part", "progress", "age", "wallets", "sellers", "app")
SOL_EDGES = np.array([.002, .005, .01, .02, .04, .07, .1, .15, .2, .3, .4, .55, .75, 1., 1.35, 1.8, 2.4, 3.2, 4.5, 6.5, 10., 16., 25.])
GAP_EDGES = np.array([.5, 1.5, 2.5, 4.5, 8.5, 16.5, 40.5, 120.5, 500.5])
PART_EDGES = np.array([.001, .2, .5, .9, .999])
PROGRESS_EDGES = np.array([1., 2.5, 5., 7.5, 10., 13., 16., 20., 25., 30., 35., 40., 47., 54., 62., 70., 78., 86., 94.])
AGE_EDGES = np.array([.5, 5., 15., 40., 90., 180., 350., 700., 1400., 3000., 8000.])
WALLET_EDGES = np.array([8., 15., 25., 40., 60., 85., 120., 170., 240., 340., 500.])
SELLER_EDGES = np.array([.01, .04, .08, .13, .2, .28, .37, .48, .6, .75])
APPS = ("6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P", "FLASHX8DrLbgeR8FcfNV1F5krxYcYMUdBkrP1EPBtxB9", "6Vo3245eszAb5wuqEMw8mGdbfRUdKbHhDHP5LcaGuTAB",  # 1 = pump.fun itself
        "GMgnVFR8Jb39LoXsEVzb3DvBy3ywCmdmJquHUy1Lrkqb", "L2TExMFKdjpN9kozasaurPirfHy9P8sbXoAN1qA3S95", "term9YPb9mzAsABaqN71A4xdbxHmpBNZavpBiQKZzN3",
        "DF1ow4tspfHX9JwWJsAb9epbkA8hmpSEAtxXy1V27QBH", "JUP6LkbZbjS1jKKwapdHNy74zcZ3tLUZoi5QNyVTaV4")
OTHER_APP = len(APPS) + 1
_CODE = {program: n + 1 for n, program in enumerate(APPS)}
_HELPERS = {"ComputeBudget111111111111111111111111111111", "11111111111111111111111111111111", "ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL",
            "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA", "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb"}
_STARTED = re.compile(r"^Program (\w+) invoke \[1\]")
INPUTS = (6, len(SOL_EDGES) + 1, len(GAP_EDGES) + 1, len(PART_EDGES) + 1, len(PROGRESS_EDGES) + 1, len(AGE_EDGES) + 1, 2, len(WALLET_EDGES) + 1,
          len(SELLER_EDGES) + 1, OTHER_APP + 1)
OUTPUTS = INPUTS[:3]  # of the next trade it guesses who does what, how much and how soon


def app_of(logs: Iterable[str]) -> int:
    """The first program a transaction called, apart from the housekeeping ones."""
    for line in logs:
        if (m := _STARTED.match(line)) and m.group(1) not in _HELPERS:
            return _CODE.get(m.group(1), OTHER_APP)
    return 0


def tokens(raw: np.ndarray) -> np.ndarray:
    """(trades, 10 raw numbers) -> (trades, 10 small whole numbers)."""
    raw = np.asarray(raw, np.float64).reshape(-1, len(RAW))
    buy, sol, gap, who, part, progress, age, wallets, sellers, app = raw.T
    tenths = sol * 10
    return np.stack([(who + 3 * (buy < .5)).astype(int), np.digitize(sol, SOL_EDGES), np.digitize(gap, GAP_EDGES),
                     np.where(buy > .5, 0, np.digitize(part, PART_EDGES)), np.digitize(progress, PROGRESS_EDGES), np.digitize(age, AGE_EDGES),
                     (np.abs(tenths - np.round(tenths)) < .01).astype(int), np.digitize(wallets, WALLET_EDGES),
                     np.digitize(sellers / np.maximum(1, wallets), SELLER_EDGES), app.astype(int)], -1)


def raw_trades(wallet: np.ndarray, sol: np.ndarray, gap: np.ndarray, part: np.ndarray, progress: np.ndarray, app: np.ndarray | None = None,
               creator: int = 0) -> np.ndarray:
    """The ten raw numbers of every trade. ``wallet`` is just a count (0 = the first wallet in this coin), ``sol`` is below zero for a sale."""
    rows, seen, sold = [], set(), set()
    for w, s, part_sold in zip(np.asarray(wallet).tolist(), np.asarray(sol).tolist(), np.asarray(part).tolist(), strict=True):
        who = 2 if w == creator else 1 if w in seen else 0
        seen.add(w)
        if s <= 0:
            sold.add(w)
        rows.append((float(s > 0), abs(s), who, 0.0 if s > 0 else part_sold, len(seen), len(sold)))
    buy, size, who, part_sold, wallets, sellers = np.array(rows, np.float64).reshape(-1, 6).T
    return np.stack([buy, size, gap, who, part_sold, progress, np.cumsum(gap), wallets, sellers, np.zeros(len(buy)) if app is None else app], -1)
