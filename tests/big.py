"""big/: a coin becomes the right lesson, and a big model only wins if it deserves it. Called by tests/offline_checks.py. The part with PyTorch only runs if it's installed."""

from __future__ import annotations

import importlib.util
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from big.lessons import (
    CRASH,
    HEAD,
    LONGEST,
    PAY_SCALE,
    PAYS,
    WALLET,
    batch,
    lessons,
    seen,
    words,
)
from pilot import train as pilot
from pilot.look import results
from radar import train as radar

Check = Callable[[str, bool], None]


def check_big(check: Check) -> None:
    with np.load(radar.HERE / "coins.npz") as z:
        d = {k: z[k] for k in z.files}
    ends = np.cumsum(d["trades"])
    some = np.sort(np.r_[np.flatnonzero(d["crash"] & d["from_birth"])[:6], np.flatnonzero(~d["crash"] & d["from_birth"] & (d["trades"] > 30))[:20], np.flatnonzero(d["trades"] > 900)[:2]])
    some = some[np.unique(d["start"][some], return_index=True)[1]]  # two launches in the same second would mix up the comparison
    part = {k: np.concatenate([v[ends[i] - d["trades"][i]:ends[i]] for i in some]) if len(v) == ends[-1] else v[some] for k, v in d.items()}
    coins, old, buys = lessons(part), {c["start"]: c for c in radar.unpack(part)}, {c["start"]: c for c in pilot.unpack(part)}
    check("big: a lesson asks what the radar learns, about the same trades", all((x.ids == old[x.start]["ids"]).all() and (x.truth[:, CRASH] == x.crash).all() and (x.truth[:, WALLET] == old[x.start]["crew"]).all() and not x.counts[:7, CRASH].any() for x in coins)
          and sum(x.crash for x in coins) == 6)
    x = max((x for x in coins if x.start in buys and x.born), key=lambda x: x.counts[:, PAYS].sum())
    at = np.flatnonzero(x.counts[:, PAYS])
    right = np.mean([pilot.growth(results(buys[x.start]["raw"], at, s)) for s in pilot.TEACH_S], 0) / PAY_SCALE
    check("big: and what the pilot learns, only at the moments it would have looked", len(at) > 3 and np.allclose(x.truth[at, PAYS], right, atol=1e-5) and set(at) <= set(buys[x.start]["at"]))
    check("big: of a long coin it sees the first trades and the newest", (seen(40) == np.arange(40)).all() and len(seen(900)) == LONGEST and seen(900)[HEAD - 1] == HEAD - 1 and seen(900)[HEAD] == 900 - LONGEST + HEAD and seen(900)[-1] == 899
          and (words(old[x.start]["raw"]) == x.ids[seen(len(x.ids))]).all())
    ids, real, truth, counts = batch(coins, np.random.default_rng(0))
    asked = counts.sum(1)
    check("big: every coin counts the same, however long it lived, and what isn't there isn't asked", np.allclose(asked[[c.born for c in coins], CRASH], 1.0, atol=1e-5) and not counts[real == 0].any() and not ids[real == 0].any() and ids.shape[1] <= LONGEST and truth.shape == counts.shape)
    if all(importlib.util.find_spec(m) for m in ("torch", "transformers", "peft", "safetensors")):
        _with_torch(check, coins)


def _with_torch(check: Check, coins: list) -> None:
    import torch

    from big.judge import verdict
    from big.model import TINY, Big
    from big.train import question_loss, train

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        file = Path(tmp) / "tiny.safetensors"
        torch.manual_seed(0)
        model = Big(TINY, dtype=torch.float32)
        ids, real, truth, counts = (torch.from_numpy(a) for a in batch(coins[:8], np.random.default_rng(0)))
        before = float(question_loss(model(ids, real)[0], truth, counts))
        stopped = train(model, coins, file, first_steps=2, steps=14, coins_a_step=8, at_once=4)
        again, facts = Big.load(file, torch.float32)
        model.to("cpu").eval()  # it learns on the graphics card if there is one
        again.eval()
        with torch.no_grad():
            said = model(ids, real)[0]
            same = torch.allclose(said, again(ids, real)[0], atol=1e-5)
            after = float(question_loss(said, truth, counts))
            later = ids.clone()
            later[:, 20:] = 0
            blind = torch.allclose(model(later, real)[0][:, :20], said[:, :20], atol=1e-5)
    whole, learning = model.size()
    check("big: the miniature learns, never looks ahead, and is the same after it was saved", after < before and same and blind and facts["step"] == stopped == 16 and learning < whole)
    check("big: it only wins if it beats the small net and its own twin with random numbers", verdict(0.94, 0.935, None).startswith("Not worth it") and "--fresh" in verdict(0.95, 0.93, None) and "it's the size" in verdict(0.95, 0.93, 0.945) and verdict(0.95, 0.93, 0.94).startswith("Worth it"))
