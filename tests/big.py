"""big/: a coin becomes the right lesson, and a big model only wins if it deserves it. Called by tests/offline_checks.py. The part with PyTorch only runs if it's installed."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import site
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

import numpy as np

from big import forecast, together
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
from big.table import duel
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
    home = Path(__file__).resolve().parents[1] / "big"
    r, page = json.loads((home / "table.json").read_text(encoding="utf-8")), (home / "README.md").read_text(encoding="utf-8")
    check("big: the page says how the table duel ended", all(f"| {int(n):,} | {r['trees'][n]:.1f}% | **{r['pretrained'][n]:.1f}%** |" in page for n in r["pretrained"]) and r["pretrained"]["3000"] > r["trees"]["29000"])
    rng = np.random.default_rng(0)
    x, asked_with = rng.normal(size=(500, 4)), []
    x[:, 2] = np.nan
    y = 3 * x[:, 0] + rng.normal(size=500)
    told = duel(x[:400], y[:400], x[400:], y[400:], {"knows it all": (100, 300), "has no idea": (100, 300)}, {"knows it all": lambda a, _b, q: (asked_with.append(a.copy()), 3 * q[:, 0])[1], "has no idea": lambda a, b, q: (asked_with.append(a.copy()), np.full(len(q), b.mean()))[1]})
    check("big: in the table duel everybody gets the same examples, and a number nobody knows is left out", [a.shape for a in asked_with] == [(100, 3), (300, 3)] * 2 and np.array_equal(asked_with[0], asked_with[2]) and np.array_equal(asked_with[1], asked_with[3])
          and min(told["knows it all"].values()) > 80 and max(told["has no idea"].values()) < 1)
    _together(check)
    _charts(check, [c for c in buys.values() if len(c["raw"]) > 30])
    if all(importlib.util.find_spec(m) for m in ("torch", "transformers", "peft", "safetensors")):
        _with_torch(check, coins)
        _kronos(check)


def _charts(check: Check, coins: list[pilot.Coin]) -> None:
    """What Chronos and Kronos get to see, and who wins (big/forecast.py)."""
    blind, right = True, True
    for c in coins:
        raw, at = c["raw"], int(c["at"][len(c["at"]) // 2])
        line, rows = forecast.seconds(raw, at), forecast.candles(raw, at)
        blind &= np.array_equal(line, forecast.seconds(raw[:at + 1], at), equal_nan=True) and np.array_equal(rows, forecast.candles(raw[:at + 1], at))
        spent = raw[:at + 1, 1][raw[:at + 1, 6] > raw[at, 6] - forecast.CANDLE_S * forecast.MOST / forecast.SLOT_S].sum()
        right &= abs(line[-1]) < 1e-6 and abs(rows[-1, 3] - 1) < 1e-6 and bool((rows[:, 1] >= rows[:, [0, 3]].max(1)).all() and (rows[:, 2] <= rows[:, [0, 3]].min(1)).all()) and np.isclose(rows[:, 5].sum(), spent, rtol=1e-3)
    check("big: a chart ends right now with the price 1, has every trade in it and nothing from later", len(coins) > 5 and blind and right)
    told = list(forecast.batches(np.array([1, 2, 1, 1, 2, 1]), 3))
    check("big: only coins that fit together are asked together, always the same number, and nobody is forgotten", [b.tolist() for b in told] == [[0, 2, 3], [5, 5, 5], [1, 4, 1]])
    seen, real = [], forecast.trees
    forecast.trees = lambda a, b, q: (seen.append((a[:, 0].max(), q[:, 0].min())), np.zeros(len(q)))[1]
    try:
        coin = np.repeat(np.arange(100), 2)
        asked, _ = forecast.walk(coin[:, None].astype(float), np.zeros(200), coin, 20)
    finally:
        forecast.trees = real
    check("big: the trees only learn from coins before the ones they are asked about", len(seen) == 4 and all(a < b for a, b in seen) and len(set(asked)) == len(asked) and coin[asked].min() == 52 and coin[asked].max() == 99)
    r, page = json.loads(forecast.OUT.read_text(encoding="utf-8")), (Path(__file__).resolve().parents[1] / "big" / "README.md").read_text(encoding="utf-8")
    rows = {"nothing": [r[d]["both"]["without"] for d in r], **{n: [r[d][k]["with"] for d in r] for n, k in (("Chronos-3", "chronos"), ("Kronos", "kronos"), ("both", "both"), ("Chronos-3, dealt wrong", "chronos, dealt wrong"), ("Kronos, dealt wrong", "kronos, dealt wrong"))}}
    check("big: the page says how the two chart models did", all(f"| {n} | {a:.2f}% | {b:.2f}% |" in page for n, (a, b) in rows.items()) and not any(forecast.verdict(r, n) for n in forecast.NAMES))
    good, bad = {"with": 24.0, "without": 23.0, "low": 0.4}, {"with": 23.0, "without": 23.0, "low": -0.5}
    check("big: a forecast only helps if it does on both days, and not if the wrong ones do too", forecast.verdict({"October": {"a": good, "a, dealt wrong": bad}, "December": {"a": good}}, "a")
          and not any(forecast.verdict({"October": {"a": x, "a, dealt wrong": y}, "December": {"a": z}}, "a") for x, y, z in ((bad, bad, good), (good, good, good), (good, bad, bad))))


def _together(check: Check) -> None:
    """Two that are wrong in different ways (big/together.py)."""
    rng = np.random.default_rng(0)
    coin = np.repeat(np.arange(400), 4)
    x = rng.normal(size=(len(coin), 3))
    x[:, 2] = np.nan
    d = {"x": x, "y": x[:, 0] + x[:, 1], "made": x[:, 0], "coin": coin, "ask": np.tile([True, False, True, False], 400)}
    honest = [(coin[a].max() < coin[b].min() and d["ask"][b].all()) for a, b in together.parts(d, 100)]
    widths = set()
    with contextlib.redirect_stdout(io.StringIO()):
        asked, said = together.walk(d, 100, {"one": lambda a, _b, q: (widths.add(a.shape[1]), q[:, 0])[1], "other": lambda _a, _b, q: q[:, 1]})
    both = (said["one"] + said["other"]) / 2
    r = forecast.more_known(d["y"][asked], coin[asked], said["one"], both)
    check("big: together they only get asked about later coins, each question once, and a number nobody knows is left out", len(honest) == 4 and all(honest) and len(set(asked)) == len(asked) == 360 and widths == {2})
    r2, page = json.loads(together.OUT.read_text(encoding="utf-8")), (Path(__file__).resolve().parents[1] / "big" / "README.md").read_text(encoding="utf-8")
    rows = [(n, *(f"{r2[d][k]['with']:.1f}%" for d in ("October", "December"))) for n, k in (("My trees", "trees"), ("Pretrained on tables", "pretrained"))]
    check("big: the page says what both know together, and that it still loses money", together.verdict(r2) and all(f"| {n} | {a} | {b} |" in page for n, a, b in rows) and "| Both together | **{:.1f}%** | **{:.1f}%** |".format(*(r2[d]["together"]["with"] for d in ("October", "December")))
          in page and "lost {:.1f}% in October and {:.1f}% in December, the trees' best {:.1f}% and {:.1f}%".format(*(-r2[d][k]["best"]["10%"] for k in ("together", "trees") for d in ("October", "December"))) in page)
    check("big: two that are wrong in different ways know more together, and that is measured right", r["low"] > 0 and abs(r["with"] - 75) < 5 and together.best(d["made"][asked], said["one"])["5%"] > together.best(d["made"][asked], said["other"])["5%"])


def _kronos(check: Check) -> None:
    import torch

    from big import kronos

    small = {"d_model": 16, "s1_bits": 4, "s2_bits": 4, "n_heads": 4, "ff_dim": 32, "d_in": 6, "n_enc_layers": 2, "n_dec_layers": 2, "n_layers": 2}
    torch.manual_seed(0)
    nets = kronos.Candles(small).eval(), kronos.Kronos(small).eval()
    rows, when = torch.rand(3, 30, 6) + 1, torch.ones(3, 30, 5, dtype=torch.long)
    long = torch.tensor([6, 15, 25])
    together = kronos.guess(nets, rows, long, when, 5, 2, top=0.0)
    alone = torch.cat([kronos.guess(nets, rows[i:i + 1, :n + 5], long[i:i + 1], when[i:i + 1, :n + 5], 5, 2, top=0.0) for i, n in enumerate(long.tolist())])
    later = rows.clone()
    for i, n in enumerate(long.tolist()):
        later[i, n:] = 999
    check("big: Kronos says the same about a coin alone and in a batch with older ones, and never looks at what comes later", together.shape == (3, 2, 5, 6) and torch.allclose(together, alone, atol=1e-4)
          and torch.allclose(together, kronos.guess(nets, later, long, when, 5, 2, top=0.0), atol=1e-4))


def _with_torch(check: Check, coins: list) -> None:
    import torch

    from big import judge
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
    if sys.platform == "win32" and sys.prefix != sys.base_prefix:
        import psutil

        other = str(Path(site.getusersitepackages()).parents[1]).lower()
        check("big: PyTorch takes no files from another Python on this PC", not [m.path for m in psutil.Process().memory_maps() if m.path.lower().startswith(other)])
    asked, out, real_everything = [], io.StringIO(), judge.everything
    judge.everything = lambda *_a, **_k: asked.append("loaded")
    try:
        with contextlib.redirect_stdout(out):
            missing = judge.main(["nofile.safetensors"])
            try:
                helped = judge.main(["--help"])
            except SystemExit as exc:
                helped = exc.code
    finally:
        judge.everything = real_everything
    check("big: the judge has a help page, and without a file it says so before it loads anything", missing == 1 and helped == 0 and not asked and "There is no file nofile.safetensors" in out.getvalue() and "usage:" in out.getvalue())
    check("big: it only wins if it beats the small net and its own twin with random numbers", verdict(0.94, 0.935, None).startswith("Not worth it") and "--fresh" in verdict(0.95, 0.93, None) and "it's the size" in verdict(0.95, 0.93, 0.945) and verdict(0.95, 0.93, 0.94).startswith("Worth it"))
