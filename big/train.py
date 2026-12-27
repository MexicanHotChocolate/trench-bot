"""Teaches a big pretrained model to read trades.  python -m big.train  (hours, on a graphics card)

First it guesses the next trade on every coin there is, that needs no crashes. Then it learns the three questions. It leaves out the last quarter of every
day, which only judges it later (python -m big.judge). Stop it whenever you want with Ctrl+C, the next start goes on from there.

  --fresh     the same model with random numbers instead of the pretrained ones. Train both, otherwise you don't know if the pretraining was worth anything
  --base X    another model from Hugging Face, for example Qwen/Qwen3.5-2B-Base
  --hours H   stop after so many hours
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from big.lessons import CRASH, PAYS, WALLET, Lesson, batch, everything
from big.model import BASE, Big, device
from radar.events import OUTPUTS
from radar.train import BLOCKS, block_of, cut, even

HOME = Path(__file__).resolve().parents[1] / "data"
FIRST_STEPS, STEPS = 3000, 3000  # guessing the next trade, then the questions
COINS, AT_ONCE = 32, 8  # coins in one step, and how many of them fit into the memory together
SPEED = 2e-4
SHARES = (1.0, 0.5, 0.5)  # how much each question counts
SAVE_S = 600.0


def older(all_of_them: Sequence[Lesson]) -> tuple[list[Lesson], list[Lesson]]:
    """(to learn from, the last quarter of every day that only judges)"""
    named = [{"start": x.start, "crash": x.crash} for x in all_of_them if x.born]
    blocks = cut(named)
    last = [block_of(x.start, blocks) == BLOCKS - 1 for x in all_of_them]
    return [x for x, out in zip(all_of_them, last, strict=True) if not out], [x for x, out in zip(all_of_them, last, strict=True) if out and x.born]


class Draw:
    """Coins for one step: a third of them crash, and every day counts the same."""

    def __init__(self, coins: list[Lesson], rng: np.random.Generator) -> None:
        self.rng, self.groups = rng, []
        for crash in (True, False):
            group = [x for x in coins if x.born and x.crash == crash]
            weight = even([{"start": x.start} for x in group])
            self.groups.append((group, np.full(len(group), 1 / len(group)) if weight is None else weight / weight.sum()))
        self.all = coins

    def anything(self, many: int) -> list[Lesson]:
        return [self.all[i] for i in self.rng.integers(0, len(self.all), many)]

    def questions(self, many: int) -> list[Lesson]:
        crash = many // 3
        return [group[i] for (group, p), n in zip(self.groups, (crash, many - crash), strict=True) for i in self.rng.choice(len(group), n, p=p)]


def next_trade_loss(guess: torch.Tensor, ids: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    total, a, has = guess.new_zeros(()), 0, real[:, 1:].bool()
    for k, n in enumerate(OUTPUTS):
        total = total + functional.cross_entropy(guess[:, :-1, a:a + n][has], ids[:, 1:, k][has])
        a += n
    return total


def question_loss(said: torch.Tensor, truth: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    total = said.new_zeros(())
    for q, share in enumerate(SHARES):
        weight = counts[..., q].sum().clamp_min(1e-6)
        wrong = functional.binary_cross_entropy_with_logits(said[..., q], truth[..., q], reduction="none") if q in (CRASH, WALLET) else functional.huber_loss(said[..., PAYS], truth[..., PAYS], reduction="none")
        total = total + share * (wrong * counts[..., q]).sum() / weight
    return total


def train(model: Big, coins: list[Lesson], file: Path, *, first_steps: int = FIRST_STEPS, steps: int = STEPS, coins_a_step: int = COINS, at_once: int = AT_ONCE, hours: float = math.inf, begin: int = 0) -> int:
    """Returns after how many steps it stopped."""
    where = device()
    model.to(where)
    if where.type != "cpu":
        model.body.gradient_checkpointing_enable()  # needs a third more time and a lot less memory
        model.body.enable_input_require_grads()
    draw = Draw(coins, np.random.default_rng(begin))
    optimizer = torch.optim.AdamW(model.learning(), SPEED, weight_decay=0.01)
    everything_, began, saved, seen, shown = first_steps + steps, time.time(), time.time(), 0.0, begin
    model.train()
    step = begin
    try:
        for step in range(begin, everything_):
            first = step < first_steps
            done = step / first_steps if first else (step - first_steps) / steps
            for group in optimizer.param_groups:
                group["lr"] = SPEED * min(1.0, (step - begin + 1) / 50) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * done)))
            picked = draw.anything(coins_a_step) if first else draw.questions(coins_a_step)
            draw.rng.shuffle(picked)  # type: ignore[arg-type]
            for a in range(0, coins_a_step, at_once):
                ids, real, truth, counts = (torch.from_numpy(x).to(where) for x in batch(picked[a:a + at_once], draw.rng))
                with torch.autocast(where.type, torch.bfloat16, enabled=where.type != "cpu"):
                    said, guess = model(ids, real)
                loss = (next_trade_loss(guess.float(), ids, real) if first else question_loss(said.float(), truth, counts)) * at_once / coins_a_step
                loss.backward()
                seen += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(model.learning(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 25 == 0:
                left = (time.time() - began) / (step + 1 - begin) * (everything_ - step - 1)
                print(f"step {step + 1:,} of {everything_:,}, {'next trade' if first else 'questions'}: loss {seen / (step + 1 - shown):.3f}, {left / 3600:.1f} hours left", flush=True)
                seen, shown = 0.0, step + 1
            if time.time() - saved > SAVE_S or time.time() - began > hours * 3600:
                model.save(file, {"step": step + 1, "steps": everything_})
                saved = time.time()
                if time.time() - began > hours * 3600:
                    return step + 1
        step += 1
    except KeyboardInterrupt:
        print("stopped, the next start goes on from here")
    model.save(file, {"step": step, "steps": everything_})
    return step


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=BASE)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--hours", type=float, default=math.inf)
    parser.add_argument("--at-once", type=int, default=AT_ONCE, help="fewer if the graphics card runs out of memory")
    options = parser.parse_args()
    file = HOME / "big" / f"{options.base.split('/')[-1]}{'-fresh' if options.fresh else ''}.safetensors"
    began = time.time()
    coins, held = older(everything(HOME / "past"))
    print(f"{len(coins):,} coins to learn from, {sum(x.crash for x in coins)} of them crashed. {len(held):,} only judge. Ready after {time.time() - began:.0f} s", flush=True)
    model, facts = Big.load(file) if file.exists() else (Big(options.base, fresh=options.fresh), {"step": 0})
    whole, learning = model.size()
    print(f"{options.base}: {whole / 1e6:,.0f} million numbers, {learning / 1e6:,.1f} million of them learn, on {device()}", flush=True)
    step = train(model, coins, file, hours=options.hours, at_once=options.at_once, begin=int(facts["step"]))
    print(f"saved {file} after step {step:,}. How good it is:  python -m big.judge {file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
