"""A small transformer in plain NumPy: forward, backward and Adam, nothing hidden.

It reads the trades of one coin the way a language model reads words. Each trade is a few small numbers (radar/events.py), each number picks a row
from its own table, the rows are added up, and attention layers look back at everything that happened before. Two things come out after every
trade: a guess at the next trade (how it learns what normal and staged trading looks like, no labels needed), and its answers to a few yes-or-no
questions, like "will this coin crash?" (radar/train.py).

The gradients are written by hand; tests/offline_checks.py compares them with numerical ones.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

Array = np.ndarray


@dataclass(frozen=True, slots=True)
class Shape:
    """How big everything is."""

    inputs: tuple[int, ...]  # number of possible values of each input number
    outputs: tuple[int, ...]  # ...of each number of the next trade it guesses
    length: int = 128  # trades it can look back at
    width: int = 48
    heads: int = 4
    layers: int = 2
    questions: int = 3  # yes-or-no answers after every trade


def softmax(x: Array) -> Array:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def sigmoid(x: Array) -> Array:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


class Transformer:
    def __init__(self, shape: Shape, seed: int = 0) -> None:
        self.shape, rng = shape, np.random.default_rng(seed)
        d, scale = shape.width, 0.6 / np.sqrt(shape.width)

        def table(rows: int, cols: int, s: float = 1.0) -> Array:
            return (rng.standard_normal((rows, cols)) * scale * s).astype(np.float32)

        self.p: dict[str, Array] = {f"in{i}": table(n, d) for i, n in enumerate(shape.inputs)}
        self.p["place"] = table(shape.length, d, 0.5)
        for n in range(shape.layers):
            for name in "qkvo":
                self.p[f"{n}{name}"] = table(d, d, 0.5 if name == "o" else 1.0)
            self.p[f"{n}a"], self.p[f"{n}ab"], self.p[f"{n}b"] = table(d, 2 * d), np.zeros(2 * d, np.float32), table(2 * d, d, 0.5)
            self.p[f"{n}n1"], self.p[f"{n}n2"] = np.ones(d, np.float32), np.ones(d, np.float32)
        self.p["norm"] = np.ones(d, np.float32)
        for i, n in enumerate(shape.outputs):
            self.p[f"out{i}"], self.p[f"out{i}b"] = table(d, n), np.zeros(n, np.float32)
        self.p["ask"], self.p["askb"] = np.zeros((d, shape.questions), np.float32), np.zeros(shape.questions, np.float32)

    @property
    def size(self) -> int:
        return sum(a.size for a in self.p.values())

    # ------------------------------------------------------------------ forward

    def forward(self, ids: Array, *, drop: float = 0.0, rng: np.random.Generator | None = None) -> tuple[list[Array], Array, list[Any]]:
        """ids (coins, trades, inputs) -> guesses at the next trade, a score for every question after every trade, and what the backward pass needs."""
        p, s = self.p, self.shape
        coins, length, _ = ids.shape
        memo: list[Any] = []

        def dropped(x: Array) -> tuple[Array, Array | None]:
            if drop <= 0 or rng is None:
                return x, None
            keep = (rng.random(x.shape) >= drop).astype(np.float32) / (1.0 - drop)
            return x * keep, keep

        x = p["place"][:length] + sum(p[f"in{i}"][ids[:, :, i]] for i in range(len(s.inputs)))
        x, keep = dropped(x)
        memo.append(keep)
        size = s.width // s.heads
        future = np.triu(np.full((length, length), -1e9, np.float32), 1)
        for n in range(s.layers):
            y, m1 = _norm(x, p[f"{n}n1"])
            q, k, v = ((y @ p[f"{n}{name}"]).reshape(coins, length, s.heads, size).transpose(0, 2, 1, 3) for name in "qkv")
            look = softmax(q @ k.transpose(0, 1, 3, 2) / math.sqrt(size) + future)
            seen = (look @ v).transpose(0, 2, 1, 3).reshape(coins, length, s.width)
            out, keep1 = dropped(seen @ p[f"{n}o"])
            x = x + out
            z, m2 = _norm(x, p[f"{n}n2"])
            wide = z @ p[f"{n}a"] + p[f"{n}ab"]
            on = wide > 0
            out, keep2 = dropped((wide * on) @ p[f"{n}b"])
            x = x + out
            memo.append((y, m1, q, k, v, look, seen, keep1, z, m2, wide, on, keep2))
        h, m = _norm(x, p["norm"])
        memo.append((h, m))
        return [h @ p[f"out{i}"] + p[f"out{i}b"] for i in range(len(s.outputs))], h @ p["ask"] + p["askb"], memo

    # ------------------------------------------------------------------ backward

    def backward(self, ids: Array, d_next: Sequence[Array], d_ask: Array, memo: list[Any]) -> dict[str, Array]:
        """From the slopes at the outputs to the slope of every parameter."""
        p, s = self.p, self.shape
        coins, length, _ = ids.shape
        g: dict[str, Array] = {}
        h, m = memo[-1]
        flat = h.reshape(-1, s.width)
        dh = d_ask @ p["ask"].T
        g["ask"], g["askb"] = flat.T @ d_ask.reshape(-1, s.questions), d_ask.sum((0, 1))
        for i, d_out in enumerate(d_next):
            dh = dh + d_out @ p[f"out{i}"].T
            g[f"out{i}"], g[f"out{i}b"] = flat.T @ d_out.reshape(-1, d_out.shape[-1]), d_out.sum((0, 1))
        dx, g["norm"] = _norm_back(dh, m, p["norm"])
        size = s.width // s.heads
        for n in reversed(range(s.layers)):
            y, m1, q, k, v, look, seen, keep1, z, m2, wide, on, keep2 = memo[n + 1]
            d_out = dx if keep2 is None else dx * keep2
            g[f"{n}b"] = (wide * on).reshape(-1, 2 * s.width).T @ d_out.reshape(-1, s.width)
            d_wide = (d_out @ p[f"{n}b"].T) * on
            g[f"{n}a"], g[f"{n}ab"] = z.reshape(-1, s.width).T @ d_wide.reshape(-1, 2 * s.width), d_wide.sum((0, 1))
            back, g[f"{n}n2"] = _norm_back(d_wide @ p[f"{n}a"].T, m2, p[f"{n}n2"])
            dx = dx + back
            d_out = dx if keep1 is None else dx * keep1
            g[f"{n}o"] = seen.reshape(-1, s.width).T @ d_out.reshape(-1, s.width)
            d_seen = (d_out @ p[f"{n}o"].T).reshape(coins, length, s.heads, size).transpose(0, 2, 1, 3)
            d_look = d_seen @ v.transpose(0, 1, 3, 2)
            d_score = look * (d_look - (d_look * look).sum(-1, keepdims=True)) / math.sqrt(size)
            parts = {"q": d_score @ k, "k": d_score.transpose(0, 1, 3, 2) @ q, "v": look.transpose(0, 1, 3, 2) @ d_seen}
            dy = np.zeros_like(y)
            for name, part in parts.items():
                part = part.transpose(0, 2, 1, 3).reshape(coins, length, s.width)
                g[f"{n}{name}"] = y.reshape(-1, s.width).T @ part.reshape(-1, s.width)
                dy += part @ p[f"{n}{name}"].T
            back, g[f"{n}n1"] = _norm_back(dy, m1, p[f"{n}n1"])
            dx = dx + back
        if memo[0] is not None:
            dx = dx * memo[0]
        g["place"] = np.zeros_like(p["place"])
        g["place"][:length] = dx.sum(0)
        for i, rows in enumerate(s.inputs):
            picked = np.zeros((rows, coins * length), dx.dtype)  # which trades used which row of the table
            picked[ids[:, :, i].ravel(), np.arange(coins * length)] = 1
            g[f"in{i}"] = picked @ dx.reshape(-1, s.width)
        return g

    # ------------------------------------------------------------------ learning

    def loss(self, ids: Array, real: Array, truth: Array, weight: Array, share: Sequence[float], *, drop: float = 0.0,
             rng: np.random.Generator | None = None) -> tuple[float, Array, dict[str, Array]]:
        """``real`` is 1 where a trade exists. ``truth`` (0 or 1) and ``weight`` (0 = the answer is unknown) are (coins, trades, questions), ``share`` is
        how much each question counts. Returns the loss for guessing the next trade, the one for every question, and the slopes of all together."""
        nexts, answers, memo = self.forward(ids, drop=drop, rng=rng)
        has_next = real[:, 1:]
        many = max(1.0, float(has_next.sum()))
        guess, d_next = 0.0, []
        for i, score in enumerate(nexts):
            chance, after = softmax(score[:, :-1]), ids[:, 1:, i]
            picked = np.take_along_axis(chance, after[:, :, None], -1)[:, :, 0]
            guess -= float((np.log(picked + 1e-9) * has_next).sum()) / many
            d = np.zeros_like(score)
            d[:, :-1] = chance
            np.put_along_axis(d[:, :-1], after[:, :, None], (picked - 1.0)[:, :, None], -1)
            d[:, :-1] *= has_next[:, :, None] / many
            d_next.append(d)
        chance, total = sigmoid(answers), np.maximum(1e-9, weight.sum((0, 1)))
        wrong = -(np.log(np.where(truth > 0, chance, 1.0 - chance) + 1e-9) * weight).sum((0, 1)) / total
        d_ask = ((chance - truth) * weight / total * np.asarray(share)).astype(answers.dtype)
        return guess, wrong, self.backward(ids, d_next, d_ask, memo)

    # ------------------------------------------------------------------ files

    def save(self, path: Any, **more: Any) -> None:
        np.savez_compressed(path, **{f"p_{k}": v.astype(np.float16) for k, v in self.p.items()},
                            shape=np.array([len(self.shape.inputs), *self.shape.inputs, *self.shape.outputs]),
                            sizes=np.array([self.shape.length, self.shape.width, self.shape.heads, self.shape.layers, self.shape.questions]), **more)

    @classmethod
    def load(cls, path: Any) -> Transformer:
        with np.load(path) as z:
            n, *values = (int(v) for v in z["shape"])
            length, width, heads, layers, questions = (int(v) for v in z["sizes"])
            model = cls(Shape(tuple(values[:n]), tuple(values[n:]), length, width, heads, layers, questions))
            model.p = {k[2:]: z[k].astype(np.float32) for k in z.files if k.startswith("p_")}
        return model


def _norm(x: Array, gain: Array) -> tuple[Array, tuple[Array, Array]]:
    """Every trade's row gets the same size, so that no layer can drown out another."""
    size = np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
    return x / size * gain, (x, size)


def _norm_back(d: Array, memo: tuple[Array, Array], gain: Array) -> tuple[Array, Array]:
    x, size = memo
    d_gain = (d * x / size).reshape(-1, x.shape[-1]).sum(0)
    d = d * gain
    return d / size - x * (d * x).mean(-1, keepdims=True) / size**3, d_gain


class Adam:
    """Each parameter takes steps of its own size, and big jumps are cut."""

    def __init__(self, params: Mapping[str, Array], lr: float = 3e-3, decay: float = 0.01) -> None:
        self.lr, self.decay, self.t = lr, decay, 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, Array], grads: Mapping[str, Array], lr: float | None = None, clip: float = 1.0) -> None:
        self.t += 1
        lr = self.lr if lr is None else lr
        length = float(np.sqrt(sum(float((g * g).sum()) for g in grads.values())))
        cut = min(1.0, clip / (length + 1e-9))
        for k, g in grads.items():
            g = g * cut
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.99 * self.v[k] + 0.01 * g * g
            step = self.m[k] / (1 - 0.9**self.t) / (np.sqrt(self.v[k] / (1 - 0.99**self.t)) + 1e-8)
            params[k] -= (lr * (step + (self.decay * params[k] if params[k].ndim > 1 else 0.0))).astype(np.float32)
