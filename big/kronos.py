"""Kronos, a model that learned from the candles of 45 stock exchanges and guesses the next ones. This is only the part that guesses.

Made from https://github.com/shiyu-coder/Kronos (commit 67b630e), with the names of its layers, so that its weights fit in. Its license:

MIT License. Copyright (c) 2025 ShiYu

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

MODEL, CANDLES = "NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base"
CLIP = 5.0  # no candle is further from the average than this many standard deviations
CLOCK = {"minute_embed": 60, "hour_embed": 24, "weekday_embed": 7, "day_embed": 32, "month_embed": 13}


class Norm(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * self.weight


def turned(x: Tensor, positions: int) -> Tensor:
    """Tells the attention where in the row a candle is, by turning its numbers."""
    size = x.shape[-1]
    angle = torch.arange(positions, device=x.device).float()[:, None] / 10000 ** (torch.arange(0, size, 2, device=x.device).float() / size)
    angle = torch.cat((angle, angle), -1)
    a, b = x.chunk(2, -1)
    return x * angle.cos() + torch.cat((-b, a), -1) * angle.sin()


class Attention(nn.Module):
    def __init__(self, size: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q_proj, self.k_proj, self.v_proj, self.out_proj = (nn.Linear(size, size) for _ in range(4))

    def forward(self, ask: Tensor, past: Tensor, seen: Tensor | None = None) -> Tensor:
        """Everybody only sees what came before, or what is in ``seen``."""
        q, k, v = (f(x).unflatten(-1, (self.heads, -1)).transpose(1, 2) for f, x in ((self.q_proj, ask), (self.k_proj, past), (self.v_proj, past)))
        many = q.shape[-2]
        return self.out_proj(F.scaled_dot_product_attention(turned(q, many), turned(k, many), v, attn_mask=seen, is_causal=seen is None).transpose(1, 2).flatten(2))


class Forward(nn.Module):
    def __init__(self, size: int, wide: int) -> None:
        super().__init__()
        self.w1, self.w3, self.w2 = nn.Linear(size, wide, bias=False), nn.Linear(size, wide, bias=False), nn.Linear(wide, size, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, size: int, heads: int, wide: int) -> None:
        super().__init__()
        self.norm1, self.self_attn, self.norm2, self.ffn = Norm(size), Attention(size, heads), Norm(size), Forward(size, wide)

    def forward(self, x: Tensor) -> Tensor:
        y = self.norm1(x)
        x = x + self.self_attn(y, y)
        return x + self.ffn(self.norm2(x))


class Candles(nn.Module):
    """Turns a candle into two words of 10 bits each, a rough one and a fine one, and back."""

    def __init__(self, c: dict[str, Any]) -> None:
        super().__init__()
        size, self.bits = c["d_model"], (c["s1_bits"], c["s2_bits"])
        self.embed, self.head = nn.Linear(c["d_in"], size), nn.Linear(size, c["d_in"])
        self.encoder = nn.ModuleList(Block(size, c["n_heads"], c["ff_dim"]) for _ in range(c["n_enc_layers"] - 1))
        self.decoder = nn.ModuleList(Block(size, c["n_heads"], c["ff_dim"]) for _ in range(c["n_dec_layers"] - 1))
        self.quant_embed, self.post_quant_embed = nn.Linear(size, sum(self.bits)), nn.Linear(sum(self.bits), size)

    def encode(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x = self.embed(x)
        for layer in self.encoder:
            x = layer(x)
        rough, fine = (self.quant_embed(x) > 0).long().split(self.bits, -1)
        return tuple((b << torch.arange(b.shape[-1], device=b.device)).sum(-1) for b in (rough, fine))  # type: ignore[return-value]

    def decode(self, rough: Tensor, fine: Tensor) -> Tensor:
        bits = torch.cat([(w[..., None] >> torch.arange(n, device=w.device)) & 1 for w, n in zip((rough, fine), self.bits, strict=True)], -1)
        x = self.post_quant_embed((bits.float() * 2 - 1) / sum(self.bits) ** 0.5)
        for layer in self.decoder:
            x = layer(x)
        return self.head(x)


class Kronos(nn.Module):
    """Reads the words of the candles so far and says how likely every next one is. The fine word is guessed after the rough one."""

    def __init__(self, c: dict[str, Any]) -> None:
        super().__init__()
        self.size = size = c["d_model"]
        self.embedding = nn.ModuleDict({"emb_s1": nn.Embedding(1 << c["s1_bits"], size), "emb_s2": nn.Embedding(1 << c["s2_bits"], size), "fusion_proj": nn.Linear(2 * size, size)})
        self.time_emb = nn.ModuleDict({name: nn.Embedding(many, size) for name, many in CLOCK.items()})
        self.transformer = nn.ModuleList(Block(size, c["n_heads"], c["ff_dim"]) for _ in range(c["n_layers"]))
        self.norm = Norm(size)
        self.dep_layer = nn.ModuleDict({"cross_attn": Attention(size, 4), "norm": Norm(size)})
        self.head = nn.ModuleDict({"proj_s1": nn.Linear(size, 1 << c["s1_bits"]), "proj_s2": nn.Linear(size, 1 << c["s2_bits"])})

    def read(self, rough: Tensor, fine: Tensor, clock: Tensor) -> Tensor:
        x = self.embedding["fusion_proj"](torch.cat((self.embedding["emb_s1"](rough), self.embedding["emb_s2"](fine)), -1) * math.sqrt(self.size))
        x = x + sum(self.time_emb[name](clock[..., i]) for i, name in enumerate(CLOCK))
        for layer in self.transformer:
            x = layer(x)
        return self.norm(x)

    def rough(self, x: Tensor, last: Tensor) -> Tensor:
        """What comes after candle number ``last`` of every row."""
        return self.head["proj_s1"](x[torch.arange(len(x), device=x.device), last])

    def fine(self, x: Tensor, last: Tensor, rough: Tensor) -> Tensor:
        seen = torch.arange(x.shape[1], device=x.device) <= last[:, None]
        now = x[torch.arange(len(x), device=x.device), last][:, None]
        return self.head["proj_s2"](self.dep_layer["norm"](now + self.dep_layer["cross_attn"](self.embedding["emb_s1"](rough), x, seen[:, None, None]))[:, 0])


def load(device: str, name: str = MODEL, words: str = CANDLES) -> tuple[Candles, Kronos]:
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file

    out = []
    for kind, repo in ((Candles, words), (Kronos, name)):
        home = Path(snapshot_download(repo, allow_patterns=["*.json", "*.safetensors"]))
        net = kind(json.loads((home / "config.json").read_text(encoding="utf-8")))
        missing, extra = net.load_state_dict(load_file(home / "model.safetensors"), strict=False)
        extra = [k for k in extra if not k.startswith(("tokenizer.bsq.", "post_quant_embed_pre.")) and not k.endswith("rotary.inv_freq")]  # only needed for its training, or worked out here
        if missing or extra:
            raise ValueError(f"These weights don't fit: {missing[:3]} {extra[:3]}")
        out.append(net.to(device).eval())
    return out[0], out[1]  # type: ignore[return-value]


def drawn(logits: Tensor, top: float, dice: torch.Generator | None) -> Tensor:
    """One word, by chance, but only from the likely ones that together make up ``top``. With ``top`` 0 it's always the likeliest."""
    p, which = logits.float().softmax(-1).sort(-1, descending=True)
    p = p.masked_fill(p.cumsum(-1) - p > top, 0.0)
    p[:, 0] = p[:, 0].clamp(min=1e-9)
    return which.gather(-1, torch.multinomial(p, 1, generator=dice))


@torch.inference_mode()
def guess(nets: tuple[Candles, Kronos], candles: Tensor, long: Tensor, clock: Tensor, ahead: int, times: int, top: float = 0.9, dice: torch.Generator | None = None) -> Tensor:
    """``times`` possible futures of every row, each ``ahead`` candles long: (rows, times, ahead, 6). ``candles`` are open, high, low, close, volume and money
    (rows, room, 6). Only the first ``long`` of a row are real, and the room behind them has to be big enough for the future. ``clock`` has the time of all.

    It only ever looks back, so it doesn't matter what is in that room. That way coins of any age fit into one batch."""
    words, net = nets
    real = (torch.arange(candles.shape[1], device=candles.device) < long[:, None])[..., None]
    middle = (candles * real).sum(1, keepdim=True) / long[:, None, None]
    spread = ((candles - middle).pow(2) * real).sum(1, keepdim=True).div(long[:, None, None]).sqrt() + 1e-5
    rough, fine = (w.repeat_interleave(times, 0) for w in words.encode(((candles - middle) / spread).clamp(-CLIP, CLIP) * real))
    clock, long, row = clock.repeat_interleave(times, 0), long.repeat_interleave(times), torch.arange(len(rough), device=rough.device)
    for k in range(ahead):
        x, last = net.read(rough, fine, clock), long + k - 1
        next_rough = drawn(net.rough(x, last), top, dice)
        fine[row, last + 1] = drawn(net.fine(x, last, next_rough), top, dice)[:, 0]
        rough[row, last + 1] = next_rough[:, 0]
    future = long[:, None] + torch.arange(ahead, device=long.device)
    return words.decode(rough, fine)[row[:, None], future].unflatten(0, (-1, times)) * spread[:, None] + middle[:, None]
