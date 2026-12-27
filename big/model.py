"""A big pretrained language model that reads trades instead of text. Needs PyTorch, transformers and peft (big/README.md).

Its own dictionary gets thrown away. Every trade is one word: ten small tables, one for each number, and their rows are added up. The body of the model
stays as it was trained, only thin extra layers in between learn (LoRA), plus the tables and the answers. So of 1.4 billion numbers 6.7 million change.

``fresh`` builds the same model with random numbers in its body instead of the pretrained ones, and everything else stays the same. That's the most important
check: if the fresh one learns just as well, the model's knowledge from the internet was worth nothing here. In a paper about number series exactly that came
out (arxiv.org/abs/2406.16964).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn

from big.lessons import QUESTIONS
from radar.events import INPUTS, OUTPUTS

BASE = "Qwen/Qwen3-1.7B-Base"  # 1.72 billion numbers with its dictionary, 1.41 without, a 3.4 GB download, Apache 2.0
RANK = 16  # how thick the extra layers are
LAYERS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "out_proj"]  # where they go. The last two only exist in Qwen3.5
TINY = "tiny"  # a miniature with random numbers, to try out the code without a download


def device() -> torch.device:
    """An Intel Arc card, one from NVIDIA, or the processor."""
    if torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _body(base: str, fresh: bool, dtype: torch.dtype) -> nn.Module:
    from transformers import AutoConfig, AutoModel, Qwen3Config

    if base == TINY or fresh:
        config = Qwen3Config(vocab_size=8, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16) if base == TINY else AutoConfig.from_pretrained(base)
        with torch.random.fork_rng(devices=[]):  # always the same random numbers, because only what it learns gets saved
            torch.manual_seed(int(fresh))
            return AutoModel.from_config(getattr(config, "text_config", config), dtype=dtype)
    model = AutoModel.from_pretrained(base, dtype=dtype)
    return getattr(model, "language_model", model)  # some of them can also see pictures


class Big(nn.Module):
    def __init__(self, base: str = BASE, *, fresh: bool = False, rank: int = RANK, dtype: torch.dtype = torch.bfloat16) -> None:
        from peft import LoraConfig, get_peft_model

        super().__init__()
        self.base, self.fresh, self.rank = base, fresh, rank
        body = _body(base, fresh, dtype)
        width, spread = body.config.hidden_size, float(body.get_input_embeddings().weight.detach().float().std())
        body.set_input_embeddings(nn.Embedding(1, width, dtype=dtype))  # the old dictionary would only take up memory
        self.body = get_peft_model(body, LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=LAYERS, lora_dropout=0.05))
        self.tables = nn.ModuleList(nn.Embedding(n, width) for n in INPUTS)
        for table in self.tables:  # together as loud as the old words were
            nn.init.normal_(table.weight, std=spread / len(INPUTS) ** 0.5)
        self.answers, self.next = nn.Linear(width, len(QUESTIONS)), nn.Linear(width, sum(OUTPUTS))
        nn.init.zeros_(self.answers.weight)

    def forward(self, ids: torch.Tensor, real: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(coins, trades, 10) -> what it answers after every trade (3 questions), and its guess about the next one. It never looks ahead."""
        x = torch.stack([table(ids[..., k]) for k, table in enumerate(self.tables)]).sum(0)
        out = self.body(inputs_embeds=x.to(next(self.body.parameters()).dtype), attention_mask=real, use_cache=False).last_hidden_state.float()
        return self.answers(out), self.next(out)

    def learning(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def size(self) -> tuple[int, int]:
        """(all numbers, the ones that learn)"""
        return sum(p.numel() for p in self.parameters()), sum(p.numel() for p in self.learning())

    def save(self, path: Path, facts: dict[str, Any]) -> None:
        """Only what was learned: 27 MB instead of 3.4 GB."""
        from safetensors.torch import save_file

        path.parent.mkdir(parents=True, exist_ok=True)
        wanted = {name for name, p in self.named_parameters() if p.requires_grad}
        part = path.with_suffix(".part")
        save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items() if k in wanted}, part, {"facts": json.dumps({"base": self.base, "fresh": self.fresh, "rank": self.rank, **facts})})
        part.replace(path)

    @classmethod
    def load(cls, path: Path, dtype: torch.dtype = torch.bfloat16) -> tuple[Big, dict[str, Any]]:
        from safetensors import safe_open

        with safe_open(path, "pt") as f:
            facts = json.loads(f.metadata()["facts"])
            learned = {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118 - it's no dictionary
        model = cls(facts["base"], fresh=facts["fresh"], rank=facts["rank"], dtype=dtype)
        missing = model.load_state_dict(learned, strict=False)
        if missing.unexpected_keys:
            raise ValueError(f"{path.name} doesn't fit to {facts['base']}")
        return model, facts
