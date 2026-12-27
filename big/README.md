# A big pretrained model that reads trades

My own models are tiny. The two crash radars have 637 thousand numbers together, and they had to learn everything from a few hundred crashes. This takes an open model that has already learned from a big part of the internet, throws its dictionary away and teaches it to read trades instead of words.

It's [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B-Base) (Apache 2.0). Every trade is one word, made of the same ten numbers that my radar reads. The model itself stays as it is, only thin layers in between learn (LoRA): 6.7 million of 1.4 billion numbers.

**I haven't trained it yet.** It needs a real graphics card and hours, so it has to wait until I'm home. What I tested is the code, with a miniature.

## Is that a good idea?

Maybe not. In [a paper about number series](https://arxiv.org/abs/2406.16964) the pretrained models were no better than the same models with random numbers inside. So I wrote down before the training what has to happen, and `big/judge.py` checks it. On coins that nobody learned from, the big one has to beat

1. a small net like the ones in my radar, that learned from exactly the same coins, by 0.01
2. its own twin with random numbers, by 0.01 too

If it only beats the first one it's just the size. If it beats neither, the small one stays.

## How to run it

For an Intel Arc card (mine is a B570 with 10 GB). For NVIDIA leave out the address in the first line.

```
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/xpu
.venv\Scripts\python -m pip install -r requirements-big.txt
.venv\Scripts\python -m big.train
.venv\Scripts\python -m big.train --fresh
.venv\Scripts\python -m big.judge data\big\Qwen3-1.7B-Base.safetensors
```

The first start downloads the model (3.4 GB). After 25 steps it says how many hours are left. You can stop it with Ctrl+C whenever you want, and the next start goes on from there. If the card runs out of memory, add `--at-once 4`.

It learns from my recordings and from every day in `data/past`. More days help more than a bigger model.

## How it could trade one day

It's too slow to look at every coin twice a second. But the small models can do that, and only ask the big one when an alarm is about to ring or a bot is about to buy. That's a few times a minute. I'll build that once it has won, not before.

`lessons.py` turns coins into words and questions, `model.py` is the model, `train.py` teaches it, and `judge.py` decides.
