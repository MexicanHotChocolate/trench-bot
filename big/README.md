# A big pretrained model that reads trades

My own models are tiny. The two crash radars have 637 thousand numbers together, and they had to learn everything from a few hundred crashes. This takes an open model that has already learned from a big part of the internet, throws its dictionary away and teaches it to read trades instead of words.

It's [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B-Base) (Apache 2.0). Every trade is one word, made of the same ten numbers that my radar reads. The model itself stays as it is, only thin layers in between learn (LoRA): 6.7 million of 1.4 billion numbers.

**I trained it on New Year's night, and it lost** ([what came out](#what-came-out)). It isn't in the bot.

## Is that a good idea?

Maybe not. In [a paper about number series](https://arxiv.org/abs/2406.16964) the pretrained models were no better than the same models with random numbers inside. So I wrote down before the training what has to happen, and `big/judge.py` checks it. On coins that nobody learned from, the big one has to beat

1. a small net like the ones in my radar, that learned from exactly the same coins, by 0.01
2. its own twin with random numbers, by 0.01 too

If it only beats the first one it's just the size. If it beats neither, the small one stays.

### What came out

It beat neither. Both big ones trained for almost four hours each, 6,000 steps on 10,561 coins, and then all three judged 3,943 coins that nobody had learned from. 1.0 would be perfect, 0.5 is a coin flip.

| | Score | Day 1 (105 crashes) | Day 2 (22 crashes) | Day 3 (1 crash) |
|---|---|---|---|---|
| My small net | **0.923** | 0.96 | 0.85 | 0.96 |
| The twin with random numbers | 0.878 | 0.95 | 0.84 | 0.85 |
| Qwen3-1.7B | 0.611 | 0.85 | 0.66 | 0.29 |

The third day has only one crash, so that column is mostly luck, and it makes the big one look worse than it is. But without that day it's still 0.75 against 0.90 for both others.

It learned my coins by heart. On the ones it had trained with it gets 1.0, and so does its twin. There are only 409 crashes to learn from, and it saw each of them about 70 times. Why the twin copes with that so much better I don't know. What the model knows from the internet was no help here, just like in the paper.

Maybe it would do better with fewer steps. But I only know that because I've looked at the judging coins now, so a second try needs new ones.

## The other one: pretrained on tables

There's a second kind of pretrained model that already runs on my laptop. [TabICL v2](https://github.com/soda-inria/tabicl) (BSD license, 110 MB) has only ever seen made-up tables of numbers. I don't train it at all. It reads a list of solved examples and then answers new ones.

I let it play against the kind of trees my pilot uses: does buying right now pay? Both got the same examples from the first 70% of October 15 and the same questions from the rest. How much of what happened did they know before?

| Examples | My trees | Pretrained on tables |
|---|---|---|
| 1,000 | 15.3% | **19.1%** |
| 3,000 | 20.1% | **23.7%** |
| 10,000 | 22.6% | **23.9%** |
| 29,000 | 23.4% | too much for my laptop |

So with 3,000 examples it knows as much as my trees with 29,000. I thought that's perfect for a market that changes all the time: just show it the newest 3,000. That was wrong. In four other parts of the day it knew 21.0% with only the newest ones, and 25.5% with 3,000 from everything before (my trees with all of it: 23.5%, and each of them won two of the four). So a colorful mix is worth more than being up to date.

But both stop at about 24%, and with that alone it still loses money: the best 20% of its answers lost 4.0% per purchase, the trees' best 3.7%. I think this is a hint for the 1.7 billion as well. The limit seems to be what one can know from the trades, not how big the model is.

As a second opinion for the crash radar it isn't worth it. On coins that nobody learned from, my nets with their formula get 0.955 and with the pretrained model instead of the formula 0.957. That's too little for a 132 MB package.

`python -m big.table` repeats the duel.

### Both together

Each of them won about half of the duels, so they make different mistakes. So I asked both and took the plain average. I wrote down before what has to happen: they have to know more than my trees alone on October 15, surely above zero, and also more on my coins from December.

| Knows before | October 15 | My coins from December |
|---|---|---|
| My trees | 25.9% | 19.3% |
| Pretrained on tables | 26.0% | 20.5% |
| Both together | **26.6%** | **20.5%** |

That's the first one of these ideas that passed, but only just (the difference in October is somewhere between +0.05 and +1.24, and in December it can still be luck). **It still loses money:** the 10% of the moments they like most lost 3.3% in October and 3.5% in December, the trees' best 3.5% and 3.2%. So it isn't in the bot. (The numbers are a bit different from the other tables because other moments were drawn.)

`python -m big.together` repeats it (about 10 minutes, without a graphics card).

## Two that have seen millions of charts

[Chronos-3](https://github.com/amazon-science/chronos-forecasting) (Amazon, Apache 2.0) learned from all kinds of number series, and [Kronos](https://github.com/shiyu-coder/Kronos) (MIT) from the candles of 45 stock exchanges. I didn't train them on my coins. They see the chart of a coin up to one moment and guess the next 30 seconds, and my trees get those guesses as extra numbers. Before I saw any result I wrote down when that counts as help: on both days, and not if the same guesses help just as much when they're dealt to the wrong moments.

How much of what happened did the trees know before?

| They also get | October 15 | My coins from December |
|---|---|---|
| nothing | 24.86% | 10.24% |
| Chronos-3 | 24.90% | 10.44% |
| Kronos | 25.07% | 10.11% |
| both | 24.99% | 10.01% |
| Chronos-3, dealt wrong | 24.98% | 10.12% |
| Kronos, dealt wrong | 24.92% | 10.45% |

So neither of them helps. All of these differences are small enough to be luck, and the wrong guesses do about as well as the right ones. The chart of a new coin doesn't look like anything they know, or there's simply nothing in it that my trees don't see already. They were the small versions, and I didn't try what happens if they learn from my coins first.

`python -m big.forecast` repeats it (about 12 minutes on my card).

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

It's too slow to look at every coin twice a second. But the small models can do that, and only ask the big one when an alarm is about to ring or a bot is about to buy. That's a few times a minute. I only wanted to build that if it wins, and it didn't.

`lessons.py` turns coins into words and questions, `model.py` is the model, `train.py` teaches it, and `judge.py` decides. `kronos.py` is a shorter version of the original, which also has the MIT license (it's at the top of the file).
