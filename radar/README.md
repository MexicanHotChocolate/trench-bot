# The crash radar

A small transformer that reads the trades of a brand new coin and says how likely one person is about to crash it, and which wallets are theirs.

## Play against it

Open `index.html` in your browser. It has ten real coins the model never learned from, one it gets wrong each way. You guess first, then it shows its guess, the wallets it suspects and what it looked at. Everything runs in the page.

## Use it in your own code

You don't need the bot for this, and nothing but NumPy:

```
pip install git+https://github.com/MexicanHotChocolate/trench-bot
crash-radar --example
```

```python
from radar.simple import crash_chance

trades = [("creator", 18.0, 402_000_000, 1000), ("wallet 2", 0.2, 3_100_000, 1003)]  # and so on: (wallet, SOL, tokens, slot)
said = crash_chance(trades)
said.chance    # 0.80
said.alarm     # True
said.suspects  # ["creator", "wallet 7", ...] probably one person
```

Give it the trades of a coin in the order of the chain, beginning with the creator's own purchase. SOL is what went into the curve, below zero for a sale. With fewer than 8 trades it has no opinion. `crash-radar trades.csv` does the same for a file with the columns wallet, sol, tokens, slot.

## Train it

```
python -m radar.train    # both radars, about ten minutes on my laptop
python -m radar.judge    # how good it is on coins it never saw (scikit-learn for the forest)
python -m radar.page     # puts the new model into the game
python -m radar.grow     # what the bot does by itself: learn from the coins it collected
python -m radar.check COIN_ADDRESS    # what it says about any coin on the chain
```

If you train it again, the numbers move a bit.

## How it works

Every trade becomes ten small numbers: who did what, how much, how soon, how far the coin is, how many wallets it has, how many of them have sold, the trading program and so on. Each number picks a row in a table, the rows are added up, and two attention layers look back at the coin's first 16 trades and the last 80. After every trade it answers two questions:

1. **Will this coin crash?** A crash means at least 30 wallets sold in the same block and took 40% or more off the price
2. **Does this trade's wallet belong to the person who will crash it?** Every crash shows who that was, so this turns 43 examples into 10,385

There are only 43 crashes to learn from, so it's easy to fool yourself. The older coins are cut into four blocks of time, and each of the four nets learns on three and gets tested on the fourth. How the nets and the simple formula are mixed comes from those tests.

The alarm level is a promise. I take normal coins the model never learned from, write down the highest chance each one ever reached, and put the level above all but 5% of them. Then on average at most 5% of coins like these ever set it off, no matter how often the radar looks and how good the model is (split conformal prediction, `guarantee.py`).

The catch is "coins like these". That's why the level moves in the bot. It's set again after every normal coin that ends: from the highest of the last 150, and a bit stricter after each alarm that isn't followed by a crash. In the long run that keeps the promise whatever the market does (adaptive conformal inference, proof in the paper).

The bot also trains it by itself. It saves every coin it watched to `data/radar` (on your PC, no addresses). After 40 new crashes it trains a new model and lets both judge the newest coins, which neither has seen. Both alarms are set again on those coins, with the same promise. The new one only takes over if it sorts the coins clearly better and also warns of at least as many crashes.

## How good it is

871 newer coins, 44 crashes. 0.5 is guessing, 1 is perfect. "Creator" is just how much SOL the creator put in. All methods learned from the same coins.

| | Radar | 95% range | Its nets alone | Its formula alone | Boosted trees | Random forest | Creator |
|---|---|---|---|---|---|---|---|
| after 15 trades | **0.952** | 0.91 to 0.98 | 0.930 | 0.928 | 0.930 | 0.918 | 0.914 |
| after 30 trades | **0.957** | 0.92 to 0.98 | 0.941 | 0.936 | 0.916 | 0.904 | 0.890 |
| after 60 trades | **0.960** | 0.92 to 0.98 | 0.945 | 0.946 | 0.913 | 0.915 | 0.877 |
| at 15% of the curve | **0.896** | 0.84 to 0.94 | 0.875 | 0.853 | 0.873 | 0.867 | 0.847 |
| at 25% of the curve | **0.927** | 0.86 to 0.97 | 0.915 | 0.898 | 0.899 | 0.889 | 0.834 |

Crashes of one group resemble each other, so the ranges come from drawing whole groups of wallets again, not single crashes. The lead over the trees is just outside luck after 15 trades and clear after 30 and 60, at the last two moments it could be luck.

Of the wallets it marks right before a crash, 86% really sell in it (72% would be right by marking everybody), and it finds about half of them.

## Two recipes, two radars

All of that is about the first radar and my own recordings. On [a day two months earlier](../paper/results.md#december-27-2026-the-crash-radar-on-a-day-it-never-saw) it's a lot worse, because the people there had the opposite recipe. So I trained a second one on both days (`two_days.npz`). Both look at every coin, they're equally loud with normal coins, and the higher warning counts:

| | Old, December | New alone, December | Both, December | Old, October | New alone, October | Both, October |
|---|---|---|---|---|---|---|
| after 15 trades | 0.952 | 0.912 | 0.924 | 0.757 | 0.966 | 0.966 |
| after 30 trades | 0.957 | 0.934 | 0.937 | 0.803 | 0.962 | 0.962 |
| after 60 trades | 0.960 | 0.952 | 0.953 | 0.824 | 0.970 | 0.970 |
| at 15% of the curve | 0.896 | 0.837 | 0.861 | 0.716 | 0.951 | 0.951 |
| at 25% of the curve | 0.927 | 0.918 | 0.917 | 0.754 | 0.940 | 0.940 |
| **average of the first three** | **0.956** | **0.933** | **0.938** | **0.795** | **0.966** | **0.966** |

| | Old, December | Both, December | Old, October | Both, October |
|---|---|---|---|---|
| crashes it warned of | 37 of 44 | 32 of 44 | 10 of 140 | 126 of 140 |
| typically so long before | 59 s | 45 s | 50 s | 33 s |
| false alarms | 4% | 5% | 0% | 8% |
| marked wallets that really sold | 86% | 88% | it marked none | 76% |

By the rule I had written down before, the first two tries failed, one by 0.003 and one by 0.001. That I use both anyway is my decision ([all three tries](../paper/results.md#december-27-2026-can-one-radar-know-two-recipes)). The game in `index.html` still shows the first one, because its coins are from the same days.

## What it can't do

- Make money, or tell when the crash comes. See the [paper](https://github.com/MexicanHotChocolate/trench-bot/blob/main/paper/a_crowd_of_one.pdf)
- See the second crash after a coin graduates. It may have an idea though: in the recordings it had rung for 8 of 12 coins that were emptied later ([predictions](../paper/predictions_second_crash.md))
- Know a new recipe right away. Most test crashes follow one it had learned. Of the 7 that don't, the alarm caught 2
- Keep its promise for free when the market changes. Set on a quiet evening and used on a busy morning, a fixed level gave 16% false alarms and caught 95% of the crashes. The moving one gave 7% and caught 74%
- Catch someone who really hides. With half of their own trades disguised, it catches about half of the crashes. There's a vaccination for that (`VACCINATED` in `train.py`), switched off until someone does it
- Say anything when the launch itself is missing. The creator's first buy matters most

## The files

```
events.py      trades to numbers
model.py       the transformer: forward, backward and the optimizer
train.py       learning
guarantee.py   the alarm that keeps a promise, fixed or moving
judge.py       the test on newer coins
predict.py     the finished radar
watch.py       the radar inside the bot
collect.py     new examples from the running bot
grow.py        learning from them
check.py       the radar for any coin address
simple.py      the radar for your own code, only needs NumPy
board.py       the live screen in the app
disguise.py    crashes that try to hide, for experiments
radar.js       the same model for the browser, checked against Python
coins.npz      2,560 recorded coins, 358,363 trades. No wallet addresses and no coin names
october.npz    2,520 coins from October 15, 2026, 420 of them crashed (made from the free day of pumpdata.fun, CC BY 4.0)
weights.npz    the first radar
two_days.npz   the second one
page.html, story.html, page.py    the game
```
