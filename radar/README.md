# The crash radar

A tiny transformer that reads the trades of a brand new coin and says how likely one person is about to crash it.

## Play against it

Open `index.html` in your browser. It has ten real coins the model never learned from, one it gets wrong each way. You guess first, then it shows its guess and what it looked at. Everything runs in the page.

## Use it

```python
from radar.events import raw_trades
from radar.predict import Radar

radar = Radar.load()
raw = raw_trades(wallet, sol, gap, part, progress)  # one value per trade since the launch, see below
print(radar.chance(raw))  # 0.74
```

| | One value per trade |
|---|---|
| `wallet` | A number for each wallet. The creator is 0 |
| `sol` | SOL paid, below zero for a sale |
| `gap` | Slots since the trade before (a slot is about 0.2 seconds) |
| `part` | For a sale: the share of its coins the wallet sold, 0 to 1 |
| `progress` | How far the coin is on its curve after the trade, in % |

## Train it

```
python -m radar.train    # a minute and a half on my laptop
python -m radar.judge    # how good it is on coins it never saw (scikit-learn for the forest)
python -m radar.page     # puts the new model into the game
```

If you train it again, the numbers move a bit.

## How it works

Every trade becomes nine small numbers: who did what, how much, how soon, how far the coin is, how many wallets it has and how many of them have sold. Each number picks a row in a table, the rows are added up, and two attention layers look back at the coin's first 16 trades and the last 80. A list of trades is a bit like a sentence, so it learns in two steps like a language model:

1. **Guess the next trade**, on all coins, no labels needed. That teaches it what normal trading looks like
2. **Guess the crash**, on the coins that were recorded from their first second. 43 of those 612 crashed

A crash means at least 30 wallets sold in the same block and took 40% or more off the price.

There are only 43 crashes to learn from, so it's easy to fool yourself. The older coins are cut into four blocks of time, and each of the four nets learns on three and gets tested on the fourth. How the nets and the simple formula are mixed, and when the alarm rings, comes from those tests. The newer coins were only used at the end.

## How good it is

871 newer coins, 44 crashes. 0.5 is guessing, 1 is perfect. "Creator" is just how much SOL the creator put in.

| | Radar | Its nets alone | Its formula alone | Random forest | Creator |
|---|---|---|---|---|---|
| after 15 trades | **0.950** | 0.930 | 0.928 | 0.896 | 0.914 |
| after 30 trades | **0.949** | 0.933 | 0.936 | 0.880 | 0.890 |
| after 60 trades | **0.953** | 0.932 | 0.946 | 0.911 | 0.877 |
| at 15% of the curve | **0.876** | 0.839 | 0.853 | 0.842 | 0.847 |
| at 25% of the curve | **0.919** | 0.884 | 0.898 | 0.843 | 0.834 |

With 44 crashes these can be off by 0.01 to 0.03. At 15% of the curve the lead over the others could still be luck, at the other moments it's clear.

## What it can't do

- Make money. See the main README
- Know new tricks. All but one of the test crashes are from the same morning as the ones it learned from
- Say anything when the launch itself is missing. The creator's first buy matters most

## The files

```
events.py      trades to numbers
model.py       the transformer: forward, backward and the optimizer
train.py       learning
judge.py       the test on newer coins
predict.py     the finished radar
watch.py       the radar inside the bot
radar.js       the same model for the browser, checked against Python
coins.npz      2,560 recorded coins, 358,363 trades. No wallet addresses and no coin names
weights.npz    the trained model
page.html, story.html, page.py    the game
```
