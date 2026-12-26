# The crash radar

A small transformer that reads the trades of a brand new coin and says how likely one person is about to crash it, and which wallets are theirs.

## Play against it

Open `index.html` in your browser. It has ten real coins the model never learned from, one it gets wrong each way. You guess first, then it shows its guess, the wallets it suspects and what it looked at. Everything runs in the page.

## Use it

```python
from radar.events import raw_trades
from radar.predict import Radar

radar = Radar.load()
raw = raw_trades(wallet, sol, gap, part, progress, app)  # one value per trade since the launch, see below
radar.chance(raw)           # 0.77
radar.wallets(raw, wallet)  # {0: -1.2, 1: 0.9, ...} above 0.32 = probably one of the same person's
```

| | One value per trade |
|---|---|
| `wallet` | A number for each wallet. The creator is 0 |
| `sol` | SOL paid, below zero for a sale |
| `gap` | Slots since the trade before (a slot is about 0.2 seconds) |
| `part` | For a sale: the share of its coins the wallet sold, 0 to 1 |
| `progress` | How far the coin is on its curve after the trade, in % |
| `app` | The program it was traded through, see `events.py`. 0 if you don't know |

## Train it

```
python -m radar.train    # 100 seconds on my laptop, then about a minute to set the alarm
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

## What it can't do

- Make money, or tell when the crash comes. See the [paper](../paper/a_crowd_of_one.pdf)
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
board.py       the live screen in the app
disguise.py    crashes that try to hide, for experiments
radar.js       the same model for the browser, checked against Python
coins.npz      2,560 recorded coins, 358,363 trades. No wallet addresses and no coin names
weights.npz    the trained model
page.html, story.html, page.py    the game
```
