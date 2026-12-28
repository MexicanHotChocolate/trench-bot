# Good or just lucky?

You have a list of trades from a bot or a backtest, and it made money. Is that real? Most of the time nobody checks, because one huge win or 30 tries are enough to make anything look good.

Drop your file into [the page](https://mexicanhotchocolate.github.io/trench-bot/luck/) (it's `index.html` in this folder, so it works without internet too). It stays in your browser. That page also shows the other five gates of the [exam](../README.md#2-the-exam). Or with Python (it only needs NumPy):

```
python -m luck trades.csv
python -m luck trades.csv --tried 30      you tried 30 versions before you had this one
python -m luck trades.csv --most 5        a stop makes sure that no trade can lose more than 5%
```

It says how good the record is, how much of it is a few lucky trades, what would happen to an account that goes on like this, and if something looks off (like 97% winners). If there are several bots in the file, it looks at each of them too.

## Which files

A CSV or JSON file with one row per trade. It needs the result in % (`roi_pct`, `profit_pct`, `return_pct` and so on), or the profit and what went in (`pnl` and `stake`). With the opening and closing times and the coins the answer gets better, because then it knows which trades were open together. It's also written for the exports of Freqtrade, TradingView, backtesting.py and vectorbt, but I only tested that with small files I made up in their format. The end of the output says how it read yours, so please check that.

## How the proof works

A gambler starts with 1 and follows your trades. When a trade opens they bet a small share of the money they have free, and when it closes they get it back, plus or minus the result. If your bot has no edge, that's like betting in a fair casino: their money can't be expected to grow, whatever they do. This means the chance that they ever get to 100 is at most 1 in 100 (that's Ville's inequality from 1939). If they get there anyway, it's hard to call it luck.

It holds for wild results, for bots that all buy the same coin, and also if you look after every trade. The usual tests need more than that to be true, and then they get fooled. I made up 1,000 records of each kind where nobody can win on average, and counted how often each test called them good (`python -m luck.fooled`):

| Records without any edge | t-test, promises 5% | the same, looking after every trade | the gambler, promises 1% |
|---|---|---|---|
| The results of my bots, moved to zero | 2.3% | 14.5% | 0.2% |
| Coin flip, +50% or -50% | 3.5% | 24.2% | 0.3% |
| Many small wins, 1 in 20 loses all | 6.7% | 42.1% | 0.0% |
| Lottery, 1 in 20 makes +1900% | 3.0% | 11.2% | 0.4% |
| 20 bots in the same 30 coins | 34.0% | | 0.1% |

The price for that is patience. With the results of my bots plus 10% per trade it's proven after 300 trades in 48% of the cases, and after 1,000 in 98%.

If you tried 30 versions and picked the best one, the gambler has to get to 3,000 instead of 100. That only works if you're honest about the number.

## The most a trade can lose

The gambler has to bet small, because I assume that a trade can lose everything. That's right for memecoins, but for stocks it's way too careful: a bot that makes 0.2% per trade gets no proof in 1,000 trades. If a stop really holds at 5%, say so with `--most 5`, and the same bot gets one in practically every case. It has to be a limit you knew before. If you just put in what your worst trade lost, the promise is gone. With leverage it can also be more than 100.

## What it can't see

- It believes your numbers. If the backtest forgot the fees or bought at a price nobody would have gotten, the profit isn't real, and this can't know
- It judges these trades. The market can change tomorrow
- "This could be luck" doesn't mean that there's no edge. Small ones need a lot of trades
- If a file only has one time per trade, I don't know which trades were open together, so trades within an hour of the one before count as one decision with their average result (both for the gamblers and gate 1). Give me both opening and closing times so I can be exact. This still can't catch someone who spreads trades that belong together over more than an hour

My own bots don't pass. Their 1,847 paper trades lost 3.7% on average, and the best bot had 1.15 where I want 2,700 (there are 27 of them).

I also found a mistake in my own bot with it. Before a bot is allowed to bet the normal size it has to prove itself, and that counted five trades that were open at the same time as five separate wins. With coins that move together, 4% of the useless bots would have gotten through instead of 1%. It uses this method now.

The code is in `engine.py`, and `engine.js` does the same in the browser (a test makes sure they agree). After a change run `python -m luck.page`.
