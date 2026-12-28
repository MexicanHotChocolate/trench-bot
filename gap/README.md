# The backtest wins. Your bot loses. Why?

**[Open it in your browser](https://mexicanhotchocolate.github.io/trench-bot/gap/)** and drop in two files from Freqtrade:

1. **Your bot's database:** `tradesv3.sqlite`, or `tradesv3.dryrun.sqlite` if it runs with fake money
2. **The backtest:** the newest `backtest-result-....zip` from `user_data/backtest_results`

Too lazy to look for them? Drop in your whole Freqtrade folder, it finds the newest bot and the backtest that fits. You don't have a backtest of the same days? Drop in only the database, and it gives you the command.

No install, no sign-up, and nothing gets uploaded.

## Or fully automatic

If you have Trench Bot on the computer where Freqtrade runs:

```
python start.py gap
```

It looks for your bot (or say where it is: `python start.py gap FOLDER`), copies the database without disturbing the bot, and finds the backtest of the same days. If there's none, it shows you the two commands and asks if it may run them with your Freqtrade, installed or in Docker. Then the page opens with your result in it.

It only reads your files. The one thing it writes, and only after your yes, is `user_data/fixed_coins.json`, a small config with the coins that your bot has traded. Freqtrade needs that because it doesn't allow a `VolumePairList` in a backtest.

![An example with made-up trades: the backtest makes +117, the live bot +1, and most of the difference comes from trades that closed at another moment](../images/gap.png)

## What you get

- **Where the money went.** It pairs every backtest trade with the live one and splits the difference: trades that one of them didn't make, worse prices, another exit, fees. It always adds up, so nothing is hidden in an "other" that nobody talks about
- **What to do.** Up to three fixes, the most expensive problem first, with the Freqtrade command to copy
- **The exam.** Your live trades go through [the same six gates](../luck/README.md) as every bot in here, so you also see if it's any good or only lucky
- **The trades that cost you the most**, so you can look them up in your chart
- **A text to copy**, if you want to ask somebody about it

## Why I built it

People have asked this in Freqtrade's issues since 2018 ([#746](https://github.com/freqtrade/freqtrade/issues/746), [#2662](https://github.com/freqtrade/freqtrade/issues/2662), [#5222](https://github.com/freqtrade/freqtrade/issues/5222), [#8451](https://github.com/freqtrade/freqtrade/issues/8451)). The answer is always the same and it's right: read [the assumptions of backtesting](https://www.freqtrade.io/en/stable/backtesting/#assumptions-made-by-backtesting) and find out what your strategy does differently. But that means going through hundreds of trades by hand. This does that part for you.

## How it works

- A backtest trade and a live trade belong together if they're the same coin and direction, and opened near the same candle (15s early to 90s late on 1m, up to 2m early and 1h late on 4h or 1d)
- Only the days that both have count
- It puts 100 into every trade on both sides. Otherwise you'd compare how much you bet and not how you trade
- If a trade has several entries or partial exits, it averages the order prices when the order history is there
- For a pair of trades it swaps one thing after the other: first the opening price, then the closing price, then the fees. What changes each time is what that thing cost you. The formula is the one from Freqtrade itself
- If both closed for the same reason and near the same moment, a different price is the order's fault. If not, they closed at another moment, and that's a different problem

## What it can't do

- It can't see orders that never got filled, because Freqtrade doesn't keep them. They look like a missing signal
- When a trade had partial exits without order details (`orders` table or `orders` in the backtest), Freqtrade only keeps the last exit price in `close_rate`, so the split between closing price and rest can't be exact. When a trade mixes partial exits with more entries, the capital changes mid-trade and the remainder goes into "The rest"
- Funding fees, leverage changes and partial-exit remainders all sit in "The rest" together
- It only sees the days between the first and last trade; it can't know if the bot was paused on days with no trades
- It counts 100 in each trade's own stake currency. If you changed stake sizes or switched stake currency mid-run, all trades still have equal weight
- It only knows Freqtrade. [Tell me](https://github.com/MexicanHotChocolate/trench-bot/issues/new/choose) if you need another one
- With under 20 trades in both, it's only a hint

I've tested it with made-up bots where I had hidden the problem myself, and with databases like Freqtrade writes them ([the tests](../tests/gap.py)). What's missing is a real bot that ran for months. If it says something strange about yours, please open an issue.

There are two other projects that split this gap, [backtest-vs-live](https://github.com/Viprasol-Tech/backtest-vs-live) and [ptr](https://github.com/SofianeBoutgajouft/ptr). They read CSV files from any program, so have a look at them if you don't use Freqtrade.
