# Two weeks of paper trading

![Two weeks of paper trading: the best 60 hours made 3.24 SOL, about $229, and the full test ended down 6.33 SOL, about $447](../results/results.png)

## How it did

I ran it for two weeks in November 2026, about $7 a trade.

| | SOL | USD |
|---|---|---|
| Best 60 hours | +3.24 | +$229 |
| Whole test | -6.33 | -$447 |

It made 1,847 trades on 1,006 coins and 34% of them won. It was already down about 4 SOL when the good run started, so it never got above zero overall.

Most of the profit came from coins that graduated. Right before the good run I made the bots wait until a coin was further along before buying, and after that 39% of the trades made it to graduation (17% before). I can't prove the rule did it, but the timing matches. One single coin made 2.52 of the 3.24 SOL though, so a lot of it was luck.

After that the bots kept picking about as well as before (36% still graduated), but each one paid a lot less, and the losses stayed the same. About 1 in 4 trades hit the stop loss, and that cost around 58% of the trade on average, because these coins crash so fast that the price is gone before the bot can sell. With numbers like that it has to win about 38% of the time to break even. It won 34%.

All the trades are in [`results/paper_trades.csv`](../results/paper_trades.csv), including the bad ones. `python -m tools.report` checks my numbers.

## Why it loses, and what I changed

In December I recorded every trade on pump.fun for three hours (420,000 trades, 4,600 new coins) to find out. The recordings aren't in here because they're full of wallet addresses.

Buying these coins is a losing game on average. I took 24,537 moments from 375 coins and checked what happened to someone who bought right then. After fees they were down 4% after 15 seconds and 10% after two minutes. A model that learned on half of the coins couldn't find the good moments in the other half. So there's no magic entry rule, and I stopped looking for one.

Here is what the bot does differently now:

- It listens to all of pump.fun at once. The free feed I used before only told it about 40% of the new coins
- It counts every wallet from a coin's first second, remembers the ones that crashed coins together, and skips coins they're in. That catches about half of them early on, the rest use fresh wallets
- It bets a fifth of the normal size until a bot's profit can't be luck. My first rule for that was too easy: of 20 bots without any edge, at least one passed within 300 trades in two of three cases. Now it happens at most once in 100 times. On my 1,847 trades this would have meant -1.27 SOL and not -6.33, because no bot ever got there
- The replay the bots train on was up to 3 points per trade too kind. Now it's within 1 point of an exact simulation
- Sales used to fail because the bot compared them to an old price. That's fixed
- When the internet is too slow it stops buying, so it doesn't trade on prices from half a minute ago
- It sells at most 4 minutes after graduation, because of the second crash
