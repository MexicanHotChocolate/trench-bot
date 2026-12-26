# Playground: does your strategy really work?

Write a rule in a few lines and play it on 1,483 real pump.fun launches from December 2026. It takes a second or two, and you need no keys and no money.

The quickest way is [`index.html`](index.html) in this folder: download it, open it, type your rule and press Run. It's the same thing in JavaScript.

```python
# my_rule.py
def rule(coin):
    if coin.trades == 20 and coin.chance < 0.1:
        return "buy"
    if coin.holding and (coin.profit > 30 or coin.held > 60):
        return "sell"
```

```
pip install numpy
python -m playground my_rule.py
```

So far every rule loses money here, mine too. These are the ones in [`rules/`](rules), on the 871 newer coins:

| Rule | Trades | Won | Average | Typical |
|---|---|---|---|---|
| `follow_the_crowd`: buy when a lot of money comes in within 10 seconds | 408 | 24% | -3.1% | -11.1% |
| `ride_the_scammer`: buy when the radar is sure it's one person, leave after 5 seconds | 29 | 41% | -3.4% | -3.1% |
| `take_profit`: in after 20 trades, out at +30%, -20% or after a minute | 590 | 24% | -4.0% | -9.2% |
| `buy_everything`: buy every coin at trade 10, sell after 15 seconds | 798 | 17% | -6.7% | -5.7% |
| `late_and_strong`: wait until the curve is 60% full, hold until it graduates | 19 | 37% | -8.9% | -30.1% |
| `listen_to_the_radar`: only buy what the crash radar trusts | 359 | 18% | -10.3% | -23.3% |
| `real_crowds_only`: wait until people come back to buy again | 160 | 21% | -10.6% | -25.5% |

If yours says PROVEN, [open an issue](https://github.com/MexicanHotChocolate/trench-bot/issues/new/choose). I really want to see it.

## Why most backtests lie, and this one tries not to

- **You only see the past.** Your rule gets called after every trade and knows nothing about what comes next
- **Your orders are late.** They arrive two blocks (0.4 seconds) after your signal, and everybody who trades in between comes first
- **You pay everything.** 1.25% for every trade and 0.0005 SOL for every transaction. If the price doesn't move at all, you're down 3.5%
- **Try things on the older coins.** The newer 871 are the test. It counts how many different rules you have shown them, because if you try 100 useless rules, one of them will look great. The more you try, the more proof it wants
- **It says when it's just luck.** Imaginary gamblers bet on your rule, trade after trade. If it has no edge, they turn 1 into 100 at most once in 100 times. That's the proof it asks for
- **Rules start at trade 8.** Coins with fewer trades weren't stored. Buying at trade 3 would mean you already know that the coin lives on

What it can't do: these are only a few hours on two days. The radar has also learned from the older coins, so there it looks better than it is. Coins that graduate are sold at the price at which their curve was full. And your order doesn't change what the others do.

## What your rule can see

| | |
|---|---|
| `coin.trades`, `coin.age` | trades so far, seconds since the launch |
| `coin.price` | 1 is the price right after the creator's own purchase |
| `coin.progress` | how full the curve is, in %. At 100 it graduates |
| `coin.wallets`, `coin.sellers`, `coin.came_back` | wallets that traded it, that have ever sold, that bought a second time |
| `coin.creator_sol`, `coin.creator_sold` | what the creator put in with the launch, and if they have sold yet |
| `coin.last_sol` | the trade that just happened, below zero for a sale |
| `coin.recent(10)` | the last 10 seconds: `.buys`, `.sells`, and `.sol` that came in minus what went out |
| `coin.chance`, `coin.highest` | what the crash radar thinks now (0 to 1), and the most it ever thought |
| `coin.holding`, `coin.held`, `coin.profit` | if you're in, for how many seconds, and what you'd make in % if you could sell right now |
| `coin.memory` | a dict that's yours, to remember things about this coin |

Return `"buy"`, `"sell"` or nothing. Every trade is 0.1 SOL, and you get one trade per coin.

`python -m playground my_rule.py --trades` lists every single trade. `python -m playground --examples` plays all the rules above.
