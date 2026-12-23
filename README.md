# Trench Bot

A bot that paper trades brand new Solana memecoins and teaches itself which rules work. **It only does fake trades.** There's no code in here that can send a real one.

It watches pump.fun coins live, and 20 bots with different rules decide when to buy and sell. Every night the worst bots get replaced by mixes of the best ones.

![Two weeks of paper trading: the best 60 hours made 3.24 SOL, about $229, and the full test ended down 6.33 SOL, about $447](results/results.png)

## How it did

I ran it for two weeks in November 2026, about $7 a trade.

| | SOL | USD |
|---|---|---|
| Best 60 hours | +3.24 | +$229 |
| Whole test | -6.33 | -$447 |

1,847 trades on 1,006 coins, and 34% of them won.

It was already down about 4 SOL when the good run started, so it never got above zero overall.

### Why it went up

Most of the profit comes from coins that "graduate", which is when a coin gets big enough to move to a real exchange.

- Right before the good run I made the bots wait until a coin was further along before buying. After that, 39% of trades made it to graduation, up from 17%. I can't prove the rule did it, but the timing matches.
- Those coins also paid really well during those days, about +0.079 SOL each.
- **One coin made 2.52 of the 3.24 SOL.** Without it the good run was only +0.72. So a lot of it was luck.

### Why it went back down

- The bots kept picking about as well as before (36% still graduated), but each one paid a lot less, about +0.045 SOL.
- The losses didn't shrink. About 1 in 4 trades hit the stop loss, both during the good run and after it, and a stop loss cost around 58% of the trade on average. These coins crash so fast that the price is already gone by the time the bot sells.
- With wins and losses that size it needs to win about 38% of the time to break even. It won 34%.

So the bot didn't really break. It only makes money when the market is hot, and I don't have a fix for that yet.

All the trades are in [`results/paper_trades.csv`](results/paper_trades.csv), including the bad ones. You can check my numbers yourself:

```
python -m tools.report
```

## Try it without any keys

```
pip install -r requirements.txt
python -m tools.demo
```

This opens the app in your browser with all my recorded trades in it.

![The app showing all 20 bots ranked by profit](images/app.png)

## What makes it different

- **The fake trades are close to real ones.** It builds the same transaction a real trade would use and runs the actual pump.fun program on a copy of the live blockchain state, on your PC. Fees, slippage, delay and failed trades all count against it.
- **The bots evolve.** Bad ones get replaced every night. The last test got to generation 8.
- **It learns from its losses.** When a bot loses too much, it stops, replays recorded coins, and only keeps new rules if they also work on coins it hasn't seen.
- **Rug checks.** It looks at who holds the coin before buying, and sells right away if one wallet gets too big or the creator dumps.
- **It explains itself.** The app shows why each trade happened and which rule blocked the ones that didn't.
- **AI matches.** You can also let language models trade against each other for a set time.

## Run the real thing

You need Windows 11, Python 3.13 and a decent CPU.

1. Copy `.env.example` and name the copy `.env`
2. Put in a free [Helius](https://helius.dev) key. It works without one, but the public data is slow
3. Run `run_trench_bot.bat`
4. For the app window: `.venv\Scripts\python -m ui.desktop_app`

It makes its own empty wallet key to sign the fake trades. Don't put money in it.

## How the code is split up

```
streams/       live coin data
math_engine/   prices and features for each coin, across several processes
strategies/    when to buy and sell
filters/       rug checks
execution/     the fake trades
trainer/       evolution, replays and learning
brain/         hype scores with a local or cloud AI
ui/            the desktop app
```

Each part runs as its own process, and they talk through shared memory so it stays fast.

## Tests

```
python -m tests.offline_checks
```

176 checks, no internet needed. They also run on GitHub after every push, and one of them makes sure nothing in the code can send a real transaction.

## Known problems

- It loses money overall. See above
- Selling can fail and retry for a while, mostly on tiny or quiet coins. I saw it happen while testing
- Groups of wallets that all dump together are behind a lot of the big losses. The bot now works out how far the price would fall if a coin's big wallets sold at once, but I don't know the right limit yet, so it blocks nothing until you set one in Settings. `python -m tools.holder_report` says when it has seen enough coins to pick one
- Some big wallets test their sale right before they dump, and the bot can see that now. In 47 minutes of live coins the price halved within a minute on 4 of the 12 coins where that happened (33%, normally it's about 5%). But most dumps come without a warning: 37 coins halved like that, and only 4 of them had one. And a few of the coins with a warning shot up instead, so selling on it did worse on average. It's off until you switch it on in Settings, and `python -m tools.holder_report` works out if it would have paid on your own trades
- The wallet copying bots barely traded, so I don't know if that idea works
- Two weeks is a short test, and I've only run it on my own PC

## Please don't use this to trade real money

It lost money in my test, and most people lose money on these coins. I made this to learn, and it's not financial advice.

## License

MIT
