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

It was already down about 4 SOL when the good run started, so it never got above zero overall. For two and a half days it looked great, and then it gave it all back. When I went through the trades I found out why:

- **One coin made 2.52 of that 3.24 SOL.** Without it the best stretch was only +0.72. It was mostly one lucky hit, not a bot that had it figured out.
- **The money comes from holding coins through "graduation"** (when a coin gets big enough to move to a real exchange). That made +27.3 SOL.
- **Stop losses ate most of it.** They lost 22 SOL. A lot of these coins crash so fast that the price is already gone by the time the bot sells.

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

157 checks, no internet needed. They also run on GitHub after every push, and one of them makes sure nothing in the code can send a real transaction.

## Please don't use this to trade real money

It lost money in my test, and most people lose money on these coins. I made this to learn, and it's not financial advice.

## License

MIT
