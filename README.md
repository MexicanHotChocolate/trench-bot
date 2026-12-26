# Trench Bot

![218 wallets buy a brand new coin. 186 of them sell in the same moment, most likely one person](radar/crash.svg)

**Know if a crowd is real before it crashes.** That's a real coin. 186 of its 218 wallets sold in the same fifth of a second, 21 seconds after the launch. A small AI model in this repo gave it a 77% chance of a crash after 40 trades, about 4 seconds in. When the crash came, it had marked more than 150 of those wallets. It had never seen that coin.

- **Play against it:** download [`radar/index.html`](radar/index.html) and open it in your browser. Ten real coins, you guess, then the model guesses. It runs right in the page
- **Ask it about any coin:** `python -m radar.check COIN_ADDRESS`
- **Watch it work:** `python -m tools.demo` opens the app without any keys and plays recorded coins through the radar. With the bot running you see every new coin on pump.fun live
- **Read how it works:** [the paper](paper/a_crowd_of_one.pdf), with the theory, the proofs, where it fails and what didn't work. And a shorter one about speed: [First in line](paper/first_in_line.pdf)
- **Check me later:** on the morning of December 25 I froze the model and wrote down [five predictions](paper/predictions.md) about coins launched after noon. If one turns out wrong, it stays there as wrong

## The crash radar

I wanted to know if a crowd is real before it's too late. So the bot has its own AI model that watches how the wallets of a new coin behave and answers two questions after every trade: will one person crash this coin, and is this wallet one of theirs? It never sees a wallet address. It's four small transformers plus one simple formula, 318,488 numbers together, written in plain NumPy without PyTorch. It trains in 100 seconds on a laptop without a graphics card.

I kept 871 newer coins away from it, and 44 of them crashed. 43 of those came within about an hour after the coins it learned from, so whether it works next week is open:

| After a coin's first 15 trades | Score (0.5 is guessing, 1 is perfect) |
|---|---|
| **The radar, 318,488 numbers** | **0.95** |
| **Simple counting, 113 numbers** | **0.95** |
| Boosted trees | 0.93 |
| How much the creator bought, nothing else | 0.91 |

- **It warns in time.** The alarm rang in 37 of the 44 crashes, typically 59 seconds before. A rule in one line, "the creator bought 16 to 25 SOL", also catches 37, but it's wrong on 11% of the normal coins. The alarm is set so that on average at most 5% of normal coins like the recorded ones ever set it off
- **The alarm corrects itself.** A fixed level breaks when the market changes: set on a quiet evening and used on a busy morning, 5% became 16%. In the bot it's set again all the time, and there's a proof that in the long run false alarms stay at 5% whatever the market does. In the same test it's 7%. The price: it warned of 74% of the crashes there, not 95%
- **It knows recipes better than people.** The 44 crashes come from groups of wallets that aren't in the training (99% of the wallets are new), but only 7 followed a new recipe (how much, how fast), and of those it caught 2
- **It keeps learning.** The bot saves the trades of every coin it watches (without addresses), trains a new model when 40 more crashes have come together, and only switches if the new one sorts the newest coins clearly better and also warns of at least as many crashes. Played through with my recordings, the new one was better at the first (0.95 against 0.93) but warned of 15 crashes instead of 16, so the old one stayed
- **It doesn't make money.** Over all coins, leaving at the alarm or staying both lost 7%. So it only informs, and `python -m tools.radar_report` shows what its warnings were worth

**What I found out about these crashes** (121 in less than four hours):

- **The wallets are burned within minutes.** Of 6,578 wallets that mostly took part in crashes, not one traded again the next evening. Of the others 7% did. So a blacklist only helps for about ten minutes
- **It's a poor business.** The curve pays what other people put in, minus what their coins are still worth, minus fees. In 64% of the crashes hardly anybody else had come, and by most ways of counting the typical one earned about nothing
- **In a real crowd, people come back.** After 60 trades at least two wallets had bought again in 73% of the normal coins, but in only 2% of the crash coins. You can check that yourself
- **A hundred numbers are almost enough.** I found no sign that the order of the trades matters. If it doesn't, counting is provably enough (the proof is in the paper). The big model only pulls ahead later, after 60 trades it's 0.96 against 0.94

How it works, the data and how to train it yourself: [`radar/`](radar/README.md)

![The radar screen of the app: a list of coins with their chance of a crash. Seven of eight crashes were warned about, typically 44 seconds before](images/radar.png)

## The bot it comes from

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

So the bot didn't really break. It only makes money when the market is hot.

All the trades are in [`results/paper_trades.csv`](results/paper_trades.csv), including the bad ones. You can check my numbers yourself:

```
python -m tools.report
```

## Why it loses, and what I changed

In December I recorded every trade on pump.fun for three hours (420,000 trades, 4,600 new coins) to find out. The recordings aren't in here, because they're full of wallet addresses.

**Buying these coins is a losing game on average.** I took 24,537 moments from 375 coins and checked what happened to someone who bought right then. After fees they were down 4% after 15 seconds and 10% after two minutes. A model that learned on half of the coins couldn't find the good moments in the other half. Buying every coin at launch lost 5 to 10%, and coins that made it to the exchange were down 27% five minutes later. So there's no magic entry rule, and I stopped looking for one.

**Most of the big losses are one person.** About 40 times an hour in the morning, 30 to 344 wallets sell the same coin in the same fifth of a second and the price is gone before anyone can react. It looks like a crowd, but it's most likely one person with a lot of wallets, and they use the same wallets again for a few minutes.

What the bot does now:

- **It hears about every new coin.** The free feed I used before only told it about 40% of them. Now it listens to all of pump.fun at once
- **It knows who is behind a coin.** It counts every wallet from a coin's first second, remembers the ones that crashed coins together, and skips coins they're in. That catches about half of them early on, the rest use fresh wallets. After a fresh start it watches for up to 15 minutes before it buys, so it knows who's at work
- **It bets small until it has proof.** A bot bets a fifth of the normal size until its profit can't be luck. My first rule for that (50 trades and a good average) was fooled: of 20 bots without any edge, at least one passed within 300 trades in two of three cases. Now a bot without an edge passes at most once in 100 times, however often one looks. On my 1,847 trades betting small would have meant -1.27 SOL instead of -6.33, because no bot ever got there
- **It keeps a book of every trader.** Who makes money, whether they keep making it, how they trade and what copying them would bring. On my recordings 34% of 35,933 traders were in profit, and the good ones stayed good. But a copy 0.4 seconds behind them lost 5.5% per coin. `python -m tools.trader_report` shows it for your own data, and how late your connection is
- **It measured what speed is worth.** Behind a famous trader many bots buy at once. The first place in that line returned 8% (95% range 2 to 16, before the tip for the place), the second 2%, and from the third on you pay the others. For traders picked without a leaderboard and tested on later coins the first place returned 3%. Being there 0.4 seconds *before* the trader would have brought 19%, so the bot collects what coins look like right before such a purchase and tries to learn it (`python -m tools.ahead_report`, not good enough yet). The whole study: [First in Line](paper/first_in_line.pdf)
- **It says how long proof takes.** If a bot really made 10% per trade, it would take about 300 to 1,000 trades to know. At 20% it's 100 to 300, at 5% up to 3,000. `python -m tools.proof_report` shows the numbers, and for each of your bots how many trades and days are still missing
- **Its practice runs are as hard as real life.** The replay the bots train on was up to 3 points per trade too kind. Now it's within 1 point of an exact simulation
- **Selling works.** Sales used to fail because the bot compared them to an old price
- **It notices when your internet is too slow.** Then it stops buying and gives the line a rest, instead of trading on prices from half a minute ago

**Launch rides looked good for one morning.** When a creator bought 17+ SOL of their own coin in the launch, buying a second later and selling 30 seconds after that made money in my recording, mostly because of one person. Since I wrote that rule down, 7 new launches fit it and 6 of them lost. **So right now it looks more like luck than like a real edge.** Two bots try it with small bets. They make about 50 trades an hour, so a day or two of running should settle it. `python -m tools.ride_report` shows how it goes.

## Try it without any keys

```
pip install -r requirements.txt
python -m tools.demo
```

This opens the app in your browser with all my recorded trades in it. The Radar page plays recorded coins, so you can watch it warn.

![The app showing all 20 bots ranked by profit](images/app.png)

## What makes it different

- **The fake trades are close to real ones.** It builds the same transaction a real trade would use and runs the actual pump.fun program on a copy of the live blockchain state, on your PC. Fees, slippage, delay and failed trades all count against it.
- **The bots evolve.** Bad ones get replaced every night. The last test got to generation 8.
- **It learns from its losses.** When a bot loses too much, it stops, replays recorded coins, and only keeps new rules if they also work on coins it hasn't seen.
- **Rug checks.** It knows who holds the coin and who has crashed coins before, and sells right away if one wallet gets too big or the creator dumps.
- **It explains itself.** The app shows why each trade happened and which rule blocked the ones that didn't.
- **AI matches.** You can also let language models trade against each other for a set time.

## Run the real thing

You need Windows 11, Python 3.13 and a decent CPU. The demo and the tests also run on Linux.

1. Copy `.env.example` and name the copy `.env`
2. Put in a free [Helius](https://helius.dev) key. It works without one, but the public data is slow
3. Run `run_trench_bot.bat`
4. For the app window: `.venv\Scripts\python -m ui.desktop_app`
5. After a day or two: `.venv\Scripts\python -m tools.home_report` tells you if everything ran, if any bot is close to proof and what the radar saw

While it runs, Windows doesn't go to sleep on its own (only when plugged in, and you can switch that off).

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
radar/         the crash radar: model, training, data and the game
paper/         the paper and its experiments
ui/            the desktop app
```

Each part runs as its own process, and they talk through shared memory so it stays fast.

## Tests

```
python -m tests.offline_checks
```

349 checks, no internet needed. They also run on GitHub after every push, and one of them makes sure nothing in the code can send a real transaction.

## Known problems

- It loses money overall. See above. The changes make it lose less, I can't show that it wins
- I only recorded less than four hours on two days. The crews change their wallets all the time, so what works today can stop working. `python -m tools.crowd_report` checks on your own recordings if skipping fake crowds pays
- It uses a lot of internet, 0.5 to 1 GB an hour, because it listens to every trade on pump.fun. Don't run it on a hotspot or a slow holiday Wi-Fi, I jammed one that way. You can turn that feed off in Settings, but then it skips most coins. The free server has holes too: once a coin is a quarter of the way the bot heard 97 to 100% of its trades in my tests, but about 4 in 10 trades of tiny coins got lost. The bot notices that and doesn't judge those coins
- There's also a limit for how far the price would fall if a coin's big wallets sold at once. I don't know the right number yet, so it blocks nothing until you set one in Settings. `python -m tools.holder_report` says when it has seen enough coins to pick one
- Some big wallets test their sale right before they dump, and the bot can see that now. In 47 minutes of live coins the price halved within a minute on 4 of the 12 coins where that happened (33%, normally it's about 5%). But most dumps come without a warning: 37 coins halved like that, and only 4 of them had one. And a few of the coins with a warning shot up instead, so selling on it did worse on average. It's off until you switch it on in Settings, and `python -m tools.holder_report` works out if it would have paid on your own trades
- Copying good wallets doesn't work. In my recordings, wallets that had been doing well made 19% on their next coin on average, but someone who follows them a second later loses about 3%. Even landing in the same block only gets you to about zero. They win because they're first
- Two weeks is a short test, and I've only run it on my own PC

## Please don't use this to trade real money

It lost money in my test, and most people lose money on these coins. I made this to learn, and it's not financial advice.

## License

MIT
