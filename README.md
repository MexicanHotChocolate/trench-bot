# Trench Bot

![218 wallets buy a brand new coin. 186 of them sell in the same moment, most likely one person](radar/crash.svg)

This is a real coin. 218 wallets bought it, and 21 seconds after the launch 186 of them sold in the same fifth of a second. That's most likely one person with a lot of wallets. I built a small AI model that tries to see this coming. For this coin it said 77% after 40 trades, about 4 seconds in, and it had never seen the coin before.

You can try it yourself:

- Download [`radar/index.html`](radar/index.html) and open it in your browser. You get ten real coins and guess if the crowd is real, then the model guesses. It runs right in the page
- `python -m tools.demo` opens the app without any keys and plays recorded coins through the radar
- `python -m radar.check COIN_ADDRESS` asks it about any coin
- `python -m tools.graduate COIN_ADDRESS` shows what happened in the first 15 minutes after any coin graduated, also for coins from weeks ago
- `pip install git+https://github.com/MexicanHotChocolate/trench-bot` installs only the radar for your own code. It's 1 MB and needs nothing but NumPy ([how to use it](radar/README.md#use-it-in-your-own-code))

I also wrote two papers about it: [A Crowd of One](paper/a_crowd_of_one.pdf) is about these crashes (with the proofs, and everything that didn't work), and [First in Line](paper/first_in_line.pdf) is about what speed is worth when you copy famous traders. Before I had any new data I wrote down [five predictions](paper/predictions.md) about the radar and [four more](paper/predictions_second_crash.md) about what happens after a coin graduates. If one of them turns out wrong, it stays there as wrong.

## The crash radar

I wanted to know if a crowd is real before it's too late. So my bot watches how the wallets of a new coin behave, and after every trade it answers two questions: will one person crash this coin, and is this wallet one of theirs? It never sees a wallet address, only what the wallets do. The model is four small transformers plus one simple formula (318,488 numbers together), written in plain NumPy. It trains in 100 seconds on my laptop.

To test it I kept 871 newer coins away from it, and 44 of them crashed. 43 of those crashes came within about an hour after the coins it learned from, so I can't say yet if it still works next week.

| After a coin's first 15 trades | Score (0.5 is guessing, 1 is perfect) |
|---|---|
| The radar, 318,488 numbers | 0.95 |
| Simple counting, 113 numbers | 0.95 |
| Boosted trees | 0.93 |
| Only how much the creator bought | 0.91 |

The alarm rang in 37 of the 44 crashes, typically 59 seconds before. A rule in one line ("the creator bought 16 to 25 SOL") also catches 37, but it's wrong on 11% of the normal coins. My alarm is set so that on average at most 5% of normal coins ever set it off.

At first that only worked while the market stayed the same. When I set the alarm on a quiet evening and used it on a busy morning, 5% became 16%. So now it adjusts itself all the time, and there's a proof in the paper that false alarms stay at 5% in the long run, no matter what the market does. In the same test it was 7%. The downside is that it warned of 74% of the crashes there and not 95%.

It also has weak spots. It mostly knows recipes (how much the person buys and how fast), and of the 7 crashes with a new recipe it only caught 2. And it doesn't make money: over all coins, leaving at the alarm and staying both lost 7%. So it only informs.

The bot saves the trades of every coin it watches (without addresses) and trains a new model after 40 more crashes. The new one only takes over if it's clearly better on the newest coins and warns of at least as many crashes.

![The radar screen of the app: a list of coins with their chance of a crash. Seven of eight crashes were warned about, typically 44 seconds before](images/radar.png)

### What I found out about these crashes

I recorded 121 of them in less than four hours. Of 6,578 wallets that mostly took part in crashes, not one traded again the next evening (7% of the others did). This means a blacklist only helps for about ten minutes.

It's also a pretty bad business. The curve pays what other people put in, minus what their coins are still worth, minus fees. In 64% of the crashes hardly anyone else had bought, and by most ways of counting the typical crash earned about nothing.

You can even check a crowd by hand, because in a real one people come back. After 60 trades at least two wallets had bought again in 73% of the normal coins, but only in 2% of the crash coins.

And I found no sign that the order of the trades matters. If it doesn't, just counting them is enough (the proof is in the paper), and 113 numbers get almost as far as the big model.

How it works, the data and how to train it yourself: [`radar/`](radar/README.md)

## The second crash

When a coin fills its curve it "graduates" to a normal pool, and that's when people think it made it. In my recordings 16 of 61 graduates lost most of their pool within minutes, 15 of them in a single block. 14 of the 16 were hit between minute 4 and 9. Someone who bought at minute 3 and sold at minute 9 lost 22% on average.

What surprised me is that the crash radar had rung for 8 of 12 coins that were emptied later, and only for 2 of 13 others (the ones I know from their first trade). It never learned that a second crash exists.

![Every red dot is a pool that was emptied, at the minute after graduation when it happened](radar/after.svg)

But almost all of these coins are from one morning, and I found the time window by looking at them. So this isn't proven. The bot now reads the pool of every new graduate for 20 minutes and shows them with a danger clock in the app. `python -m tools.after_report` checks my predictions on them once there are 200, and `python -m tools.after_report paper/graduates.json` shows the 61 I have.

## The bot

The radar is part of a bot that paper trades brand new Solana memecoins and teaches itself which rules work. **It only does fake trades.** There's no code in here that can send a real one.

It watches pump.fun live, and 20 bots with different rules decide when to buy and sell. Every night the worst ones get replaced by mixes of the best ones.

![Two weeks of paper trading: the best 60 hours made 3.24 SOL, about $229, and the full test ended down 6.33 SOL, about $447](results/results.png)

### How it did

I ran it for two weeks in November 2026, about $7 a trade.

| | SOL | USD |
|---|---|---|
| Best 60 hours | +3.24 | +$229 |
| Whole test | -6.33 | -$447 |

It made 1,847 trades on 1,006 coins and 34% of them won. It was already down about 4 SOL when the good run started, so it never got above zero overall.

Most of the profit came from coins that graduated. Right before the good run I made the bots wait until a coin was further along before buying, and after that 39% of the trades made it to graduation (17% before). I can't prove the rule did it, but the timing matches. One single coin made 2.52 of the 3.24 SOL though, so a lot of it was luck.

After that the bots kept picking about as well as before (36% still graduated), but each one paid a lot less, and the losses stayed the same. About 1 in 4 trades hit the stop loss, and that cost around 58% of the trade on average, because these coins crash so fast that the price is gone before the bot can sell. With numbers like that it has to win about 38% of the time to break even. It won 34%.

All the trades are in [`results/paper_trades.csv`](results/paper_trades.csv), including the bad ones. `python -m tools.report` checks my numbers.

### Why it loses, and what I changed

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

### Things I tested that didn't work

- Copying good wallets. In my recordings 34% of 35,933 traders were in profit and the good ones stayed good, but someone who copies them 0.4 seconds later lost 5.5% per coin. They win because they're first (`python -m tools.trader_report`)
- Being a bit faster. Behind a famous trader the first place in line made 8% (before paying for the place), the second 2%, and from the third on you pay the others. Being there *before* them would have made 19%, so the bot now tries to learn when they buy. It isn't good enough yet (`python -m tools.ahead_report`)
- Buying at launch when the creator bought 17+ SOL. It looked good for one morning, but 6 of the next 7 launches lost. Two bots still try it with small bets (`python -m tools.ride_report`)
- Buying the dip after one big sale, and buying after the creator has sold everything. Both lost 4 to 7%, on more than a thousand coins each

If a bot really made 10% per trade, it would still take about 300 to 1,000 trades to know. `python -m tools.proof_report` shows how far each bot is. So far none of them has a proven profit.

## Try it without any keys

```
pip install -r requirements.txt
python -m tools.demo
```

This opens the app in your browser with all my recorded trades in it. The Radar page plays recorded coins, so you can watch it warn.

![The app showing all 20 bots ranked by profit](images/app.png)

## How the fake trades work

The bot builds the same transaction a real trade would use and runs the actual pump.fun program on a copy of the live blockchain state, on your PC. Fees, slippage, delay and failed trades all count against it. When a bot loses too much it stops, replays recorded coins, and only keeps new rules if they also work on coins it hasn't seen. The app shows why each trade happened and which rule blocked the ones that didn't. You can also let language models trade against each other for a set time.

## Run the real thing

You need Windows 11, Python 3.13 and a decent CPU. The demo and the tests also run on Linux.

1. Copy `.env.example` and name the copy `.env`
2. Put in a free [Helius](https://helius.dev) key. It works without one, but the public data is slow
3. Run `run_trench_bot.bat`
4. For the app window: `.venv\Scripts\python -m ui.desktop_app`
5. After a day or two: `.venv\Scripts\python -m tools.home_report` tells you if everything ran, if any bot is close to proof, and what the radar saw

While it runs, Windows doesn't go to sleep on its own (only when plugged in, and you can switch that off). It makes its own empty wallet key to sign the fake trades. Don't put money in it.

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
paper/         the papers and their experiments
ui/            the desktop app
```

Each part runs as its own process, and they talk through shared memory so it stays fast.

## Tests

```
python -m tests.offline_checks
```

376 checks, no internet needed. They also run on GitHub after every push, and one of them makes sure nothing in the code can send a real transaction.

## Known problems

- It loses money overall. The changes make it lose less, but I can't show that it wins
- I only recorded less than four hours on two days. The people behind the crashes change their wallets all the time, so what works today can stop working
- It uses a lot of internet, 0.5 to 1 GB an hour, because it listens to every trade on pump.fun. Don't run it on a hotspot or a slow holiday Wi-Fi (I jammed one that way). You can turn that off in Settings, but then it skips most coins. The free server also has holes: once a coin is a quarter of the way the bot heard 97 to 100% of its trades in my tests, but about 4 in 10 trades of tiny coins got lost. The bot notices that and doesn't judge those coins
- There's a limit for how far the price would fall if a coin's big wallets sold at once. I don't know the right number yet, so it's off until you set one in Settings. `python -m tools.holder_report` says when it has seen enough coins to pick one
- Some big wallets test their sale right before they dump, and the bot can see that. In 47 minutes of live coins the price halved within a minute on 4 of the 12 coins where that happened (normally it's about 5%). But most dumps come without a warning, and a few of those coins shot up afterwards, so selling on it did worse on average. It's off until you switch it on
- Two weeks is a short test, and I've only run it on my own PC

## Please don't use this to trade real money

It lost money in my test, and most people lose money on these coins. I made this to learn, and it's not financial advice.

## License

MIT
