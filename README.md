# Trench Bot

[![tests](https://github.com/MexicanHotChocolate/trench-bot/actions/workflows/tests.yml/badge.svg)](https://github.com/MexicanHotChocolate/trench-bot/actions/workflows/tests.yml) [![license: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE) ![python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

![218 wallets buy a brand new coin. 186 of them sell in the same moment, most likely one person](radar/crash.svg)

This is a real coin. 218 wallets bought it, and 21 seconds after the launch 186 of them sold in the same fifth of a second. That's most likely one person with a lot of wallets. I built a small AI model that tries to see this coming, a bot that lets this AI trade with fake money and learns from every coin it hears, and a place where you can test your own trading rules on real launches.

## Start here

**The easy way:** [download it](https://github.com/MexicanHotChocolate/trench-bot/archive/refs/heads/main.zip), unzip it and double-click `start.bat` (on Linux or a Mac: `python start.py`). It installs what it needs into its own folder and asks what you want to do. You need [Python 3.12 or newer](https://www.python.org/downloads/).

**Or let your AI do it:** open the folder in Claude Code and type `/trench-bot`, in Codex type `$trench-bot`, and in Gemini CLI or Antigravity just say "set up trench-bot". It installs everything, asks before anything big, explains how it works and tells you honestly if it makes money. [This is what it gets told](.claude/skills/trench-bot/SKILL.md).

Or pick one thing:

| I want to... | Do this | You need |
|---|---|---|
| **guess if a crowd is real**, against the AI | download [`radar/index.html`](radar/index.html) and open it | a browser |
| **test my trading strategy** on 1,483 real launches | download [`playground/index.html`](playground/index.html) and open it, or in Python: `python -m playground playground/rules/take_profit.py` | a browser, or NumPy |
| **find out if my bot is good or just lucky** (any bot, any market) | download [`luck/index.html`](luck/index.html), open it and drop in your trades, or in Python: `python -m luck trades.csv` | a browser, or NumPy |
| **use the crash radar** in my own code | `pip install git+https://github.com/MexicanHotChocolate/trench-bot`, then `crash-radar --example` | NumPy |
| **look up any coin** | `python -m radar.check COIN` or `python -m tools.graduate COIN` | the requirements |
| **know if it makes money** | `python start.py numbers` | the requirements |
| **see the whole app** with recorded coins | `python -m tools.demo` | the requirements |
| **run small scripts** like a live list of new coins | [the cookbook](cookbook/README.md) | the requirements |

For everything that needs Python:

```
git clone https://github.com/MexicanHotChocolate/trench-bot
cd trench-bot
pip install -r requirements.txt
```

No keys, no wallet, no sign-up. Nothing in here can send a real transaction.

## Does your strategy really work?

![The playground: a rule on the left, and on the right what it made. The classic "out at +30% or -20%" loses 4% per trade](images/playground.png)

```python
# my_rule.py
def rule(coin):
    if coin.trades == 20 and coin.chance < 0.1:   # chance: what the crash radar thinks
        return "buy"
    if coin.holding and (coin.profit > 30 or coin.held > 60):
        return "sell"
```

`python -m playground my_rule.py` plays it on real launches in a second or two, with all fees and with orders that arrive late. The [browser version](playground/index.html) does the same in JavaScript, and a test checks that both make exactly the same trades. It also counts how many rules you've tried, because with enough tries one always looks good. **So far every rule in there loses money, mine too.** If you beat it, [show me](https://github.com/MexicanHotChocolate/trench-bot/issues/new/choose). [How it works](playground/README.md)

## Is your bot good or just lucky?

![A page that judges a list of trades. For the luckiest of 50 coin flippers it says: this could be luck](images/luck.png)

Drop in the trades of any bot or backtest, and it tells you if the profit is real. A normal t-test is easy to fool: I made up 20 bots that flip coins and buy the same 30 memecoins, and it called 34% of those records good. Mine was fooled in 0.1%, and it has a proof that it's never more than 1%, no matter how wild the trades are. It also shows if all of the profit comes from a few lucky trades. My own bots don't pass. [How it works](luck/README.md)

## The crash radar

After every trade it answers two questions: will one person crash this coin, and is this wallet one of theirs? It never sees a wallet address, only what the wallets do. It's four small transformers plus one simple formula (318,488 numbers together), written in plain NumPy, and it trains in 100 seconds on my laptop.

I tested it on 871 newer coins it had never seen, and 44 of them crashed:

| After a coin's first 15 trades | Score (0.5 is guessing, 1 is perfect) |
|---|---|
| The radar, 318,488 numbers | 0.95 |
| Simple counting, 113 numbers | 0.95 |
| Boosted trees | 0.93 |
| Only how much the creator bought | 0.91 |

The alarm of this first radar rang in 37 of the 44 crashes, typically 59 seconds before, and it's set so that on average at most 5% of normal coins ever set it off. The level moves with the market, and there's a proof in the paper that this keeps the promise in the long run.

It has weak spots too. 43 of the 44 crashes came within about an hour after the coins it learned from. It mostly knows recipes, and of the 7 crashes with a new one it only caught 2. I also tested it on a whole day two months earlier, with 420 crashes, and there the 0.95 was **only 0.75**. Back then the people behind it didn't buy big at launch. So now there are two radars, the first one and one that learned both days, and the higher warning counts. At the end of that day in October they get 0.97 together instead of 0.76, and on my recordings 0.92 instead of 0.95. Their alarm rings in 126 of the 140 crashes there, the first one alone in 10. On my recordings it's 32 of 44 instead of 37, so knowing two recipes costs a bit. By [the rule I had written down](paper/results.md) that failed twice before I used them anyway, because nobody knows which recipe comes next. The bot's own training starts with both days as well. And its warning alone doesn't make money, but together with everything else it's what the [AI pilot](#the-ai-pilot) trades on. More about it in [`radar/`](radar/README.md).

![The radar screen of the app: a list of coins with their chance of a crash. Seven of eight crashes were warned about, typically 44 seconds before](images/radar.png)

### What I found out about these crashes

I recorded 121 of them in less than four hours. Of 6,578 wallets that mostly took part in crashes, not one traded again the next evening (7% of the others did). This means a blacklist only helps for about ten minutes.

It's also a pretty bad business. The curve pays what other people put in, minus what their coins are still worth, minus fees. In 64% of the crashes hardly anyone else had bought, and by most ways of counting the typical crash earned about nothing.

You can even check a crowd by hand, because in a real one people come back. After 60 trades at least two wallets had bought again in 73% of the normal coins, but only in 2% of the crash coins.

And I found no sign that the order of the trades matters. If it doesn't, just counting them is enough (the proof is in the paper), and 113 numbers get almost as far as the big model.

## The AI pilot

The radar can say if a coin will crash. The pilot answers the question that matters: **does buying right now pay?** It looks at every coin on pump.fun twice a second, and when it says yes two times in a row, a bot buys on paper and sells 30 seconds later.

It sees how fast a coin moves, who holds it and how much profit they're sitting on, and it remembers how every wallet and every creator did in the coins before. What of that it really uses gets decided in every training, on coins it hasn't learned from.

It doesn't have to trade to learn. After a coin is over I know every trade in it, so it can work out what buying at any moment would have made, with all fees and late orders. After 500 new coins it trains again, and the new version has to beat the old one. If its paper trades end worse than it promised, it gets pickier, and it has to earn every bigger bet: [only while its last 50 coins are up](docs/pilot.md#it-has-to-earn-it). On the day in October that rule would have stopped every single one of its 185 bets.

| Average per purchase, all fees | |
|---|---|
| Buying at a random moment | -10.7% |
| My 20 bots with rules, in November | -3.7% |
| The AI in my recordings from December, always learning from the past | +23.6% (85 purchases, range +0% to +47%) |
| **The same AI on a whole day it had never seen**, October 15 with 10,537 coins | **-8.8%** (185 purchases, range -15% to -3%) |
| The AI if it can also learn during that day | -4.1% (174 purchases, range -9% to +1%) |

So **it doesn't make money yet**. The +23.6% looked great, but most of it came from one single person, who launched coin after coin with exactly 19.98 SOL. The AI had learned them by heart. Without their coins it's +6.6%, and if it never learned from that person at all, it loses 5.9%. On another day it's worse than my simple rules.

It isn't stupid, though. During the day in October it knew 26% of what would happen to a coin, and it avoids most of the bad ones. But knowing what's bad isn't enough. I gave it orders that take 0.2 seconds, a second AI that decides when to sell, and no fees at all, and its favorite coins still only end up around zero. I think that's the real result here, and I only found it because I kept testing my own good news. [How it works, how I found out, and what didn't help](docs/pilot.md). `python -m pilot.stress` shows who paid for the profit, and `python -m pilot.account 0.33` what $20 would have become.

All of my models are tiny. A big one that was pretrained on half the internet (1.7 billion numbers) is [ready to be taught](big/README.md) as soon as I'm back at a real graphics card, and it has to beat the small ones and its own twin with random numbers.

You can do the same with any other day: pick 5 in `start.bat`. It tests both radars, the second crash and the AI on a day nobody has looked at. My next one is December 26, and [what](paper/predictions_december_26.md) [I expect](paper/predictions_december_26_more.md) is already written down.

## The second crash

When a coin fills its curve it "graduates" to a normal pool, and that's when people think it made it. In my recordings 16 of 61 graduates lost most of their pool within minutes, usually in a single block. Almost all of them were from one morning, so I wrote down rules and then checked random coins from eleven other days, straight from the blockchain. **32 of those 75 coins got emptied in their first 15 minutes.** Someone who bought at minute 3 and sold at minute 9 lost 13.6% on average. Then I got every trade of a whole day in October: 211 of 776 graduates got emptied, and minute 3 to 9 cost 11.5%.

![Every red dot is a pool that was emptied, at the minute after graduation when it happened. Most of them come after minute 4](radar/after.svg)

I had also predicted an exact time window, minute 4.5 to 8, and that part failed. It's spread out more. But in both groups almost nothing happens between minute 1 and 4, and then it starts. I think I know why: for about five minutes pump.fun itself buys every fresh graduate, once every 11 seconds, with 17.6 SOL that it kept back (they call it BOOST). When that money is used up, the big holders sell. The buying is measured, the reason is still a guess, and the [test for it](paper/predictions_boost.md) is written down.

In my recordings the crash radar had rung for 8 of 12 coins that were emptied later, and only for 2 of 13 others. It never learned that a second crash exists.

The bot reads the pool of every new graduate for 20 minutes and shows them with a clock in the app. `python -m tools.graduate COIN` does it for any coin, and [what came out](paper/results.md) has all results, also the bad ones.

## The papers

- [A Crowd of One](paper/a_crowd_of_one.pdf): who is behind these crashes, what they earn, how the radar works, the proofs, and everything that didn't work
- [First in Line](paper/first_in_line.pdf): what speed is worth when you copy famous traders. First place in line makes 8%, third place already loses

Before I had any new data I wrote down [five predictions](paper/predictions.md) about the radar and [four](paper/predictions_second_crash.md) about the second crash. If one of them turns out wrong, it stays there as wrong. The first check is in: [one passed and one failed](paper/results.md).

## The bot

The radar is part of a bot that paper trades brand new Solana memecoins and teaches itself which rules work. It hears every trade on pump.fun. Four of its 20 bots do what the [AI pilot](#the-ai-pilot) says, the others have different rules, and every night the worst ones get replaced by mixes of the best ones. For a fake trade it builds the same transaction a real one would use and runs the actual pump.fun program on a copy of the live blockchain state.

**It loses money.** In two weeks of paper trading it was up 3.24 SOL at its best and ended at -6.33 SOL. I found out why and fixed a lot, so it should lose less now, but no bot has a proven profit.

- [How it works, as a pipeline](docs/pipeline.md)
- [Two weeks of paper trading](docs/two-weeks.md), with all 1,847 trades
- [What didn't work](docs/what-failed.md), probably the most useful page

![The app showing all 20 bots ranked by profit](images/app.png)

### Run it

You need Windows 11, Python 3.13 and a decent CPU. (Everything in the table at the top also runs on Linux and should run on a Mac.)

1. Copy `.env.example` and name the copy `.env`
2. Put in a free [Helius](https://helius.dev) key. It works without one, but the public data is slow
3. Double-click `start.bat` and pick 2. That opens the app, and the app starts the bot (`run_trench_bot.bat` runs it without the app)
4. After a day or two pick 3. It tells you if everything ran, if any bot is close to proof, and what the radar saw

While it runs, Windows doesn't go to sleep on its own (only when plugged in, and you can switch that off). It makes its own empty wallet key to sign the fake trades. Don't put money in it.

## Known problems

- It loses money overall. The changes make it lose less, but I can't show that it wins
- I only recorded less than four hours on two days. The people behind the crashes change their wallets all the time, so what works today can stop working
- It uses a lot of internet, 0.5 to 1 GB an hour, because it listens to every trade on pump.fun. Don't run it on a hotspot or a slow holiday Wi-Fi (I jammed one that way). You can turn that off in Settings, but then it skips most coins. The free server also has holes: once a coin is a quarter of the way the bot heard 97 to 100% of its trades in my tests, but about 4 in 10 trades of tiny coins got lost. The bot notices that and doesn't judge those coins
- There's a limit for how far the price would fall if a coin's big wallets sold at once. I don't know the right number yet, so it's off until you set one in Settings. `python -m tools.holder_report` says when it has seen enough coins to pick one
- Some big wallets test their sale right before they dump, and the bot can see that. In 47 minutes of live coins the price halved within a minute on 4 of the 12 coins where that happened (normally it's about 5%). But most dumps come without a warning, and a few of those coins shot up afterwards, so selling on it did worse on average. It's off until you switch it on
- Two weeks is a short test, and I've only run it on my own PC

## Help me break it

`python -X utf8 -m tests.offline_checks` runs 551 checks without internet (two of them only if PyTorch is there), and GitHub runs them on Windows and Linux after every push. If you find something that's wrong, or a rule that beats the playground, I'd like to know: [how to help](CONTRIBUTING.md).

## Please don't use this to trade real money

It lost money in my test, and most people lose money on these coins. I made this to learn, and it's not financial advice.

## License

MIT
