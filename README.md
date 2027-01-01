<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg"><img src="assets/logo-light.svg" alt="Trench Bot" height="64"></picture></p>

<p align="center">Training AI models in every way I can think of,<br>until one of them is good enough to trade with real money (scroll down to see that).<br>On the way I also built two standalone tools for any bot: the Freqtrade gap finder and the six-gate exam.</p>

<p align="center"><b><a href="https://discord.gg/tcXUMtk5aD">Join the Discord</a></b> or <a href="https://mexicanhotchocolate.github.io/trench-bot/">try it in the browser</a></p>

<p align="center"><a href="https://github.com/MexicanHotChocolate/trench-bot/actions/workflows/tests.yml"><img src="https://github.com/MexicanHotChocolate/trench-bot/actions/workflows/tests.yml/badge.svg" alt="tests"></a> <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="license: MIT"></a> <img src="https://img.shields.io/badge/python-3.12%2B-blue" alt="python 3.12+"></p>

## The backtest wins. Your bot loses. Why?

**[Drop in your Freqtrade folder and find out](https://mexicanhotchocolate.github.io/trench-bot/gap/).** It pairs every backtest trade with the live one, shows you where the money went, and says what to do about it, with the Freqtrade command to copy. No install, and the files never leave your browser.

[![An example with made-up trades: the backtest makes +117, the live bot +1, and most of the difference comes from trades that closed at another moment](images/gap.png)](https://mexicanhotchocolate.github.io/trench-bot/gap/)

It finds the files in the folder by itself, or you choose them: the database (`tradesv3.sqlite`) and the backtest of the same days. You don't have one? It gives you the command. After that your live trades go right through [the exam](#2-the-exam), so you also see if the bot is any good.

With Trench Bot on the same computer it's one line, and it even runs the missing backtest for you:

```
python start.py gap
```

[How it works, and what it can't tell you](gap/README.md). People have asked this in Freqtrade's issues since 2018, and the usual answer is to go through your trades by hand.

**I need real bots.** So far it has only seen made-up ones, where I knew what was wrong. If you run Freqtrade, put yours through and [tell me if the answer makes sense](https://github.com/MexicanHotChocolate/trench-bot/issues/new/choose). The button "Copy the result" gives you a text without your coins or your settings in it.

<p align="center"><a href="https://discord.gg/tcXUMtk5aD"><img src="images/discord.svg" alt="Join the Trench Bot Discord" width="100%"></a></p>

<p align="center"><b>Want to be a contributor? <a href="https://discord.gg/tcXUMtk5aD">Join the Discord</a> and press "Apply as Builder".</b><br>It's also where you get the updates, and where you can show your bot.</p>

## What this is all about

![The road: train a bot, then six gates, then real money. My AI has passed 1 of 6, nobody is at the end yet](images/road.svg)

The goal is one AI that can trade with real money. I don't know which way of training gets there, so I'm trying all of them: small models built from scratch, big pretrained ones, and bots that keep learning while they run. And you can train yours in here too.

The hard part is knowing when one is really good. Every trading bot looks great in its own backtest. Mine made +23.6% per trade, and I was super happy. Then I tested it on a day it had never seen, and it lost 8.8%. Most of the profit had come from one single person, and the AI had learned them by heart.

So every model goes through the same exam before it may touch real money: six gates that don't let you fool yourself. It works for any other bot as well, and for the trades you make by hand.

At the end of it is the final bot. **It doesn't exist yet.** Nobody has passed it yet, me included.

## Every way I've trained it so far

| Method | How it learns | What came out |
|---|---|---|
| Decision trees ([the pilot](docs/pilot.md)) | from what buying at every single moment would have made | +23.6% per trade on my recordings, -8.8% on a day it had never seen |
| The same on 18 times more coins (`more_ai`) | 11,149 launches from two different months | -0.1% per trade, the closest one so far |
| Small transformers, [built from scratch](radar/README.md) | read a coin's trades like words in a sentence | good at seeing crashes coming, but a bot that only listens to them loses 10.3% per trade |
| A model [pretrained on tables](big/README.md) | reads solved examples, no training at all | knows as much from 3,000 examples as my trees from 29,000, still loses |
| A [1.7B language model](big/README.md) (Qwen3) that reads trades instead of text | thin new layers in a model that already learned from a big part of the internet | learned my coins by heart. On new ones it gets 0.611, my small net 0.923 |
| Learning while it runs | after 500 new coins it trains again, and the new one has to beat the old one | works, but it hasn't made the pilot profitable |
| 20 bots with rules, no AI | they don't, that's the comparison | -3.7% per trade, live on paper |

Everything else I tried is in [what didn't work](docs/what-failed.md). Know a way that's missing? [That's the most wanted one](https://github.com/MexicanHotChocolate/trench-bot/issues/19).

## Build it with me

I'm looking for two kinds of people: those who can train a better model, and those who can prove that it isn't better.

For the first ones, [bring a way of training that nobody here has tried](https://github.com/MexicanHotChocolate/trench-bot/issues/19). The recorded coins, the fees and the late orders are all there, you only bring the idea.

For the second ones, the six gates are supposed to stop every bot that only got lucky, and there may still be holes in them: someone broke them before by opening ten coins at once with only one time per trade ([now fixed](https://github.com/MexicanHotChocolate/trench-bot/issues/11)). Which assumption breaks next? Send it the strangest trade history you can come up with, or attack the statistics behind [gate 5](luck/README.md).

There's also a lot to harden in the code: the exam runs in Python and in JavaScript and both have to agree on every gate, the file reader has to cope with every export people throw at it, and the live trading has to survive a server that loses trades.

The [open issues](https://github.com/MexicanHotChocolate/trench-bot/issues) say which files each one is about and when it's done. New here? Start with a [good first issue](https://github.com/MexicanHotChocolate/trench-bot/issues?q=is%3Aopen+label%3A%22good+first+issue%22). For the hard ones look at [help wanted](https://github.com/MexicanHotChocolate/trench-bot/issues?q=is%3Aopen+label%3A%22help+wanted%22).

**Apply to be a contributor:** [join the Discord](https://discord.gg/tcXUMtk5aD), open #join-the-crew and press "Apply as Builder". It asks four questions. You don't have to apply to send a pull request, but in there you get the updates, somebody to ask, and a room only for builders.

(There's no Trench Bot coin and there never will be. Nobody from here will ask for your wallet.)

## Where do you start?

| You... | Do this | You need |
|---|---|---|
| **want to train your own AI** | `python start.py train` (it takes less than a minute) | Python |
| **have a bot or a backtest**, for any market | `python start.py exam my_trades.csv` | Python |
| **trade by hand** | the same with the trades you've exported, or take the whole exam [in your browser](https://mexicanhotchocolate.github.io/trench-bot/luck/) | Python, or only a browser |
| **have a Freqtrade bot** that does worse than its backtest | drop its folder into [this page](https://mexicanhotchocolate.github.io/trench-bot/gap/), or `python start.py gap` | a browser |
| **have an idea for a rule** | type it into [the playground](https://mexicanhotchocolate.github.io/trench-bot/playground/) and press Run | a browser |
| **just want to look around** | `python start.py look`, or [guess if a crowd is real](https://mexicanhotchocolate.github.io/trench-bot/radar/), against my AI | Python, or only a browser |

(The pages run in your browser and upload nothing. They're also in the download, so they work without internet.)

**The easy way:** [download everything](https://github.com/MexicanHotChocolate/trench-bot/archive/refs/heads/main.zip), unzip it and double-click `start.bat` (on Linux or a Mac: `python start.py`). It installs what it needs into its own folder and shows you a menu. You need [Python 3.12 or newer](https://www.python.org/downloads/). GitHub tries exactly that on fresh Windows, Mac and Linux computers after every change.

**Or let your AI do it:** open the folder in Claude Code and type `/trench-bot`, in Codex type `$trench-bot`, and in Gemini CLI or Antigravity just say "set up trench-bot". It installs everything, asks before anything big, explains how it works and tells you honestly if it makes money. [This is what it gets told](.claude/skills/trench-bot/SKILL.md).

No keys, no wallet, no sign-up.

## 1. Train it

Your AI is one small file. You only decide what it looks at:

```python
# my_bots/my_ai.py
HOLD = 30  # seconds until it sells again

def look(coin):
    now = coin.recent(10)
    return [coin.trades, coin.price, coin.wallets, coin.sellers / coin.wallets, coin.chance, now.buys, now.sol]
```

`python start.py train` plays it through 612 real pump.fun launches, works out what buying at every single moment would have made (with all fees, and with orders that arrive late), and learns from that. If you'd rather write a rule yourself, that works too: [the playground](playground/README.md) has everything you can use, and seven examples.

Those 612 launches come from a few hours, and an AI can learn a few hours by heart. `python start.py train --more` gets a whole extra day as well: 10,537 launches from October, one download of 15 MB (made from [pumpdata.fun's free day](https://huggingface.co/datasets/pumpdatafun/pump-fun-trades-sample), CC BY 4.0). Then my example AI makes 298 trades instead of 46, and -0.1% per trade instead of a lucky +21%. That's no profit yet, but nobody else in the table below gets that close with enough trades.

`coin.chance` is my [crash radar](docs/findings.md). It says how likely it is that one person with a lot of wallets is behind the whole crowd.

## 2. The exam

This is the first AI that `train` makes for you, on 871 launches it has never seen:

```
THE EXAM: first_ai

  FAIL  1. Enough trades                    46 (it takes 50)
  pass  2. Wins on coins it has never seen  +21.1% per trade on 871 launches
  FAIL  3. Still wins without its best 3    -4.6%
  pass  4. Survives a bad day               +17.8% with late orders and worse prices
  FAIL  5. Can't be luck                    a gambler made 2.3 out of 1 (it takes 100)
   -    6. Did it live                      a backtest can't show that

NOT READY FOR REAL MONEY: 2 of 6
Next: Let it trade more often, or for longer. With so few trades even a coin flip looks like a genius.
```

+21% per trade on new coins! It would be easy to stop here and call it a winner. But take away its three best trades and it loses money. And with `--more` it has to win on a second day too, and there it loses 7.9% per trade.

| Gate | What it stops |
|---|---|
| 1. Enough trades | 12 trades and a big smile |
| 2. Wins on coins it has never seen | an AI that has learned the past by heart |
| 3. Still wins without its best 3 | one lucky coin that pays for everything |
| 4. Survives a bad day | an edge that needs perfect prices and instant orders |
| 5. Can't be luck | trying 100 versions until one looks good ([how it knows](luck/README.md)) |
| 6. Did it live | every mistake a backtest can hide, on 14 different days |

It takes rules, AIs, and the trades of any other bot as CSV or JSON, like Freqtrade or TradingView write them. So far:

| Who | Gates | Average per trade | Trades |
|---|---|---|---|
| first_ai | 2 of 6 | +21.1% | 46 |
| more_ai | 1 of 6 | -0.1% | 298 |
| follow_the_crowd | 1 of 6 | -3.1% | 408 |
| my 20 bots with rules, live on paper | 1 of 6 | -3.7% | 1,847 |
| take_profit | 1 of 6 | -4.0% | 590 |
| buy_everything | 1 of 6 | -6.7% | 798 |
| the AI pilot | 1 of 6 | -8.8% | 185 |
| listen_to_the_radar | 1 of 6 | -10.3% | 359 |
| real_crowds_only | 1 of 6 | -10.6% | 160 |
| ride_the_scammer | 0 of 6 | -3.4% | 29 |
| late_and_strong | 0 of 6 | -8.9% | 19 |

If you beat them, [show me](https://github.com/MexicanHotChocolate/trench-bot/issues/new/choose) and you're in the table.

## 3. Let it trade live, with fake money

`python start.py live my_bots/my_ai.py` lets your bot trade every new launch on pump.fun while it happens. It sees exactly what it saw in training (a test compares every trade), its orders arrive about a second late, and every trade goes into a file that you take back to the exam. It needs about 0.8 GB of internet per hour, so please not on a hotspot (I jammed a holiday Wi-Fi like that).

My own bots do the same with a whole app around them: [how that works](docs/live.md).

You already have a bot running in Freqtrade? Then you don't need any of this. `python start.py gap` takes its live trades, compares them with the backtest and sends them through the exam.

## 4. The final bot

My AI looks at every coin on pump.fun twice a second and asks one question: **does buying right now pay?** After 500 new coins it trains again, and the new version has to beat the old one. It has to earn every bigger bet: [only while its last 50 coins are up](docs/pilot.md#it-has-to-earn-it). On that day in October this rule would have stopped every single one of its 185 bets.

| Average per purchase, all fees | |
|---|---|
| Buying at a random moment | -10.7% |
| My 20 bots with rules, in November | -3.7% |
| The AI in my recordings from December, always learning from the past | +23.6% (85 purchases, range +0% to +47%) |
| **The same AI on a whole day it had never seen**, October 15 with 10,537 coins | **-8.8%** (185 purchases, range -15% to -3%) |
| The AI if it can also learn during that day | -4.1% (174 purchases, range -9% to +1%) |

So **it doesn't make money yet**. The +23.6% looked great, but most of it came from one single person, who launched coin after coin with exactly 19.98 SOL. The AI had learned them by heart. Without their coins it's +6.6%, and if it never learned from that person at all, it loses 5.9%. On another day it's worse than my simple rules.

It isn't stupid, though. During the day in October it knew 26% of what would happen to a coin, and it avoids most of the bad ones. But knowing what's bad isn't enough. I gave it orders that take 0.2 seconds, a second AI that decides when to sell, and no fees at all, and its favorite coins still only end up around zero. I think that's the real result here, and I only found it because I kept testing my own good news. [How it works, how I found out, and what didn't help](docs/pilot.md). `python -m pilot.stress` shows who paid for the profit, and `python -m pilot.account 0.33` what $20 would have become.

What's next: more days (I've [written](paper/predictions_december_26.md) [down](paper/predictions_december_26_more.md) what I expect from December 26 before I have the data), and [a much bigger model](big/README.md) as soon as I'm back at a real graphics card.

**When does it trade real money?** When a bot has passed all six gates, and not a day earlier. Until then there's no code in this repo that could send a real transaction, and a test makes sure of that. Then it will be your money and your decision. Passing means that the usual ways to fool yourself are ruled out. It doesn't mean that it wins tomorrow.

## What's in here, and what it's for

| Part | Its job on the road |
|---|---|
| [`road/`](road) | the road itself: training, the exam, live trading |
| [`playground/`](playground/README.md) | 1,483 real launches to train and test on |
| [`radar/`](radar/README.md) | the crash radar, the best thing your AI can look at. Also on its own: `pip install git+https://github.com/MexicanHotChocolate/trench-bot` |
| [`luck/`](luck/README.md) | gate 5: gamblers who bet on your trades. Without a real edge they get rich at most once in 100 times |
| [`gap/`](gap/README.md) | why a Freqtrade bot makes less live than in its backtest, and what to do about it |
| [`pilot/`](docs/pilot.md) | my own AI, the one that's supposed to become the final bot |
| `strategies/`, `trainer/`, `execution/`, `ui/` | my 20 bots, how they learn from each other, the fake trades and the app ([as a pipeline](docs/pipeline.md)) |
| [`paper/`](paper/README.md) | two papers, and predictions I made before I had the data |
| [`cookbook/`](cookbook/README.md) | small scripts that do one thing each |

## What I found out on the way

![218 wallets buy a brand new coin. 186 of them sell in the same moment, most likely one person](radar/crash.svg)

This is a real coin. 218 wallets bought it, and 21 seconds after the launch 186 of them sold in the same fifth of a second. That's most likely one person with a lot of wallets, and it happens all the time. There's also a second crash after a coin graduates, when everybody thinks it's safe.

- [Everything about the crashes](docs/findings.md), and the two papers about them
- [What didn't work](docs/what-failed.md), probably the most useful page
- [How my AI works, and how its good result fell apart](docs/pilot.md)
- [What I predicted, and what came out](paper/results.md), also when I was wrong

AI has helped me a lot with this project. What to build, what to test and what not to believe was my part.

## Help me break it

Train something, send it through the exam and [tell me how it went](https://github.com/MexicanHotChocolate/trench-bot/issues/new/choose), also if it failed. If you think a gate is too easy or unfair, even better. `python -X utf8 -m tests.offline_checks` runs 641 checks without internet (five of them only if PyTorch is there), and GitHub runs them on Windows and Linux after every push. [How to help](CONTRIBUTING.md).

This is not financial advice. Most people lose money on these coins, and so far every bot in here would have too.

The code has the MIT license. The [two papers](paper/README.md) don't, please ask me before you publish a copy.
