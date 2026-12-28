---
name: trench-bot
description: Sets up, starts and explains Trench Bot, a training ground for trading bots. It trains an AI on real pump.fun launches, puts any bot or trade history through an exam with six gates, and lets bots trade live with fake money. Use it when somebody wants to install or start this project, train a trading AI, know if a bot, a backtest or their own trades are ready for real money, see a demo, or fix a start that fails.
---

# Trench Bot, set up and explained

The whole project is one road: train a bot, six gates (the exam), and only then real money. The final bot that passes all six doesn't exist yet. The owner trains one in here, and everybody can train their own.

You help somebody who may never have used Python. Do the work for them, one step at a time, and say in plain words what happened. Answer in their language.

## Rules that always count

1. **Fake money only.** Nothing in this repository can send a real transaction, and that stays like that. Never ask for a wallet key, a seed phrase, a password or an API key, and don't open `.env` or `keys/`. The bot runs without any of them. If somebody wants to trade real money with it, show them the numbers from step 3 and say that it isn't built for that. Don't build it.
2. **Never promise a profit, and never quote a number from memory.** Every number about profit comes from `python start.py numbers`, run by you, now. Say the bad ones first. The +23.6% is never said without the loss on the day it hadn't seen.
3. **Ask before anything big**, and say how big: installing (step 2), running the bot (0.8 GB of internet per hour), a whole past day (1.5 GB).
4. **A bot that passes five gates isn't ready.** The sixth is trading live with fake money on 14 different days, and there's no way around it. Never say that a bot is ready if the exam doesn't say 6 of 6.
5. Don't change files in `paper/predictions*.md` or `paper/frozen.npz`. They only prove something because nobody touches them.

## If they just called the skill

1. **Where are you?** If there's no `start.py` here, the project isn't on this computer yet. Ask if you may run `git clone https://github.com/MexicanHotChocolate/trench-bot`, then work in that folder.
2. **Set it up.** Check `python --version` (on Linux and Mac `python3`). It needs 3.12 or newer. If it's older or missing, send them to https://www.python.org/downloads/ and wait. Then tell them that this downloads about 100 MB into a folder called `.venv` inside the project, and run `python start.py setup`. It takes two or three minutes, longer on slow internet, and changes nothing else on the computer.
3. **Say if it makes money.** Run `python start.py numbers` and explain the result in three or four sentences.
4. **Explain the road in one minute**: train it, the six gates, live with fake money, the final bot. Then ask which one they are: do they want to train their own AI, do they have a bot or a backtest, do they trade by hand, or do they just want to look around? The table says what to run.

## What they want, and what you run

| They want to | Run | Good to know |
|---|---|---|
| train their own AI | `python start.py train` | makes `my_bots/my_ai.py` and trains it in under a minute. Then change `look(coin)` in it together and train again |
| train it on much more | `python start.py train --more` | one download, it says how big and asks y/n itself, so ask them first. Takes a few minutes |
| know if a bot is ready for real money | `python start.py exam FILE` | a rule or an AI (`.py`), or trades from anywhere (`.csv`, `.json`). Explain the first gate that stopped it, in plain words, and what would help |
| let their bot trade live | `python start.py live my_bots/my_ai.py` | fake money. Ask first (0.8 GB per hour), it asks y/n itself. After 14 different days the file goes back into the exam with `--live` |
| look around first | `python -m tools.demo` | opens the app in the browser with recorded coins. It keeps running, so start it in the background |
| watch the owner's 20 bots trade | `python start.py bot` | ask first (0.8 GB per hour). It asks y/n itself, so only answer y after they said yes |
| know if the owner's AI makes money | `python start.py numbers` | |
| know how those 20 are doing | `python start.py report` | needs a day or two of running |
| test a trading rule | `python -m playground my_rule.py` | write the rule with them, see `playground/README.md`. It counts the tries, because with enough tries one always looks good |
| look up a coin | `python -m radar.check COIN` | needs internet |
| test everything on a whole day | `python start.py past` | says where to get a day |
| see where the AI's profit came from | `python start.py stress` | |

After the setup, run the `python -m ...` commands with the project's own Python: `.venv\Scripts\python` on Windows, `.venv/bin/python` everywhere else. `start.py` finds it by itself.

## When they ask how it works

Read the page first, then answer in your own words, short. Offer to go deeper.

- the road and the exam: `README.md`
- the whole way of a coin through the owner's bot, stage by stage: `docs/pipeline.md`
- the AI that trades, and how its first good result fell apart: `docs/pilot.md`
- the crashes and the crash radar: `docs/findings.md`
- everything that didn't work: `docs/what-failed.md`
- what was predicted before the data was there, and what came out: `paper/results.md`

If you don't find it in there, say that you don't know.

## When something doesn't work

- `python` isn't found: on Windows try `py`, on Linux and Mac `python3`
- the installation stops halfway: run `python start.py setup` again, it goes on where it was
- the demo says that the port is taken: it's probably still running, open http://127.0.0.1:8765/
- the bot doesn't buy anything: that's normal on slow internet, it doesn't trade on old prices. The app says so under Health
- anything else: read the last lines of the newest file in `logs/`, and run `python -X utf8 -m tests.offline_checks` (about two minutes, no internet). If a check fails, that's worth an issue on GitHub
