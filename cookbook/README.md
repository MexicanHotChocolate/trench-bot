# Cookbook

Small scripts that do one thing each. No keys, no wallet, no config. Run them from the main folder after `pip install -r requirements.txt`.

| Run this | What you get | Internet |
|---|---|---|
| `python -m cookbook.watch_launches 60` | every new pump.fun coin the moment it's created | very little |
| `python -m cookbook.watch_graduations 600` | every coin that graduates (some hours that's only one every few minutes) | very little |
| `python -m cookbook.coin_right_now COIN` | how full a coin's curve is, or what's left in its pool | one or two requests |
| `python -m cookbook.score_a_coin` | how the crash radar gets more and more sure about a real coin | none |
| `python -m cookbook.what_a_trade_costs 0.1 20` | what 0.1 SOL really buys when the curve is 20% full, and what you've lost before anything happened | none |

The bigger tools work the same way:

| Run this | What you get |
|---|---|
| `python -m playground playground/rules/take_profit.py` | your trading rule on 1,483 real launches ([playground](../playground/README.md)) |
| `python -m radar.check COIN` | what the radar says about any coin |
| `python -m tools.graduate COIN` | the first 15 minutes after any coin graduated, also weeks later |
| `python -m tools.after_report paper/graduates_history.json` | when graduates get emptied, 75 random ones from eleven days |
| `python -m tools.demo` | the whole app with recorded coins |

Nothing in this repo can send a real transaction, and a test makes sure it stays that way.

If you write a script like this that you'd have liked to find here, open a pull request. One file, one job, and the first line says what it does.
