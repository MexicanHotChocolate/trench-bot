# Contributing

The easiest way to help is to break something I claim.

**Beat the playground.** Write a rule (5 lines are enough), run `python -m playground your_rule.py`, and if it says PROVEN, open an issue with the rule. So far nobody has done it, me included. Rules that fail in an interesting way are welcome too.

**Check my numbers.** Every number in the papers comes from a script in `paper/experiments`, and `paper/README.md` says which one. If you get something else, please tell me.

**Add a script to the [cookbook](cookbook/README.md).** One file, one job, no keys.

**Fix a bug.** Run the tests before you open a pull request:

```
pip install -r requirements.txt
python -X utf8 -m tests.offline_checks
```

They need no internet and take about a minute. If you fix something, add a check that fails without your fix.

## Rules

- Nothing that sends real transactions. This is a research project with fake money
- No wallet addresses of private people in the repo. The recorded coins only have numbers
- If a result is bad, it goes in anyway. The list of things that didn't work is the most useful part
- `paper/predictions*.md` and `paper/frozen.npz` never change. They only prove something because they're older than the coins
