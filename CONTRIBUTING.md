# Contributing

The [open issues](https://github.com/MexicanHotChocolate/trench-bot/issues) are the best place to start, each one says which files it's about and when it's done. Write a comment if you take one, so nobody does it twice.

Want to be part of the crew? [Join the Discord](https://discord.gg/tcXUMtk5aD) and press "Apply as Builder" in #join-the-crew. You can also just send a pull request without it.

The easiest way to help is to train something and send it through the exam.

**Get into the table.** Train an AI (`python start.py train`) or write a rule, then `python start.py exam your_bot.py`. If you want it in the table in the README, open a pull request that puts it into `road/bots/`: the `.py` file, and the `.trained.npz` next to it if it's an AI. It doesn't have to be good. One that fails in an interesting way is worth more than another one that nobody understands.

**Fool the exam.** If you find a bot that passes gates it shouldn't, that's the best bug you can report. Same if a gate is unfair to a good one.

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
