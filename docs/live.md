# Trading live, with fake money

This is how a bot gets through the last gate of the [exam](../README.md#2-the-exam).

## My bots

The radar is part of a bot that paper trades brand new Solana memecoins and teaches itself which rules work. It hears every trade on pump.fun. Four of its 20 bots do what the [AI pilot](pilot.md) says, the others have different rules, and every night the worst ones get replaced by mixes of the best ones. For a fake trade it builds the same transaction a real one would use and runs the actual pump.fun program on a copy of the live blockchain state.

**It loses money.** In two weeks of paper trading it was up 3.24 SOL at its best and ended at -6.33 SOL. I found out why and fixed a lot, so it should lose less now, but no bot has a proven profit.

- [How it works, as a pipeline](pipeline.md)
- [Two weeks of paper trading](two-weeks.md), with all 1,847 trades
- [What didn't work](what-failed.md), probably the most useful page

![The app showing all 20 bots ranked by profit](../images/app.png)

### Run it

You need Windows 11, Python 3.13 and a decent CPU. (Training, the exam and your own bots also run on Linux and on a Mac.)

1. Copy `.env.example` and name the copy `.env`
2. Put in a free [Helius](https://helius.dev) key. It works without one, but the public data is slow
3. Double-click `start.bat` and pick 5. That opens the app, and the app starts the bot (`run_trench_bot.bat` runs it without the app)
4. After a day or two pick 6. It tells you if everything ran, if any bot is close to proof, and what the radar saw

While it runs, Windows doesn't go to sleep on its own (only when plugged in, and you can switch that off). It makes its own empty wallet key to sign the fake trades. Don't put money in it.

## Known problems

- It loses money overall. The changes make it lose less, but I can't show that it wins
- I only recorded less than four hours on two days. The people behind the crashes change their wallets all the time, so what works today can stop working
- It uses a lot of internet, 0.5 to 1 GB an hour, because it listens to every trade on pump.fun. Don't run it on a hotspot or a slow holiday Wi-Fi (I jammed one that way). You can turn that off in Settings, but then it skips most coins. The free server also has holes: once a coin is a quarter of the way the bot heard 97 to 100% of its trades in my tests, but about 4 in 10 trades of tiny coins got lost. The bot notices that and doesn't judge those coins
- There's a limit for how far the price would fall if a coin's big wallets sold at once. I don't know the right number yet, so it's off until you set one in Settings. `python -m tools.holder_report` says when it has seen enough coins to pick one
- Some big wallets test their sale right before they dump, and the bot can see that. In 47 minutes of live coins the price halved within a minute on 4 of the 12 coins where that happened (normally it's about 5%). But most dumps come without a warning, and a few of those coins shot up afterwards, so selling on it did worse on average. It's off until you switch it on
- Two weeks is a short test, and I've only run it on my own PC
