# The second crash on coins from other days

Written on December 26, 2026, before I looked at any of these coins. The commit that adds this file is the proof.

My [predictions about the second crash](predictions_second_crash.md) come from 61 graduates, and nearly all of them are from one morning. They wait for new coins that my bot has to collect. But the blockchain keeps everything, so I can also go back and check coins from days on which I didn't record anything. This is a separate test, and it doesn't replace the other one.

How it works, decided before looking:

- The coins are drawn at random (seed 26) from all graduations between December 12 and December 22, 2026, 24:00 UTC. My recordings start on December 23, so none of these coins had any part in the idea
- I look at each pool about every 30 seconds for the first 15 minutes, by reading the last transaction before each moment. A coin counts under the same rules as before: a normal pool (at least 40 SOL at the first look, which has to come within 90 seconds), and "emptied" means that 60% of the SOL is gone between two looks that are at most 65 seconds apart
- The verdict is about the first 200 coins in the order in which they were drawn. If the data limit (30 MB) stops me earlier, it's about the ones I have, and I say so
- `python -m tools.after_report` judges them with the same code as the coins of the bot

What has to happen if I'm right:

1. The clock. More of the crashes happen between minute 4.5 and minute 8 than if every minute was equally dangerous (one-sided binomial test, p below 0.01)
2. The cost. Buying at minute 3 and selling at minute 9 loses at least 5% on average, all fees included

I also expect that between 10% and 45% of the coins get emptied within 15 minutes, but that is a guess and not a test. I can't check the radar this way, because that needs every trade before the graduation and would take too much data.

What I know already: while testing if this works at all, I saw one coin from December 26 that lost its SOL within minutes. It's not in the time range above.
