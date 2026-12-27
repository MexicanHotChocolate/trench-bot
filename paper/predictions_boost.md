# Does the second crash wait for BOOST?

Written on December 26, 2026, before I looked at any coin from July or August. The commit that adds this file is the proof.

Since July 21, 2026 (14:23 UTC, as reported) pump.fun buys every coin that graduates for about five minutes. In the coins I know, all from December, almost no pool gets emptied between minute 1 and 4, and then it starts ([what came out so far](results.md)). My idea is that the owners wait until pump.fun's money is used up. If that's right, nobody had a reason to wait before July 21.

How it works, decided before looking:

- Two groups, drawn at random from all graduations: July 7 to 19 (before) and July 23 to August 4 (after), both in UTC
- 60 coins with a normal pool in each group, read like in the [December test](predictions_history.md): a look about every 30 seconds for 15 minutes, normal means at least 40 SOL at the first look, emptied means 60% of the SOL is gone between two looks at most 65 seconds apart
- At most 20 MB for each group. If that stops me earlier, it's about the coins I have, and I say so

What has to happen if I'm right:

1. Of the coins that are not empty after one minute, a larger share gets emptied between minute 1 and 4 in the group before BOOST than in the group after it (one-sided Fisher test, p below 0.01). With one such crash in the group after it, that takes nine before it

If the two groups look the same, BOOST is not the reason, and I'll write that here in [results](results.md). Other things can have changed in July too, so even a clear difference is only strong evidence and no proof.
