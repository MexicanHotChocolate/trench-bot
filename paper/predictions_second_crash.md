# Predictions about the second crash

Written on December 25, 2026, in the evening, before any of the coins they are about existed. The commit that adds this file is the proof of the date. `python -m tools.after_report` checks them on what the bot collects. Nothing here will be changed afterwards. If one turns out wrong, it stays here as wrong.

Of 61 coins that graduated in my recordings, 16 lost most of their pool within minutes, 15 of them in one block. I found everything below by looking at those coins, and nearly all of them are from one morning. So this is a list of guesses, not of results. The coins are in `graduates.json` (numbered, without addresses), and `python -m tools.after_report paper/graduates.json` prints the numbers in the list below.

I count coins that graduated after midnight on December 26, 2026 (Mountain Time) into a normal pool (at least 40 SOL), seen within 90 seconds and looked at about every 30 seconds. Emptied means that 60% of the SOL is gone between two looks. The verdict on 1 to 3 is about the first 200 coins, the one on 4 about the first 100 rides, both in the order in which the coins graduated. It is made once, so nobody can wait for a better day.

1. There is a clock. More of these crashes happen between minute 4.5 and minute 8 after graduation than if every minute was equally dangerous (one-sided binomial test, p below 0.01). In the recordings it was 12 of 16, by chance it would have been 27% of them.
2. Holding through it costs a lot. Buying at minute 3 and selling at minute 9 loses at least 5% on average, all fees included. In the recordings it was 22%.
3. The crash radar sees it coming. It has only ever learned crashes before graduation, and to it a graduate is a normal coin. Still, its highest chance on the curve is higher for coins that get emptied later: a score of at least 0.70 (0.5 is guessing). In the recordings it was 0.90 on 25 coins, and it had rung for 8 of 12 emptied coins and for 2 of 13 others.
4. Riding along pays until minute 4. Buying coins the radar had rung for at the first look after graduation, and selling at minute 4, makes money on average after all fees. In the recordings 8 of 10 won, with a median of +29% and an average of +14%, but two lost nearly everything, and the range of that average is wide open (-22 to +43). I trust this one the least. If the 95% range of the average includes zero, or the average is only above zero because of the single best coin, it is dead, and I won't look for a better minute afterwards.

What would prove me wrong for good: crashes spread evenly over the 15 minutes would mean that I described one group on one morning.
