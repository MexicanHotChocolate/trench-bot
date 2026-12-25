# Predictions

Written on December 25, 2026, before any of the coins they are about existed. The commit that adds this file is the proof of the date. The model is frozen in `frozen.npz` (SHA-256 starts with `b3b7dd16aabb8b22`), and `python -m paper.experiments.future` checks everything below on what the bot collects from now on. Nothing here will be changed afterwards. If a prediction turns out wrong, it stays here as wrong.

Counted are coins launched after noon on December 25, 2026 (Mountain Time) that the bot followed from the launch, with at most 3% of the supply missed and fewer than 3,000 trades. A coin's life ends when the bot stops following it. For 2 and 3 only coins with at least 15 trades count (for a crash: before it). The verdict is about the first 100 crashes by launch time and the other coins up to then. It is made once, 6 hours after the 100th launch, so nobody can wait for a better day.

1. **It still works later.** The score after 15, 30 and 60 trades is at least 0.90 each time. (On the newer coins of the paper it was 0.95 to 0.96.)
2. **The alarm stays usable.** At most 10% of the coins that don't crash ever set it off. The alarm itself promises 5%, but the paper shows how that breaks when the market changes, so I expect less of it.
3. **It still warns in time.** At least 65% of the crashes set off the alarm before they happen.
4. **The order of trades still means nothing.** Shuffling the trades seen so far costs the nets less than 0.02 (mean over the five moments of the paper).
5. **Wallets are still thrown away.** Two crashes that are 30 minutes to a day apart share less than 1% of their wallets on average (all crashes the bot heard in that time).

What would prove me wrong for good: a score below 0.80 would mean the radar only knew the recipes of one morning. More than 20% false alarms would mean the promise is worthless without constant renewal.
