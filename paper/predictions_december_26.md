# What will December 26 look like?

Written on December 27, 2026, before I ordered the data. The commit that adds this file is the proof.

pumpdata.fun gives away one day of its archive, and I'm taking December 26, 2026 (UTC). All of my models, rules and favorite settings are older than the coins of that day, or were made without looking at it. So it's the first real look into the future for everything in here. `python -m tools.new_day FOLDER` checks all of this in one go, with everything as it is in this commit.

**The crash radar.** Two radars look together now, although two of my three tests said that they shouldn't ([results](results.md)). The score is the average after 15, 30 and 60 trades.

1. Both together get at least 0.85
2. They're at most 0.02 worse than the old one alone. That's the rule that failed twice, now on coins I have never looked at
3. Their alarm rings in at least 65% of the crashes, and in at most 10% of the other coins

**The second crash.** Coins that graduated into a normal pool.

4. Between 15% and 45% of them get emptied within 15 minutes (it was 26%, 43% and 27% before)
5. Buying at minute 3 and selling at minute 9 loses at least 5% on average

**The AI pilot.** The version that ships, 0.0005 SOL for every order.

6. It loses money: the average per purchase is below 0%, but above -15%
7. If it can also learn during that day, it's between -8% and +3%
8. Buying at a random moment loses between 8% and 13%

I'm surest about 5, 6 and 8, and least sure about 2. If 6 is wrong because the AI makes money, that would be great, but then I'd still want a second day like that before I believe it.

If 1 is below 0.75, two days of recipes weren't enough either, and the radar only ever knows yesterday.

My older predictions about [the radar](predictions.md) and [the second crash](predictions_second_crash.md) are about coins that the bot hears itself, so their verdict still waits for that. But the command shows what they would say.
