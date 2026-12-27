# What came out

The predictions stay as they are. This page says what happened to them, and what I got wrong on the way.

## December 27, 2026: can one radar know two recipes?

The first crash radar only knows my recordings from December, and on October 15 it's a lot worse ([below](#december-27-2026-the-crash-radar-on-a-day-it-never-saw)). So I trained one on both days. Before that I [wrote down](predictions_radar_2.md) when it may replace the old one: at least 0.05 better on the end of the day in October, and at most 0.02 worse on my newer recordings. Neither of them learned from these coins.

| | Old, December | New alone, December | Both, December | Old, October | New alone, October | Both, October |
|---|---|---|---|---|---|---|
| after 15 trades | 0.952 | 0.912 | 0.924 | 0.757 | 0.966 | 0.966 |
| after 30 trades | 0.957 | 0.934 | 0.937 | 0.803 | 0.962 | 0.962 |
| after 60 trades | 0.960 | 0.952 | 0.953 | 0.824 | 0.970 | 0.970 |
| at 15% of the curve | 0.896 | 0.837 | 0.861 | 0.716 | 0.951 | 0.951 |
| at 25% of the curve | 0.927 | 0.918 | 0.917 | 0.754 | 0.940 | 0.940 |
| **average of the first three** | **0.956** | **0.933** | **0.938** | **0.795** | **0.966** | **0.966** |

1. **The new one alone failed.** In October it's far better. But on my recordings it's 0.023 worse, and I had only allowed 0.020
2. **Both together, the higher warning counts, [also failed](predictions_radar_3.md).** That was 0.021 worse. Later I saw why it was the same as before: the new radar learned from more crashes and is louder in general, so the old one never had a say
3. **Both together and equally loud [passed](predictions_radar_4.md).** It's 0.018 worse on my recordings (the columns "Both"). But this was my third look at the same coins, so it's no proof

Before the third try I had already decided to use both in the bot, although the second one had failed. That's my decision and not a test result. The reason: nobody knows which recipe comes next. If it's like December, two radars cost a little, and if it's like October, they win a lot. With an alarm level that only 5% of my normal coins ever reach, it looks like this:

| | Old, December | Both, December | Old, October | Both, October |
|---|---|---|---|---|
| crashes it warned of | 37 of 44 | 32 of 44 | 10 of 140 | 126 of 140 |
| typically so long before | 59 s | 45 s | 50 s | 33 s |
| false alarms | 4% | 5% | 0% | 8% |
| marked wallets that really sold | 86% | 88% | it marked none | 76% |

It makes sense that one model for both has to pay for it. In December the people behind the crashes bought a lot at launch, in October less than everybody else. If a model believes in both, it has to be a bit more careful with each.

The way it learns is different now, too. Every day counts the same, otherwise the day with 280 crashes drowns the one with 43 (0.942 instead of 0.930 on December coins it hadn't learned). And every day gets cut into blocks by itself, before that one of the four nets would have never seen December. The bot's own training starts with both days, and there new coins decide if the new one is better. `python -m paper.experiments.two_days` repeats all of this.

## December 27, 2026: the second crash on a whole day

My tests so far had 61 and 75 coins. Then I found [every trade of October 15, 2026](https://huggingface.co/datasets/pumpdatafun/pump-fun-trades-sample) (by pumpdata.fun, CC BY 4.0). On that day 776 coins graduated into a normal pool, and I looked at all of them with the same rules. They are in `graduates_october.json` without their addresses, and `python -m tools.after_report paper/graduates_october.json` prints this.

| | What I needed | What came out | |
|---|---|---|---|
| The clock: more crashes between minute 4.5 and 8 than by chance | p below 1% | 83 of 211, 24% would be chance, p = 0.00007% | **passed** |
| The same with only the first 200 coins, which is what I had written down | p below 1% | 14 of 36, p = 3.2% | failed again |
| Holding from minute 3 to 9 loses at least 5% on average | -5% | -11.5% (95% range -16 to -7) | **passed** |
| My guess: 10% to 45% of the coins get emptied | | 27% (211 of 776) | inside |

So it's real: more than every fourth coin gets emptied in its first 15 minutes, on a normal day in October as well. Buying right after graduation and leaving at minute 4 loses 5.1% too.

But I have to be careful with the clock. Here I have every single trade, so I could look second by second instead of every 30 seconds. Then the danger begins at about minute 2, stays the same until minute 11, and goes down after that. Around the end of BOOST (minute 4.5 to 6) there were 39 crashes where 27 would be normal. By luck that happens in 1.7% of all cases, and I picked that window after looking. So "they wait until pump.fun's money is used up" is still only a suspicion.

## December 27, 2026: the crash radar on a day it never saw

The same day in October also has 420 crowd crashes (I had recorded 121), in 12,210 coins. The radar only learned from the morning of December 23. How often does it give a crash the higher number?

| After | My newer recordings | The same without the app | October 15 | October 15, only the launch buy |
|---|---|---|---|---|
| 8 trades | 0.95 | 0.95 | 0.71 | 0.34 |
| 15 trades | 0.95 | 0.95 | 0.75 | 0.29 |
| 30 trades | 0.96 | 0.95 | 0.79 | 0.26 |
| 60 trades | 0.96 | 0.96 | 0.81 | 0.25 |

(0.5 is guessing. Nobody wrote down the app of the October trades, so the third column shows that the missing number isn't the reason.)

The last column is why. In December whoever crashed a coin had bought a lot of it at launch. In October it was the other way around, they bought less than everybody else. The radar had learned the December recipe, and only the part of a crash that's always the same helped it in October. After 60 trades that's quite a bit.

I had guessed that it knows recipes and not people, and that a new recipe is its weak spot. Now it's measured. The bot learns from every day it gets, also from this one (`python -m paper.experiments.october FOLDER` repeats the test).

## December 26, 2026: the second crash on coins from other days

The [rules](predictions_history.md) were written before I looked. I drew random coins that graduated between December 12 and 22. The data limit stopped me at 75 coins with a normal pool, from all eleven days. They are in `graduates_history.json`, and `python -m tools.after_report paper/graduates_history.json` prints the numbers.

| | What I needed | What came out | |
|---|---|---|---|
| The clock: more crashes between minute 4.5 and 8 than by chance | p below 1% | 13 of 32, p = 4.1% | **failed** |
| Holding from minute 3 to 9 loses at least 5% on average | -5% | -13.6% (95% range -27 to -1) | **passed** |
| My guess: 10% to 45% of the coins get emptied | | 43% (32 of 75) | inside |

So the second crash is real, and it's even more common than on my one morning (26% there). But my time window was too narrow. The crashes are spread over a longer time than I thought.

What I noticed afterwards, so it's an idea and not a result: between minute 1 and minute 4 almost nothing happens. That was 1 of 75 coins here and 1 of 61 in my recordings. From minute 4 on it starts, and 40 of all 48 crashes came between minute 4 and 13.

## Why minute 4? Probably BOOST

I didn't know this when I wrote the predictions. Since July 21, 2026 pump.fun buys every coin that graduates for about five minutes and burns what it gets. They call it BOOST. [This guide](https://blofin.com/en/academy/education/pumpfun/pump-fun-boost-mode-explained) explains it well, and it also says that the exact mechanics aren't public and have to be measured on the chain. So I measured them in my recordings (`python -m paper.experiments.boost`, the numbers are in `results/boost.json`):

- 59 of 60 graduates have one new wallet that only buys, exactly every 11 seconds
- It buys about 29 times for 0.3 to 1.7 SOL each, around 17.3 SOL together (my recorder misses some trades, so I count a pause of 22 seconds as one missed buy)
- The last buy comes between minute 4.8 and 5.5

So for five minutes pump.fun itself holds the price up, on a schedule everybody can see. Of the 48 crashes in both groups, 37 came after minute 5.4, when that money is used up. My guess is that whoever owns most of the coin waits for exactly that and then sells. But 7 came between minute 1 and 5.4 and 4 even in the first minute, so not everybody waits.

If my guess is true, coins that graduated before July 21 should get emptied earlier, because there was nothing to wait for. I can check that too, and the [rules for it](predictions_boost.md) are written down.

## What I had to correct

- The price in a pool is not SOL divided by tokens, because pump.fun counts 17.6 SOL more than there really are. People really paid about 20% more than my price said. With the right formula it's within 1 to 2% of what they paid. The loss from minute 3 to 9 in my recordings stays at 22%. The ride in prediction 4 of the [second crash](predictions_second_crash.md) looked better than it was: a median of +23% and an average of +9% (range -22 to +35), not +29% and +14%. That file doesn't change, but its numbers for the recordings do when you run the tool today
- The bot learned from the same mistake. Its replay valued graduated coins 21% too low, so it was too careful with them. Fixed
- With the formula I had when I wrote the rules for this test, holding from minute 3 to 9 came out at -11.9% (range -26 to +3). That would have passed as well
