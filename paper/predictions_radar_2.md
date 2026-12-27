# Is a crash radar that learned two days better?

Written on December 27, 2026, before any version with two days was trained for real. The commit that adds this file is the proof.

The radar learned from 43 crashes of one morning in December. On newer coins from that morning and the next evening it gets 0.95 after 15 trades, but [on a whole day in October](results.md) only 0.75, because the people there had another recipe. So it should learn from both.

How I test it:

- It learns from my recordings before December 23, 09:20 (as before) and from the first two thirds of the 420 crashes in October, with normal coins from the same time
- The settings get chosen only with coins from those two parts, each time on a block of time that the net didn't learn from
- Then it's tested once: on my newer recordings (44 crashes) and on the last third of the crashes in October (140)
- The score is the average after 15, 30 and 60 trades

It replaces the old one only if both are true:

1. On the end of the day in October it's at least 0.05 better than the old one
2. On my newer recordings it's at most 0.02 worse

What I expect: the first one is easy, I guess 0.90 or more. The second one could fail. I had already tried one quick version with two days before I wrote this, without any of the fixes, and it got 0.91, 0.94 and 0.96 on my newer recordings after 15, 30 and 60 trades. That would be 0.02 worse, right at the limit.
