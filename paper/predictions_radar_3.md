# A second try: both radars together

Written on December 27, 2026. The commit that adds this file is older than the test.

My [first try](predictions_radar_2.md) failed by my own rule. A radar that learned both days got 0.966 instead of 0.795 on the end of the day in October, but on my newer recordings it got 0.933 instead of 0.956. That's 0.023 worse, and I had only allowed 0.020. So it doesn't replace the old one.

I think the reason is that the two recipes are opposites (buy a lot at launch, or buy less than everybody else), and one small model has to find a middle. So now both of them look at every coin, the old one that only knows December and the new one that knows both days, and **the higher warning counts**. I picked that from four ways to mix them, only with the older coins that both days have for learning, each time with nets that hadn't learned the coin: 0.940 on average, the new one alone 0.937, the old one alone 0.840.

The rules are the same as before, with the average after 15, 30 and 60 trades:

1. On the end of the day in October it's at least 0.05 better than the old one alone
2. On my newer recordings it's at most 0.02 worse

What I expect: about 0.966 in October, and between 0.935 and 0.945 on my recordings. So it should pass, but not by much.

This test is worth less than the first one, because it's the second look at the same coins. If it passes, it's only a reason to use both. Only new days can show that it's really better.
