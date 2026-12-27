# Does the AI pilot work on coins nobody has seen yet?

Written on December 26, 2026, before the [pilot](../docs/pilot.md) made a single paper trade in the running bot. The commit that adds this file is the proof.

It's about the first 300 closed paper trades of all pilot bots together (`python -m tools.home_report` says how many there are). Orders that never went through don't count.

What I expect:

1. It loses less than the rule bots did in November. They lost 3.7% per trade on average, and the pilot's average is above that
2. Its opinion means something: the half of its trades with the higher promise does better on average than the other half
3. After learning from at least 3,000 coins that the bot heard itself, a new pilot has taken over at least once

And what I don't expect: a proven profit. In the test on newer coins it was at -0.1%, and the range went from -12% to +12%. If the gamblers get to 100 anyway, I'll be the first one who's surprised.

If one of these turns out wrong, it stays here and the answer goes into [results](results.md).
