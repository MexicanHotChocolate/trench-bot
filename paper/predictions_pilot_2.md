# Does the second version of the AI pilot make money?

Written on December 26, 2026, before the new [pilot](../docs/pilot.md) heard a single new coin. The commit that adds this file is the proof. The [first predictions](predictions_pilot.md) were about a version that didn't know who holds a coin. They stay as they are.

Tonight I made it a lot better on recorded coins. But I also tried around 60 different versions on the same 1,267 coins, and with enough tries something always looks good. So all of it has to happen again with coins that nobody has seen.

It's about the first 100 closed paper trades of the pilot bot with the normal settings (30 seconds, nothing extra), in the order in which they closed. Orders that never went through don't count.

What I expect:

1. It makes money: the average is above 0%, with all fees. In the recordings it was +23.6%, and I expect a lot less than that
2. Its promises mean something: the half of all pilot trades with the higher promise does better on average than the other half
3. It keeps depending on a few big winners: at most 40% of the trades win

What would prove me wrong: an average below -3.7%. That's what my old bots with simple rules made, and then tonight was just luck.

And what 100 trades can't do is prove a profit. For that the gamblers in [`luck/`](../luck/README.md) have to get to 100. `python -m tools.home_report` and `python -m pilot.reality` show how it's going.
