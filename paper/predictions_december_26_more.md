# Two more predictions about December 26

Written on December 27, 2026. I still don't have the data. The commit that adds this file is the proof, and the [first eight](predictions_december_26.md) stay as they are.

Since then I've built two things, and I made both of them with October 15 in front of me. So they need a day that I haven't seen.

9. **The AI has to earn its bets** ([how](../docs/pilot.md#it-has-to-earn-it)). If the version that ships trades that day with this rule, it bets on at most one in five of its purchases, and loses at most 2 bets altogether. In October it was 0 of 185
10. **It isn't the fees.** With orders that are in after one block, a second AI that decides when to sell (below 0%) and no fees at all, the 10% of the coins that the AI likes most make between -2% and +2% on average. In October it was +0.0%

`python -m tools.new_day FOLDER` checks number 9 together with the other eight. Number 10 takes a few minutes more: `python -m pilot.best_case FOLDER`.

If the AI makes money that day, 9 can still be wrong because the rule lets it bet more often. I'd be fine with that. What would really bother me is the rule letting it bet a lot while it loses.
