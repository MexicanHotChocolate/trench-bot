# What I found out on the way

To train a bot you have to know what happens on pump.fun, so I looked. This is what the [AI](pilot.md) learned from, and what's in the [papers](#the-papers).

## The crash radar

After every trade it answers two questions: will one person crash this coin, and is this wallet one of theirs? It never sees a wallet address, only what the wallets do. It's four small transformers plus one simple formula (318,488 numbers together), written in plain NumPy, and it trains in 100 seconds on my laptop.

I tested it on 871 newer coins it had never seen, and 44 of them crashed:

| After a coin's first 15 trades | Score (0.5 is guessing, 1 is perfect) |
|---|---|
| The radar, 318,488 numbers | 0.95 |
| Simple counting, 113 numbers | 0.95 |
| Boosted trees | 0.93 |
| Only how much the creator bought | 0.91 |

The alarm of this first radar rang in 37 of the 44 crashes, typically 59 seconds before, and it's set so that on average at most 5% of normal coins ever set it off. The level moves with the market, and there's a proof in the paper that this keeps the promise in the long run.

It has weak spots too. 43 of the 44 crashes came within about an hour after the coins it learned from. It mostly knows recipes, and of the 7 crashes with a new one it only caught 2. I also tested it on a whole day two months earlier, with 420 crashes, and there the 0.95 was **only 0.75**. Back then the people behind it didn't buy big at launch. So now there are two radars, the first one and one that learned both days, and the higher warning counts. At the end of that day in October they get 0.97 together instead of 0.76, and on my recordings 0.92 instead of 0.95. Their alarm rings in 126 of the 140 crashes there, the first one alone in 10. On my recordings it's 32 of 44 instead of 37, so knowing two recipes costs a bit. By [the rule I had written down](../paper/results.md) that failed twice before I used them anyway, because nobody knows which recipe comes next. The bot's own training starts with both days as well. And its warning alone doesn't make money, but together with everything else it's what the [AI pilot](pilot.md) trades on. More about it in [`radar/`](../radar/README.md).

![The radar screen of the app: a list of coins with their chance of a crash. Seven of eight crashes were warned about, typically 44 seconds before](../images/radar.png)

### What I found out about these crashes

I recorded 121 of them in less than four hours. Of 6,578 wallets that mostly took part in crashes, not one traded again the next evening (7% of the others did). This means a blacklist only helps for about ten minutes.

It's also a pretty bad business. The curve pays what other people put in, minus what their coins are still worth, minus fees. In 64% of the crashes hardly anyone else had bought, and by most ways of counting the typical crash earned about nothing.

You can even check a crowd by hand, because in a real one people come back. After 60 trades at least two wallets had bought again in 73% of the normal coins, but only in 2% of the crash coins.

And I found no sign that the order of the trades matters. If it doesn't, just counting them is enough (the proof is in the paper), and 113 numbers get almost as far as the big model.

## The second crash

When a coin fills its curve it "graduates" to a normal pool, and that's when people think it made it. In my recordings 16 of 61 graduates lost most of their pool within minutes, usually in a single block. Almost all of them were from one morning, so I wrote down rules and then checked random coins from eleven other days, straight from the blockchain. **32 of those 75 coins got emptied in their first 15 minutes.** Someone who bought at minute 3 and sold at minute 9 lost 13.6% on average. Then I got every trade of a whole day in October: 211 of 776 graduates got emptied, and minute 3 to 9 cost 11.5%.

![Every red dot is a pool that was emptied, at the minute after graduation when it happened. Most of them come after minute 4](../radar/after.svg)

I had also predicted an exact time window, minute 4.5 to 8, and that part failed. It's spread out more. But in both groups almost nothing happens between minute 1 and 4, and then it starts. I think I know why: for about five minutes pump.fun itself buys every fresh graduate, once every 11 seconds, with 17.6 SOL that it kept back (they call it BOOST). When that money is used up, the big holders sell. The buying is measured, the reason is still a guess, and the [test for it](../paper/predictions_boost.md) is written down.

In my recordings the crash radar had rung for 8 of 12 coins that were emptied later, and only for 2 of 13 others. It never learned that a second crash exists.

The bot reads the pool of every new graduate for 20 minutes and shows them with a clock in the app. `python -m tools.graduate COIN` does it for any coin, and [what came out](../paper/results.md) has all results, also the bad ones.

## The papers

- [A Crowd of One](https://github.com/MexicanHotChocolate/trench-bot/blob/main/paper/a_crowd_of_one.pdf): who is behind these crashes, what they earn, how the radar works, the proofs, and everything that didn't work
- [First in Line](https://github.com/MexicanHotChocolate/trench-bot/blob/main/paper/first_in_line.pdf): what speed is worth when you copy famous traders. First place in line makes 8%, third place already loses

Before I had any new data I wrote down [five predictions](../paper/predictions.md) about the radar and [four](../paper/predictions_second_crash.md) about the second crash. If one of them turns out wrong, it stays there as wrong. The first check is in: [one passed and one failed](../paper/results.md).
