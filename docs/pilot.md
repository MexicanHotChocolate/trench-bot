# The AI pilot

This is where everything comes together. The crash radar only warned, and 20 bots traded by rules. The pilot connects them: the AI looks at a coin, says if buying right now pays, and a bot does it. On paper, like everything here.

```mermaid
flowchart LR
    A[Every trade<br/>on pump.fun] --> B[Crash radar<br/>4 small transformers]
    A --> C[43 numbers<br/>speed, wallets, SOL]
    B -- will it crash?<br/>is this one of a team? --> D[Pilot<br/>450 small trees]
    C --> D
    D -- pays --> E[Paper trade<br/>30 seconds]
    A --> F[(Every coin<br/>is stored)]
    F -- after 500 new coins --> G[Learn again]
    G -- only if it beats<br/>the old one --> D
    E -- worse than<br/>it promised? --> H[Get pickier]
    H --> D
```

## How it learns

A bot that learns from its own trades is slow, because it makes maybe 50 a day. But after a coin is over, I know every trade in it. So I can work out what buying at *any* moment would have made, with all fees and with orders that arrive a second late. One coin gives me about 55 answers that way, and the bot doesn't have to buy anything for it.

So the training goes like this: take every moment in every recorded coin, write down what one could know right then, and what buying there and selling 30 seconds later made. Then small decision trees learn to predict it. While the bot runs it stores every coin it hears, and after 500 new ones (an hour or two) it learns again. The new pilot has to beat the old one on the newest coins, which neither of them has seen. Otherwise the old one stays.

There's one thing a recording can't tell, and that's how the bot's own orders really end. So every paper trade stores what the pilot had promised. If the trades end worse than that, it gets pickier by the same amount (with few trades only a bit of it, because then it could just be bad luck).

## What came out

I chose everything on the 520 older coins, always testing on a block of time that it hadn't learned from. Each number is the average per purchase, all fees included:

| What picks the moment | Older coins, held out | Newer coins, never seen |
|---|---|---|
| A random moment | -9.5% | -10.7% |
| The pilot | +9.2% (range -10 to +29) | **+0.3%** (range -12 to +13) |

So it takes away the whole loss, but **that's not a profit**. It made 157 purchases on the newer coins, only 20% of them won, and without the best one it would be -2.8%. I put them into [my own luck tool](../luck/README.md) and it says that this could be luck.

To be fair, those newer coins weren't perfectly fresh anymore. I had tried two simpler versions on them before, and after the first look (-0.1%) I noticed that the pilot sometimes bought coins on which it expected a small loss itself. It doesn't do that anymore, and that's the version in the table.

The version that ships has learned from all of them. In the same kind of test as for the older coins it made 150 purchases in 1,267 coins with +13.4% on average (range -2 to +29), and a random moment made -10.2%. That test is easier than real life though, because it also learned from coins that came later.

**In the real bot.** The numbers above come from a simple simulation. So I also let the whole bot live through a recorded hour that the pilot didn't know, with all its processes, its own order delays and its own database. The four pilot bots made 148 trades in 80 coins there, without a single error, and lost 2.3% per trade. That's worse than the +0.3%, but still inside the range. It had also promised too much, and in that hour its higher promises did no better than its lower ones. The reality check noticed that and would have made it a lot pickier. (That was the version before I fixed the limit, and I play the pump.fun program itself with the same formulas there, because there's no internet in a recording.)

**Does more data help?** For this one it only ever learned from the last coins, and then traded the 170 that came right after them:

| It learned from the last | Purchases | Average |
|---|---|---|
| 150 coins | 228 | -3.9% (±9) |
| 300 coins | 142 | -5.1% (±10) |
| 600 coins | 93 | -0.3% (±16) |
| 900 coins | 81 | +5.9% (±22) |

It looks like it does, but the ranges are way too wide to be sure. That's the reason why the bot now stores every coin it hears.

What helped, on the older coins:

- **Asking the radar.** With its answers plain trees went from +6.2% to +12.1%, and the ones that learn growth from +12.4% to +15.6%. The radar alone, trained to answer "does this pay?" directly, looked fine on the older coins and then lost 7% on the newer ones
- **Learning growth instead of the average.** It learns how much an account grows that puts 30% into every trade. A plain average loves the one trade that makes 900%
- **Selling after 30 seconds, no matter what.** I also let it learn when to sell. That halved the losses of bad purchases, but made the good ones worse

## What has to happen now

The real test is the future, so I [wrote down](../paper/predictions_pilot.md) what I expect before any of these trades exist. The four pilot bots bet a fifth of the normal size until their profit can't be luck (the same test as in [`luck/`](../luck/README.md)).

- `python -m pilot.reality` compares its paper trades with its promises
- `python -m tools.home_report` has a part about it, and about every round of learning
- `python -m pilot.train` trains the version that ships (about three minutes), and with `--judge` it repeats the test above

The code is short: `pilot/look.py` is what it sees, `pilot/model.py` the trees in plain NumPy, `pilot/train.py` how it learns, `pilot/grow.py` how it goes on learning, and `strategies/pilot.py` the bot.
