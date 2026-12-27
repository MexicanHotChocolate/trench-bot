# The AI pilot

This is where everything comes together. The bot hears every trade on pump.fun, the AI looks at each coin twice a second and says if buying right now pays, and a bot does it. On paper, like everything here.

```mermaid
flowchart LR
    A[Every trade<br/>on pump.fun] --> C[The coin<br/>43 numbers]
    A --> M[Memory<br/>who holds, who is who]
    A --> B[Crash radar<br/>4 small transformers]
    C --> D[Pilot<br/>450 small trees]
    M --> D
    B --> D
    D -- yes, twice in a row --> E[Paper trade<br/>30 seconds]
    A --> F[(Every coin<br/>is stored)]
    F -- after 500 new coins --> G[Learn again,<br/>pick the best senses]
    G -- only if it beats<br/>the old one --> D
    E -- worse than<br/>it promised? --> H[Get pickier]
    H --> D
```

**The short answer: it doesn't make money yet.** In my own recordings it made +23.6% per purchase. Then I got a whole day it had never seen, with ten times more coins, and there it lost 8.8%. Everything about that is [further down](#a-whole-day-it-had-never-seen).

## How it learns

A bot that learns from its own trades is slow, because it makes maybe 50 a day. But after a coin is over, I know every trade in it. So I can work out what buying at *any* moment would have made, with all fees and with orders that arrive a second late. One coin gives me about 55 answers that way, and the bot doesn't have to buy anything for it.

So the training goes like this: take every moment in every recorded coin, write down what one could know right then, and what buying there and selling 30 seconds later made. Then small decision trees learn to predict it. While the bot runs it stores every coin it hears, and after 500 new ones (an hour or two) it learns again. The new pilot has to beat the old one on the newest coins, which neither of them has seen. Otherwise the old one stays.

There's one thing a recording can't tell, and that's how the bot's own orders really end. So every paper trade stores what the pilot had promised. If the trades end worse than that, it gets pickier by the same amount.

## What it looks at

- **The coin:** speed, wallets, SOL in and out, the creator's money, all of it for the last 2 to 60 seconds
- **The holders:** who holds how much, and how much profit they're sitting on. In a typical coin 72% of the held tokens are in profit, and people with profit sell
- **The memory:** how every wallet did in the coins before, who came over together from the same coin, what this creator launched before, and if the whole market is hot or dead
- **The radar:** will it crash, and is whoever just bought one of a team

More isn't automatically better. With few coins the AI learns things by heart that were only true for an hour, and then it gets worse. So I don't decide what it looks at. Every training tries all of these sets, each in a normal and in a careful version, and takes the one that knows most about coins it hasn't learned from. Right now that's the coin and its holders, carefully, and my radar doesn't make it (I would have liked that). The rest gets stored with every coin, so it can come in as soon as there's enough data.

## What came out

All numbers are the average per purchase, with all fees. A random moment loses 10.7%.

**The strict test:** learn only from the 520 older coins, then trade the 747 newer ones. That was 100 purchases, +8.5% on average (range -10% to +27%), and +3.1% without the best one. But I've looked at those newer coins many times by now while I made it better (it started at -0.1%), so they aren't a clean test anymore.

**Like in real life:** learn from everything so far, trade the next 80 coins, learn again, and so on. This is what the bot does when it runs (`python -m pilot.train` prints both tests):

| It promised at least | Purchases | Average | Without the best three |
|---|---|---|---|
| 0 | 85 | +23.6% (±23) | +8.9% |
| 1 | 54 | +38.9% (±36) | +16.1% |
| 2 | 32 | +62.4% (±58) | +23.7% |

The more it promises, the better it gets, and that was the same in all eight versions I tried. Learned on the morning of the 23rd, it was still positive on the evening of the 24th. That's a good sign, but no proof. Only about every third purchase wins, and nearly all of the profit comes from the best five: without them it's +0.9%. [My own luck tool](../luck/README.md) says that it could still be luck, and that 40 to 90 more trades like these would settle it.

**In the real bot:** the tests above are a simple simulation. So I also let the whole bot live through a recorded hour, with all its processes, its own order delays and its own database, and with an AI that only knew the coins from before that hour. The four pilot bots made 92 trades in 30 coins, without an error and with +32.2% on average (+21.5% if every coin counts once, range -18% to +61%). The half with the higher promises made +52.7%, the other half +11.8%. The first version of the AI lost 2.3% per trade in the same hour. But three coins made nearly all of that profit, and one hour isn't much.

## A whole day it had never seen

Listening for a day takes a day and about 19 GB of internet. But every trade is still on the blockchain, and pumpdata.fun [gives away one complete day](https://huggingface.co/datasets/pumpdatafun/pump-fun-trades-sample) (October 15, 2026, CC BY 4.0). `python -m tools.past_day` turns it into coins like the ones the bot hears itself, in about two minutes. On my own recordings that conversion gets 1,246 of 1,247 coins exactly right. So now I have 10,537 more coins and 687,411 more moments to learn from, from a day two months earlier.

| October 15 | Purchases | Average | Range | 50 in a row end in profit |
|---|---|---|---|---|
| The version that ships, it never saw anything of that day | 185 | -8.8% | -15.1 to -2.6 | 10% |
| Always learning from the past of that day | 174 | -4.1% | -9.3 to +1.0 | 23% |
| The same, but never from the people it's asked about | 184 | -7.0% | -10.8 to -3.2 | 4% |
| The other way around: learned from October, trades my recordings | 38 | -14.0% | -25.9 to -2.2 | 3% |

A random moment lost 10.9% on that day. So my +23.6% was mostly one person, and the AI is far from making money.

I tried a lot to change that, always on about 8,000 coins: eleven versions with bigger models, other goals and hold times from 10 seconds to 5 minutes, all memories together, and an own AI for the first minutes after graduation, where one loses only about 2% by buying blindly. None of them was surely above zero. The best ones end up around it.

What it can do is know things. During that day it explained 26% of what happened to a coin. And if it starts with October, it knows 10.0% about strangers in December, without October only 3.4%. It just uses that to say no: it bought 30 times instead of 142. A purchase and a sale cost about 3 to 4% together, and its advantage is about that big.

My tests are a bit too hard on it, by the way. They assume 0.0005 SOL for the network with every order, but on that day half of all purchases paid 0.00009 or less. With 0.0001 the version that ships would have lost 8.0% instead of 8.8%, and the one that learns during the day 3.3% instead of 4.1%. So that's not the reason either. I left the training as it is, because something that loses money should rather buy too little.

`python -m pilot.past FOLDER` repeats all of this, and `python -m tools.new_day FOLDER` is the quick test for any other day. If there's a day in `data/past`, the bot learns from it too.

## What if everything went perfectly?

Maybe it's only the fees, or my slow orders, or that it always sells after 30 seconds. So I took all of that away, one after the other: orders that are in after a single block, a second AI that decides when to sell, and no fees at all. These are the roughly 800 purchases it promised most for, one in every tenth coin:

| Orders need | Sells | All fees | The network almost for free | No fees at all |
|---|---|---|---|---|
| 0.2 s | after 30 s | -3.8% (±1.8) | -3.0% (±1.8) | -0.3% (±1.8) |
| 0.2 s | when the AI says so | -3.4% (±0.7) | -2.6% (±0.7) | +0.0% (±0.8) |
| 1.1 s | after 30 s | -4.7% (±1.7) | -4.0% (±1.7) | -1.3% (±1.7) |
| 1.1 s | when the AI says so | -4.0% (±0.7) | -3.2% (±0.7) | -0.6% (±0.7) |

So the second AI and faster orders both help a little, less than 1% each. But look at the last column. **Even if every trade was free, it would only end up around zero.** On that day it had no real advantage that the fees could eat. It's good at knowing what's bad, and that's it. The best 3% look the same (-2.7% to +0.8% without fees). For the best 1% it's anything from -5.2% to +4.1%, but that's only 81 purchases, and their ranges are just as wide. `python -m pilot.best_case FOLDER` repeats it.

I also gave it new things to look at. That day has 7.9 million orders that failed, so I can see who wanted a coin and didn't get it, and the computing power of an order gives away which software sent it. Nothing: it knew 24.9% before and 25.1% after. And I searched 1,180 places where buying could pay (only young coins, only after a dip, only with few sellers, and so on, with hold times from 10 seconds to 5 minutes). 19 of them made money in the first half of the day. In the second half, none of those 19 did.

## It has to earn it

An AI that promises a profit 185 times and loses 8.8% shouldn't get to bet 185 times. There already was a brake for that: if its paper trades end worse than promised, it gets pickier. But when I looked closer, it forgot everything whenever the AI learned again, and that's every 500 coins, or about 15 purchases. If the AI learns during that day in October and trades like the bot does, it loses 11.4 bets without that brake and 10.9 with it. Now it never gets a clean record, and it's 8.6. Better, but still far from good.

So there's a second, simpler rule in `pilot/earn.py`. It always trades small amounts on paper, and the normal size it has to earn: its last 50 coins have to be up, and that has to hold in 80% of 2,000 re-drawn tries, so one lucky coin isn't enough. This is what the rule would have changed, in bets won or lost:

| | Every purchase | Only when it has earned it |
|---|---|---|
| October 15, a day it had never seen | 185 bets, -16.3 | 0 bets, +0.0 |
| My recordings, the strict test | 100 bets, +8.5 | 31 bets, -2.4 |
| My recordings, like in real life | 85 bets, +20.1 | 64 bets, +8.2 |

It costs a lot when things go well, because the best trades often come early. But it would have saved everything on the bad day. I tried 27 versions of the rule (30 to 100 coins, 10 to 30 before it starts, 70 to 90%), and all of them say the same about October.

It's a brake, not a proof. An AI without any advantage still gets through about one time in six. That's why a pilot bot needs both for the normal size: this, and a profit that [can't be luck](../luck/README.md). `python -m pilot.earn` shows the table and how your own bot is doing.

## What would $20 have become?

About $3, if it had traded that day in October. `python -m pilot.account 0.33` plays the purchases with a real balance (0.33 SOL are about $20): the network's fee for every order, the SOL that every open coin locks, and it stops when there's too little left for the next bet. In October 0.33 SOL became 0.053, and of 5,000 tries with another order of luck only 1 in 500 ended higher than it began. If it had to earn its bets, it would still have the 0.33, because it never got to bet.

In my recordings it looked completely different. In the real-life test 0.33 SOL became 1.72, in the strict one 0.58. The order of luck matters a lot with so little money, so it also draws the same purchases again 5,000 times: usually 1.64 SOL, 1 in 10 below 0.56, and it was cut in half on the way in 1% of them. With bets it has to earn, 0.33 SOL would have become 0.64 instead of 1.72.

That sounds great, but please don't read it as "I'll make money". It only means that *these* purchases in a few recorded hours would have been fine. Without the best five of them, 0.33 SOL would usually have ended at 0.32, so everything depends on catching a few big winners.

## What if it goes worse, and who paid for it?

My goal isn't to win most trades. It's that 50 trades in a row nearly always end in profit. `python -m pilot.stress` makes the same purchases again under worse conditions and counts how often that happens. The recorded purchases were only one draw of luck themselves, so they get drawn again too, otherwise it would look more certain than it is.

| | It promised at least 0 | 50 in a row end up | It promised at least 1 | 50 in a row end up |
|---|---|---|---|---|
| As in the test, orders need 1 s | +23.6% | 90% | +38.9% | 94% |
| Orders need 3 s | +17.2% | 82% | +32.4% | 90% |
| Every price 5% worse | +11.5% | 73% | +25.3% | 86% |
| 2 s, 2% worse, and a buy fails if the price ran 15% | +17.9% | 83% | +36.0% | 93% |

So it can take slow orders and bad prices. What it can't take is losing one person.

Somebody launched 21 coins on the morning of the 23rd, from 13 wallets, and put exactly 19.98 SOL into every one of them. In some of them a second wallet then put in up to 60 SOL and the price went up about four times within half a minute. The AI bought 7 of these coins and made +212.4% on average. **Without that person the other 78 purchases made +6.6%, and 50 in a row end in profit in only 61%.** If I count it as luck who shows up, and not only which coin, it's 82% (88% if it promised at least 1).

It gets worse. I ran the real-life test again, but this time it never got to learn from that person's coins: 62 purchases, -5.9%. And when it never learned from anybody whose coins it then had to trade (same launch amount, 3 SOL or more), it made 103 purchases with -2.6%. A random moment loses 10.7%, so it does know something about strangers, but not enough to pay the fees. **Most of what it earned, it had learned by heart about one person.**

I hoped that it could still work, because the bot learns again every hour or two and these people launch coin after coin. So I looked for more coins to test that.

## What didn't help

- A learned exit, twice. In my recordings it halved the losses of bad purchases, but made the good ones worse. On the whole day in October it lost a bit less, but I can't tell that from luck. So everything gets sold after 30 seconds
- Being faster. If it learns and trades with orders that need 0.2, 0.4 or 1.1 seconds it loses about 5% every time. Only 2 seconds are really worse (9%)
- The radar's network alone, trained to answer "does this pay?" directly. It looked fine on the older coins and then lost 7% on the newer ones
- Copying the settings from other people's models. I tried 24 versions with other tree sizes and speeds, and the ones I had were already near the top
- Remembering how wallets and the market did, for now. It made the AI worse, because a few hours aren't enough to learn from that

What helped most: learning growth instead of the average (a plain average loves the one trade that makes 900%), learning from three hold times at once, needing a yes twice in a row, the holders, and being careful with few coins.

## What has to happen now

I [wrote down](../paper/predictions_pilot_2.md) what I expect before this version heard a single new coin (and [here](../paper/predictions_pilot.md) is what I expected from the first one). My first prediction there is an average above 0%, and after October I don't believe in it anymore. But it stays as it is. The pilot bots bet a fifth of the normal size until their profit can't be luck, and they go back to that when their last 50 trades go wrong.

- `python -m pilot.reality` compares its paper trades with its promises
- `python -m tools.home_report` has a part about it, and about every round of learning
- `python -m pilot.train` trains the version that ships

The code is short: `pilot/look.py` is what it sees in a coin, `pilot/memory.py` what it remembers about everybody, `pilot/model.py` the trees in plain NumPy, `pilot/train.py` how it learns, `pilot/grow.py` how it goes on learning, and `strategies/pilot.py` the bot.
