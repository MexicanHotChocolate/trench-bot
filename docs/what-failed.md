# What didn't work

I think this is the most useful page in here. Everything on it sounded like a good idea first.

- Making money with the AI. In my recordings it made +23.6% per purchase, on a whole day it had never seen it lost 8.8%. Most of the profit came from one single person it had learned by heart ([the whole story](pilot.md#a-whole-day-it-had-never-seen))
- Making the AI faster, or its trades cheaper. With orders that are in after one block, a second AI that decides when to sell and no fees at all it still only gets to about zero ([the table](pilot.md#what-if-everything-went-perfectly)). It doesn't see enough, that's the real problem
- Looking for a corner where buying pays. I tried 1,180 of them, 19 made money in the first half of a day, and none of those 19 in the second half
- Failed orders as a warning. I had 7.9 million of them, so I know who wanted a coin and didn't get it. The AI learned nothing from it that it didn't know already
- "Second leg", the strategy that buys the first deep dip after graduation. I never finished it in the bot, and now I know that I don't have to. On all 789 graduates of that day in October it made 18 trades and lost 12.2% on average. Of 300 other settings 13 made money in the first half of the day, and the best 10 of them lost 6.2% in the second half
- Just holding the big coins. Above 5,000 SOL of market cap a coin is up in 75% of all hours, typically by 0.5%. That looks like free money. But in 3 of 100 hours it loses more than half, and so the average is -1.9% an hour, before any fees. 170 of them climbed really calmly for at least an hour on that day, hardly a wobble, and 46 of those collapsed before it was over
- Following whoever launches with the same amount of SOL as somebody who paid before. It worked for one person in December. In October 347 coins like that lost 8% on average, about as much as all others
- Riding along while pump.fun itself buys every graduate for five minutes. Buying in the first seconds and selling a minute or two later loses about 2%, so the fees again. An AI that picks the better half of 719 graduates gets to about zero
- Copying good wallets. In my recordings 34% of 35,933 traders were in profit and the good ones stayed good, but someone who copies them 0.4 seconds later lost 5.5% per coin. They win because they're first (`python -m tools.trader_report`)
- Beating pump.fun's own agent. In "Mayhem mode" it trades new coins by itself, every second or so, and one tiny purchase of it can move the price by 20%. Two thirds of all active coins are like that. I looked at 209,595 of its trades in 4,150 coins, and it's a perfect coin flip: it buys in 50.1% of the cases, and it does the same as last time in 49.9%. So there's no pattern to trade on. And the coin flip isn't even fair for you, because you can never get more SOL out than there is in the pool. Buying at any moment and selling 30 seconds later loses 20.1%. The bot stays out of these coins (`python -m paper.experiments.mayhem FOLDER`)
- Being a bit faster. Behind a famous trader the first place in line made 8% (before paying for the place), the second 2%, and from the third on you pay the others. Being there *before* them would have made 19%, so the bot now tries to learn when they buy. It isn't good enough yet (`python -m tools.ahead_report`)
- Buying at launch when the creator bought 17+ SOL. It looked good for one morning, but 6 of the next 7 launches lost. Two bots still try it with small bets (`python -m tools.ride_report`)
- Buying the dip after one big sale, and buying after the creator has sold everything. Both lost 4 to 7%, on more than a thousand coins each
- Seven simple rules in the [playground](../playground/README.md), like "out at +30% or -20%". They lose between 3% and 11% a trade on average
- Riding the pump of a crash crew before the coin graduates. The price does go up for a few seconds, but the fees eat it
- Skipping coins where almost nobody has ever sold. It looked good on the first recording and was worse on the next coins
- Guessing the next trade before learning about crashes, finding the fake wallets without labels, and predicting the exact second of a crash. Section 10 of the [paper](../paper/a_crowd_of_one.pdf) has the numbers

If a bot really made 10% per trade, it would still take about 300 to 1,000 trades to know. `python -m tools.proof_report` shows how far each bot is. So far none of them has a proven profit.
