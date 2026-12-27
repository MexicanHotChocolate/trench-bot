"""A first AI. Change what it looks at, then:  python start.py train my_bots/my_ai.py"""

HOLD = 30  # seconds until it sells again


def look(coin):
    """Everything your AI gets to know at one moment, as a list of numbers. It finds out by itself what they're good for."""
    now = coin.recent(10)
    return [
        coin.trades,
        coin.age,
        coin.progress,                       # how full the curve is, in %
        coin.price,                          # 1 is the price right after the creator's own purchase
        coin.wallets,
        coin.sellers / coin.wallets,         # how many of them have sold already
        coin.came_back / coin.wallets,       # real people come back, fake crowds don't
        coin.creator_sol,
        coin.chance,                         # what the crash radar thinks
        now.buys,
        now.sells,
        now.sol,                             # what came in minus what went out
    ]
