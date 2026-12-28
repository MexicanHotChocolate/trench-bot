"""The same as first_ai, but trained with --more: 11,149 launches from two months instead of 612 from a few hours.

It isn't lucky anymore. It trades six times as often, knows more about coins it has never seen, and ends up around zero after all fees.
python start.py train road/bots/more_ai.py --more
"""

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
