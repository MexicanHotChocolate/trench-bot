"""Only buys coins the crash radar trusts, and leaves the moment it gets nervous."""


def rule(coin):
    if coin.trades == 30 and coin.highest < 0.05:
        return "buy"
    if coin.holding and (coin.chance > 0.276 or coin.held > 120):
        return "sell"
