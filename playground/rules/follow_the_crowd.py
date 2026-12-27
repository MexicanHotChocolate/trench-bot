"""Buys when a lot of money comes in within 10 seconds, and leaves when more goes out than in."""


def rule(coin):
    now = coin.recent(10)
    if not coin.holding and now.sol > 5 and now.buys > 10:
        return "buy"
    if coin.holding and now.sol < 0:
        return "sell"
