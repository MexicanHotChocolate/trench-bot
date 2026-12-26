"""Buys every coin at trade 10 and sells after 15 seconds."""


def rule(coin):
    if coin.trades == 10:
        return "buy"
    if coin.holding and coin.held > 15:
        return "sell"
