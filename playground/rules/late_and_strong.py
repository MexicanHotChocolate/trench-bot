"""Waits until a coin is far along its curve and holds it until it graduates."""


def rule(coin):
    if not coin.holding and coin.progress > 60 and not coin.creator_sold:
        return "buy"
    if coin.holding and (coin.progress > 98 or coin.profit < -30):
        return "sell"
