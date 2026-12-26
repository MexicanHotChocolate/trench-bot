"""Buys what the radar is sure about, to ride the pump of the person behind it, and hopes to leave first."""


def rule(coin):
    if not coin.holding and coin.chance > 0.6 and coin.age < 20:
        return "buy"
    if coin.holding and coin.held > 5:
        return "sell"
