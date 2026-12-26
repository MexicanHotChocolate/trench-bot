"""The classic: in after 20 trades, out at +30%, at -20% or after a minute."""


def rule(coin):
    if coin.trades == 20:
        return "buy"
    if coin.holding and (coin.profit > 30 or coin.profit < -20 or coin.held > 60):
        return "sell"
