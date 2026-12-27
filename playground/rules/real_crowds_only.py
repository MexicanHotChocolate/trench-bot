"""In a real crowd people come back. Waits until three wallets bought a second time."""


def rule(coin):
    if not coin.holding and coin.came_back >= 3 and coin.sellers < coin.wallets / 3:
        return "buy"
    if coin.holding and (coin.profit < -25 or coin.held > 90):
        return "sell"
