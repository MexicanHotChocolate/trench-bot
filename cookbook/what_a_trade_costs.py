"""What do you really pay for a memecoin trade?  python -m cookbook.what_a_trade_costs [SOL] [PROGRESS]

Buys for that much SOL when the curve is that full (in %) and sells again at once, with nobody trading in between. No internet needed.
"""

import sys

K, FEE, NETWORK = 32_190.0, 0.0125, 0.0005  # SOL times millions of tokens, fee per trade, SOL per transaction

bet = float(sys.argv[1]) if len(sys.argv) > 1 else 0.1
progress = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
x = 30 + 0.85005 * progress  # SOL in the curve, 30 of them virtual

into = bet / (1 + FEE)
tokens = K / x - K / (x + into)
back = ((x + into) - K / (K / (x + into) + tokens)) * (1 - FEE)
print(f"You pay {bet} SOL and get {tokens:.2f} million tokens. That moves the price up by {100 * (((x + into) / x) ** 2 - 1):.1f}%.")
print(f"Selling them at once gives {back:.4f} SOL back.")
print(f"With {2 * NETWORK} SOL for the network you have lost {100 * (1 - (back - NETWORK) / (bet + NETWORK)):.1f}% before anything has happened.")

target = x
while (((target + into) - K / (K / (target + into) + tokens)) * (1 - FEE) - NETWORK) < bet + NETWORK:
    target += 0.001
print(f"To get even, others have to buy for another {target - x:.2f} SOL after you.")
