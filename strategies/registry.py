"""Strategy lookup by name (on-chain strategies; CEX momentum runs in its own service)."""

from __future__ import annotations

from strategies.base import Strategy
from strategies.final_stretch import FinalStretch
from strategies.launch_ride import LaunchRide
from strategies.pilot import PilotBot
from strategies.second_leg import SecondLeg
from strategies.social_scout import SocialScout
from strategies.wallet_convergence import WalletConvergence

ONCHAIN_STRATEGIES: dict[str, Strategy] = {
    "final_stretch": FinalStretch(),
    "wallet_convergence": WalletConvergence(),
    "second_leg": SecondLeg(),
    "social_scout": SocialScout(),
    "launch_ride": LaunchRide(),
    "pilot": PilotBot(),
}


def strategy(name: str) -> Strategy | None:
    return ONCHAIN_STRATEGIES.get(name)
