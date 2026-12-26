"""Program IDs, well-known accounts and PDA derivations for pump.fun and SPL token programs.

Every PDA recipe here was checked against the ``pda`` seed definitions inside the vendored
``idl/pump.json`` (commit 639b87fb45). Addresses that change over time (fee recipients,
buyback recipients, fee tiers) are deliberately NOT hardcoded: they are read from the
on-chain ``Global`` / ``FeeConfig`` accounts by :mod:`chain.pump_state`.
"""

from __future__ import annotations

from functools import lru_cache

from solders.pubkey import Pubkey

PUMP_PROGRAM_ID = Pubkey.from_string("6EF8rrecthR5Dkzon8Nwu78hRvfCKubJ14M5uBEwF6P")
PUMP_AMM_PROGRAM_ID = Pubkey.from_string("pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA")
PUMP_FEES_PROGRAM_ID = Pubkey.from_string("pfeeUxB6jkeY1Hxd7CsFCAjcbHA9rWtchMGdZ6VojVZ")

SYSTEM_PROGRAM_ID = Pubkey.from_string("11111111111111111111111111111111")
TOKEN_PROGRAM_ID = Pubkey.from_string("TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA")
TOKEN_2022_PROGRAM_ID = Pubkey.from_string("TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb")
ASSOCIATED_TOKEN_PROGRAM_ID = Pubkey.from_string("ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL")
COMPUTE_BUDGET_PROGRAM_ID = Pubkey.from_string("ComputeBudget111111111111111111111111111111")
WSOL_MINT = Pubkey.from_string("So11111111111111111111111111111111111111112")
USDC_MINT = Pubkey.from_string("EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v")
DEFAULT_PUBKEY = Pubkey.default()

# Helius Sender tip accounts (https://www.helius.dev/docs/sending-transactions/sender, Nov 2026).
SENDER_TIP_ACCOUNTS: tuple[Pubkey, ...] = tuple(
    Pubkey.from_string(address)
    for address in (
        "4ACfpUFoaSD9bfPdeu6DBt89gB6ENTeHBXCAi87NhDEE",
        "D2L6yPZ2FmmmTKPgzaMKdhu6EWZcTpLy1Vhx8uvZe7NZ",
        "9bnz4RShgq1hAnLnZbP8kbgBg1kEmcJBYQq3gQbmnSta",
        "5VY91ws6B2hMmBFRsXkoAAdsPHBJwRfBht4DXox3xkwn",
        "2nyhqdwKcJZR2vcqCyrYsaPVdAnFoJjiksCXJ7hfEYgD",
        "2q5pghRs6arqVjRvT5gfgWfWcHWmw1ZuCzphgd5KfWGJ",
        "wyvPkWjVZz1M8fHQnMMCDTQDbkManefNNhweYk5WkcF",
        "3KCKozbAaF75qEU33jtzozcJ29yJuaLJTy2jFdzUY8bT",
        "4vieeGHPYPG2MmyPRcYjdiDmmhN3ww7hsFNap8pVN3Ey",
        "4TQLFNWK8AovT1gFvda5jfw2oJeRMKEmw7aH6MGBJ3or",
    )
)

TOKEN_DECIMALS = 6
BASIS_POINTS = 10_000
SPL_TOKEN_ACCOUNT_LEN = 165
# Rent-exempt minimums (lamports) - used for ledger estimates only; exact rent comes from simulation.
RENT_SPL_TOKEN_ACCOUNT = 2_039_280
RENT_USER_VOLUME_ACCUMULATOR = 1_844_400  # 137-byte account, per pump docs ("0.0018444 SOL")


def _pda(seeds: list[bytes], program: Pubkey) -> Pubkey:
    return Pubkey.find_program_address(seeds, program)[0]


GLOBAL_PDA = _pda([b"global"], PUMP_PROGRAM_ID)
MINT_AUTHORITY_PDA = _pda([b"mint-authority"], PUMP_PROGRAM_ID)  # used by every launch and by nothing else
EVENT_AUTHORITY_PDA = _pda([b"__event_authority"], PUMP_PROGRAM_ID)
FEE_CONFIG_PDA = _pda([b"fee_config", bytes(PUMP_PROGRAM_ID)], PUMP_FEES_PROGRAM_ID)
GLOBAL_VOLUME_ACCUMULATOR_PDA = _pda([b"global_volume_accumulator"], PUMP_PROGRAM_ID)


@lru_cache(maxsize=65_536)
def bonding_curve_pda(mint: Pubkey) -> Pubkey:
    return _pda([b"bonding-curve", bytes(mint)], PUMP_PROGRAM_ID)


@lru_cache(maxsize=16_384)
def user_volume_accumulator_pda(user: Pubkey) -> Pubkey:
    return _pda([b"user_volume_accumulator", bytes(user)], PUMP_PROGRAM_ID)


@lru_cache(maxsize=65_536)
def associated_token_address(owner: Pubkey, mint: Pubkey, token_program: Pubkey) -> Pubkey:
    """ATA derivation for either SPL Token or Token-2022 (the token program is part of the seeds)."""
    return _pda([bytes(owner), bytes(token_program), bytes(mint)], ASSOCIATED_TOKEN_PROGRAM_ID)


def creator_vault_pda(creator: Pubkey) -> Pubkey:
    return _pda([b"creator-vault", bytes(creator)], PUMP_PROGRAM_ID)
