"""PumpSwap (pump.fun's AMM): where a coin trades after its bonding curve completes.

Layouts, discriminators and account order come from the pinned official IDL (idl/pump_amm.json), the same
source as the bonding-curve code. The canonical pool of a graduated pump.fun coin is a PDA of
["pool", index 0, creator, base mint, WSOL], where creator is the pump program's ["pool-authority", mint]
PDA (verified on live graduated coins, 2026-11-16).
"""

from __future__ import annotations

from dataclasses import dataclass

from solders.instruction import AccountMeta, Instruction
from solders.pubkey import Pubkey

from chain.constants import (
    PUMP_FEES_PROGRAM_ID,
    PUMP_PROGRAM_ID,
    SYSTEM_PROGRAM_ID,
    TOKEN_PROGRAM_ID,
    WSOL_MINT,
    associated_token_address,
)
from chain.pump_state import pump_amm_codec

PUMP_AMM_PROGRAM_ID = Pubkey.from_string("pAMMBay6oceH9fJKBRHGP5D4bD4sWpmSwMn52FMfXEA")
AMM_GLOBAL_CONFIG = Pubkey.find_program_address([b"global_config"], PUMP_AMM_PROGRAM_ID)[0]
AMM_EVENT_AUTHORITY = Pubkey.find_program_address([b"__event_authority"], PUMP_AMM_PROGRAM_ID)[0]
AMM_FEE_CONFIG = Pubkey.find_program_address([b"fee_config", bytes(PUMP_AMM_PROGRAM_ID)], PUMP_FEES_PROGRAM_ID)[0]
_CLOSE_ACCOUNT = bytes([9])  # SPL Token / Token-2022 CloseAccount


def pool_authority(mint: Pubkey) -> Pubkey:
    return Pubkey.find_program_address([b"pool-authority", bytes(mint)], PUMP_PROGRAM_ID)[0]


def canonical_pool(mint: Pubkey) -> Pubkey:
    """The PumpSwap pool a graduated pump.fun coin migrates into (index 0, quoted in WSOL)."""
    return Pubkey.find_program_address([b"pool", (0).to_bytes(2, "little"), bytes(pool_authority(mint)), bytes(mint), bytes(WSOL_MINT)],
                                       PUMP_AMM_PROGRAM_ID)[0]


def pool_shares(pool: Pubkey) -> Pubkey:
    """The token for shares of a pool. Traders never touch it, so its oldest transaction is the one that opened the pool."""
    return Pubkey.find_program_address([b"pool_lp_mint", bytes(pool)], PUMP_AMM_PROGRAM_ID)[0]


def coin_creator_vault_authority(coin_creator: Pubkey) -> Pubkey:
    return Pubkey.find_program_address([b"creator_vault", bytes(coin_creator)], PUMP_AMM_PROGRAM_ID)[0]


@dataclass(frozen=True, slots=True)
class AmmPool:
    address: Pubkey
    base_mint: Pubkey
    quote_mint: Pubkey
    pool_base_token_account: Pubkey
    pool_quote_token_account: Pubkey
    coin_creator: Pubkey
    is_mayhem: bool
    is_cashback: bool

    @classmethod
    def decode(cls, address: Pubkey, data: bytes) -> AmmPool:
        p = pump_amm_codec().decode_account("Pool", data, allow_short=True)
        return cls(address=address, base_mint=p["base_mint"], quote_mint=p["quote_mint"], pool_base_token_account=p["pool_base_token_account"],
                   pool_quote_token_account=p["pool_quote_token_account"], coin_creator=p["coin_creator"],
                   is_mayhem=bool(p.get("is_mayhem_mode")), is_cashback=bool(p.get("is_cashback_coin")))


def user_volume_accumulator(user: Pubkey) -> Pubkey:
    return Pubkey.find_program_address([b"user_volume_accumulator", bytes(user)], PUMP_AMM_PROGRAM_ID)[0]


def buyback_fee_token_account(global_config_data: bytes, quote_mint: Pubkey, salt: int = 0,
                              quote_token_program: Pubkey = TOKEN_PROGRAM_ID) -> Pubkey:
    """The quote-mint token account of one of the 8 buyback fee recipients (GlobalConfig); v2 trades pay the buyback fee there."""
    wallets = [w for w in pump_amm_codec().decode_account("GlobalConfig", global_config_data, allow_short=True)["buyback_fee_recipients"]
               if w != Pubkey.default()]
    if not wallets:
        raise ValueError("GlobalConfig lists no buyback fee recipient")
    return associated_token_address(wallets[salt % len(wallets)], quote_mint, quote_token_program)


def sell_ix(pool: AmmPool, user: Pubkey, *, base_amount_in: int, min_quote_amount_out: int, base_token_program: Pubkey,
            buyback_token_account: Pubkey, quote_token_program: Pubkey = TOKEN_PROGRAM_ID) -> Instruction:
    """``sell_v2``: 17 accounts, no remaining accounts; protocol and creator fees stay in the pool (swept later).
    Not for cashback-coin pools (the program rejects v2 there with CashbackCoinNotSupported)."""
    metas = [
        AccountMeta(pool.address, False, True),
        AccountMeta(user, True, True),
        AccountMeta(AMM_GLOBAL_CONFIG, False, False),
        AccountMeta(pool.base_mint, False, False),
        AccountMeta(pool.quote_mint, False, False),
        AccountMeta(associated_token_address(user, pool.base_mint, base_token_program), False, True),
        AccountMeta(associated_token_address(user, pool.quote_mint, quote_token_program), False, True),
        AccountMeta(pool.pool_base_token_account, False, True),
        AccountMeta(pool.pool_quote_token_account, False, True),
        AccountMeta(base_token_program, False, False),
        AccountMeta(quote_token_program, False, False),
        AccountMeta(SYSTEM_PROGRAM_ID, False, False),
        AccountMeta(user_volume_accumulator(user), False, True),
        AccountMeta(AMM_FEE_CONFIG, False, False),
        AccountMeta(buyback_token_account, False, True),
        AccountMeta(AMM_EVENT_AUTHORITY, False, False),
        AccountMeta(PUMP_AMM_PROGRAM_ID, False, False),
    ]
    data = pump_amm_codec().encode_instruction_data("sell_v2", {"base_amount_in": int(base_amount_in), "min_quote_amount_out": int(min_quote_amount_out)})
    return Instruction(PUMP_AMM_PROGRAM_ID, data, metas)


def close_token_account(account: Pubkey, destination: Pubkey, owner: Pubkey, token_program: Pubkey) -> Instruction:
    return Instruction(token_program, _CLOSE_ACCOUNT, [AccountMeta(account, False, True), AccountMeta(destination, False, True), AccountMeta(owner, True, False)])


def sell_fork_addresses(pool: AmmPool, buyback_token_account: Pubkey, user: Pubkey) -> list[Pubkey]:
    """Every live account a PumpSwap ``sell_v2`` reads, cloned into the fork before replaying it."""
    return [
        pool.address, AMM_GLOBAL_CONFIG, pool.base_mint, pool.quote_mint, pool.pool_base_token_account, pool.pool_quote_token_account,
        buyback_token_account, AMM_FEE_CONFIG, user_volume_accumulator(user),
    ]
