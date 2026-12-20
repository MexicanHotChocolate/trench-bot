"""pump.fun v3 trade instruction builders (17 accounts), generated from the vendored IDL.

v3 is the current, smallest interface (``docs/instructions/TRADE_V3.md``): the protocol and
creator fee stay on the curve, so no fee-recipient / creator-vault accounts are needed. Rules
that matter for building a valid transaction:

* the user's base-token account must already exist -> prepend an idempotent ATA create using the
  **mint's own token program** (Token-2022 for every ``create_v2`` coin);
* for SOL-paired coins pass wrapped SOL as ``quote_mint`` and SPL Token as ``quote_token_program``;
  the quote ATAs are seed-checked but need not exist;
* ``buyback_fee_recipient`` is one of ``Global.buyback_fee_recipients`` (the wallet itself on SOL pairs).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from solders.instruction import AccountMeta, Instruction
from solders.pubkey import Pubkey

from chain.constants import (
    EVENT_AUTHORITY_PDA,
    FEE_CONFIG_PDA,
    GLOBAL_PDA,
    PUMP_PROGRAM_ID,
    SYSTEM_PROGRAM_ID,
    TOKEN_PROGRAM_ID,
    WSOL_MINT,
    associated_token_address,
    bonding_curve_pda,
    user_volume_accumulator_pda,
)
from chain.pump_state import pump_codec
from chain.token_accounts import close_token_account, create_ata_idempotent

_V3_ACCOUNT_ORDER = (
    "global",
    "base_mint",
    "quote_mint",
    "base_token_program",
    "quote_token_program",
    "bonding_curve",
    "associated_base_bonding_curve",
    "associated_quote_bonding_curve",
    "user",
    "associated_base_user",
    "associated_quote_user",
    "user_volume_accumulator",
    "fee_config",
    "buyback_fee_recipient",
    "system_program",
    "event_authority",
    "program",
)


@dataclass(frozen=True, slots=True)
class TradeTarget:
    """Everything needed to address one SOL-paired bonding curve."""

    mint: Pubkey
    base_token_program: Pubkey  # owner program of the mint account (SPL Token or Token-2022)

    @property
    def bonding_curve(self) -> Pubkey:
        return bonding_curve_pda(self.mint)


def _v3_accounts(target: TradeTarget, user: Pubkey, buyback_recipient: Pubkey) -> dict[str, Pubkey]:
    curve = target.bonding_curve
    return {
        "global": GLOBAL_PDA,
        "base_mint": target.mint,
        "quote_mint": WSOL_MINT,
        "base_token_program": target.base_token_program,
        "quote_token_program": TOKEN_PROGRAM_ID,
        "bonding_curve": curve,
        "associated_base_bonding_curve": associated_token_address(curve, target.mint, target.base_token_program),
        "associated_quote_bonding_curve": associated_token_address(curve, WSOL_MINT, TOKEN_PROGRAM_ID),
        "user": user,
        "associated_base_user": associated_token_address(user, target.mint, target.base_token_program),
        "associated_quote_user": associated_token_address(user, WSOL_MINT, TOKEN_PROGRAM_ID),
        "user_volume_accumulator": user_volume_accumulator_pda(user),
        "fee_config": FEE_CONFIG_PDA,
        "buyback_fee_recipient": buyback_recipient,
        "system_program": SYSTEM_PROGRAM_ID,
        "event_authority": EVENT_AUTHORITY_PDA,
        "program": PUMP_PROGRAM_ID,
    }


def _build(ix_name: str, accounts: dict[str, Pubkey], args: dict[str, object]) -> Instruction:
    spec = pump_codec().instructions[ix_name]
    if spec.account_names != _V3_ACCOUNT_ORDER:
        raise RuntimeError(f"IDL account order for {ix_name} changed; refresh chain/pump_ix.py ({spec.account_names})")
    metas = [
        AccountMeta(accounts[name], is_signer=signer, is_writable=writable)
        for name, signer, writable in zip(spec.account_names, spec.signer, spec.writable, strict=True)
    ]
    return Instruction(PUMP_PROGRAM_ID, pump_codec().encode_instruction_data(ix_name, args), metas)


def pick_buyback_recipient(recipients: Sequence[Pubkey], *, rng: random.Random | None = None) -> Pubkey:
    if not recipients:
        raise ValueError("Global.buyback_fee_recipients is empty")
    return (rng or random).choice(list(recipients))


def buy_exact_sol_in_v3(
    target: TradeTarget,
    user: Pubkey,
    *,
    spendable_lamports: int,
    min_tokens_out: int,
    buyback_recipient: Pubkey,
) -> list[Instruction]:
    """[create user ATA (idempotent), buy_exact_quote_in_v3] - spend a fixed SOL budget incl. fees."""
    accounts = _v3_accounts(target, user, buyback_recipient)
    return [
        create_ata_idempotent(user, user, target.mint, target.base_token_program),
        _build(
            "buy_exact_quote_in_v3",
            accounts,
            {"spendable_quote_in": spendable_lamports, "min_tokens_out": min_tokens_out, "partial_fill": [False]},
        ),
    ]


def sell_v3(
    target: TradeTarget,
    user: Pubkey,
    *,
    token_amount: int,
    min_sol_output: int,
    buyback_recipient: Pubkey,
    close_account_after: bool,
) -> list[Instruction]:
    """[sell_v3, optional close of the now-empty token account to recover its rent]."""
    accounts = _v3_accounts(target, user, buyback_recipient)
    instructions = [
        _build("sell_v3", accounts, {"amount": token_amount, "min_sol_output": min_sol_output}),
    ]
    if close_account_after:
        instructions.append(
            close_token_account(accounts["associated_base_user"], user, user, target.base_token_program)
        )
    return instructions
