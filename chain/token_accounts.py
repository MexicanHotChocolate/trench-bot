"""Instruction helpers that are not pump-specific: ATAs (SPL Token and Token-2022), compute budget, tips."""

from __future__ import annotations

import struct

from solders.compute_budget import set_compute_unit_limit, set_compute_unit_price
from solders.instruction import AccountMeta, Instruction
from solders.pubkey import Pubkey
from solders.system_program import TransferParams, transfer

from chain.constants import (
    ASSOCIATED_TOKEN_PROGRAM_ID,
    SYSTEM_PROGRAM_ID,
    associated_token_address,
)

_ATA_CREATE_IDEMPOTENT = bytes([1])
_TOKEN_CLOSE_ACCOUNT = bytes([9])


def create_ata_idempotent(payer: Pubkey, owner: Pubkey, mint: Pubkey, token_program: Pubkey) -> Instruction:
    """``CreateIdempotent`` on the Associated Token program: no-op when the account already exists."""
    ata = associated_token_address(owner, mint, token_program)
    return Instruction(
        ASSOCIATED_TOKEN_PROGRAM_ID,
        _ATA_CREATE_IDEMPOTENT,
        [
            AccountMeta(payer, is_signer=True, is_writable=True),
            AccountMeta(ata, is_signer=False, is_writable=True),
            AccountMeta(owner, is_signer=False, is_writable=False),
            AccountMeta(mint, is_signer=False, is_writable=False),
            AccountMeta(SYSTEM_PROGRAM_ID, is_signer=False, is_writable=False),
            AccountMeta(token_program, is_signer=False, is_writable=False),
        ],
    )


def close_token_account(account: Pubkey, destination: Pubkey, owner: Pubkey, token_program: Pubkey) -> Instruction:
    """Close an (empty) token account and refund its rent to ``destination``. Same layout for both token programs."""
    return Instruction(
        token_program,
        _TOKEN_CLOSE_ACCOUNT,
        [
            AccountMeta(account, is_signer=False, is_writable=True),
            AccountMeta(destination, is_signer=False, is_writable=True),
            AccountMeta(owner, is_signer=True, is_writable=False),
        ],
    )


def compute_budget(cu_limit: int, cu_price_microlamports: int) -> list[Instruction]:
    return [set_compute_unit_limit(cu_limit), set_compute_unit_price(cu_price_microlamports)]


def tip(payer: Pubkey, tip_account: Pubkey, lamports: int) -> Instruction:
    return transfer(TransferParams(from_pubkey=payer, to_pubkey=tip_account, lamports=lamports))


def priority_fee_lamports(cu_limit: int, cu_price_microlamports: int) -> int:
    """Priority fee charged on the *requested* CU limit, rounded up."""
    return -(-cu_limit * cu_price_microlamports // 1_000_000)


def token_amount_from_account_data(data: bytes) -> int:
    """Token balance from raw SPL / Token-2022 account data (amount is at byte offset 64)."""
    return struct.unpack_from("<Q", data, 64)[0] if len(data) >= 72 else 0
