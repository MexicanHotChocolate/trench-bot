"""Honest paper sells: execute the real pump program on a local fork of live mainnet accounts.

Why this exists: a paper wallet never actually holds the tokens it "bought", and core Solana RPC
``simulateTransaction`` has no account overrides, so a mainnet-simulated sell would always fail.
Instead, every account a ``sell_v3`` touches is fetched from mainnet at ``processed`` commitment
(one ``getMultipleAccounts`` call), loaded into LiteSVM (shipped inside ``solders``) together with
the live pump program bytecode, and the paper position's token balance is written into the user's
token account. The real program then computes the proceeds, fees and compute units - no
hand-written formula is trusted for the exit.

The same fork can replay a buy, which the tests use to cross-check the mainnet simulation path.
"""

from __future__ import annotations

import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from solders.account import Account
from solders.instruction import Instruction
from solders.keypair import Keypair
from solders.litesvm import Clock, LiteSVM
from solders.message import MessageV0
from solders.pubkey import Pubkey
from solders.transaction import VersionedTransaction

from chain.constants import (
    FEE_CONFIG_PDA,
    GLOBAL_PDA,
    PUMP_PROGRAM_ID,
    SYSTEM_PROGRAM_ID,
    WSOL_MINT,
    associated_token_address,
    user_volume_accumulator_pda,
)
from chain.pump_amm import AmmPool, close_token_account
from chain.pump_amm import sell_ix as amm_sell_ix
from chain.pump_ix import TradeTarget, buy_exact_sol_in_v3, sell_v3
from chain.pump_state import TradeTick, pump_amm_codec, pump_codec
from chain.token_accounts import compute_budget, create_ata_idempotent, tip

UPGRADEABLE_LOADER_ID = Pubkey.from_string("BPFLoaderUpgradeab1e11111111111111111111111")
PROGRAMDATA_HEADER_LEN = 45  # enum tag (4) + slot (8) + Option<Pubkey> authority (1 + 32)
_FORK_WALLET_LAMPORTS = 1_000 * 1_000_000_000


@dataclass(frozen=True, slots=True)
class ForkSnapshot:
    """Live accounts (address -> Account or None if missing) plus the cluster time they were read at."""

    accounts: Mapping[Pubkey, Account | None]
    slot: int
    unix_timestamp: int = field(default_factory=lambda: int(time.time()))


@dataclass(frozen=True, slots=True)
class AmmSellResult:
    ok: bool
    error: str | None
    units_consumed: int
    event: dict | None  # the AMM's SellEvent: user_quote_amount_out and every fee
    logs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ForkTradeResult:
    ok: bool
    error: str | None
    units_consumed: int
    trade: TradeTick | None
    wallet_delta_lamports: int  # change in the user's SOL balance: proceeds - tx fee - tip +/- rent flows (ATA close, accumulator)
    logs: tuple[str, ...]


def programdata_address(program_account_data: bytes) -> Pubkey:
    """Upgradeable-loader ``Program`` account -> address of its ``ProgramData`` account."""
    if len(program_account_data) < 36:
        raise ValueError("not an upgradeable program account")
    return Pubkey.from_bytes(program_account_data[4:36])


def elf_from_programdata(programdata_account_data: bytes) -> bytes:
    return programdata_account_data[PROGRAMDATA_HEADER_LEN:]


def sell_fork_addresses(target: TradeTarget, user: Pubkey, buyback_recipient: Pubkey) -> list[Pubkey]:
    """Every account that must be cloned from mainnet before forking a ``sell_v3``."""
    curve = target.bonding_curve
    return [
        GLOBAL_PDA,
        FEE_CONFIG_PDA,
        target.mint,
        WSOL_MINT,
        curve,
        associated_token_address(curve, target.mint, target.base_token_program),
        user_volume_accumulator_pda(user),
        buyback_recipient,
    ]


class CurveForkSimulator:
    """Holds the pump program bytecode and executes trades on throw-away LiteSVM forks."""

    def __init__(self, programs: Mapping[Pubkey, bytes]) -> None:
        if PUMP_PROGRAM_ID not in programs:
            raise ValueError("the pump program bytecode is required")
        self._programs = dict(programs)

    def _new_svm(self, snapshot: ForkSnapshot) -> LiteSVM:
        svm = LiteSVM()
        for program_id, elf in self._programs.items():
            svm.add_program(program_id, elf)
        clock = svm.get_clock()
        svm.set_clock(Clock(snapshot.slot, clock.epoch_start_timestamp, clock.epoch, clock.leader_schedule_epoch, snapshot.unix_timestamp))
        for address, account in snapshot.accounts.items():
            if account is not None:
                svm.set_account(address, account)
        return svm

    @staticmethod
    def _run(svm: LiteSVM, payer: Keypair, instructions: Sequence[Instruction]) -> tuple[bool, str | None, int, tuple[str, ...]]:
        message = MessageV0.try_compile(payer.pubkey(), list(instructions), [], svm.latest_blockhash())
        tx = VersionedTransaction(message, [payer])
        result = svm.send_transaction(tx)
        meta = result.meta() if hasattr(result, "err") else result
        logs = tuple(meta.logs())
        units = int(meta.compute_units_consumed())
        if hasattr(result, "err"):
            error = str(result.err())
            match = re.search(r"InsufficientFundsForRent \{ account_index: (\d+) \}", error)
            if match:  # name the account, so a stale or missing balance in the fork snapshot can be traced
                keys = list(message.account_keys)
                index = int(match.group(1))
                if index < len(keys):
                    error = f"{error} [account {keys[index]}]"
            return False, error, units, logs
        return True, None, units, logs

    def simulate_sell(
        self,
        snapshot: ForkSnapshot,
        *,
        target: TradeTarget,
        wallet: Keypair,
        token_amount: int,
        min_sol_output: int,
        buyback_recipient: Pubkey,
        close_account_after: bool = True,
        cu_limit: int = 120_000,
        cu_price_microlamports: int = 150_000,
        tip_account: Pubkey | None = None,
        tip_lamports: int = 0,
    ) -> ForkTradeResult:
        """Sell ``token_amount`` that the paper ``wallet`` is assumed to hold, against the snapshot state."""
        user = wallet.pubkey()
        svm = self._new_svm(snapshot)
        svm.set_account(user, Account(_FORK_WALLET_LAMPORTS, b"", SYSTEM_PROGRAM_ID, False, 0))

        # 1) Materialise the user's token account through the real ATA program (right Token-2022 extensions).
        ok, err, _, logs = self._run(svm, wallet, [create_ata_idempotent(user, user, target.mint, target.base_token_program)])
        if not ok:
            return ForkTradeResult(False, f"fork setup failed: {err}", 0, None, 0, logs)
        ata = associated_token_address(user, target.mint, target.base_token_program)
        ata_account = svm.get_account(ata)
        if ata_account is None:
            return ForkTradeResult(False, "fork setup failed: ATA missing", 0, None, 0, ())
        # 2) Give it the paper position's balance (amount lives at byte offset 64 in both token programs).
        raw = bytearray(ata_account.data)
        raw[64:72] = int(token_amount).to_bytes(8, "little")
        svm.set_account(ata, Account(ata_account.lamports, bytes(raw), ata_account.owner, False, ata_account.rent_epoch))

        before = svm.get_balance(user) or 0
        instructions: list[Instruction] = [
            *compute_budget(cu_limit, cu_price_microlamports),
            *sell_v3(target, user, token_amount=token_amount, min_sol_output=min_sol_output,
                     buyback_recipient=buyback_recipient, close_account_after=close_account_after),
        ]
        if tip_account is not None and tip_lamports > 0:
            svm.set_account(tip_account, Account(1_000_000, b"", SYSTEM_PROGRAM_ID, False, 0))
            instructions.append(tip(user, tip_account, tip_lamports))
        ok, err, units, logs = self._run(svm, wallet, instructions)
        after = svm.get_balance(user) or 0
        trade = next((TradeTick.from_event(e) for n, e in pump_codec().decode_log_events(logs) if n == "TradeEvent"), None)
        if not ok:
            return ForkTradeResult(False, _explain(err), units, trade, 0, logs)
        return ForkTradeResult(True, None, units, trade, after - before, logs)


    def simulate_amm_sell(
        self,
        snapshot: ForkSnapshot,
        *,
        pool: AmmPool,
        wallet: Keypair,
        base_token_program: Pubkey,
        buyback_token_account: Pubkey,
        token_amount: int,
        min_quote_out: int,
        close_base_after: bool = True,
        cu_limit: int = 200_000,
        cu_price_microlamports: int = 150_000,
        tip_account: Pubkey | None = None,
        tip_lamports: int = 0,
    ) -> AmmSellResult:
        """Sell ``token_amount`` of a graduated coin on PumpSwap against the snapshot's live pool, as one live transaction would:
        create the WSOL account, sell into it, close it (unwrapping the SOL) and optionally close the emptied token account."""
        from chain.constants import TOKEN_PROGRAM_ID

        user = wallet.pubkey()
        svm = self._new_svm(snapshot)
        svm.set_account(user, Account(_FORK_WALLET_LAMPORTS, b"", SYSTEM_PROGRAM_ID, False, 0))
        ok, err, _, logs = self._run(svm, wallet, [create_ata_idempotent(user, user, pool.base_mint, base_token_program)])
        if not ok:
            return AmmSellResult(False, f"fork setup failed: {err}", 0, None, logs)
        base_ata = associated_token_address(user, pool.base_mint, base_token_program)
        account = svm.get_account(base_ata)
        if account is None:
            return AmmSellResult(False, "fork setup failed: token account missing", 0, None, ())
        raw = bytearray(account.data)
        raw[64:72] = int(token_amount).to_bytes(8, "little")
        svm.set_account(base_ata, Account(account.lamports, bytes(raw), account.owner, False, account.rent_epoch))
        wsol_ata = associated_token_address(user, pool.quote_mint, TOKEN_PROGRAM_ID)
        instructions: list[Instruction] = [
            *compute_budget(cu_limit, cu_price_microlamports),
            create_ata_idempotent(user, user, pool.quote_mint, TOKEN_PROGRAM_ID),
            amm_sell_ix(pool, user, base_amount_in=token_amount, min_quote_amount_out=min_quote_out, base_token_program=base_token_program,
                        buyback_token_account=buyback_token_account),
            close_token_account(wsol_ata, user, user, TOKEN_PROGRAM_ID),
        ]
        if close_base_after:
            instructions.append(close_token_account(base_ata, user, user, base_token_program))
        if tip_account is not None and tip_lamports > 0:
            svm.set_account(tip_account, Account(1_000_000, b"", SYSTEM_PROGRAM_ID, False, 0))
            instructions.append(tip(user, tip_account, tip_lamports))
        ok, err, units, logs = self._run(svm, wallet, instructions)
        event = next((e for n, e in pump_amm_codec().decode_log_events(logs) if n == "SellEvent"), None)
        if not ok:
            return AmmSellResult(False, _explain_amm(err), units, event, logs)
        return AmmSellResult(True, None, units, event, logs)

    def simulate_buy(
        self,
        snapshot: ForkSnapshot,
        *,
        target: TradeTarget,
        wallet: Keypair,
        spendable_lamports: int,
        min_tokens_out: int,
        buyback_recipient: Pubkey,
        cu_limit: int = 150_000,
        cu_price_microlamports: int = 150_000,
        tip_account: Pubkey | None = None,
        tip_lamports: int = 0,
    ) -> ForkTradeResult:
        """Buy on a fork of live state (used before the paper wallet key is funded for mainnet simulation)."""
        user = wallet.pubkey()
        svm = self._new_svm(snapshot)
        svm.set_account(user, Account(_FORK_WALLET_LAMPORTS, b"", SYSTEM_PROGRAM_ID, False, 0))
        before = svm.get_balance(user) or 0
        instructions: list[Instruction] = [
            *compute_budget(cu_limit, cu_price_microlamports),
            *buy_exact_sol_in_v3(target, user, spendable_lamports=spendable_lamports, min_tokens_out=min_tokens_out, buyback_recipient=buyback_recipient),
        ]
        if tip_account is not None and tip_lamports > 0:
            svm.set_account(tip_account, Account(1_000_000, b"", SYSTEM_PROGRAM_ID, False, 0))
            instructions.append(tip(user, tip_account, tip_lamports))
        ok, err, units, logs = self._run(svm, wallet, instructions)
        after = svm.get_balance(user) or 0
        trade = next((TradeTick.from_event(e) for n, e in pump_codec().decode_log_events(logs) if n == "TradeEvent"), None)
        if not ok:
            return ForkTradeResult(False, _explain(err), units, trade, 0, logs)
        return ForkTradeResult(True, None, units, trade, after - before, logs)


def _explain_amm(err: str | None) -> str:
    if not err:
        return "unknown error"
    match = re.search(r"Custom\((\d+)\)", err)
    return f"{err} [{pump_amm_codec().error_name(int(match.group(1)))}]" if match else err


def _explain(err: str | None) -> str:
    """Translate ``Custom(n)`` program errors into the IDL error name."""
    if not err:
        return "unknown error"
    match = re.search(r"Custom\((\d+)\)", err)
    if match:
        return f"{err} [{pump_codec().error_name(int(match.group(1)))}]"
    return err
