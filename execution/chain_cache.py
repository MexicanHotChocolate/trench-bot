"""Cached on-chain context the engine needs to build and price trades.

* ``Global`` + ``FeeConfig`` (fee tiers, buyback recipients), refreshed every 10 minutes;
* each mint's token program (SPL Token vs Token-2022: decides the ATA address and rent);
* the pump / pump-fees program bytecode for LiteSVM forks (cached on disk for 6 hours);
* fresh fork snapshots (one ``getMultipleAccounts`` = 1 credit per simulated exit).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from solders.pubkey import Pubkey

from chain.pump_amm import AMM_GLOBAL_CONFIG, PUMP_AMM_PROGRAM_ID, AmmPool, buyback_fee_token_account, canonical_pool
from chain.pump_amm import sell_fork_addresses as amm_sell_fork_addresses
from chain.constants import (
    FEE_CONFIG_PDA,
    GLOBAL_PDA,
    PUMP_FEES_PROGRAM_ID,
    PUMP_PROGRAM_ID,
    TOKEN_2022_PROGRAM_ID,
    bonding_curve_pda,
)
from chain.pump_ix import TradeTarget
from chain.pump_state import BondingCurveAccount, FeeSchedule, GlobalState
from execution.litesvm_sim import ForkSnapshot, elf_from_programdata, programdata_address, sell_fork_addresses
from math_engine.bonding_curve import CurveState, FeeBps
from rpc.helius_client import SolanaRpc

logger = logging.getLogger("trench.chain_cache")

RENT_PER_BYTE_YEAR = 3_480
RENT_EXEMPT_YEARS = 2
ACCOUNT_STORAGE_OVERHEAD = 128


def rent_exempt_lamports(data_len: int) -> int:
    return (data_len + ACCOUNT_STORAGE_OVERHEAD) * RENT_PER_BYTE_YEAR * RENT_EXEMPT_YEARS


def ata_rent_lamports(token_program: Pubkey) -> int:
    """SPL token account = 165 bytes; Token-2022 ATA carries ImmutableOwner -> 170 bytes."""
    return rent_exempt_lamports(170 if token_program == TOKEN_2022_PROGRAM_ID else 165)


class ChainCache:
    def __init__(self, rpc: SolanaRpc, programs_dir: Path) -> None:
        self._rpc = rpc
        self._programs_dir = programs_dir
        self.global_state: GlobalState | None = None
        self.fee_schedule: FeeSchedule | None = None
        self._static_ts = 0.0
        self.token_programs: dict[Pubkey, Pubkey] = {}
        self.elfs: dict[Pubkey, bytes] = {}
        self.amm_pools: dict[Pubkey, AmmPool] = {}
        self._amm_global: tuple[float, bytes] | None = None

    async def refresh_static(self, *, force: bool = False) -> None:
        if not force and self.global_state is not None and time.time() - self._static_ts < 600:
            return
        _, (global_account, fee_account) = await self._rpc.get_multiple_accounts([GLOBAL_PDA, FEE_CONFIG_PDA], subsystem="misc")
        if global_account is None or fee_account is None:
            raise RuntimeError("pump Global / FeeConfig account missing")
        self.global_state = GlobalState.decode(global_account.data)
        self.fee_schedule = FeeSchedule.decode(fee_account.data)
        self._static_ts = time.time()

    def fees_for(self, state: CurveState) -> FeeBps:
        if self.fee_schedule is None:
            raise RuntimeError("fee schedule not loaded")
        return self.fee_schedule.for_curve(state)

    def buyback_recipient(self, salt: int) -> Pubkey:
        if self.global_state is None or not self.global_state.buyback_fee_recipients:
            raise RuntimeError("Global not loaded")
        recipients = self.global_state.buyback_fee_recipients
        return recipients[salt % len(recipients)]

    def note_token_program(self, mint: Pubkey, program: Pubkey) -> None:
        self.token_programs[mint] = program

    async def token_program(self, mint: Pubkey) -> Pubkey:
        cached = self.token_programs.get(mint)
        if cached is not None:
            return cached
        _, account = await self._rpc.get_account(mint, subsystem="misc")
        if account is None:
            raise RuntimeError(f"mint {mint} not found")
        self.token_programs[mint] = account.owner
        return account.owner

    async def load_programs(self) -> dict[Pubkey, bytes]:
        """Pump + pump-fees bytecode for forks (disk cache; refetched after 6 h or after a redeploy)."""
        for program_id in (PUMP_PROGRAM_ID, PUMP_FEES_PROGRAM_ID, PUMP_AMM_PROGRAM_ID):
            path = self._programs_dir / f"{program_id}.so"
            sidecar = path.with_suffix(".slot")
            if path.exists() and sidecar.exists() and time.time() - path.stat().st_mtime < 6 * 3600:
                self.elfs[program_id] = path.read_bytes()
                continue
            try:
                _, program = await self._rpc.get_account(program_id, subsystem="misc", commitment="confirmed")
                if program is None:
                    raise RuntimeError(f"program {program_id} not found")
                _, programdata = await self._rpc.get_account(programdata_address(program.data), subsystem="misc", commitment="confirmed")
                if programdata is None:
                    raise RuntimeError(f"programdata for {program_id} not found")
                elf = elf_from_programdata(programdata.data)
            except Exception as exc:
                if not (path.exists() and sidecar.exists()):
                    raise
                # ten minutes later check_program_upgrades compares it with the chain anyway
                logger.warning("Program %s could not be fetched (%s): using the copy from last time.", program_id, type(exc).__name__)
                self.elfs[program_id] = path.read_bytes()
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(elf)
            sidecar.write_text(str(int.from_bytes(programdata.data[4:12], "little")), encoding="utf-8")
            self.elfs[program_id] = elf
            logger.info("Loaded program %s (%d KiB) for LiteSVM forks", program_id, len(elf) // 1024)
        return self.elfs

    async def check_program_upgrades(self) -> list[Pubkey]:
        """Programs redeployed since their bytecode was cached (reloaded before returning). ~4 credits."""
        changed: list[Pubkey] = []
        for program_id in (PUMP_PROGRAM_ID, PUMP_FEES_PROGRAM_ID, PUMP_AMM_PROGRAM_ID):
            sidecar = (self._programs_dir / f"{program_id}.so").with_suffix(".slot")
            program = await self._rpc.get_account_slice(program_id, 0, 36)
            if program is None or not sidecar.exists():
                continue
            header = await self._rpc.get_account_slice(programdata_address(program), 0, 12)
            if header is None:
                continue
            deployed_slot = int.from_bytes(header[4:12], "little")
            if deployed_slot != int(sidecar.read_text(encoding="utf-8").strip() or 0):
                logger.warning("Program %s was redeployed at slot %d: reloading its bytecode.", program_id, deployed_slot)
                (self._programs_dir / f"{program_id}.so").unlink(missing_ok=True)
                sidecar.unlink(missing_ok=True)
                self.elfs.pop(program_id, None)
                changed.append(program_id)
        if changed:
            await self.load_programs()
            await self.refresh_static(force=True)
        return changed

    async def amm_pool(self, mint: Pubkey) -> AmmPool | None:
        """The graduated coin's PumpSwap pool (cached once found; it never moves)."""
        cached = self.amm_pools.get(mint)
        if cached is not None:
            return cached
        _, account = await self._rpc.get_account(canonical_pool(mint), subsystem="simulate")
        if account is None or account.owner != PUMP_AMM_PROGRAM_ID:
            return None  # migration not finished yet: the caller retries
        pool = AmmPool.decode(canonical_pool(mint), account.data)
        self.amm_pools[mint] = pool
        return pool

    async def amm_fork_snapshot(self, pool: AmmPool, user: Pubkey, salt: int) -> tuple[ForkSnapshot, Pubkey]:
        """Live accounts for one PumpSwap ``sell_v2``; the buyback fee account comes from the live GlobalConfig."""
        if self._amm_global is None or time.time() - self._amm_global[0] > 600:
            _, account = await self._rpc.get_account(AMM_GLOBAL_CONFIG, subsystem="simulate")
            if account is None:
                raise RuntimeError("PumpSwap GlobalConfig not found")
            self._amm_global = (time.time(), account.data)
        recipient = buyback_fee_token_account(self._amm_global[1], pool.quote_mint, salt)
        addresses = amm_sell_fork_addresses(pool, recipient, user)
        slot, accounts = await self._rpc.get_multiple_accounts(addresses, subsystem="simulate")
        return ForkSnapshot(accounts={a: (acc.to_litesvm() if acc else None) for a, acc in zip(addresses, accounts, strict=True)}, slot=slot), recipient

    async def curve(self, mint: Pubkey) -> tuple[int, BondingCurveAccount | None]:
        slot, account = await self._rpc.get_account(bonding_curve_pda(mint), subsystem="poll")
        return slot, (BondingCurveAccount.decode(bonding_curve_pda(mint), account.data) if account else None)

    async def fork_snapshot(self, target: TradeTarget, user: Pubkey, buyback: Pubkey) -> tuple[ForkSnapshot, BondingCurveAccount | None]:
        addresses = sell_fork_addresses(target, user, buyback)
        slot, accounts = await self._rpc.get_multiple_accounts(addresses, subsystem="simulate")
        snapshot = ForkSnapshot(accounts={a: (acc.to_litesvm() if acc else None) for a, acc in zip(addresses, accounts, strict=True)}, slot=slot)
        curve_account = accounts[addresses.index(target.bonding_curve)]
        decoded = BondingCurveAccount.decode(target.bonding_curve, curve_account.data) if curve_account else None
        return snapshot, decoded
