"""Async Solana JSON-RPC client (Helius or public endpoint) with credit budgeting and rate limiting.

Every call names the budget subsystem it is charged to (see :mod:`rpc.budget`). History calls
always pass ``maxSupportedTransactionVersion: 1`` because mainnet now carries v1 transactions.
"""

from __future__ import annotations

import base64
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx
import orjson
from solders.account import Account
from solders.hash import Hash
from solders.pubkey import Pubkey

from net.retry import DEFAULT_POLICY, FAST_POLICY, RetriesExhausted, RetryPolicy, TokenBucket, request_with_retry
from rpc.budget import CreditBudget

logger = logging.getLogger("trench.rpc")
MAX_MULTIPLE_ACCOUNTS = 100


class RpcError(RuntimeError):
    def __init__(self, method: str, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"{method}: [{code}] {message}")
        self.method = method
        self.code = code
        self.message = message
        self.data = data


@dataclass(frozen=True, slots=True)
class RawAccount:
    lamports: int
    owner: Pubkey
    data: bytes
    executable: bool

    @classmethod
    def from_rpc(cls, value: dict[str, Any]) -> RawAccount:
        data_field = value["data"]
        raw = base64.b64decode(data_field[0]) if isinstance(data_field, list) else b""
        return cls(int(value["lamports"]), Pubkey.from_string(value["owner"]), raw, bool(value.get("executable", False)))

    def to_litesvm(self) -> Account:
        return Account(self.lamports, self.data, self.owner, self.executable, 0)


@dataclass(frozen=True, slots=True)
class SimulationResult:
    slot: int
    err: Any
    logs: tuple[str, ...]
    units_consumed: int
    accounts: tuple[RawAccount | None, ...]
    raw: dict[str, Any]

    @property
    def ok(self) -> bool:
        return self.err is None


class _PrimaryUnavailable(Exception):
    """Internal: the primary endpoint rejected or failed the call; try the fallback."""


class SolanaRpc:
    def __init__(
        self,
        url: str,
        *,
        budget: CreditBudget,
        rps: float,
        policy: RetryPolicy = DEFAULT_POLICY,
        timeout_s: float = 8.0,
        fallback_url: str | None = None,
    ) -> None:
        self.url = url
        self.fallback_url = fallback_url if fallback_url and fallback_url != url else None
        self._primary_down_until = 0.0
        self.failovers = 0
        self.budget = budget
        self.bucket = TokenBucket(rps, capacity=max(1.0, rps))
        self.policy = policy
        self._client = httpx.AsyncClient(
            http2=True,
            timeout=httpx.Timeout(timeout_s, connect=4.0),
            limits=httpx.Limits(max_keepalive_connections=16, max_connections=32, keepalive_expiry=60.0),
            headers={"Content-Type": "application/json", "User-Agent": "solana-trench-bot/1.0"},
        )
        self._id = 0

    async def aclose(self) -> None:
        await self._client.aclose()

    async def call(
        self,
        method: str,
        params: list[Any],
        *,
        subsystem: str,
        credits: float = 1.0,
        policy: RetryPolicy | None = None,
        url: str | None = None,
        rate_limited: bool = True,
    ) -> Any:
        """One JSON-RPC call. Raises :class:`RpcError` for JSON-RPC errors."""
        self.budget.require(subsystem, credits)
        self._id += 1
        body = orjson.dumps({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
        can_fail_over = url is None and self.fallback_url is not None
        target = url or self.url
        if can_fail_over and time.monotonic() < self._primary_down_until:
            target = self.fallback_url  # primary recently failed: stay on the fallback for a while
        try:
            response = await request_with_retry(
                self._client, "POST", target, content=body, policy=policy or self.policy, bucket=self.bucket if rate_limited else None
            )
            if can_fail_over and target != self.fallback_url and response.status_code in (401, 403):
                raise _PrimaryUnavailable(f"HTTP {response.status_code}")
        except (RetriesExhausted, _PrimaryUnavailable) as exc:
            if not can_fail_over or target == self.fallback_url:
                raise  # _PrimaryUnavailable only occurs when failover is possible, so this is RetriesExhausted
            self._primary_down_until = time.monotonic() + 60.0
            self.failovers += 1
            logger.warning("Primary RPC failed (%s); using the public fallback for 60 s.", exc)
            response = await request_with_retry(
                self._client, "POST", self.fallback_url, content=body, policy=policy or self.policy, bucket=self.bucket if rate_limited else None
            )
        self.budget.spend(subsystem, credits)
        if response.status_code >= 400:
            raise RpcError(method, response.status_code, response.text[:300])
        try:
            payload = orjson.loads(response.content)
        except orjson.JSONDecodeError:
            payload = None
        if not isinstance(payload, dict) or "error" not in payload and "result" not in payload:
            # A login page of a Wi-Fi, an error page of a proxy, half an answer: callers only know RpcError
            raise RpcError(method, response.status_code, f"this is no answer: {response.text[:100]!r}")
        if (err := payload.get("error")) is not None:
            err = err if isinstance(err, dict) else {"message": err}
            code = err.get("code")
            raise RpcError(method, code if isinstance(code, int) else 0, str(err.get("message", "")), err.get("data"))
        return payload.get("result")

    # ------------------------------------------------------------------ accounts

    async def get_multiple_accounts(
        self, addresses: Sequence[Pubkey], *, commitment: str = "processed", subsystem: str = "poll", policy: RetryPolicy | None = None
    ) -> tuple[int, list[RawAccount | None]]:
        slot = 0
        out: list[RawAccount | None] = []
        for start in range(0, len(addresses), MAX_MULTIPLE_ACCOUNTS):
            chunk = addresses[start : start + MAX_MULTIPLE_ACCOUNTS]
            result = await self.call(
                "getMultipleAccounts",
                [[str(a) for a in chunk], {"encoding": "base64", "commitment": commitment}],
                subsystem=subsystem,
                policy=policy,
            )
            slot = max(slot, int(result["context"]["slot"]))
            out.extend(RawAccount.from_rpc(v) if v else None for v in result["value"])
        return slot, out

    async def get_account(self, address: Pubkey, *, commitment: str = "processed", subsystem: str = "poll") -> tuple[int, RawAccount | None]:
        result = await self.call("getAccountInfo", [str(address), {"encoding": "base64", "commitment": commitment}], subsystem=subsystem)
        value = result["value"]
        return int(result["context"]["slot"]), (RawAccount.from_rpc(value) if value else None)

    async def get_account_slice(self, address: Pubkey, offset: int, length: int, *, subsystem: str = "misc") -> bytes | None:
        """Only ``length`` bytes of an account (e.g. a program's 45-byte header instead of its 10 MB image)."""
        result = await self.call(
            "getAccountInfo",
            [str(address), {"encoding": "base64", "commitment": "confirmed", "dataSlice": {"offset": offset, "length": length}}],
            subsystem=subsystem,
        )
        value = result["value"]
        return base64.b64decode(value["data"][0]) if value else None

    async def get_balance(self, address: Pubkey, *, commitment: str = "processed", subsystem: str = "misc") -> int:
        result = await self.call("getBalance", [str(address), {"commitment": commitment}], subsystem=subsystem)
        return int(result["value"])

    async def token_largest_accounts(self, mint: Pubkey, *, subsystem: str = "audit", policy: RetryPolicy | None = None) -> list[dict[str, Any]]:
        result = await self.call("getTokenLargestAccounts", [str(mint), {"commitment": "confirmed"}], subsystem=subsystem, policy=policy)
        return list(result["value"])

    # ------------------------------------------------------------------ transactions

    async def latest_blockhash(self, *, commitment: str = "confirmed") -> tuple[Hash, int, int]:
        """(blockhash, last_valid_block_height, context_slot)."""
        result = await self.call("getLatestBlockhash", [{"commitment": commitment}], subsystem="blockhash", policy=FAST_POLICY)
        value = result["value"]
        return Hash.from_string(value["blockhash"]), int(value["lastValidBlockHeight"]), int(result["context"]["slot"])

    async def simulate(
        self,
        tx_bytes: bytes,
        *,
        sig_verify: bool,
        replace_blockhash: bool,
        commitment: str = "processed",
        account_addresses: Sequence[Pubkey] = (),
        inner_instructions: bool = True,
    ) -> SimulationResult:
        config: dict[str, Any] = {
            "encoding": "base64",
            "commitment": commitment,
            "sigVerify": sig_verify,
            "replaceRecentBlockhash": replace_blockhash,
            "innerInstructions": inner_instructions,
        }
        if account_addresses:
            config["accounts"] = {"encoding": "base64", "addresses": [str(a) for a in account_addresses]}
        result = await self.call(
            "simulateTransaction",
            [base64.b64encode(tx_bytes).decode("ascii"), config],
            subsystem="simulate",
            policy=FAST_POLICY,
        )
        value = result["value"]
        accounts = tuple(RawAccount.from_rpc(a) if a else None for a in (value.get("accounts") or []))
        return SimulationResult(
            slot=int(result["context"]["slot"]),
            err=value.get("err"),
            logs=tuple(value.get("logs") or ()),
            units_consumed=int(value.get("unitsConsumed") or 0),
            accounts=accounts,
            raw=value,
        )

    async def get_transaction(
        self, signature: str, *, commitment: str = "confirmed", subsystem: str = "history", policy: RetryPolicy | None = None
    ) -> dict[str, Any] | None:
        return await self.call(
            "getTransaction",
            [signature, {"encoding": "json", "maxSupportedTransactionVersion": 1, "commitment": commitment}],
            subsystem=subsystem,
            policy=policy,
        )

    async def signatures_for_address(
        self,
        address: Pubkey,
        *,
        limit: int = 1000,
        before: str | None = None,
        until: str | None = None,
        subsystem: str = "history",
        policy: RetryPolicy | None = None,
    ) -> list[dict[str, Any]]:
        config: dict[str, Any] = {"limit": min(1000, max(1, limit)), "commitment": "confirmed"}
        if before:
            config["before"] = before
        if until:
            config["until"] = until
        return list(await self.call("getSignaturesForAddress", [str(address), config], subsystem=subsystem, policy=policy))

    async def get_slot(self, *, commitment: str = "processed") -> int:
        return int(await self.call("getSlot", [{"commitment": commitment}], subsystem="misc", policy=FAST_POLICY))
