"""On-chain token audit for HOT candidates (the expensive anti-rug evidence, gathered once per token).

Collected per mint (features F1-F4, F8, F10 of the gate):
* F1  mint/freeze authority and Token-2022 extensions (critical ones = honeypot capability);
* F2  top-10 holder share, excluding the bonding curve's own token account and AMM pools;
* F3  creator holding share (+ creator's own early buys);
* F4  share of supply bought in the creation slot and the next one (bundlers incl. the dev);
* F8  creator's funding wallet (1 hop) - used for serial-launcher / rug-factory clustering;
* F10 metadata identity: image CID (IPFS content hash) and X/Twitter handle, for copycat detection.

Credit cost is bounded: ~3 for holders/mint, <= ``max_signature_pages`` + ``max_early_txs`` for
early trades, ~2-3 for the funder. Results are published as an AUDIT event and cached in SQLite.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx
import orjson
from solders.pubkey import Pubkey

from chain.constants import SYSTEM_PROGRAM_ID, bonding_curve_pda
from chain.mint_info import decode_mint, token_account_owner_and_amount
from chain.pump_state import TradeTick, pump_codec
from net.retry import RetriesExhausted, RetryPolicy, request_with_retry

# Audits are optional evidence: fail fast on rate limits instead of stalling the audit queue.
AUDIT_RPC_POLICY = RetryPolicy(attempts=2, base_delay_s=0.5, max_delay_s=2.0, max_retry_after_s=3.0)
from rpc.budget import BudgetExceeded
from rpc.helius_client import RpcError, SolanaRpc

logger = logging.getLogger("trench.audit")

METADATA_GRACE_S = 1.0  # how long the finished on-chain facts wait for the coin's web page

_IPFS_CID = re.compile(r"(?:ipfs/|ipfs://)([A-Za-z0-9]{46,64})")
_X_HANDLE = re.compile(r"(?:twitter\.com|x\.com)/(?!i/|intent/|home|search)([A-Za-z0-9_]{1,15})", re.IGNORECASE)
_IPFS_GATEWAYS = ("https://ipfs.io/ipfs/", "https://dweb.link/ipfs/")


@dataclass(slots=True)
class AuditResult:
    mint: str
    ts: float
    token_program: str = ""
    authorities_revoked: bool | None = None
    critical_extensions: list[str] = field(default_factory=list)
    suspicious_extensions: list[str] = field(default_factory=list)
    supply: int = 0
    top10_pct: float | None = None
    dev_pct: float | None = None
    creator: str = ""
    creation_slot: int | None = None
    bundler_pct: float | None = None
    early_buyers: list[str] = field(default_factory=list)
    creator_funder: str = ""
    image_cid: str = ""
    x_handle: str = ""
    website: str = ""
    telegram: str = ""
    description_len: int = 0
    credits_used: float = 0.0
    errors: list[str] = field(default_factory=list)

    def as_message(self) -> dict[str, Any]:
        body = asdict(self)
        body["early_buyers"] = body["early_buyers"][:12]
        return body


class TokenAuditor:
    def __init__(
        self,
        rpc: SolanaRpc,
        *,
        max_signature_pages: int = 3,
        max_early_txs: int = 12,
    ) -> None:
        self._rpc = rpc
        self.max_signature_pages = max_signature_pages
        self.max_early_txs = max_early_txs
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(6.0, connect=4.0), follow_redirects=True)
        self._policy = RetryPolicy(attempts=2, base_delay_s=0.5, max_delay_s=2.0, max_retry_after_s=5.0)
        self._late_pages: set[asyncio.Task[None]] = set()

    async def aclose(self) -> None:
        for page in list(self._late_pages):
            page.cancel()
        await self._http.aclose()

    async def audit(self, mint: Pubkey, *, creator: Pubkey | None, uri: str, known_creation_slot: int | None = None, light: bool = False,
                    birth_known: bool = False, on_page: Callable[[AuditResult], None] | None = None) -> AuditResult:
        """``light``: only what the coin's own trades cannot tell (its mint account and its web page). For the free server, which refuses to list
        holders and lets nobody page through histories quickly; every such request made the bot's own buys wait. ``birth_known``: the first
        trades were fetched already. ``on_page`` gets the result once more when the web page answers after the on-chain facts went out."""
        result = AuditResult(mint=str(mint), ts=time.time(), creator=str(creator) if creator else "")
        budget = self._rpc.budget
        before = budget.used("audit") + budget.used("history")
        curve = bonding_curve_pda(mint)

        async def run(step: Any) -> None:
            try:
                await step(result, mint, curve, creator, uri, known_creation_slot)
            except (BudgetExceeded, RpcError, RetriesExhausted, httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
                result.errors.append(f"{step.__name__}: {type(exc).__name__}: {str(exc)[:120]}")

        # All at once: a coin goes from 50% to 73% of its curve in seconds, and the slowest step (the coin's picture page, often 6 s) used to
        # hold back the answers that decide a trade. Those wait at most METADATA_GRACE_S for it now.
        steps = (self._mint,) if light else (self._holders, self._funder) if birth_known else (self._holders, self._early_trades, self._funder)
        facts = asyncio.gather(*(run(step) for step in steps))
        page = asyncio.create_task(run(self._metadata))
        await facts
        done, _late = await asyncio.wait({page}, timeout=METADATA_GRACE_S)
        if not done:  # the copycat check needs it, but no buy waits for it
            self._late_pages.add(page)
            page.add_done_callback(self._late_pages.discard)
            if on_page is not None:
                page.add_done_callback(lambda task: None if task.cancelled() else on_page(result))
        result.credits_used = round(budget.used("audit") + budget.used("history") - before, 2)
        return result

    # ------------------------------------------------------------------ F1, F2, F3

    async def _mint(self, result: AuditResult, mint: Pubkey, _curve: Pubkey, _creator: Pubkey | None, _uri: str, _slot: int | None) -> Any:
        _, accounts = await self._rpc.get_multiple_accounts([mint], subsystem="audit", policy=AUDIT_RPC_POLICY)
        mint_account = accounts[0]
        if mint_account is None:
            raise ValueError("mint account not found")
        info = decode_mint(mint_account.data, mint_account.owner)
        result.token_program = str(mint_account.owner)
        result.authorities_revoked = info.authorities_revoked
        result.critical_extensions = info.critical_extensions
        result.suspicious_extensions = info.suspicious_extensions
        result.supply = info.supply
        return info

    async def _holders(self, result: AuditResult, mint: Pubkey, curve: Pubkey, creator: Pubkey | None, uri: str, slot: int | None) -> None:
        info = await self._mint(result, mint, curve, creator, uri, slot)
        largest = await self._rpc.token_largest_accounts(mint, subsystem="audit", policy=AUDIT_RPC_POLICY)
        addresses = [Pubkey.from_string(entry["address"]) for entry in largest]
        if not addresses or info.supply == 0:
            return
        _, token_accounts = await self._rpc.get_multiple_accounts(addresses, subsystem="audit", policy=AUDIT_RPC_POLICY)
        holders: list[tuple[Pubkey, int]] = []
        dev_amount = 0
        for account in token_accounts:
            if account is None:
                continue
            parsed = token_account_owner_and_amount(account.data)
            if parsed is None:
                continue
            owner, amount = parsed
            if owner == curve:
                continue  # unsold supply sitting on the bonding curve is not a holder
            if creator is not None and owner == creator:
                dev_amount += amount
            holders.append((owner, amount))
        owner_accounts = await self._owner_kinds([o for o, _ in holders])
        top = sorted((a for o, a in holders if owner_accounts.get(o, True)), reverse=True)[:10]
        result.top10_pct = 100.0 * sum(top) / info.supply
        result.dev_pct = 100.0 * dev_amount / info.supply

    async def _owner_kinds(self, owners: list[Pubkey]) -> dict[Pubkey, bool]:
        """True for wallet-like owners (system accounts or missing); False for program-owned PDAs (AMM pools, vaults)."""
        if not owners:
            return {}
        unique = list(dict.fromkeys(owners))
        _, accounts = await self._rpc.get_multiple_accounts(unique, subsystem="audit", policy=AUDIT_RPC_POLICY)
        return {owner: (acc is None or acc.owner == SYSTEM_PROGRAM_ID) for owner, acc in zip(unique, accounts, strict=True)}

    # ------------------------------------------------------------------ F4 (bundlers)

    async def _early_trades(self, result: AuditResult, mint: Pubkey, curve: Pubkey, _creator: Pubkey | None, _uri: str, known_slot: int | None) -> None:
        oldest: list[dict[str, Any]] = []
        before: str | None = None
        reached_start = False
        for _ in range(self.max_signature_pages):
            page = await self._rpc.signatures_for_address(curve, limit=1000, before=before, subsystem="history", policy=AUDIT_RPC_POLICY)
            if not page:
                reached_start = True
                break
            oldest = page
            before = page[-1]["signature"]
            if len(page) < 1000:
                reached_start = True
                break
        if not reached_start or not oldest:
            return  # too many trades to page back cheaply: bundler share stays unknown
        creation_slot = min(int(s["slot"]) for s in oldest)
        result.creation_slot = creation_slot if known_slot is None else min(known_slot, creation_slot)
        early = [s for s in oldest if int(s["slot"]) <= creation_slot + 1 and not s.get("err")]
        early.sort(key=lambda s: int(s["slot"]))
        bought = 0
        buyers: list[str] = []
        codec = pump_codec()
        for entry in early[: self.max_early_txs]:
            tx = await self._rpc.get_transaction(entry["signature"], subsystem="history", policy=AUDIT_RPC_POLICY)
            if not tx:
                continue
            for name, body in codec.decode_log_events((tx.get("meta") or {}).get("logMessages") or []):
                if name != "TradeEvent":
                    continue
                tick = TradeTick.from_event(body)
                if tick.mint == mint and tick.is_buy:
                    bought += tick.token_amount
                    buyers.append(str(tick.user))
        supply = result.supply or 1_000_000_000_000_000
        result.bundler_pct = 100.0 * bought / supply
        result.early_buyers = list(dict.fromkeys(buyers))

    # ------------------------------------------------------------------ F8 (creator funding, 1 hop)

    async def _funder(self, result: AuditResult, _mint: Pubkey, _curve: Pubkey, creator: Pubkey | None, _uri: str, _slot: int | None) -> None:
        if creator is None:
            return
        page = await self._rpc.signatures_for_address(creator, limit=1000, subsystem="history", policy=AUDIT_RPC_POLICY)
        if not page or len(page) >= 1000:
            return  # very active wallet: funding origin is too far back to find cheaply
        first = page[-1]
        tx = await self._rpc.get_transaction(first["signature"], subsystem="history", policy=AUDIT_RPC_POLICY)
        if not tx:
            return
        message = (tx.get("transaction") or {}).get("message") or {}
        keys = [str(k) for k in message.get("accountKeys") or []]
        loaded = (tx.get("meta") or {}).get("loadedAddresses") or {}
        keys += [str(k) for k in loaded.get("writable") or []] + [str(k) for k in loaded.get("readonly") or []]
        pre = (tx.get("meta") or {}).get("preBalances") or []
        post = (tx.get("meta") or {}).get("postBalances") or []
        creator_str = str(creator)
        if creator_str not in keys:
            return
        gained = post[keys.index(creator_str)] - pre[keys.index(creator_str)] if keys.index(creator_str) < len(post) else 0
        if gained <= 0:
            return
        best_payer, best_drop = "", 0
        for index, key in enumerate(keys[: len(post)]):
            if key == creator_str:
                continue
            drop = pre[index] - post[index]
            if drop > best_drop:
                best_payer, best_drop = key, drop
        result.creator_funder = best_payer

    # ------------------------------------------------------------------ F10 (metadata identity)

    async def _metadata(self, result: AuditResult, _mint: Pubkey, _curve: Pubkey, _creator: Pubkey | None, uri: str, _slot: int | None) -> None:
        if not uri:
            return
        urls = [uri]
        match = _IPFS_CID.search(uri)
        if match:
            urls += [gateway + match.group(1) for gateway in _IPFS_GATEWAYS if gateway + match.group(1) != uri]
        body: dict[str, Any] | None = None
        for url in urls:
            try:
                response = await request_with_retry(self._http, "GET", url, policy=self._policy)
            except RetriesExhausted:
                continue
            if response.status_code == 200:
                try:
                    parsed = orjson.loads(response.content)
                except orjson.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    body = parsed
                    break
        if body is None:
            result.errors.append("metadata: unreachable")
            return
        image = str(body.get("image", ""))
        cid = _IPFS_CID.search(image)
        result.image_cid = cid.group(1) if cid else image[-64:]
        text_fields = " ".join(str(body.get(k, "")) for k in ("twitter", "website", "telegram", "description"))
        handle = _X_HANDLE.search(text_fields)
        result.x_handle = handle.group(1).lower() if handle else ""
        result.website = str(body.get("website", ""))[:120]
        result.telegram = str(body.get("telegram", ""))[:120]
        result.description_len = len(str(body.get("description", "")))
