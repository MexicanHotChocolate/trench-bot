"""Decode SPL Token / Token-2022 mint accounts and flag extensions that enable honeypots.

Base mint layout (both programs): mint_authority COption<Pubkey> @0, supply u64 @36,
decimals u8 @44, is_initialized @45, freeze_authority COption<Pubkey> @46 (82 bytes).
Token-2022 mints with extensions: account type byte @165 (1 = Mint), TLV entries from @166
(u16 type, u16 length, value). Pump's own ``create_v2`` mints carry only MetadataPointer (18)
and TokenMetadata (19) - anything that can seize, freeze, tax or block transfers is flagged.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from solders.pubkey import Pubkey

EXTENSION_NAMES: dict[int, str] = {
    1: "TransferFeeConfig",
    3: "MintCloseAuthority",
    4: "ConfidentialTransferMint",
    6: "DefaultAccountState",
    9: "NonTransferable",
    10: "InterestBearingConfig",
    12: "PermanentDelegate",
    14: "TransferHook",
    16: "ConfidentialTransferFeeConfig",
    18: "MetadataPointer",
    19: "TokenMetadata",
    20: "GroupPointer",
    21: "TokenGroup",
    22: "GroupMemberPointer",
    23: "TokenGroupMember",
    24: "ConfidentialMintBurn",
    25: "ScaledUiAmount",
    26: "Pausable",
}
# Extensions that let someone take, freeze, tax or block holders' tokens.
CRITICAL_EXTENSIONS = frozenset({6, 9, 12, 14, 26})
SUSPICIOUS_EXTENSIONS = frozenset({1, 3, 10, 25})


@dataclass(frozen=True, slots=True)
class MintInfo:
    token_program: Pubkey
    mint_authority: Pubkey | None
    freeze_authority: Pubkey | None
    supply: int
    decimals: int
    extensions: tuple[int, ...]
    transfer_fee_bps: int

    @property
    def authorities_revoked(self) -> bool:
        return self.mint_authority is None and self.freeze_authority is None

    @property
    def critical_extensions(self) -> list[str]:
        return [EXTENSION_NAMES.get(e, str(e)) for e in self.extensions if e in CRITICAL_EXTENSIONS]

    @property
    def suspicious_extensions(self) -> list[str]:
        flagged = [EXTENSION_NAMES.get(e, str(e)) for e in self.extensions if e in SUSPICIOUS_EXTENSIONS]
        if 1 in self.extensions and self.transfer_fee_bps == 0:
            flagged.remove("TransferFeeConfig")  # configured at 0% - harmless
        return flagged


def _coption_pubkey(data: bytes, offset: int) -> Pubkey | None:
    tag = struct.unpack_from("<I", data, offset)[0]
    return Pubkey.from_bytes(data[offset + 4 : offset + 36]) if tag == 1 else None


def decode_mint(data: bytes, token_program: Pubkey) -> MintInfo:
    if len(data) < 82:
        raise ValueError("not a mint account")
    extensions: list[int] = []
    fee_bps = 0
    if len(data) > 166 and data[165] == 1:
        offset = 166
        while offset + 4 <= len(data):
            ext_type, length = struct.unpack_from("<HH", data, offset)
            if ext_type == 0 and length == 0:
                break
            value = data[offset + 4 : offset + 4 + length]
            extensions.append(ext_type)
            if ext_type == 1 and len(value) >= 108:
                # TransferFeeConfig: 2 authorities (64), withheld (8), older fee (epoch 8, max 8, bps 2), newer fee (...)
                newer_bps = struct.unpack_from("<H", value, 106)[0]
                older_bps = struct.unpack_from("<H", value, 88)[0]
                fee_bps = max(newer_bps, older_bps)
            offset += 4 + length
    return MintInfo(
        token_program=token_program,
        mint_authority=_coption_pubkey(data, 0),
        freeze_authority=_coption_pubkey(data, 46),
        supply=struct.unpack_from("<Q", data, 36)[0],
        decimals=data[44],
        extensions=tuple(extensions),
        transfer_fee_bps=fee_bps,
    )


def token_account_owner_and_amount(data: bytes) -> tuple[Pubkey, int] | None:
    """(owner, amount) from SPL / Token-2022 token-account data."""
    if len(data) < 72:
        return None
    return Pubkey.from_bytes(data[32:64]), struct.unpack_from("<Q", data, 64)[0]
