"""Generic Anchor (IDL spec 0.1.0) Borsh codec driven by the vendored IDL JSON files.

Instead of hand-copying byte offsets from blog posts (which go stale every program upgrade),
every account, event and instruction layout is read from the official IDL that pump.fun
publishes (``idl/pump.json`` etc., pinned in ``idl/SOURCE.txt``).

Supported IDL types: bool, u8..u128, i8..i128, f32, f64, bytes, string, pubkey,
``{"vec": T}``, ``{"option": T}``, ``{"coption": T}``, ``{"array": [T, n]}`` and
``{"defined": {"name": X}}`` for structs (named or tuple fields) and enums.

Account layouts on pump.fun grow by *appending* fields; accounts written before a field
existed are shorter. ``decode_account(..., allow_short=True)`` therefore fills missing
trailing fields with zero values instead of failing, exactly as the program documents.
"""

from __future__ import annotations

import base64
import json
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from solders.pubkey import Pubkey

ANCHOR_EVENT_IX_TAG = bytes.fromhex("e445a52e51cb9a1d")  # emit_cpi! self-CPI tag (sha256("anchor:event")[:8])
DEFAULT_PUBKEY = Pubkey.default()

_INT_FORMATS: dict[str, tuple[str, int]] = {
    "u8": ("<B", 1),
    "i8": ("<b", 1),
    "u16": ("<H", 2),
    "i16": ("<h", 2),
    "u32": ("<I", 4),
    "i32": ("<i", 4),
    "u64": ("<Q", 8),
    "i64": ("<q", 8),
    "f32": ("<f", 4),
    "f64": ("<d", 8),
}


class IdlCodecError(ValueError):
    """Raised when bytes do not match the IDL layout (wrong discriminator, truncated data, unknown type)."""


class _Truncated(Exception):
    """Internal: the buffer ended inside a value."""


@dataclass(frozen=True, slots=True)
class InstructionSpec:
    name: str
    discriminator: bytes
    account_names: tuple[str, ...]
    writable: tuple[bool, ...]
    signer: tuple[bool, ...]
    fixed_addresses: Mapping[str, Pubkey]
    args: tuple[tuple[str, Any], ...]


class IdlCodec:
    """Encode/decode accounts, events and instruction data for one Anchor program."""

    def __init__(self, idl: Mapping[str, Any]) -> None:
        self.idl = idl
        self.program_id = Pubkey.from_string(str(idl["address"]))
        self.types: dict[str, Mapping[str, Any]] = {t["name"]: t for t in idl.get("types", [])}
        self.account_disc: dict[str, bytes] = {a["name"]: bytes(a["discriminator"]) for a in idl.get("accounts", [])}
        self.event_disc: dict[str, bytes] = {e["name"]: bytes(e["discriminator"]) for e in idl.get("events", [])}
        self._event_by_disc: dict[bytes, str] = {v: k for k, v in self.event_disc.items()}
        self._account_by_disc: dict[bytes, str] = {v: k for k, v in self.account_disc.items()}
        self.errors: dict[int, str] = {int(e["code"]): str(e["name"]) for e in idl.get("errors", [])}
        self.instructions: dict[str, InstructionSpec] = {}
        for ix in idl.get("instructions", []):
            accounts = ix.get("accounts", [])
            fixed = {a["name"]: Pubkey.from_string(a["address"]) for a in accounts if a.get("address")}
            self.instructions[ix["name"]] = InstructionSpec(
                name=ix["name"],
                discriminator=bytes(ix["discriminator"]),
                account_names=tuple(a["name"] for a in accounts),
                writable=tuple(bool(a.get("writable")) for a in accounts),
                signer=tuple(bool(a.get("signer")) for a in accounts),
                fixed_addresses=fixed,
                args=tuple((arg["name"], arg["type"]) for arg in ix.get("args", [])),
            )

    @classmethod
    def from_file(cls, path: Path) -> IdlCodec:
        return cls(json.loads(path.read_text(encoding="utf-8")))

    # ------------------------------------------------------------------ decoding

    def decode_account(self, name: str, data: bytes, *, allow_short: bool = True) -> dict[str, Any]:
        """Decode an account of IDL type ``name`` (checks the 8-byte discriminator)."""
        expected = self.account_disc.get(name)
        if expected is None:
            raise IdlCodecError(f"IDL has no account named {name!r}")
        if bytes(data[:8]) != expected:
            raise IdlCodecError(f"{name}: discriminator mismatch ({bytes(data[:8]).hex()} != {expected.hex()})")
        value, _ = self._decode_struct_fields(self._struct_fields(name), memoryview(data), 8, allow_short=allow_short)
        return value

    def identify_account(self, data: bytes) -> str | None:
        """Name of the IDL account type whose discriminator prefixes ``data``, if any."""
        return self._account_by_disc.get(bytes(data[:8]))

    def decode_event(self, payload: bytes) -> tuple[str, dict[str, Any]] | None:
        """Decode an Anchor event from ``Program data:`` log bytes or from an emit_cpi inner-instruction payload."""
        raw = bytes(payload)
        if raw.startswith(ANCHOR_EVENT_IX_TAG):
            raw = raw[8:]
        name = self._event_by_disc.get(raw[:8])
        if name is None:
            return None
        value, _ = self._decode_struct_fields(self._struct_fields(name), memoryview(raw), 8, allow_short=True)
        return name, value

    def decode_log_events(self, log_messages: Sequence[str]) -> list[tuple[str, dict[str, Any]]]:
        """Decode every ``Program data: <base64>`` line in a transaction's logs that belongs to this IDL."""
        out: list[tuple[str, dict[str, Any]]] = []
        for line in log_messages:
            if not line.startswith("Program data: "):
                continue
            try:
                decoded = self.decode_event(base64.b64decode(line[14:].strip()))
            except (ValueError, IdlCodecError, struct.error):
                continue
            if decoded is not None:
                out.append(decoded)
        return out

    def error_name(self, code: int) -> str:
        return self.errors.get(code, f"Unknown({code})")

    # ------------------------------------------------------------------ encoding

    def encode_instruction_data(self, name: str, args: Mapping[str, Any]) -> bytes:
        spec = self.instructions.get(name)
        if spec is None:
            raise IdlCodecError(f"IDL has no instruction named {name!r}")
        parts: list[bytes] = [spec.discriminator]
        for arg_name, arg_type in spec.args:
            if arg_name not in args:
                raise IdlCodecError(f"{name}: missing argument {arg_name!r}")
            parts.append(self._encode(arg_type, args[arg_name]))
        return b"".join(parts)

    # ------------------------------------------------------------------ internals

    def _struct_fields(self, name: str) -> list[Any]:
        definition = self.types.get(name)
        if definition is None:
            raise IdlCodecError(f"IDL has no type named {name!r}")
        type_body = definition["type"]
        if type_body.get("kind") != "struct":
            raise IdlCodecError(f"{name} is not a struct")
        return list(type_body.get("fields", []))

    def _decode_struct_fields(
        self, fields: Sequence[Any], buf: memoryview, offset: int, *, allow_short: bool
    ) -> tuple[Any, int]:
        named = bool(fields) and isinstance(fields[0], Mapping) and "name" in fields[0]
        values: dict[str, Any] | list[Any] = {} if named else []
        for index, field in enumerate(fields):
            ftype = field["type"] if named else field
            try:
                value, offset = self._decode(ftype, buf, offset)
            except _Truncated:
                if not allow_short:
                    raise IdlCodecError(f"data truncated at field {index}") from None
                for rest in fields[index:]:
                    rtype = rest["type"] if named else rest
                    default = self._zero(rtype)
                    if named:
                        values[rest["name"]] = default  # type: ignore[index]
                    else:
                        values.append(default)  # type: ignore[union-attr]
                return values, len(buf)
            if named:
                values[field["name"]] = value  # type: ignore[index]
            else:
                values.append(value)  # type: ignore[union-attr]
        return values, offset

    def _decode(self, ftype: Any, buf: memoryview, offset: int) -> tuple[Any, int]:
        if isinstance(ftype, str):
            return self._decode_primitive(ftype, buf, offset)
        if "vec" in ftype:
            length, offset = self._decode_primitive("u32", buf, offset)
            items = []
            for _ in range(length):
                item, offset = self._decode(ftype["vec"], buf, offset)
                items.append(item)
            return items, offset
        if "option" in ftype or "coption" in ftype:
            inner = ftype.get("option", ftype.get("coption"))
            if "coption" in ftype:
                tag, offset = self._decode_primitive("u32", buf, offset)
            else:
                tag, offset = self._decode_primitive("u8", buf, offset)
            if tag == 0:
                return None, offset
            return self._decode(inner, buf, offset)
        if "array" in ftype:
            inner, length = ftype["array"]
            items = []
            for _ in range(int(length)):
                item, offset = self._decode(inner, buf, offset)
                items.append(item)
            return items, offset
        if "defined" in ftype:
            name = ftype["defined"]["name"] if isinstance(ftype["defined"], Mapping) else ftype["defined"]
            definition = self.types.get(name)
            if definition is None:
                raise IdlCodecError(f"undefined type {name!r}")
            body = definition["type"]
            if body["kind"] == "struct":
                return self._decode_struct_fields(body.get("fields", []), buf, offset, allow_short=False)
            if body["kind"] == "enum":
                variant_index, offset = self._decode_primitive("u8", buf, offset)
                variants = body["variants"]
                if variant_index >= len(variants):
                    raise IdlCodecError(f"{name}: bad enum variant {variant_index}")
                variant = variants[variant_index]
                fields = variant.get("fields")
                if not fields:
                    return variant["name"], offset
                value, offset = self._decode_struct_fields(fields, buf, offset, allow_short=False)
                return {variant["name"]: value}, offset
            raise IdlCodecError(f"unsupported defined kind {body['kind']!r}")
        raise IdlCodecError(f"unsupported IDL type {ftype!r}")

    @staticmethod
    def _decode_primitive(name: str, buf: memoryview, offset: int) -> tuple[Any, int]:
        if name == "bool":
            if offset + 1 > len(buf):
                raise _Truncated
            return buf[offset] != 0, offset + 1
        if name in _INT_FORMATS:
            fmt, size = _INT_FORMATS[name]
            if offset + size > len(buf):
                raise _Truncated
            return struct.unpack_from(fmt, buf, offset)[0], offset + size
        if name in ("u128", "i128"):
            if offset + 16 > len(buf):
                raise _Truncated
            return int.from_bytes(buf[offset : offset + 16], "little", signed=name == "i128"), offset + 16
        if name == "pubkey":
            if offset + 32 > len(buf):
                raise _Truncated
            return Pubkey.from_bytes(bytes(buf[offset : offset + 32])), offset + 32
        if name in ("string", "bytes"):
            if offset + 4 > len(buf):
                raise _Truncated
            (length,) = struct.unpack_from("<I", buf, offset)
            offset += 4
            if offset + length > len(buf):
                raise _Truncated
            raw = bytes(buf[offset : offset + length])
            return (raw.decode("utf-8", errors="replace") if name == "string" else raw), offset + length
        raise IdlCodecError(f"unsupported primitive {name!r}")

    def _zero(self, ftype: Any) -> Any:
        if isinstance(ftype, str):
            if ftype == "bool":
                return False
            if ftype == "pubkey":
                return DEFAULT_PUBKEY
            if ftype == "string":
                return ""
            if ftype == "bytes":
                return b""
            if ftype in ("f32", "f64"):
                return 0.0
            return 0
        if "vec" in ftype:
            return []
        if "option" in ftype or "coption" in ftype:
            return None
        if "array" in ftype:
            inner, length = ftype["array"]
            return [self._zero(inner) for _ in range(int(length))]
        if "defined" in ftype:
            name = ftype["defined"]["name"] if isinstance(ftype["defined"], Mapping) else ftype["defined"]
            body = self.types[name]["type"]
            if body["kind"] == "struct":
                fields = body.get("fields", [])
                if fields and isinstance(fields[0], Mapping) and "name" in fields[0]:
                    return {f["name"]: self._zero(f["type"]) for f in fields}
                return [self._zero(f) for f in fields]
            return body["variants"][0]["name"]
        return None

    def _encode(self, ftype: Any, value: Any) -> bytes:
        if isinstance(ftype, str):
            if ftype == "bool":
                return b"\x01" if value else b"\x00"
            if ftype in _INT_FORMATS:
                return struct.pack(_INT_FORMATS[ftype][0], value)
            if ftype in ("u128", "i128"):
                return int(value).to_bytes(16, "little", signed=ftype == "i128")
            if ftype == "pubkey":
                return bytes(value)
            if ftype == "string":
                raw = str(value).encode("utf-8")
                return struct.pack("<I", len(raw)) + raw
            if ftype == "bytes":
                raw = bytes(value)
                return struct.pack("<I", len(raw)) + raw
            raise IdlCodecError(f"cannot encode primitive {ftype!r}")
        if "vec" in ftype:
            items = list(value)
            return struct.pack("<I", len(items)) + b"".join(self._encode(ftype["vec"], v) for v in items)
        if "option" in ftype:
            return b"\x00" if value is None else b"\x01" + self._encode(ftype["option"], value)
        if "array" in ftype:
            inner, length = ftype["array"]
            items = list(value)
            if len(items) != int(length):
                raise IdlCodecError(f"array needs {length} items, got {len(items)}")
            return b"".join(self._encode(inner, v) for v in items)
        if "defined" in ftype:
            name = ftype["defined"]["name"] if isinstance(ftype["defined"], Mapping) else ftype["defined"]
            body = self.types[name]["type"]
            if body["kind"] == "struct":
                fields = body.get("fields", [])
                if fields and isinstance(fields[0], Mapping) and "name" in fields[0]:
                    return b"".join(self._encode(f["type"], value[f["name"]]) for f in fields)
                seq = value if isinstance(value, (list, tuple)) else [value]
                return b"".join(self._encode(f, v) for f, v in zip(fields, seq, strict=True))
            if body["kind"] == "enum":
                names = [v["name"] for v in body["variants"]]
                key = value if isinstance(value, str) else next(iter(value))
                return struct.pack("<B", names.index(key))
        raise IdlCodecError(f"cannot encode {ftype!r}")
