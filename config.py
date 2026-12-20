"""Trench bot configuration.

A frozen, validated pydantic model filled from environment variables (optionally loaded from ``.env``),
an explicit field -> variable map, and a ``ConfigError`` that names the offending variable.

* Every credential is a ``SecretStr`` so it can never leak into logs or the dashboard.
* Paper trading is the only mode. This repo has no code that sends a transaction.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator, model_validator

PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
KEYS_DIR: Path = PROJECT_ROOT / "keys"
LOG_DIR: Path = PROJECT_ROOT / "logs"
IDL_DIR: Path = PROJECT_ROOT / "idl"
for _directory in (DATA_DIR, KEYS_DIR, LOG_DIR):
    _directory.mkdir(parents=True, exist_ok=True)

load_dotenv(PROJECT_ROOT / ".env", override=False, encoding="utf-8")

LAMPORTS_PER_SOL = 1_000_000_000
PUBLIC_MAINNET_RPC = "https://api.mainnet-beta.solana.com"
SENDER_SWQOS_URL = "https://sender.helius-rpc.com/fast?swqos_only=true"
SENDER_PING_URL = "https://sender.helius-rpc.com/ping"
SWQOS_MIN_TIP_LAMPORTS = 5_000

ENV_VARS: dict[str, str] = {
    "mode": "TRENCH_MODE",
    "bankroll_sol": "BANKROLL_SOL",
    "max_position_sol": "MAX_POSITION_SOL",
    "max_concurrent_positions": "MAX_CONCURRENT_POSITIONS",
    "paper_pool_sol": "PAPER_POOL_SOL",
    "bot_portion_sol": "BOT_PORTION_SOL",
    "wallet_reset_below_pct": "WALLET_RESET_BELOW_PCT",
    "max_bots_per_coin": "MAX_BOTS_PER_COIN",
    "min_position_sol": "MIN_POSITION_SOL",
    "pool_max_exposure_pct": "POOL_MAX_EXPOSURE_PCT",
    "bot_max_exposure_pct": "BOT_MAX_EXPOSURE_PCT",
    "daily_loss_limit_sol": "DAILY_LOSS_LIMIT_SOL",
    "helius_api_key": "HELIUS_API_KEY",
    "helius_daily_credit_budget": "HELIUS_DAILY_CREDIT_BUDGET",
    "helius_rps": "HELIUS_RPS",
    "sender_tip_lamports": "SENDER_TIP_LAMPORTS",
    "priority_fee_microlamports": "PRIORITY_FEE_MICROLAMPORTS",
    "burner_keypair_path": "BURNER_KEYPAIR_PATH",
    "blockhash_refresh_s": "BLOCKHASH_REFRESH_S",
    "landing_delay_slots": "LANDING_DELAY_SLOTS",
    "paper_buy_sim": "PAPER_BUY_SIM",
    "pumpportal_api_key": "PUMPPORTAL_API_KEY",
    "pumpportal_daily_sol_cap": "PUMPPORTAL_DAILY_SOL_CAP",
    "groq_api_key": "GROQ_API_KEY",
    "groq_model": "GROQ_MODEL",
    "ollama_endpoint": "OLLAMA_ENDPOINT",
    "ollama_model": "OLLAMA_MODEL",
    "cabalspy_api_key": "CABALSPY_API_KEY",
    "gemini_api_key": "GEMINI_API_KEY",
    "anthropic_api_key": "ANTHROPIC_API_KEY",
    "anthropic_model": "ANTHROPIC_MODEL",
    "groq_smart_model": "GROQ_SMART_MODEL",
    "gemini_model": "GEMINI_MODEL",
    "telegram_api_id": "TELEGRAM_API_ID",
    "telegram_api_hash": "TELEGRAM_API_HASH",
    "telegram_channels": "TELEGRAM_CHANNELS",
    "hype_llm_enabled": "HYPE_LLM_ENABLED",
    "db_path": "TRENCH_DB_PATH",
    "log_level": "TRENCH_LOG_LEVEL",
}

_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


class ConfigError(ValueError):
    """Raised when an environment variable holds a value the bot cannot use."""


def _blank_secret() -> SecretStr:
    return SecretStr("")


class Settings(BaseModel):
    """Validated, immutable runtime configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # --- mode & risk --------------------------------------------------------------------------
    mode: Literal["PAPER"] = "PAPER"
    bankroll_sol: float = Field(default=1.0, gt=0, le=1_000)
    max_position_sol: float = Field(default=0.10, gt=0, le=100)
    max_concurrent_positions: int = Field(default=3, ge=1, le=50)
    # One shared paper wallet for every bot, the size the live wallet will be. No bot can take more than its share.
    paper_pool_sol: float = Field(default=1.0, gt=0, le=1_000)
    # Paper only: each bot's portion of the wallet. A bot that loses its portion stops, trains deeply on its own record,
    # then gets a fresh portion. Below WALLET_RESET_BELOW_PCT of its start, the whole wallet trains and starts a new epoch.
    bot_portion_sol: float = Field(default=0.25, gt=0, le=100)
    wallet_reset_below_pct: float = Field(default=40.0, gt=0, lt=100)
    max_bots_per_coin: int = Field(default=2, ge=1, le=20)  # one dump must not hit the whole team at once
    min_position_sol: float = Field(default=0.08, gt=0, le=100)  # ~$6 a trade at 1 SOL: a real trenching size
    pool_max_exposure_pct: float = Field(default=70.0, gt=0, le=100)  # most of the wallet that may sit in open trades at once
    bot_max_exposure_pct: float = Field(default=20.0, gt=0, le=100)  # most of the wallet one bot may have in open trades
    daily_loss_limit_sol: float = Field(default=0.15, gt=0)

    # --- Solana / Helius ------------------------------------------------------------------------
    helius_api_key: SecretStr = Field(default_factory=_blank_secret)
    helius_daily_credit_budget: int = Field(default=30_000, ge=1_000)
    helius_rps: float = Field(default=9.0, gt=0, le=500)
    sender_tip_lamports: int = Field(default=10_000, ge=SWQOS_MIN_TIP_LAMPORTS)
    priority_fee_microlamports: int = Field(default=150_000, ge=0)
    burner_keypair_path: Path = KEYS_DIR / "burner.json"
    blockhash_refresh_s: float = Field(default=15.0, ge=2.0, le=50.0)
    landing_delay_slots: int = Field(default=1, ge=0, le=10)
    # Paper buys: "fork" runs the real pump program on a LiteSVM copy of live mainnet state and
    # needs no SOL at all. "mainnet" uses signed simulateTransaction against mainnet, which needs a
    # funded wallet (nothing is ever spent).
    paper_buy_sim: Literal["fork", "mainnet"] = "fork"

    # --- data feeds -----------------------------------------------------------------------------
    pumpportal_api_key: SecretStr = Field(default_factory=_blank_secret)
    pumpportal_daily_sol_cap: float = Field(default=0.02, ge=0)

    # --- AI tiers -------------------------------------------------------------------------------
    groq_api_key: SecretStr = Field(default_factory=_blank_secret)
    groq_model: str = "openai/gpt-oss-20b"
    ollama_endpoint: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:7b"

    # --- notifications & webhooks ----------------------------------------------------------------
    cabalspy_api_key: SecretStr = Field(default_factory=_blank_secret)  # free key: smart-wallet seed list
    gemini_api_key: SecretStr = Field(default_factory=_blank_secret)  # comma-separated allowed; second AI after Groq
    gemini_model: str = "gemini-3.8-flash"
    anthropic_api_key: SecretStr = Field(default_factory=_blank_secret)  # optional: Claude for the smart jobs (bot analysis)
    anthropic_model: str = "claude-opus-5-5"
    groq_smart_model: str = "openai/gpt-oss-120b"  # Groq's larger model for smart jobs when Claude and Gemini are absent
    telegram_api_id: str = ""  # my.telegram.org (free); log in once with tools/telegram_login.py
    telegram_api_hash: SecretStr = Field(default_factory=_blank_secret)
    telegram_channels: str = ""  # comma-separated public channels to read for coin mentions
    hype_llm_enabled: bool = True  # local Ollama reads collected posts; free, runs on this PC

    db_path: Path = DATA_DIR / "trench.sqlite3"
    log_level: str = "INFO"

    @field_validator("mode", mode="before")
    @classmethod
    def _upper_mode(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("paper_buy_sim", mode="before")
    @classmethod
    def _lower_sim(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("groq_model", "ollama_model")
    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip().strip('"').strip("'")

    @field_validator("ollama_endpoint")
    @classmethod
    def _check_endpoint(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("must start with http:// or https://")
        return value

    @field_validator("burner_keypair_path", "db_path", mode="before")
    @classmethod
    def _resolve_path(cls, value: object) -> object:
        if isinstance(value, str):
            path = Path(os.path.expandvars(value.strip().strip('"').strip("'"))).expanduser()
            return path if path.is_absolute() else PROJECT_ROOT / path
        return value

    @field_validator("log_level")
    @classmethod
    def _check_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        if level not in _LOG_LEVELS:
            raise ValueError(f"must be one of {', '.join(sorted(_LOG_LEVELS))}")
        return level

    @model_validator(mode="after")
    def _risk_consistency(self) -> Settings:
        if self.max_position_sol > self.bankroll_sol:
            raise ValueError("MAX_POSITION_SOL cannot exceed BANKROLL_SOL")
        return self

    # --- derived endpoints ----------------------------------------------------------------------
    @property
    def has_helius(self) -> bool:
        return bool(self.helius_api_key.get_secret_value())

    @property
    def rpc_url(self) -> str:
        """Helius mainnet RPC when a key is configured, else the rate-limited public endpoint."""
        key = self.helius_api_key.get_secret_value()
        return f"https://mainnet.helius-rpc.com/?api-key={key}" if key else PUBLIC_MAINNET_RPC

    @property
    def ws_url(self) -> str:
        key = self.helius_api_key.get_secret_value()
        return f"wss://mainnet.helius-rpc.com/?api-key={key}" if key else "wss://api.mainnet-beta.solana.com"

    @property
    def pumpportal_ws_url(self) -> str:
        key = self.pumpportal_api_key.get_secret_value()
        return f"wss://pumpportal.fun/api/data?api-key={key}" if key else "wss://pumpportal.fun/api/data"



def load_settings(environ: Mapping[str, str] | None = None) -> Settings:
    """Build :class:`Settings` from ``environ`` (defaults to ``os.environ``).

    Raises:
        ConfigError: if any variable fails validation; the message names the variable.
    """
    env = os.environ if environ is None else environ
    values: dict[str, str] = {}
    for field_name, env_name in ENV_VARS.items():
        raw = env.get(env_name)
        if raw is None or not raw.strip():
            continue
        values[field_name] = raw.split("#", 1)[0].strip() if not field_name.endswith(("key", "token", "secret", "b64")) else raw.strip()
    try:
        return Settings(**values)
    except ValidationError as exc:
        problems = []
        for error in exc.errors():
            location = error.get("loc") or ("?",)
            field_name = str(location[0]) if location else "?"
            problems.append(f"{ENV_VARS.get(field_name, field_name)}: {error.get('msg', 'invalid value')}")
        raise ConfigError("Invalid configuration:\n  " + "\n  ".join(problems)) from exc


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings, loaded on first use."""
    return load_settings()
