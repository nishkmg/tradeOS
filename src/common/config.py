"""Centralised, type-safe configuration management.

Uses pydantic-settings for environment-variable overrides with validation.
All secrets must be injected via environment variables; no hard-coded defaults.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, HttpUrl, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class PolymarketConfig(BaseSettings):
    """Polymarket API and on-chain configuration."""

    model_config = SettingsConfigDict(env_prefix="POLY_")

    gamma_base: HttpUrl = Field(
        default="https://gamma-api.polymarket.com",
        description="Gamma API base URL",
    )
    data_base: HttpUrl = Field(
        default="https://data-api.polymarket.com",
        description="Data API base URL",
    )
    clob_base: HttpUrl = Field(
        default="https://clob.polymarket.com",
        description="CLOB REST base URL",
    )
    bridge_base: HttpUrl = Field(
        default="https://bridge.polymarket.com",
        description="Bridge API base URL",
    )
    ws_base: str = Field(
        default="wss://ws-subscriptions-clob.polymarket.com/ws/market",
        description="CLOB WebSocket endpoint",
    )
    api_key: SecretStr | None = Field(
        default=None,
        description="Polymarket API key",
    )
    api_secret: SecretStr | None = Field(
        default=None,
        description="Polymarket API secret",
    )
    passphrase: SecretStr | None = Field(
        default=None,
        description="Polymarket API passphrase",
    )
    address: str | None = Field(
        default=None,
        description="Polygon signer address",
    )
    chain_id: int = Field(
        default=137,
        description="EVM chain ID (137=Polygon mainnet)",
    )
    rpc_url: HttpUrl | None = Field(
        default=None,
        description="Custom RPC endpoint for on-chain reads",
    )
    max_slippage_bps: int = Field(
        default=50,
        ge=0,
        le=1000,
        description="Maximum acceptable slippage in basis points",
    )


class RiskConfig(BaseSettings):
    """Risk-management thresholds and circuit-breaker settings."""

    model_config = SettingsConfigDict(env_prefix="RISK_")

    max_position_size_usd: float = Field(
        default=10_000.0,
        gt=0,
        description="Hard cap on any single position in USD",
    )
    max_daily_loss_usd: float = Field(
        default=5_000.0,
        gt=0,
        description="Daily loss limit before trading halts",
    )
    max_drawdown_pct: float = Field(
        default=0.10,
        gt=0,
        le=1.0,
        description="Max portfolio drawdown before circuit breaker",
    )
    circuit_breaker_cooldown_sec: int = Field(
        default=300,
        ge=0,
        description="Seconds to wait after circuit breaker trip before re-enabling",
    )
    volatility_threshold: float = Field(
        default=0.15,
        ge=0,
        description="Annualised volatility threshold for position sizing",
    )
    min_edge_bps: int = Field(
        default=100,
        ge=0,
        description="Minimum required edge in basis points",
    )
    max_slippage_bps: int = Field(
        default=50,
        ge=0,
        le=1000,
        description="Max acceptable slippage in basis points",
    )


class LoggingConfig(BaseSettings):
    """Structured-logging configuration."""

    model_config = SettingsConfigDict(env_prefix="LOG_")

    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO",
        description="Root logger level",
    )
    format: Literal["json", "text"] = Field(
        default="json",
        description="Log output format",
    )
    include_traceback: bool = Field(
        default=True,
        description="Include exception tracebacks in log output",
    )


class DatabaseConfig(BaseSettings):
    """Database connection settings."""

    model_config = SettingsConfigDict(env_prefix="DB_")

    database_url: str = Field(
        default="postgresql+asyncpg://polytradeos:polytradeos@localhost:5432/polytradeos",
        description="PostgreSQL application-state URL",
    )
    timescale_url: str = Field(
        default="postgresql+asyncpg://polytradeos:polytradeos@localhost:5432/timescale",
        description="TimescaleDB time-series URL",
    )
    redis_url: str = Field(
        default="redis://localhost:6379/0",
        description="Redis hot-state URL",
    )


class AppConfig(BaseSettings):
    """Top-level application settings aggregating all sub-configs."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["dev", "staging", "prod"] = Field(
        default="dev",
        description="Runtime environment",
    )
    execution_mode: Literal["PAPER", "DRY_RUN", "LIVE"] = Field(
        default="PAPER",
        description="Trading execution mode",
    )
    polymarket: PolymarketConfig = Field(default_factory=PolymarketConfig)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)

    # Global retry / circuit-breaker defaults
    default_timeout_sec: float = Field(default=30.0, gt=0)
    default_max_retries: int = Field(default=3, ge=0)
    default_backoff_base_sec: float = Field(default=1.0, gt=0)


def get_config() -> AppConfig:
    """Return a cached singleton of :class:`AppConfig`.

    The singleton pattern avoids re-parsing environment variables on every call.
    """
    if not hasattr(get_config, "_instance"):
        get_config._instance = AppConfig()  # type: ignore[attr-defined]
    return get_config._instance  # type: ignore[return-value]
