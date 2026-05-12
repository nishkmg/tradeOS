"""Unit tests for configuration management."""

from __future__ import annotations

import os

import pytest

from common.config import AppConfig, get_config


class TestAppConfig:
    def test_default_values(self) -> None:
        cfg = AppConfig()
        assert cfg.env == "dev"
        assert cfg.execution_mode == "PAPER"
        assert str(cfg.polymarket.clob_base).rstrip("/") == "https://clob.polymarket.com"
        assert cfg.risk.max_position_size_usd == 10_000.0
        assert cfg.logging.level == "INFO"
        assert cfg.logging.format == "json"

    def test_env_override(self) -> None:
        os.environ["ENV"] = "staging"
        cfg = AppConfig()
        assert cfg.env == "staging"
        del os.environ["ENV"]

    def test_poly_prefix(self) -> None:
        os.environ["POLY_CLOB_BASE"] = "https://custom.clob.com"
        cfg = AppConfig()
        assert str(cfg.polymarket.clob_base).rstrip("/") == "https://custom.clob.com"
        del os.environ["POLY_CLOB_BASE"]

    def test_risk_prefix(self) -> None:
        os.environ["RISK_MAX_POSITION_SIZE_USD"] = "5000"
        cfg = AppConfig()
        assert cfg.risk.max_position_size_usd == 5000.0
        del os.environ["RISK_MAX_POSITION_SIZE_USD"]

    def test_singleton(self) -> None:
        c1 = get_config()
        c2 = get_config()
        assert c1 is c2


class TestExecutionMode:
    def test_paper_default(self) -> None:
        cfg = AppConfig()
        assert cfg.execution_mode == "PAPER"

    def test_live_mode(self) -> None:
        os.environ["EXECUTION_MODE"] = "LIVE"
        cfg = AppConfig()
        assert cfg.execution_mode == "LIVE"
        del os.environ["EXECUTION_MODE"]
