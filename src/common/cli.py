"""PolytradeOS CLI entry point."""

from __future__ import annotations

import asyncio

import click

from common.config import get_config
from common.logging import configure_logging, get_logger

logger = get_logger(__name__)


@click.group()
@click.option("--env", default=None, help="Override ENV setting")
@click.option("--mode", default=None, type=click.Choice(["PAPER", "DRY_RUN", "LIVE"]))
def cli(env: str | None, mode: str | None) -> None:
    """PolytradeOS — trading operating system for Polymarket."""
    configure_logging()
    cfg = get_config()
    if env:
        cfg.env = env  # type: ignore[misc]
    if mode:
        cfg.execution_mode = mode  # type: ignore[misc]
    logger.info("polytradeos_started", env=cfg.env, mode=cfg.execution_mode)


@cli.command()
def version() -> None:
    """Print version information."""
    click.echo("PolytradeOS 0.1.0-alpha")


@cli.command()
def health() -> None:
    """Run a basic health check."""
    cfg = get_config()
    click.echo(f"Environment: {cfg.env}")
    click.echo(f"Execution mode: {cfg.execution_mode}")
    click.echo("Health check: OK")


if __name__ == "__main__":
    cli()
