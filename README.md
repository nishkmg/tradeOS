# PolytradeOS

A production-grade trading operating system for [Polymarket](https://polymarket.com).

## Status

🚧 **Alpha — active development** 🚧

## System Architecture

PolytradeOS is organised into seven layers, each responsible for a distinct
concern in the trading lifecycle:

| Layer | Module | Status | Description |
|-------|--------|--------|-------------|
| 1 | `data_ingestion` | 🚧 | Polymarket API clients (Gamma, Data, CLOB) with retries & circuit breakers |
| 2 | `monitoring` | 📋 | Real-time market, position, and system health tracking |
| 3 | `assessment` | 📋 | Market quality scoring, liquidity analysis, sentiment extraction |
| 4 | `prediction` | 📋 | Ensemble ML models with calibration and backtesting |
| 5 | `recommendation` | 📋 | Expected-value-based trade recommendations |
| 6 | `execution` | 📋 | Safe order placement with full audit trail |
| 7 | `risk_management` | 🚧 | Pre-trade validation, position limits, circuit breakers, kill switches |

## Quick Start

```bash
# 1. Copy environment template
cp .env.template .env
# Edit .env with your Polymarket API credentials

# 2. Start backing services
docker-compose up -d

# 3. Install dependencies (Poetry)
poetry install --with dev

# 4. Run tests
poetry run pytest

# 5. Run linting & type checks
poetry run ruff check src tests
poetry run mypy src
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ENV` | `dev` | Runtime environment |
| `EXECUTION_MODE` | `PAPER` | `PAPER` / `DRY_RUN` / `LIVE` |
| `POLY_GAMMA_BASE` | `https://gamma-api.polymarket.com` | Gamma API |
| `POLY_DATA_BASE` | `https://data-api.polymarket.com` | Data API |
| `POLY_CLOB_BASE` | `https://clob.polymarket.com` | CLOB API |
| `POLY_API_KEY` | — | API key |
| `POLY_API_SECRET` | — | API secret |
| `POLY_PASSPHRASE` | — | API passphrase |
| `RISK_MAX_POSITION_SIZE_USD` | `10000` | Max single position |
| `RISK_MAX_DAILY_LOSS_USD` | `5000` | Daily loss limit |
| `LOG_LEVEL` | `INFO` | Logging level |
| `DATABASE_URL` | — | PostgreSQL URL |
| `REDIS_URL` | — | Redis URL |

## Project Structure

```
tradeOS/
├── src/
│   ├── common/           # Shared utilities, config, logging, HTTP client, domain models
│   ├── data_ingestion/   # API clients (Gamma, Data, CLOB)
│   ├── monitoring/       # Market & position monitoring
│   ├── assessment/       # Market quality & signal aggregation
│   ├── prediction/       # ML pipeline, ensemble, calibration
│   ├── recommendation/   # Opportunity scoring & portfolio optimisation
│   ├── execution/        # Order building, routing, settlement
│   └── risk_management/  # Pre-trade validation, circuit breakers, kill switches
├── tests/
│   ├── unit/
│   ├── integration/
│   └── fixtures/
├── notebooks/           # Research / exploration
├── config/              # Runtime configuration files
├── docs/                # Documentation
├── scripts/             # Operational scripts
├── docker-compose.yml   # Local backing services
└── pyproject.toml       # Poetry dependencies & tool configs
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for coding standards and workflow.

## Architecture

See `/home/team/shared/architecture/` for full system design docs.

## License

MIT
