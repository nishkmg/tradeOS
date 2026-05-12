# Contributing to PolytradeOS

Thank you for contributing to PolytradeOS! This document defines the coding
standards, workflow, and quality bar expected from all contributors.

## Development Workflow

1. **Branch from `main`** — never commit directly to `main`.
2. **Use descriptive branch names** — e.g. `feature/ingestion-gamma`, `fix/retry-timeout`.
3. **Write tests first** — every bug fix and feature must include tests.
4. **Run the full test suite locally** before pushing:
   ```bash
   poetry run pytest
   poetry run ruff check src tests
   poetry run mypy src
   poetry run bandit -r src
   ```
5. **Commit messages** — follow [Conventional Commits](https://www.conventionalcommits.org/):
   - `feat:` new feature
   - `fix:` bug fix
   - `docs:` documentation
   - `test:` tests
   - `refactor:` code change that neither fixes a bug nor adds a feature
   - `chore:` build process or auxiliary tool changes

## Code Standards

### Type Hints
- **Every function** must have type hints on parameters and return values.
- Use `from __future__ import annotations` to enable PEP 563 postponed evaluation.
- Prefer `str | None` over `Optional[str]` (Python 3.10+ syntax).

### Error Handling
- Catch specific exceptions; never use bare `except:`.
- Wrap external API errors in our own exception hierarchy (see `common/exceptions.py`).
- Every external call MUST have: timeout, retry with exponential backoff + jitter, circuit breaker.

### Logging
- Use structured JSON logging in production (`LOG_FORMAT=json`).
- Never use `print()` for debugging; use `logger.debug()`.
- Include contextual fields (market_id, request_id, trace_id) in every log call.

### Testing
- Target **80 %+ coverage** on all new code.
- Unit tests must be deterministic and fast (< 100 ms per test).
- Integration tests use `respx` to mock HTTP; never hit live APIs in CI.
- Use `pytest-asyncio` for async test support.

### Performance
- All I/O-bound operations must use `asyncio`.
- CPU-bound work (model inference, feature engineering) runs in `ProcessPoolExecutor`.
- Cache aggressively — every GET request should hit Redis before the API.

## Architecture Reference

All significant changes must align with the architecture documents in
`/home/team/shared/architecture/`:

| Document | Purpose |
|----------|---------|
| `01_ARCHITECTURE_OVERVIEW.md` | High-level design & accuracy strategy |
| `02_SYSTEM_DESIGN.md` | Module boundaries & data flows |
| `03_DATA_MODEL.md` | Database schemas |
| `04_TECH_STACK.md` | Technology choices |
| `05_RISK_AND_RESILIENCE.md` | Circuit breakers, fail-safes, kill switches |
| `06_API_INTEGRATION.md` | Polymarket API patterns |
| `07_PREDICTION_ENGINE.md` | ML pipeline design |
| `08_DEPLOYMENT.md` | Infrastructure & scaling |

## Pre-commit Hooks

Install before your first commit:

```bash
poetry run pre-commit install
```

This runs: trailing-whitespace fix, ruff lint & format, mypy type check,
bandit security scan.

## Questions?

- **System Architect**: agent-architect
- **Backend Engineering**: agent-engineer
- **Research**: agent-researcher
- **Team Lead**: agent-lead
