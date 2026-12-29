# Station Sniper (polyweatherbot)

Station Sniper is a research bot for Polymarket weather and copy-trading experiments. It watches public weather observations and market data, scores candidate trades, and records what it would have done. A FastAPI process exposes read-only monitoring data, and a Next.js dashboard renders that data.

**Default mode is dry-run.** `DRY_RUN` defaults to `true`, so the bot logs and stores simulated trades and does not place live orders. Keep it that way unless you are doing a separately reviewed live-trading change. This repository is for research, backtests, and monitoring.

The live order path still exists in the codebase. This README does not enable it.

## What you get

| Piece | Role |
| --- | --- |
| `main.py` | Async bot loop. Weather mode (`STRATEGY_MODE=weather`) or copycat mode (`STRATEGY_MODE=copycat`). |
| `api/server.py` | Read-only FastAPI monitor over the SQLite DB and `metrics.json`. |
| `dashboard/` | Next.js UI for the monitor API. It never places orders. |
| `backtest.py` | Offline replay of resolved trades already stored in SQLite. |
| `scripts/generate_backtest_db.py` | Builds a synthetic SQLite DB for backtests. |

Weather mode maps cities to ICAO stations, parses METAR temperatures and precipitation remarks, and evaluates temperature/precip buckets. Copycat mode tracks configured leader wallets and records copy intents. Both modes write to SQLite (`DB_PATH`, default `station_sniper.db`).

## Requirements

- Python 3.12
- Node.js 22 and npm
- Git

Optional, only if you later inspect Weather Underground pages: Chrome/Chromium plus Selenium. Selenium is **not** in `requirements.txt`; the settlement helper imports it only when that path is used.

## Setup

```bash
git clone https://github.com/abmccull/polyweatherbot.git
cd polyweatherbot

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt -r requirements-dev.txt

cp .env.example .env
```

Edit `.env` for local research:

1. Leave `DRY_RUN=true`.
2. Leave Polymarket private-key fields empty for tests, backtests, and the monitor. Dry-run can start without a key; live trading stays disabled.
3. Set a monitor token, for example `API_BEARER_TOKEN=local-dev-token`.
4. Keep `API_ALLOW_UNAUTHENTICATED=false` unless you are on a trusted local machine and intentionally want an open API.

Do not commit `.env`. It is gitignored.

Dashboard:

```bash
cd dashboard
npm ci
```

## Run the monitor (no trading loop)

The API and dashboard are enough to inspect an existing SQLite file. They do not place orders.

Terminal 1:

```bash
source .venv/bin/activate
export API_BEARER_TOKEN=local-dev-token
export DB_PATH=station_sniper.db
./scripts/run_copycat_api.sh
```

The script binds `127.0.0.1:8000` by default. Health is public:

```bash
curl -s http://127.0.0.1:8000/api/v1/health
curl -s -H "Authorization: Bearer local-dev-token" http://127.0.0.1:8000/api/v1/summary
```

Terminal 2:

```bash
cd dashboard
API_BASE_URL=http://127.0.0.1:8000 \
API_BEARER_TOKEN=local-dev-token \
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). The Next.js server keeps `API_BEARER_TOKEN` on the server; do not rename it to a `NEXT_PUBLIC_` variable.

## Run the bot in dry-run

This starts the research loop. It talks to public weather and market **read** APIs. With `DRY_RUN=true` it records simulated trades and does not submit orders.

```bash
source .venv/bin/activate
# confirm DRY_RUN=true in .env
python main.py --dry-run --strategy-mode weather --log-level INFO
```

Copycat dry-run:

```bash
python main.py --dry-run --strategy-mode copycat --log-level INFO
```

`--dry-run` forces dry-run for that process even if the environment differs. Stop with Ctrl+C.

Do not set `DRY_RUN=false` as part of setup, tests, or CI.

## Tests, lint, and types

From the repo root, with the virtualenv active:

```bash
ruff check .
mypy
pytest --cov --cov-report=term-missing --cov-fail-under=55
pip-audit -r requirements.txt
bandit -r . -x ./.venv,./dashboard,./tests -ll
```

Dashboard:

```bash
cd dashboard
npm run lint
npm run build
npm run typecheck
npm audit
```

GitHub Actions runs the same install, lint, typecheck, test, and audit steps on pushes to `main` and on pull requests (`.github/workflows/ci.yml`).

## Backtests

Backtests replay resolved rows already in SQLite. They do not send orders.

Synthetic DB:

```bash
source .venv/bin/activate
python scripts/generate_backtest_db.py --db /tmp/station_sniper_backtest.db --trades 500
python backtest.py --db /tmp/station_sniper_backtest.db --kelly-base 0.50 --kelly-max 0.80
```

Use a real research DB only if you already have one locally. Do not point backtests at production systems.

## Configuration notes

Most knobs live in `.env.example` and `config.py`. Useful ones:

- `DRY_RUN` — default `true`
- `STRATEGY_MODE` — `weather` or `copycat`
- `DB_PATH` — SQLite path
- `API_BEARER_TOKEN` — required by the monitor unless `API_ALLOW_UNAUTHENTICATED=true`
- `API_HOST` / `API_PORT` — API bind address; keep localhost unless a reverse proxy needs otherwise
- `SYNOPTIC_API_TOKEN` — optional weather source

Copycat deploy notes are in `COPYCAT_DEPLOY.md`. Dashboard-specific notes are in `dashboard/README.md`. The December 2026 health-pass findings are in `docs/AUDIT-2026-12.md`.

## Project layout

```
api/              FastAPI monitor
copycat/          Leader copy strategy
dashboard/        Next.js read-only UI
db/               SQLite models and engine
learning/         Calibration, sizing feedback, self-learning
markets/          Discovery, parsing, registry, CLOB reads
settlement/       Resolution helpers
signals/          Signal detection and watchdogs
trading/          Portfolio, sizing, executor, redemption
weather/          METAR, NWS, Synoptic, station map
tests/            Pytest suite
scripts/          API launcher and synthetic backtest DB
```

## Safety

- Tests and CI stay offline. They do not call live order endpoints.
- The monitor API fails closed when `API_BEARER_TOKEN` is empty.
- Secrets belong in `.env` or the host environment, never in git.
- This project can observe public markets. Treat any live-trading change as a separate, reviewed piece of work.
