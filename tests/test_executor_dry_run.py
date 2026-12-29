"""Executor stays offline in dry-run and never places a live order."""

from __future__ import annotations

from datetime import date

import pytest

from config import Config
from db.engine import get_session
from db.models import Trade
from signals.confidence import ConfidenceFactors
from signals.detector import TradeSignal
from trading.executor import TradeExecutor
from trading.portfolio import Portfolio


def _signal(**overrides):
    base = dict(
        event_id="evt1",
        condition_id="cond1",
        city="Chicago",
        market_date=date(2026, 2, 12),
        icao_station="KORD",
        bucket_value=30,
        bucket_type="geq",
        unit="F",
        token_id="tok_dry",
        market_type="temperature",
        best_ask=0.40,
        ask_depth=500.0,
        win_probability=0.92,
        confidence=ConfidenceFactors(
            base=0.55,
            precision_bonus=0.10,
            margin_bonus=0.0,
            wu_lag_bonus=0.0,
            peak_hours_bonus=0.10,
            recency_bonus=0.15,
            historical_blend=0.0,
            calibration_adjustment=0.0,
            total=0.90,
        ),
        metar_temp_c=1.0,
        metar_precision="tenths",
        wu_displayed_high=34,
        margin_from_boundary=1.2,
        local_hour_val=14,
    )
    base.update(overrides)
    return TradeSignal(**base)


@pytest.mark.asyncio
async def test_execute_dry_run_records_trade_without_placing_order(db_session, monkeypatch):
    cfg = Config(dry_run=True, initial_bankroll=1000.0, enable_ev_gate=False, kelly_mode=False)
    portfolio = Portfolio(cfg)
    executor = TradeExecutor(cfg, portfolio)

    def _should_not_place(*_args, **_kwargs):
        raise AssertionError("live order path must not run in dry-run")

    monkeypatch.setattr(executor, "_place_order", _should_not_place)

    trade = await executor.execute(_signal())
    assert trade is not None
    assert trade.order_status == "DRY_RUN"

    session = get_session()
    try:
        stored = session.query(Trade).filter(Trade.token_id == "tok_dry").one()
        assert stored.order_status == "DRY_RUN"
        assert stored.cost > 0
    finally:
        session.close()


@pytest.mark.asyncio
async def test_execute_returns_none_without_ask(db_session):
    cfg = Config(dry_run=True, initial_bankroll=1000.0)
    executor = TradeExecutor(cfg, Portfolio(cfg))
    assert await executor.execute(_signal(best_ask=None)) is None
