"""Parameter optimizer restore and adjustment rules."""

from __future__ import annotations

from config import Config
from db.models import ParameterAdjustment
from learning.optimizer import ParameterOptimizer, restore_tunable_params
from learning.tracker import TradeStats


class _Tracker:
    def __init__(self, stats: TradeStats) -> None:
        self._stats = stats

    def get_stats(self, lookback_days: int | None = None) -> TradeStats:
        return self._stats


def _stats(**overrides) -> TradeStats:
    base = dict(
        total_trades=40,
        resolved_trades=40,
        wins=36,
        losses=4,
        win_rate=0.90,
        total_pnl=12.0,
        avg_roi=2.0,
    )
    base.update(overrides)
    return TradeStats(**base)


def test_restore_tunable_params_clamps_to_bounds(db_session):
    db_session.add(
        ParameterAdjustment(
            parameter_name="min_confidence",
            old_value=0.85,
            new_value=0.99,
            delta=0.14,
            reason="test",
            win_rate=0.9,
            sample_size=40,
        )
    )
    db_session.commit()

    cfg = Config(dry_run=True)
    restored = restore_tunable_params(cfg)
    assert restored
    assert cfg.min_confidence.value == cfg.min_confidence.max_val


def test_optimizer_skips_when_sample_too_small():
    cfg = Config(dry_run=True)
    optimizer = ParameterOptimizer(cfg, _Tracker(_stats(resolved_trades=3, total_trades=3)))
    assert optimizer.optimize() == []


def test_optimizer_lowers_confidence_when_winning(db_session):
    cfg = Config(dry_run=True)
    start = cfg.min_confidence.value
    optimizer = ParameterOptimizer(cfg, _Tracker(_stats(win_rate=0.92, avg_roi=2.0)))
    adjustments = optimizer.optimize()
    assert adjustments
    assert cfg.min_confidence.value < start
