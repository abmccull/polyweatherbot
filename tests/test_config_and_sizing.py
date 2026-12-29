"""Config defaults, tunable bounds, and non-Kelly sizing."""

from __future__ import annotations

from config import Config, TunableParam
from trading.sizing import aggression_multiplier, compute_size, effective_max_bet


def test_dry_run_defaults_true_and_from_env(monkeypatch):
    cfg = Config()
    assert cfg.dry_run is True

    monkeypatch.setenv("DRY_RUN", "false")
    monkeypatch.setenv("STRATEGY_MODE", "copycat")
    monkeypatch.setenv("INITIAL_BANKROLL", "350")
    loaded = Config.from_env()
    assert loaded.dry_run is False
    assert loaded.strategy_mode == "copycat"
    assert loaded.initial_bankroll == 350.0


def test_invalid_strategy_mode_falls_back_to_weather(monkeypatch):
    monkeypatch.setenv("STRATEGY_MODE", "live-yolo")
    loaded = Config.from_env()
    assert loaded.strategy_mode == "weather"


def test_tunable_param_respects_bounds_and_consecutive_limit():
    param = TunableParam(value=0.85, min_val=0.70, max_val=0.95, max_consecutive=2)
    assert param.adjust(0.20) is True
    assert param.value == 0.95
    assert param.adjust(0.01) is False

    down = TunableParam(value=0.85, min_val=0.70, max_val=0.95, max_consecutive=2)
    assert down.adjust(-0.02) is True
    assert down.adjust(-0.02) is True
    assert down.adjust(-0.02) is False


def test_compute_size_respects_min_max_and_liquidity():
    cfg = Config(dry_run=True, initial_bankroll=1000.0, dynamic_max_bet_enabled=False)
    size = compute_size(cfg, portfolio_value=1000.0, confidence=0.90, ask_depth=20.0, price=0.40)
    assert size >= cfg.min_bet
    assert size <= cfg.max_bet
    # Liquidity cap is 80% of ask depth by default.
    assert size <= 20.0 * cfg.liquidity_cap + 0.01


def test_aggression_and_dynamic_max_bet():
    cfg = Config(
        dry_run=True,
        aggression_enabled=True,
        aggression_min_samples=10,
        aggression_target_win_rate=0.90,
        dynamic_max_bet_enabled=True,
        dynamic_max_bet_pct=0.08,
        dynamic_max_bet_floor=50,
        dynamic_max_bet_cap=200,
    )
    assert aggression_multiplier(cfg, win_rate=None, samples=0, portfolio_value=1000, peak_value=1000) == 1.0
    boosted = aggression_multiplier(cfg, win_rate=0.99, samples=80, portfolio_value=1000, peak_value=1000)
    assert boosted >= 1.0
    max_bet = effective_max_bet(cfg, portfolio_value=1000.0)
    assert 50 <= max_bet <= 200 * max(1.0, boosted)
