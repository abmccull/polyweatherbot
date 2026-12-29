"""Confidence scoring components."""

from __future__ import annotations

from signals.confidence import compute_confidence
from weather.temperature import BucketMatch, Precision


def test_strong_fresh_peak_signal_scores_high():
    factors = compute_confidence(
        bucket_match=BucketMatch(hit=True, confidence=0.55, margin=1.5),
        precision=Precision.TENTHS,
        wu_lag_confirmed=False,
        is_peak_hours=True,
        historical_accuracy=None,
        metar_age_minutes=5,
    )
    assert factors.precision_bonus == 0.10
    assert factors.peak_hours_bonus == 0.10
    assert factors.recency_bonus == 0.15
    assert factors.total == 0.90


def test_off_peak_stale_whole_degree_signal_is_penalized():
    factors = compute_confidence(
        bucket_match=BucketMatch(hit=True, confidence=0.30, margin=0.05),
        precision=Precision.WHOLE,
        wu_lag_confirmed=True,
        is_peak_hours=False,
        metar_age_minutes=40,
    )
    assert factors.peak_hours_bonus == -0.10
    assert factors.recency_bonus == 0.0
    assert factors.total < 0.30


def test_confidence_is_clamped_to_unit_interval():
    factors = compute_confidence(
        bucket_match=BucketMatch(hit=True, confidence=0.95, margin=3.0),
        precision=Precision.TENTHS,
        wu_lag_confirmed=False,
        is_peak_hours=True,
        historical_accuracy=1.0,
        calibration_adjustment=0.10,
        metar_age_minutes=1,
    )
    assert 0.0 <= factors.total <= 1.0
