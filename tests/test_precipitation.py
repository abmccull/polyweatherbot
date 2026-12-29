"""METAR precipitation parsing and monthly accumulation."""

from __future__ import annotations

from datetime import datetime, timezone

from weather.precipitation import MonthlyPrecipAccumulator, parse_precip_remarks


def test_parse_precip_remarks_groups():
    reading = parse_precip_remarks("METAR KORD RMK P0013 60009 70045")
    assert reading is not None
    assert reading.inches_1h == 0.13
    assert reading.inches_6h == 0.09
    assert reading.inches_24h == 0.45


def test_parse_precip_remarks_none_when_absent():
    assert parse_precip_remarks("METAR KORD 121251Z 18008KT 10SM CLR 15/10") is None


def test_monthly_accumulator_tracks_24h_growth_and_reset():
    acc = MonthlyPrecipAccumulator(station="KORD", month="2026-02")
    t0 = datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 2, 1, 18, 0, tzinfo=timezone.utc)
    t2 = datetime(2026, 2, 2, 1, 0, tzinfo=timezone.utc)

    first = parse_precip_remarks("70020")
    grown = parse_precip_remarks("70050")
    reset = parse_precip_remarks("70010")
    assert first and grown and reset

    acc.update(first, t0)
    assert acc.total_inches == 0.20
    acc.update(grown, t1)
    assert acc.total_inches == 0.50
    acc.update(reset, t2)
    # Reset adds the new post-reset 24h value.
    assert acc.total_inches == 0.60


def test_monthly_accumulator_falls_back_to_hourly_p_group():
    acc = MonthlyPrecipAccumulator(station="KSEA", month="2026-02")
    reading = parse_precip_remarks("P0025")
    assert reading is not None
    acc.update(reading, datetime(2026, 2, 3, 8, 0, tzinfo=timezone.utc))
    assert acc.total_inches == 0.25
