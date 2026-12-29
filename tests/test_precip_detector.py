"""Precipitation bucket evaluation without live market calls."""

from __future__ import annotations

from datetime import datetime, timezone

from config import Config
from markets.discovery import DiscoveredPrecipBucket, DiscoveredPrecipMarket
from markets.parser import PrecipBucketInfo, PrecipMarketInfo
from signals.precip_detector import PrecipDetector, _days_confidence, _month_name_to_num
from weather.precipitation import MonthlyPrecipAccumulator


class _Feed:
    def __init__(self, acc: MonthlyPrecipAccumulator | None) -> None:
        self._acc = acc

    def get_monthly_precip(self, icao: str) -> MonthlyPrecipAccumulator | None:
        return self._acc


def _market(bucket: PrecipBucketInfo, token_id: str = "tok_p") -> DiscoveredPrecipMarket:
    return DiscoveredPrecipMarket(
        event_id="evt_p",
        info=PrecipMarketInfo(city="Seattle", month="February", year=2026, raw_title="x"),
        icao="KSEA",
        timezone="America/Los_Angeles",
        buckets=[
            DiscoveredPrecipBucket(
                token_id=token_id,
                condition_id="cond_p",
                bucket=bucket,
                outcome="Yes",
            )
        ],
    )


def test_month_name_and_days_confidence_helpers():
    assert _month_name_to_num("February") == 2
    assert _month_name_to_num("nope") is None
    assert _days_confidence(0, 2.5) > _days_confidence(8, 0.05)


def test_lt_bucket_emits_no_once_total_exceeds_limit():
    acc = MonthlyPrecipAccumulator(station="KSEA", month="2026-02", total_inches=3.2)
    detector = PrecipDetector(Config(dry_run=True, min_confidence=Config().min_confidence), _Feed(acc))
    detector._config.min_confidence.value = 0.50
    market = _market(PrecipBucketInfo("lt", None, 2.0, "Less than 2 inches"))
    signals = detector.detect([market], {"tok_p": (0.40, 100.0)})
    assert len(signals) == 1
    assert signals[0].side == "NO"
    # Dedup: second pass should not re-emit.
    assert detector.detect([market], {"tok_p": (0.40, 100.0)}) == []


def test_detector_skips_when_month_or_feed_missing():
    detector = PrecipDetector(Config(dry_run=True), _Feed(None))
    market = _market(PrecipBucketInfo("gt", 6.0, None, "More than 6 inches"))
    assert detector.detect([market], {}) == []

    acc = MonthlyPrecipAccumulator(station="KSEA", month="2026-01", total_inches=1.0)
    detector = PrecipDetector(Config(dry_run=True), _Feed(acc))
    assert detector.detect([market], {"tok_p": (0.40, 50.0)}) == []


def test_price_above_max_is_skipped():
    acc = MonthlyPrecipAccumulator(station="KSEA", month="2026-02", total_inches=8.0)
    cfg = Config(dry_run=True)
    cfg.max_price.value = 0.50
    cfg.min_confidence.value = 0.50
    detector = PrecipDetector(cfg, _Feed(acc))
    market = _market(PrecipBucketInfo("gt", 6.0, None, "More than 6 inches"))
    assert detector.detect([market], {"tok_p": (0.80, 100.0)}) == []
