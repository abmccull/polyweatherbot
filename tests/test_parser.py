"""Market title and bucket parsing."""

from __future__ import annotations

from datetime import date

from markets.parser import (
    parse_bucket_question,
    parse_event_title,
    parse_precip_bucket_question,
    parse_precip_event_title,
)


def test_parse_event_title_extracts_city_and_date():
    info = parse_event_title("Highest temperature in Seoul on February 10?")
    assert info is not None
    assert info.city == "Seoul"
    assert info.market_date == date(info.market_date.year, 2, 10)


def test_parse_event_title_rejects_unrelated_text():
    assert parse_event_title("Will it rain in Seoul tomorrow?") is None


def test_parse_bucket_question_temperature_variants():
    geq = parse_bucket_question(
        "Will the highest temperature in New York City be 44°F or higher on February 11?"
    )
    assert geq is not None
    assert geq.bucket_type == "geq"
    assert geq.bucket_value == 44
    assert geq.unit == "F"

    leq = parse_bucket_question("be 8C or below")
    assert leq is not None
    assert leq.bucket_type == "leq"
    assert leq.bucket_value == 8
    assert leq.unit == "C"

    exact = parse_bucket_question("be 9C")
    assert exact is not None
    assert exact.bucket_type == "exact"
    assert exact.bucket_value == 9

    high = parse_bucket_question("be 14C or higher")
    assert high is not None
    assert high.bucket_type == "geq"
    assert high.bucket_value == 14


def test_parse_bucket_question_negative_celsius():
    bucket = parse_bucket_question("be -3°C or below")
    assert bucket is not None
    assert bucket.bucket_value == -3
    assert bucket.bucket_type == "leq"


def test_parse_precip_event_and_buckets():
    info = parse_precip_event_title("Precipitation in Seattle in February 2026?")
    assert info is not None
    assert info.city == "Seattle"
    assert info.month == "February"
    assert info.year == 2026

    lt = parse_precip_bucket_question("Less than 2 inches")
    assert lt is not None
    assert lt.bucket_type == "lt"
    assert lt.high_inches == 2.0

    rng = parse_precip_bucket_question("2 to 3 inches")
    assert rng is not None
    assert rng.bucket_type == "range"
    assert rng.low_inches == 2.0
    assert rng.high_inches == 3.0

    gt = parse_precip_bucket_question("6 inches or more")
    assert gt is not None
    assert gt.bucket_type == "gt"
    assert gt.low_inches == 6.0
