"""METAR temperature parsing and bucket matching."""

from __future__ import annotations

from weather.temperature import (
    Precision,
    c_to_f,
    f_to_c,
    parse_metar_temp,
    parse_t_group,
    temp_hits_bucket,
)


def test_parse_t_group_positive_and_negative():
    warm = parse_t_group("METAR KORD 121251Z 00000KT T01560055")
    assert warm is not None
    assert warm.celsius == 15.6
    assert warm.precision == Precision.TENTHS

    cold = parse_t_group("METAR CYWG 121200Z T10121008")
    assert cold is not None
    assert cold.celsius == -1.2


def test_parse_metar_temp_falls_back_to_whole_degrees():
    temp = parse_metar_temp("METAR KORD 121251Z 18008KT 10SM FEW250 15/10 A2992")
    assert temp is not None
    assert temp.celsius == 15.0
    assert temp.precision == Precision.WHOLE

    freezing = parse_metar_temp("METAR PANC 121253Z M02/M05 A3012")
    assert freezing is not None
    assert freezing.celsius == -2.0


def test_temp_hits_bucket_geq_leq_exact_and_unknown():
    temp = parse_t_group("T02000000")
    assert temp is not None

    geq = temp_hits_bucket(temp, "geq", 20, unit="C")
    assert geq.hit is True
    assert geq.confidence > 0

    miss = temp_hits_bucket(temp, "geq", 25, unit="C")
    assert miss.hit is False
    assert miss.confidence == 0.0

    leq = temp_hits_bucket(temp, "leq", 20, unit="C")
    assert leq.hit is True

    exact = temp_hits_bucket(temp, "exact", 20, unit="C")
    assert exact.hit is True

    unknown = temp_hits_bucket(temp, "between", 20, unit="C")
    assert unknown.hit is False


def test_fahrenheit_bucket_uses_wu_display_rounding():
    temp = parse_t_group("T02000000")  # 20.0C = 68.0F
    assert temp is not None
    hit = temp_hits_bucket(temp, "exact", 68, unit="F")
    assert hit.hit is True


def test_celsius_fahrenheit_round_trip():
    assert round(f_to_c(c_to_f(12.5)), 6) == 12.5
