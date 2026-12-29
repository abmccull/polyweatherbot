"""Station lookup and local-time helpers."""

from __future__ import annotations

from datetime import datetime, timezone

from utils.time_utils import is_peak_heating, local_midnight_utc, to_local, to_utc
from weather.station_map import all_icao_codes, lookup_city, lookup_ghcnd, lookup_icao


def test_lookup_city_by_name_and_alias():
    chicago = lookup_city("Chicago")
    assert chicago is not None
    assert chicago.icao == "KORD"
    assert lookup_city("nyc") is not None
    assert lookup_city("nyc").icao == "KLGA"
    assert lookup_city("not-a-city") is None


def test_lookup_icao_and_ghcnd():
    info = lookup_icao("kord")
    assert info is not None
    assert info.timezone == "America/Chicago"
    assert lookup_ghcnd("Chicago") == "USW00094846"
    assert "KORD" in all_icao_codes()
    assert lookup_icao("ZZZZ") is None


def test_timezone_round_trip_and_peak_heating(monkeypatch):
    utc = datetime(2026, 7, 15, 18, 0, tzinfo=timezone.utc)
    local = to_local(utc, "America/Chicago")
    assert local.hour == 13
    back = to_utc(local.replace(tzinfo=None), "America/Chicago")
    assert back.hour == 18

    monkeypatch.setattr("utils.time_utils.local_hour", lambda _tz: 14)
    assert is_peak_heating("America/Chicago") is True
    monkeypatch.setattr("utils.time_utils.local_hour", lambda _tz: 9)
    assert is_peak_heating("America/Chicago") is False


def test_local_midnight_utc_for_chicago():
    midnight = local_midnight_utc("America/Chicago", for_date=datetime(2026, 1, 15).date())
    local = to_local(midnight, "America/Chicago")
    assert local.hour == 0
    assert local.day == 15
