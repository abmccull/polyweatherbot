"""Offline METAR XML parsing."""

from __future__ import annotations

from weather.metar_feed import MetarFeed

SAMPLE_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<response>
  <data>
    <METAR>
      <station_id>KORD</station_id>
      <raw_text>METAR KORD 121251Z 18008KT 10SM FEW250 16/10 A2992 RMK T01560100 P0005</raw_text>
      <observation_time>2026-02-12T12:51:00Z</observation_time>
    </METAR>
    <METAR>
      <station_id>ZZZZ</station_id>
      <raw_text>METAR ZZZZ 121251Z 00000KT 10SM CLR 10/10 A3000</raw_text>
      <observation_time>2026-02-12T12:51:00Z</observation_time>
    </METAR>
  </data>
</response>
"""


def test_parse_xml_keeps_tracked_stations_only():
    feed = MetarFeed()
    observations = feed._parse_xml(SAMPLE_XML)  # noqa: SLF001
    assert len(observations) == 1
    obs = observations[0]
    assert obs.station == "KORD"
    assert obs.temp is not None
    assert obs.temp.celsius == 15.6
    assert obs.precip is not None
    assert obs.precip.inches_1h == 0.05


def test_parse_xml_rejects_malformed_payload():
    feed = MetarFeed()
    assert feed._parse_xml(b"<not-xml") == []  # noqa: SLF001
