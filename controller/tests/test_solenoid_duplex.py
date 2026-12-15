"""Unit tests for on-demand Solenoid duplex mode (em_solenoid_duplex)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import em_solenoid_duplex


def test_build_satellite_url_appends_room_and_binary_mode():
    url = em_solenoid_duplex.build_satellite_url(
        "wss://solenoid.tailde1d78.ts.net/api/voice/satellite",
        room="Office",
    )
    assert "audio=binary" in url
    assert "room=Office" in url


def test_build_satellite_url_preserves_existing_query_params():
    url = em_solenoid_duplex.build_satellite_url(
        "wss://solenoid.tailde1d78.ts.net/api/voice/satellite?conversationId=abc",
        room="Kitchen",
    )
    assert "conversationId=abc" in url
    assert "audio=binary" in url
    assert "room=Kitchen" in url
