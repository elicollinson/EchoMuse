"""Unit tests for on-demand Solenoid duplex mode (em_solenoid_duplex)."""

import struct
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


def test_pcm16_rms_distinguishes_silence_from_speech():
    silence = bytes(2560)
    assert em_solenoid_duplex.pcm16_rms(silence) == 0.0

    # Constant +1000 amplitude (~0.0305 normalized RMS, well above 0.004 threshold)
    loud = struct.pack("<1280h", *([1000] * 1280))
    rms = em_solenoid_duplex.pcm16_rms(loud)
    assert rms > em_solenoid_duplex.MIC_SPEECH_RMS_THRESHOLD
