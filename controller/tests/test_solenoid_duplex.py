"""Unit tests for on-demand Solenoid duplex mode (em_solenoid_duplex)."""

import asyncio
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import em_solenoid_duplex
import em_state


class _FakeDevice:
    def __init__(self, device_id: str, *, private_listening: bool = False, noise_floor: float = 0.0):
        self.device_id = device_id
        self.private_listening = private_listening
        self.noise_floor = noise_floor
        self.voice_lock = asyncio.Lock()
        self.oww_paused = asyncio.Event()
        self.voice_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=32)
        self.mic_gated = False
        self.events: list[str] = []

    async def mic_stop(self):
        self.events.append("mic_stop")

    async def mic_start(self):
        self.events.append(f"mic_start(oww_paused={self.oww_paused.is_set()})")

    async def send_control(self, msg: dict):
        self.events.append(f"ctrl:{msg.get('type')}")

    def begin_data_stream(self):
        self.events.append("begin_data_stream")

    async def send_data(self, data: bytes):
        self.events.append(f"data:{data[0]:#x}:{len(data)}")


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


def test_pcm16_rms_and_adaptive_noise_floor_threshold():
    silence = bytes(2560)
    assert em_solenoid_duplex.pcm16_rms(silence) == 0.0

    # +1000 amplitude (~0.0305 RMS) clears default floor (0.015)
    loud = struct.pack("<1280h", *([1000] * 1280))
    dev_quiet = _FakeDevice("d1", noise_floor=0.002)
    assert em_solenoid_duplex.mic_activity_threshold(dev_quiet) == em_solenoid_duplex.MIC_SPEECH_RMS_MIN
    assert em_solenoid_duplex.pcm16_rms(loud) > em_solenoid_duplex.mic_activity_threshold(dev_quiet)

    # Noisy room (noise_floor=0.02 -> threshold 0.06) filters out fan/TV at 0.03
    dev_noisy = _FakeDevice("d2", noise_floor=0.02)
    assert em_solenoid_duplex.mic_activity_threshold(dev_noisy) == pytest.approx(0.06)
    assert em_solenoid_duplex.pcm16_rms(loud) < em_solenoid_duplex.mic_activity_threshold(dev_noisy)


def test_resolve_device_last_uses_last_voice_device_id_not_heartbeat():
    dev_a = _FakeDevice("dev-a")
    dev_b = _FakeDevice("dev-b")
    with patch.dict(em_state.devices, {"dev-a": dev_a, "dev-b": dev_b}, clear=True), \
         patch.object(em_state, "last_voice_device_id", "dev-a"), \
         patch.object(em_solenoid_duplex.db, "get_device", side_effect=lambda did: {"device_id": did, "label": f"room-{did}"}):
        dev, label = em_solenoid_duplex.resolve_device("last")
        assert dev is dev_a
        assert label == "room-dev-a"

    with patch.dict(em_state.devices, {"dev-a": dev_a}, clear=True), \
         patch.object(em_state, "last_voice_device_id", None):
        dev, label = em_solenoid_duplex.resolve_device("last")
        assert dev is None
        assert label == ""


def test_start_session_rejects_private_listening_and_disabled_aec():
    dev_priv = _FakeDevice("dev-priv", private_listening=True)
    with pytest.raises(em_solenoid_duplex.PrivateListeningError):
        asyncio.run(
            em_solenoid_duplex.start_session(
                dev_priv,
                satellite_url="wss://solenoid.example/api/voice/satellite",
            )
        )

    dev_no_aec = _FakeDevice("dev-no-aec", private_listening=False)
    with patch.object(
        em_solenoid_duplex.db,
        "get_effective_device_config",
        return_value={"aecEnabled": False},
    ):
        with pytest.raises(em_solenoid_duplex.AecDisabledError):
            asyncio.run(
                em_solenoid_duplex.start_session(
                    dev_no_aec,
                    satellite_url="wss://solenoid.example/api/voice/satellite",
                )
            )


def test_watchdog_pauses_idle_while_working_and_enforces_hard_cap():
    async def _run():
        # 1. Idle timeout fires when server is NOT working
        stop_idle = asyncio.Event()
        t0 = time.monotonic() - 10.0
        reason = await em_solenoid_duplex._run_watchdog(
            device_id="d1",
            started_at=t0,
            get_last_activity=lambda: t0,
            is_server_working=lambda: False,
            idle_timeout_s=1.0,
            max_session_s=60.0,
            stop_ev=stop_idle,
            tick_s=0.01,
        )
        assert reason == "idle"
        assert stop_idle.is_set()

        # 2. While server_working is True, idle does NOT fire — hard cap still fires
        stop_cap = asyncio.Event()
        t_cap = time.monotonic() - 10.0
        reason_cap = await em_solenoid_duplex._run_watchdog(
            device_id="d1",
            started_at=t_cap,
            get_last_activity=lambda: t_cap,
            is_server_working=lambda: True,
            idle_timeout_s=1.0,
            max_session_s=5.0,
            stop_ev=stop_cap,
            tick_s=0.01,
        )
        assert reason_cap == "max_session"
        assert stop_cap.is_set()

    asyncio.run(_run())


def test_duplex_loop_teardown_order_on_connection_failure():
    async def _run():
        dev = _FakeDevice("dev-teardown")
        stop_ev = asyncio.Event()

        class _FailingSession:
            async def __aenter__(self):
                raise RuntimeError("ws connect failed")

            async def __aexit__(self, *args):
                return False

        await em_solenoid_duplex._run_duplex_loop(
            dev,
            ws_url="wss://solenoid.example/api/voice/satellite",
            token="secret",
            idle_timeout_s=5.0,
            max_session_s=30.0,
            stop_ev=stop_ev,
            session_factory=_FailingSession,
        )

        # Startup: mic_stop -> ungated ctrl:mic_start
        # Teardown: mic_stop -> oww_paused cleared -> mic_start
        assert dev.events == [
            "mic_stop",
            "ctrl:mic_start",
            "mic_stop",
            "mic_start(oww_paused=False)",
        ]
        assert not dev.oww_paused.is_set()

    asyncio.run(_run())
