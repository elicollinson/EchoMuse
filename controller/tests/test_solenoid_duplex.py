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


def test_esphome_solenoid_switch_list_subscribe_and_commands():
    import em_esphome
    from esphome.vendor import api_pb2

    assert em_esphome.SOLENOID_SWITCH_KEY == 7

    # Build a minimal EchoMuseSatellite stub without opening a real TCP socket
    sat = object.__new__(em_esphome.EchoMuseSatellite)
    sat.device_id = "dev-office"
    sat.label = "Office"
    sat._log_name = "dev-office"
    sat.peer = "127.0.0.1"
    sat._owning_server = SimpleNamespace(
        device_id="dev-office",
        mic_muted=False,
        output_mute=SimpleNamespace(muted=False),
    )
    sat._button_event_capable = False
    sat._ambient_light_capable = False
    sat._temperature_capable = False
    sat._mic_capable = False
    sat._current_volume = 0.5
    sat._current_muted = False
    sat._media_state_msg = lambda: api_pb2.MediaPlayerStateResponse(key=em_esphome.MEDIA_PLAYER_KEY)
    sent_msgs: list = []
    sat._send_one = lambda m: sent_msgs.append(m)

    # 1. ListEntitiesRequest advertises Solenoid Conversation switch before Done
    listed = list(sat.handle_message(api_pb2.ListEntitiesRequest()))
    switches = [m for m in listed if isinstance(m, api_pb2.ListEntitiesSwitchResponse)]
    assert len(switches) == 1
    assert switches[0].object_id == "solenoid_conversation"
    assert switches[0].name == "Solenoid Conversation"
    assert switches[0].key == em_esphome.SOLENOID_SWITCH_KEY
    assert isinstance(listed[-1], api_pb2.ListEntitiesDoneResponse)

    # 2. SubscribeStatesRequest reports SwitchStateResponse
    with patch.object(em_solenoid_duplex, "is_active", return_value=False):
        states = list(sat.handle_message(api_pb2.SubscribeStatesRequest()))
    sw_states = [m for m in states if isinstance(m, api_pb2.SwitchStateResponse)]
    assert len(sw_states) == 1
    assert sw_states[0].key == em_esphome.SOLENOID_SWITCH_KEY
    assert sw_states[0].state is False

    # 3. SwitchCommandRequest ON/OFF and state push on start, refusal, and stop
    async def _run_commands():
        dev = _FakeDevice("dev-office")
        fake_server = SimpleNamespace(get_satellite=lambda: sat)
        active_flag = {"on": False}

        async def _fake_start(device, *, room=""):
            assert device is dev
            assert room == "Office"
            active_flag["on"] = True
            return True

        async def _fake_stop(device_id):
            assert device_id == "dev-office"
            active_flag["on"] = False
            return True

        with patch.dict(em_state.devices, {"dev-office": dev}, clear=True), \
             patch.object(em_esphome, "get_server", return_value=fake_server), \
             patch.object(em_solenoid_duplex, "start_session", side_effect=_fake_start), \
             patch.object(em_solenoid_duplex, "stop_session", side_effect=_fake_stop), \
             patch.object(em_solenoid_duplex, "is_active", side_effect=lambda _d: active_flag["on"]):
            list(sat.handle_message(api_pb2.SwitchCommandRequest(key=em_esphome.SOLENOID_SWITCH_KEY, state=True)))
            await asyncio.sleep(0.02)
            assert sent_msgs[-1].key == em_esphome.SOLENOID_SWITCH_KEY
            assert sent_msgs[-1].state is True

            list(sat.handle_message(api_pb2.SwitchCommandRequest(key=em_esphome.SOLENOID_SWITCH_KEY, state=False)))
            await asyncio.sleep(0.02)
            assert sent_msgs[-1].key == em_esphome.SOLENOID_SWITCH_KEY
            assert sent_msgs[-1].state is False

        # Refused start still pushes authoritative state=False
        async def _refuse_start(_device, *, room=""):
            raise em_solenoid_duplex.AecDisabledError("aec off")

        sent_msgs.clear()
        with patch.dict(em_state.devices, {"dev-office": dev}, clear=True), \
             patch.object(em_esphome, "get_server", return_value=fake_server), \
             patch.object(em_solenoid_duplex, "start_session", side_effect=_refuse_start), \
             patch.object(em_solenoid_duplex, "is_active", return_value=False):
            list(sat.handle_message(api_pb2.SwitchCommandRequest(key=em_esphome.SOLENOID_SWITCH_KEY, state=True)))
            await asyncio.sleep(0.02)
            assert len(sent_msgs) == 1
            assert sent_msgs[0].state is False

        # Session-end hook pushes state=False when HA is connected, and skips cleanly when disconnected
        sent_msgs.clear()
        with patch.object(em_esphome, "get_server", return_value=fake_server), \
             patch.object(em_solenoid_duplex, "is_active", return_value=False):
            em_solenoid_duplex._cleanup_refs("dev-office", object(), asyncio.Event())
            assert len(sent_msgs) == 1
            assert sent_msgs[0].key == em_esphome.SOLENOID_SWITCH_KEY
            assert sent_msgs[0].state is False

        sent_msgs.clear()
        with patch.object(em_esphome, "get_server", return_value=SimpleNamespace(get_satellite=lambda: None)):
            em_solenoid_duplex._cleanup_refs("dev-office", object(), asyncio.Event())
            assert sent_msgs == []

    asyncio.run(_run_commands())
