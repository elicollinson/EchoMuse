"""Unit tests for on-demand Solenoid duplex mode (em_solenoid_duplex)."""

import asyncio
from collections import deque
import json
import struct
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import aiohttp
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import em_solenoid_duplex
import em_state


class _FakeDevice:
    def __init__(
        self,
        device_id: str,
        *,
        private_listening: bool = False,
        noise_floor: float = 0.0,
        muted: bool = False,
        wake_word_enabled: bool = True,
        barge_in_enabled: bool = True,
    ):
        self.device_id = device_id
        self.private_listening = private_listening
        self.noise_floor = noise_floor
        self.muted = muted
        self.wake_word_enabled = wake_word_enabled
        self.barge_in_enabled = barge_in_enabled
        self.voice_lock = asyncio.Lock()
        self.oww_paused = asyncio.Event()
        self.voice_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=32)
        self.mic_gated = False
        self.speaker_busy = 0
        self.playbacks: list[SimpleNamespace] = []
        self._playback_waiters: deque[asyncio.Event] = deque()
        self.events: list[str] = []

    def begin_playback(self):
        ended = asyncio.Event()
        self._playback_waiters.append(ended)
        pb = SimpleNamespace(ended=ended, started=asyncio.Event())
        self.playbacks.append(pb)
        self.events.append("begin_playback")
        return pb

    def end_playback(self, pb):
        try:
            self._playback_waiters.remove(pb.ended)
        except ValueError:
            pass
        self.events.append("end_playback")

    def signal_playback_done(self):
        if self._playback_waiters:
            self._playback_waiters.popleft().set()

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
    assert "playback_feedback=1" in url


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
    sat._device_has = lambda cap: False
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
        em_solenoid_duplex.set_on_session_end(em_esphome.push_solenoid_switch_state)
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


class _FakeWs:
    """Scriptable aiohttp WebSocket mock for duplex loop tests."""

    def __init__(self, incoming: asyncio.Queue, ready: bool = True):
        if ready:
            # As Solenoid does once its model is up; mic audio waits for it.
            incoming.put_nowait(
                SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps({"type": "ready"}))
            )
        self._incoming = incoming
        self.sent_bytes: list[bytes] = []
        self.sent_str: list[str] = []
        self.got_bytes = asyncio.Event()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        msg = await self._incoming.get()
        if msg is None:
            raise StopAsyncIteration
        return msg

    async def send_bytes(self, data: bytes):
        self.sent_bytes.append(data)
        self.got_bytes.set()

    async def send_str(self, data: str):
        self.sent_str.append(data)


class _FakeHttpSession:
    def __init__(self, ws: _FakeWs):
        self._ws = ws

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def ws_connect(self, *args, **kwargs):
        return self._ws


class _FakeBargeScorer:
    def __init__(self, fire_on_calls: set[int] | None = None):
        self._fire_on_calls = fire_on_calls or set()
        self.feed_calls = 0
        self.reset_calls = 0

    async def reset(self):
        self.reset_calls += 1

    async def feed(self, frame: bytes) -> bool:
        self.feed_calls += 1
        return self.feed_calls in self._fire_on_calls


def test_playback_silence_gates_mic_and_ungates_after_drain():
    async def _run():
        dev = _FakeDevice("dev-gate")
        stop_ev = asyncio.Event()
        incoming: asyncio.Queue = asyncio.Queue()
        ws = _FakeWs(incoming)
        scorer = _FakeBargeScorer()

        loud_frame = struct.pack("<1280h", *([2000] * 1280))
        silence_frame = bytes(len(loud_frame))
        spk_chunk = struct.pack("<2048h", *([1500] * 2048))

        loop_task = asyncio.create_task(
            em_solenoid_duplex._run_duplex_loop(
                dev,
                ws_url="wss://solenoid.example/api/voice/satellite",
                token="secret",
                idle_timeout_s=30.0,
                max_session_s=60.0,
                stop_ev=stop_ev,
                session_factory=lambda: _FakeHttpSession(ws),
                barge_scorer=scorer,
                playback_tail_guard_s=0.01,
                turn_complete_grace_s=0.02,
            )
        )

        # 1. Start Solenoid playback -> mic should be silence-gated
        await incoming.put(SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=spk_chunk))
        await asyncio.sleep(0.02)
        assert len(dev.playbacks) == 1

        ws.got_bytes.clear()
        await dev.voice_queue.put(loud_frame)
        await asyncio.wait_for(ws.got_bytes.wait(), timeout=1.0)
        assert ws.sent_bytes[-1] == silence_frame
        assert scorer.feed_calls == 1

        # 2. audio_turn_complete arrives, but Echo hasn't finished draining yet -> still gated
        await incoming.put(
            SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps({"type": "audio_turn_complete"}))
        )
        await asyncio.sleep(0.02)
        ws.got_bytes.clear()
        await dev.voice_queue.put(loud_frame)
        await asyncio.wait_for(ws.got_bytes.wait(), timeout=1.0)
        assert ws.sent_bytes[-1] == silence_frame

        # 3. Echo reports playback ended -> after tail guard, mic un-mutes and forwards live audio
        dev.playbacks[0].ended.set()
        await asyncio.sleep(0.05)
        assert "end_playback" in dev.events

        ws.got_bytes.clear()
        await dev.voice_queue.put(loud_frame)
        await asyncio.wait_for(ws.got_bytes.wait(), timeout=1.0)
        assert ws.sent_bytes[-1] == loud_frame

        stop_ev.set()
        await incoming.put(None)
        await asyncio.wait_for(loop_task, timeout=2.0)

    asyncio.run(_run())


def test_wake_word_barge_in_flushes_speaker_drops_stale_audio_and_unmutes():
    async def _run():
        dev = _FakeDevice("dev-barge")
        stop_ev = asyncio.Event()
        incoming: asyncio.Queue = asyncio.Queue()
        ws = _FakeWs(incoming)
        scorer = _FakeBargeScorer(fire_on_calls={1})

        loud_frame = struct.pack("<1280h", *([2500] * 1280))
        spk_chunk = struct.pack("<2048h", *([1500] * 2048))

        loop_task = asyncio.create_task(
            em_solenoid_duplex._run_duplex_loop(
                dev,
                ws_url="wss://solenoid.example/api/voice/satellite",
                token="secret",
                idle_timeout_s=30.0,
                max_session_s=60.0,
                stop_ev=stop_ev,
                session_factory=lambda: _FakeHttpSession(ws),
                barge_scorer=scorer,
                playback_tail_guard_s=0.01,
            )
        )

        # 1. Solenoid starts speaking -> gated
        await incoming.put(SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=spk_chunk))
        await asyncio.sleep(0.02)
        assert len(dev.playbacks) == 1
        data_events_before = [e for e in dev.events if e.startswith("data:0x2:")]
        assert len(data_events_before) == 1

        # 2. User says wake word -> barge scorer fires on frame 1
        ws.got_bytes.clear()
        await dev.voice_queue.put(loud_frame)
        await asyncio.wait_for(ws.got_bytes.wait(), timeout=1.0)

        assert "ctrl:speaker_flush" in dev.events
        assert "data:0x3:1" in dev.events
        assert "end_playback" in dev.events
        assert ws.sent_bytes[-1] == loud_frame
        assert scorer.reset_calls >= 2

        # 3. Stale trailing binary chunk from the barged reply arrives before "interrupted" -> dropped
        await incoming.put(SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=spk_chunk))
        await asyncio.sleep(0.02)
        data_events_after = [e for e in dev.events if e.startswith("data:0x2:")]
        assert len(data_events_after) == 1  # stale chunk was NOT forwarded to speaker
        assert len(dev.playbacks) == 1  # did NOT start a new playback or re-gate mic

        # Live mic still flows unimpeded while stale reply finishes yielding
        ws.got_bytes.clear()
        await dev.voice_queue.put(loud_frame)
        await asyncio.wait_for(ws.got_bytes.wait(), timeout=1.0)
        assert ws.sent_bytes[-1] == loud_frame

        # 4. Server confirms interrupted -> subsequent reply plays normally again
        await incoming.put(SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps({"type": "interrupted"})))
        await incoming.put(SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=spk_chunk))
        await asyncio.sleep(0.02)
        assert len(dev.playbacks) == 2

        stop_ev.set()
        await incoming.put(None)
        await asyncio.wait_for(loop_task, timeout=2.0)

    asyncio.run(_run())


def test_barge_gated_by_wake_allowed_and_barge_in_enabled():
    async def _check(**dev_kwargs):
        dev = _FakeDevice("dev-policy", **dev_kwargs)
        stop_ev = asyncio.Event()
        incoming: asyncio.Queue = asyncio.Queue()
        ws = _FakeWs(incoming)
        scorer = _FakeBargeScorer(fire_on_calls={1})
        loud_frame = struct.pack("<1280h", *([2500] * 1280))
        silence_frame = bytes(len(loud_frame))
        spk_chunk = struct.pack("<2048h", *([1500] * 2048))

        loop_task = asyncio.create_task(
            em_solenoid_duplex._run_duplex_loop(
                dev,
                ws_url="wss://solenoid.example/api/voice/satellite",
                token="secret",
                idle_timeout_s=30.0,
                max_session_s=60.0,
                stop_ev=stop_ev,
                session_factory=lambda: _FakeHttpSession(ws),
                barge_scorer=scorer,
                playback_tail_guard_s=0.01,
            )
        )
        await incoming.put(SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=spk_chunk))
        await asyncio.sleep(0.02)

        ws.got_bytes.clear()
        await dev.voice_queue.put(loud_frame)
        await asyncio.wait_for(ws.got_bytes.wait(), timeout=1.0)
        assert ws.sent_bytes[-1] == silence_frame
        assert "ctrl:speaker_flush" not in dev.events
        assert scorer.feed_calls == 0

        stop_ev.set()
        await incoming.put(None)
        await asyncio.wait_for(loop_task, timeout=2.0)

    asyncio.run(_check(wake_word_enabled=False))
    asyncio.run(_check(muted=True))
    asyncio.run(_check(barge_in_enabled=False))


def test_barge_forwards_preroll_ahead_of_detection_frame():
    async def _run():
        dev = _FakeDevice("dev-preroll")
        stop_ev = asyncio.Event()
        incoming: asyncio.Queue = asyncio.Queue()
        ws = _FakeWs(incoming)
        scorer = _FakeBargeScorer(fire_on_calls={2})

        frame_onset = struct.pack("<1280h", *([1111] * 1280))
        frame_detect = struct.pack("<1280h", *([2222] * 1280))
        silence_frame = bytes(len(frame_onset))
        spk_chunk = struct.pack("<2048h", *([1500] * 2048))

        loop_task = asyncio.create_task(
            em_solenoid_duplex._run_duplex_loop(
                dev,
                ws_url="wss://solenoid.example/api/voice/satellite",
                token="secret",
                idle_timeout_s=30.0,
                max_session_s=60.0,
                stop_ev=stop_ev,
                session_factory=lambda: _FakeHttpSession(ws),
                barge_scorer=scorer,
                playback_tail_guard_s=0.01,
            )
        )
        await incoming.put(SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=spk_chunk))
        await asyncio.sleep(0.02)

        # Frame 1: onset does not fire -> silence sent, frame retained in pre-roll
        ws.got_bytes.clear()
        await dev.voice_queue.put(frame_onset)
        await asyncio.wait_for(ws.got_bytes.wait(), timeout=1.0)
        assert ws.sent_bytes == [silence_frame]

        # Frame 2: detection fires -> flushes and sends [frame_onset, frame_detect]
        ws.sent_bytes.clear()
        ws.got_bytes.clear()
        await dev.voice_queue.put(frame_detect)
        await asyncio.sleep(0.03)
        assert ws.sent_bytes == [frame_onset, frame_detect]

        stop_ev.set()
        await incoming.put(None)
        await asyncio.wait_for(loop_task, timeout=2.0)

    asyncio.run(_run())


def test_back_to_back_playbacks_preserve_fifo_waiters():
    async def _run():
        dev = _FakeDevice("dev-fifo")
        stop_ev = asyncio.Event()
        incoming: asyncio.Queue = asyncio.Queue()
        ws = _FakeWs(incoming)
        scorer = _FakeBargeScorer()

        loud_frame = struct.pack("<1280h", *([2000] * 1280))
        silence_frame = bytes(len(loud_frame))
        spk_chunk = struct.pack("<2048h", *([1500] * 2048))

        loop_task = asyncio.create_task(
            em_solenoid_duplex._run_duplex_loop(
                dev,
                ws_url="wss://solenoid.example/api/voice/satellite",
                token="secret",
                idle_timeout_s=30.0,
                max_session_s=60.0,
                stop_ev=stop_ev,
                session_factory=lambda: _FakeHttpSession(ws),
                barge_scorer=scorer,
                playback_tail_guard_s=0.01,
                turn_complete_grace_s=0.005,
            )
        )

        # Reply A starts and reaches audio_turn_complete before Echo finishes draining A
        await incoming.put(SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=spk_chunk))
        await incoming.put(SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps({"type": "audio_turn_complete"})))
        await asyncio.sleep(0.02)

        # Reply B starts BEFORE Reply A's signal_playback_done() arrives
        await incoming.put(SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=spk_chunk))
        await incoming.put(SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps({"type": "audio_turn_complete"})))
        await asyncio.sleep(0.02)
        assert len(dev.playbacks) == 2

        # Echo reports Reply A done -> must resolve A's waiter ONLY, keeping mic gated for B
        dev.signal_playback_done()
        await asyncio.sleep(0.04)
        assert dev.playbacks[0].ended.is_set()
        assert not dev.playbacks[1].ended.is_set()

        ws.got_bytes.clear()
        await dev.voice_queue.put(loud_frame)
        await asyncio.wait_for(ws.got_bytes.wait(), timeout=1.0)
        assert ws.sent_bytes[-1] == silence_frame

        # Echo reports Reply B done -> now mic un-gates
        dev.signal_playback_done()
        await asyncio.sleep(0.04)
        assert dev.playbacks[1].ended.is_set()

        ws.got_bytes.clear()
        await dev.voice_queue.put(loud_frame)
        await asyncio.wait_for(ws.got_bytes.wait(), timeout=1.0)
        assert ws.sent_bytes[-1] == loud_frame

        stop_ev.set()
        await incoming.put(None)
        await asyncio.wait_for(loop_task, timeout=2.0)

    asyncio.run(_run())


def test_oww_barge_scorer_serializes_feed_and_reset():
    async def _run():
        import numpy as np
        import em_barge
        import em_oww_models
        import em_oww_warmup
        import em_wake_model

        dev = _FakeDevice("dev-lock")
        in_predict = asyncio.Event()
        release_predict = asyncio.Event()
        loop = asyncio.get_running_loop()

        class _SlowModel:
            def predict(self, samples):
                loop.call_soon_threadsafe(in_predict.set)
                # Block worker thread until test releases it
                fut = asyncio.run_coroutine_threadsafe(release_predict.wait(), loop)
                fut.result(timeout=2.0)
                return {"hey_rocky": 0.9}

            def reset(self):
                pass

        scorer = em_solenoid_duplex._OwwBargeScorer(
            dev, _SlowModel(), "hey_rocky", em_oww_warmup.WarmupGate(), em_barge, em_oww_models, np
        )
        frame = bytes(em_solenoid_duplex.em_wire.CHUNK_BYTES)

        with patch.object(em_wake_model, "reset_model", side_effect=lambda m: asyncio.sleep(0)):
            feed_task = asyncio.create_task(scorer.feed(frame))
            await asyncio.wait_for(in_predict.wait(), timeout=1.0)

            # Start reset() while feed() is blocked inside model.predict
            reset_task = asyncio.create_task(scorer.reset())
            await asyncio.sleep(0.02)
            assert not reset_task.done()

            release_predict.set()
            await asyncio.wait_for(feed_task, timeout=2.0)
            await asyncio.wait_for(reset_task, timeout=2.0)
            # Reset ran strictly after feed completed, so stale 0.9 score was cleared
            assert scorer._prev_score == 0.0

    asyncio.run(_run())


def test_cancellation_during_model_load_runs_cleanup():
    async def _run():
        dev = _FakeDevice("dev-cancel-load", barge_in_enabled=True)
        stop_ev = asyncio.Event()
        loading_started = asyncio.Event()

        async def _blocking_acquire(_dev):
            loading_started.set()
            await asyncio.Event().wait()

        with patch.object(em_solenoid_duplex, "_acquire_barge_scorer", side_effect=_blocking_acquire):
            task = asyncio.create_task(
                em_solenoid_duplex._run_duplex_loop(
                    dev,
                    ws_url="wss://solenoid.example/api/voice/satellite",
                    token="secret",
                    idle_timeout_s=5.0,
                    max_session_s=30.0,
                    stop_ev=stop_ev,
                )
            )
            await asyncio.wait_for(loading_started.wait(), timeout=1.0)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert not dev.oww_paused.is_set()
        # The mic stream is up before the model load: the person is already talking.
        assert dev.events == ["mic_stop", "ctrl:mic_start", "mic_stop", "mic_start(oww_paused=False)"]

    asyncio.run(_run())


def test_mic_audio_from_before_ready_is_held_and_sent_in_order():
    """
    Field, 2026-12-19: Solenoid's model was ready 1.25 s after the session was
    the person's, and what they said meanwhile was discarded.
    """
    async def _run():
        dev = _FakeDevice("dev-ready")
        stop_ev = asyncio.Event()
        incoming: asyncio.Queue = asyncio.Queue()
        ws = _FakeWs(incoming, ready=False)
        frames = [struct.pack("<1280h", *([1000 * n] * 1280)) for n in (1, 2, 3)]

        loop_task = _start_loop(dev, ws, _FakeBargeScorer(), stop_ev)
        await asyncio.sleep(0.01)  # past the session's own start, which empties the queue
        for frame in frames:
            await dev.voice_queue.put(frame)
        await asyncio.sleep(0.05)
        assert ws.sent_bytes == []

        await incoming.put(_text(type="ready"))
        await asyncio.sleep(0.05)
        assert ws.sent_bytes == frames

        stop_ev.set()
        await incoming.put(None)
        await asyncio.wait_for(loop_task, timeout=2.0)

    asyncio.run(_run())


def test_a_server_that_never_says_ready_still_gets_the_mic():
    async def _run():
        dev = _FakeDevice("dev-no-ready")
        stop_ev = asyncio.Event()
        incoming: asyncio.Queue = asyncio.Queue()
        ws = _FakeWs(incoming, ready=False)
        frame = struct.pack("<1280h", *([1000] * 1280))

        with patch.object(em_solenoid_duplex, "READY_WAIT_S", 0.05):
            loop_task = _start_loop(dev, ws, _FakeBargeScorer(), stop_ev)
            await asyncio.sleep(0.01)  # past the session's own start, which empties the queue
            assert await _mic_sends(dev, ws, frame) == frame

        stop_ev.set()
        await incoming.put(None)
        await asyncio.wait_for(loop_task, timeout=2.0)

    asyncio.run(_run())


# ── end of audio: handshake, failsafe, barge drop (2026-12-18) ──────────────

def _text(**ev):
    return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(ev))


def _start_loop(dev, ws, scorer, stop_ev, grace_s=0.05):
    return asyncio.create_task(
        em_solenoid_duplex._run_duplex_loop(
            dev,
            ws_url="wss://solenoid.example/api/voice/satellite",
            token="secret",
            idle_timeout_s=30.0,
            max_session_s=60.0,
            stop_ev=stop_ev,
            session_factory=lambda: _FakeHttpSession(ws),
            barge_scorer=scorer,
            playback_tail_guard_s=0.01,
            turn_complete_grace_s=grace_s,
        )
    )


async def _mic_sends(dev, ws, frame):
    """Put one live mic frame in and return what reached Solenoid for it."""
    ws.got_bytes.clear()
    await dev.voice_queue.put(frame)
    await asyncio.wait_for(ws.got_bytes.wait(), timeout=1.0)
    return ws.sent_bytes[-1]


def test_legacy_tail_patch_after_turn_complete_does_not_strand_the_mic():
    """
    AmphionLive sends a frame's events before that frame's audio, so a legacy
    Solenoid's audio_turn_complete is followed by the reply's last 160 ms
    patch. That patch reopened a speaker stream nothing ever closed, and the
    mic stayed silence-gated until the session cap (field, 2026-12-18).
    """
    async def _run():
        dev = _FakeDevice("dev-tail")
        stop_ev = asyncio.Event()
        incoming: asyncio.Queue = asyncio.Queue()
        ws = _FakeWs(incoming)
        loud_frame = struct.pack("<1280h", *([2000] * 1280))
        spk_chunk = struct.pack("<2048h", *([1500] * 2048))
        binary = SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=spk_chunk)

        loop_task = _start_loop(dev, ws, _FakeBargeScorer(), stop_ev)
        await incoming.put(binary)
        await incoming.put(_text(type="audio_turn_complete"))
        await incoming.put(binary)          # the tail patch
        await asyncio.sleep(0.02)
        for pb in dev.playbacks:            # the Echo plays out all it was sent
            pb.ended.set()
        await asyncio.sleep(0.3)

        assert await _mic_sends(dev, ws, loud_frame) == loud_frame
        assert dev.events.count("data:0x3:1") == dev.events.count("begin_data_stream") == 1

        stop_ev.set()
        await incoming.put(None)
        await asyncio.wait_for(loop_task, timeout=2.0)

    asyncio.run(_run())


def test_legacy_audio_after_turn_complete_stays_one_stream_closed_after_the_grace():
    """
    With Kokoro, a legacy Solenoid's audio_turn_complete was followed by five
    more patches of the same reply (0.67 s of speech, 2026-12-18). Closing on
    the event cut the sentence in two streams; the stream now closes once it
    has been quiet for the grace.
    """
    async def _run():
        dev = _FakeDevice("dev-burst")
        stop_ev = asyncio.Event()
        incoming: asyncio.Queue = asyncio.Queue()
        ws = _FakeWs(incoming)
        loud_frame = struct.pack("<1280h", *([2000] * 1280))
        silence_frame = bytes(len(loud_frame))
        binary = SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=struct.pack("<2048h", *([1500] * 2048)))

        def count(prefix):
            return sum(e.startswith(prefix) for e in dev.events)

        loop_task = _start_loop(dev, ws, _FakeBargeScorer(), stop_ev, grace_s=0.15)
        await incoming.put(_text(type="text", text="Hi."))
        await incoming.put(binary)
        await incoming.put(_text(type="audio_turn_complete"))
        for _ in range(5):
            await incoming.put(binary)
        await asyncio.sleep(0.05)

        # All six patches in the one stream, still open inside the grace
        assert (count("begin_data_stream"), count("data:0x2:"), count("data:0x3:")) == (1, 6, 0)

        await asyncio.sleep(0.25)
        assert (count("begin_data_stream"), count("data:0x2:"), count("data:0x3:")) == (1, 6, 1)
        assert len(dev.playbacks) == 1

        # Closed, but the Echo has not played it out: still gated
        assert await _mic_sends(dev, ws, loud_frame) == silence_frame
        dev.playbacks[0].ended.set()
        await asyncio.sleep(0.05)
        assert await _mic_sends(dev, ws, loud_frame) == loud_frame

        stop_ev.set()
        await incoming.put(None)
        await asyncio.wait_for(loop_task, timeout=2.0)

    asyncio.run(_run())


def test_failsafe_closes_a_stream_that_no_marker_ends():
    async def _run():
        dev = _FakeDevice("dev-failsafe")
        stop_ev = asyncio.Event()
        incoming: asyncio.Queue = asyncio.Queue()
        ws = _FakeWs(incoming)
        loud_frame = struct.pack("<1280h", *([2000] * 1280))
        binary = SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=struct.pack("<2048h", *([1500] * 2048)))

        with patch.object(em_solenoid_duplex, "DEFAULT_STREAM_IDLE_S", 0.2):
            # The grace is far longer here: only the failsafe can close this.
            loop_task = _start_loop(dev, ws, _FakeBargeScorer(), stop_ev, grace_s=5.0)
            await incoming.put(_text(type="reply_started"))
            await incoming.put(binary)
            await asyncio.sleep(0.08)
            assert "data:0x3:1" not in dev.events       # inside stream_idle_s: left open
            dev.playbacks[0].ended.set()
            await asyncio.sleep(0.4)
            assert dev.events.count("data:0x3:1") == 1
            assert await _mic_sends(dev, ws, loud_frame) == loud_frame

            stop_ev.set()
            await incoming.put(None)
            await asyncio.wait_for(loop_task, timeout=2.0)

    asyncio.run(_run())


def test_sends_to_the_echo_are_paced_and_a_flush_ends_the_wait():
    """
    The Echo's channel holds ~5.5 s; AmphionLive ran 4.75 s ahead of playback
    on a 34 s reply (2026-12-18). The bridge holds the lead itself (em_pacing).
    """
    async def _run():
        dev = _FakeDevice("dev-pace")
        ws = _FakeWs(asyncio.Queue())
        period_s = em_solenoid_duplex.em_wire.SPEAKER_PERIOD_SECONDS
        lead_s = 0.1
        spk = em_solenoid_duplex._Speaker(
            dev, ws, None, tail_guard_s=0.0, stream_idle_s=0.02, grace_s=0.02, lead_s=lead_s,
        )
        stop_ev = asyncio.Event()
        watch = asyncio.create_task(spk.watch_idle(stop_ev))

        def sent():
            return sum(e.startswith("data:0x2:") for e in dev.events)

        # Two seconds of audio in one go: about fifty periods
        total = int(2.0 / period_s)
        t0 = time.monotonic()
        patch_task = asyncio.create_task(spk.audio(bytes(total * em_solenoid_duplex.em_wire.SPEAKER_BYTES)))
        await asyncio.sleep(0.3)
        elapsed = time.monotonic() - t0

        # Held at the lead: what went out is realtime plus the lead, not all of it
        assert not patch_task.done()
        assert lead_s <= sent() * period_s <= elapsed + lead_s + 3 * period_s
        assert sent() < total
        # Audio waiting to go out is not silence: the idle watch (0.02 s, under one
        # period's wait) left the stream open
        assert spk.stream_open and "data:0x3:1" not in dev.events

        # A flush lands inside the wait and takes the rest of the patch with it
        before = sent()
        await spk.flush("barge", send_flush_ctrl=True, drop_rest=True)
        await asyncio.wait_for(patch_task, timeout=0.2)
        await asyncio.sleep(0.1)
        assert sent() == before
        assert not spk.stream_open and not spk.pending and not spk.gated

        stop_ev.set()
        await asyncio.wait_for(watch, timeout=1.0)

    asyncio.run(_run())


def test_audio_end_closes_the_stream_and_reports_drained_once_the_echo_finished():
    async def _run():
        dev = _FakeDevice("dev-handshake")
        stop_ev = asyncio.Event()
        incoming: asyncio.Queue = asyncio.Queue()
        ws = _FakeWs(incoming)
        loud_frame = struct.pack("<1280h", *([2000] * 1280))
        silence_frame = bytes(len(loud_frame))
        spk_chunk = struct.pack("<2048h", *([1500] * 2048))

        def drained():
            return [json.loads(s) for s in ws.sent_str if "playback_drained" in s]

        loop_task = _start_loop(dev, ws, _FakeBargeScorer(), stop_ev)
        await incoming.put(_text(type="ready", playbackFeedback=True))
        await incoming.put(SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=spk_chunk))
        await incoming.put(_text(type="audio_end", id="7"))
        await asyncio.sleep(0.02)

        # Stream closed at once; nothing reported while the Echo still plays
        assert dev.events.count("data:0x3:1") == 1
        assert drained() == []
        assert await _mic_sends(dev, ws, loud_frame) == silence_frame

        dev.playbacks[0].ended.set()
        await asyncio.sleep(0.05)
        assert drained() == [{"type": "playback_drained", "id": "7"}]
        assert await _mic_sends(dev, ws, loud_frame) == loud_frame

        # With the handshake, audio_turn_complete arrives after drained: a no-op
        before = list(dev.events)
        await incoming.put(_text(type="audio_turn_complete"))
        await asyncio.sleep(0.02)
        assert dev.events == before
        assert len(drained()) == 1
        assert await _mic_sends(dev, ws, loud_frame) == loud_frame

        stop_ev.set()
        await incoming.put(None)
        await asyncio.wait_for(loop_task, timeout=2.0)

    asyncio.run(_run())


def test_barge_drop_ends_at_reply_started_and_is_not_set_without_an_open_stream():
    async def _run():
        dev = _FakeDevice("dev-drop")
        stop_ev = asyncio.Event()
        incoming: asyncio.Queue = asyncio.Queue()
        ws = _FakeWs(incoming)
        scorer = _FakeBargeScorer(fire_on_calls={1, 2})
        loud_frame = struct.pack("<1280h", *([2500] * 1280))
        spk_chunk = struct.pack("<2048h", *([1500] * 2048))
        binary = SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=spk_chunk)

        loop_task = _start_loop(dev, ws, scorer, stop_ev)

        # Barge while a stream is open: the rest of that reply is dropped...
        await incoming.put(binary)
        await asyncio.sleep(0.02)
        assert await _mic_sends(dev, ws, loud_frame) == loud_frame
        await incoming.put(binary)
        await asyncio.sleep(0.02)
        assert len(dev.playbacks) == 1

        # ...until a new reply starts: its audio is the answer, and is played
        await incoming.put(_text(type="reply_started"))
        await incoming.put(binary)
        await asyncio.sleep(0.02)
        assert len(dev.playbacks) == 2

        # Barge after audio_end, while the Echo drains: no stream is open, so
        # nothing is marked for dropping and the next audio plays. The flushed
        # reply is reported drained, since nothing of it will play now.
        await incoming.put(_text(type="audio_end", id="9"))
        await asyncio.sleep(0.02)
        flushes = dev.events.count("ctrl:speaker_flush")
        assert await _mic_sends(dev, ws, loud_frame) == loud_frame
        assert dev.events.count("ctrl:speaker_flush") == flushes + 1
        assert {"type": "playback_drained", "id": "9"} in [json.loads(s) for s in ws.sent_str]
        await incoming.put(binary)
        await asyncio.sleep(0.02)
        assert len(dev.playbacks) == 3

        stop_ev.set()
        await incoming.put(None)
        await asyncio.wait_for(loop_task, timeout=2.0)

    asyncio.run(_run())


def test_stream_idle_option_defaults_and_is_floored():
    with patch.dict("os.environ", {}, clear=False) as env:
        env.pop("SOLENOID_STREAM_IDLE_S", None)
        assert em_solenoid_duplex._configured_stream_idle() == 2.0
        env["SOLENOID_STREAM_IDLE_S"] = "0.1"
        assert em_solenoid_duplex._configured_stream_idle() == 0.5
        env["SOLENOID_STREAM_IDLE_S"] = "nonsense"
        assert em_solenoid_duplex._configured_stream_idle() == 2.0
