"""
On-demand full-duplex bridge from a rooted EchoMuse Echo Dot to Solenoid
Assistant's `/api/voice/satellite` WebSocket (AmphionLive-1.0 + Inkling).

Normal wake-word turns stay on stock Home Assistant Assist so everyday smart-home
commands stay snappy and single-turn. Calling `start_session(device)`
(via the ESPHome `Solenoid Conversation` switch or POST /api/devices/{id}/solenoid/start)
flips that Echo Dot into a continuous multi-turn Solenoid conversation until:
  - AmphionLive invokes `end_conversation` (`{"type": "session_ended"}`),
  - the ESPHome switch is turned off or POST /api/devices/{id}/solenoid/stop is called,
  - the dedicated inactivity watchdog expires (`SOLENOID_IDLE_TIMEOUT_S`, default 90s;
    paused while Solenoid reports `interaction_status.working == True`), or
  - the hard max session cap expires (`SOLENOID_MAX_SESSION_S`, default 600s).

Acoustic echo protection (Option 1 — playback silence-gating + wake-word barge-in):
  SpeexDSP's linear AEC on the Echo Dot Gen 2 leaves nonlinear residual echo
  loud enough to trigger AmphionLive's 80 ms yield head. While the Echo speaker
  is actively playing Solenoid audio (until the device's `playback.ended` report
  plus a short room-reverb tail), this bridge sends 16 kHz silence to Solenoid
  instead of live mic frames, while running EchoMuse's openWakeWord barge scorer
  on the live mic so saying the wake word immediately flushes the speaker and
  un-mutes the mic. Between turns, no wake word is needed.

End of a reply's audio (field, 2026-12-18: the mic never re-opened after the first reply):
  AmphionLive sends a frame's events before that frame's audio, so "reply
  finished" is NOT "audio finished": the last 160 ms patch follows it. The
  bridge asks Solenoid for the explicit marker (`playback_feedback=1`):
    Solenoid -> bridge  {"type": "audio_end", "id": ...}  after the last patch
    bridge -> Solenoid  {"type": "playback_drained", "id": ...}  once the Echo
                        has finished playing (device report + reverb tail)
  A Solenoid without it sends only `audio_turn_complete`, which says the
  reply's text is finished, not its audio: the stream closes once it has then
  been quiet for TURN_COMPLETE_GRACE_S. A stream no audio has reached for
  SOLENOID_STREAM_IDLE_S is closed regardless, so no missing marker can leave
  the mic gated. Sends to the Echo are held em_wire.VOICE_LEAD_S ahead of
  realtime, as the stock voice path's are (em_pacing).

Start of a session (field, 2026-12-19: a request's opening words were mis-heard):
  The person talks as soon as the session is theirs, and Solenoid discards
  audio until its model is ready (1.25 s after the turn before it ended). The
  mic stream starts before anything slow and its frames wait in voice_queue
  for Solenoid's `ready`, then go out in order.

Wire formats match natively with zero resampling:
  - Upstream:   16 kHz S16_LE mono PCM (`em_wire.CHUNK_BYTES` = 2560 B / 80 ms)
  - Downstream: 48 kHz S16_LE mono PCM (`em_wire.SPEAKER_BYTES` = 4096 B periods)
"""

from __future__ import annotations

import array
import asyncio
from collections import deque
import contextlib
import json
import logging
import math
import os
import sys
import time
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import aiohttp

import em_db as db
import em_device
import em_pacing
import em_state
import em_tasks
import em_wakeword
import em_wire

log = logging.getLogger("echomuse.solenoid")

DEFAULT_IDLE_TIMEOUT_S = 90.0
DEFAULT_MAX_SESSION_S = 600.0
# A speaker stream with no audio for this long is closed without its end
# marker. Patches arrive every 160 ms mid-reply; 2 s rides out a slow frame.
DEFAULT_STREAM_IDLE_S = 2.0
# Minimum floor for normalized S16_LE mic RMS; scaled up against device.noise_floor
# so steady room noise (fans, AC, TV) does not keep the idle watchdog alive.
MIC_SPEECH_RMS_MIN = 0.015
MIC_NOISE_FLOOR_MULTIPLIER = 3.0
# Normalized S16_LE RMS floor for incoming 48 kHz speaker PCM so long spoken
# replies count as activity while silent audio patches do not.
SPEAKER_SPEECH_RMS_THRESHOLD = 0.005
# Short room-reverb tail after the device reports playback_stats ended before
# re-opening the live mic stream to Solenoid.
PLAYBACK_TAIL_GUARD_S = 0.25
# Without the end-of-audio handshake, `audio_turn_complete` only says the
# reply's text is finished: its audio can still be arriving (five patches,
# 0.67 s of speech, followed it on 2026-12-18). The stream closes once it has
# then been quiet this long. The longest pause measured inside a reply was 0.54 s.
TURN_COMPLETE_GRACE_S = 0.75
# Bounded ring of recent 80 ms live mic frames retained while silence-gated so
# wake-word barge-in forwards the onset audio ahead of the detection frame.
BARGE_PREROLL_FRAMES = 6
# How long mic frames wait for Solenoid's `ready` before they are sent without
# it. Its model took 0.45 s on 2026-12-19; voice_queue holds 20 s.
READY_WAIT_S = 10.0

# Active duplex tasks keyed by device_id so stop/status can inspect or cancel them.
_active_tasks: dict[str, asyncio.Task] = {}
_stop_events: dict[str, asyncio.Event] = {}
_on_session_end = None


def set_on_session_end(callback) -> None:
    """Register a callback `fn(device_id)` invoked whenever a duplex session ends."""
    global _on_session_end
    _on_session_end = callback


class AecDisabledError(RuntimeError):
    """Raised when starting full-duplex on a device with on-device AEC disabled."""


class PrivateListeningError(RuntimeError):
    """Raised when starting full-duplex on a device in private-listening mode."""


def _barge_permitted(device: em_device.Device) -> bool:
    """Whether wake-word barge-in is currently allowed for this device."""
    if not bool(getattr(device, "barge_in_enabled", False)):
        return False
    return em_wakeword.wake_allowed(
        mic_muted=bool(getattr(device, "muted", False)),
        enabled=bool(getattr(device, "wake_word_enabled", True)),
    )


class _OwwBargeScorer:
    """Thin wrapper around EchoMuse's cached OWW barge model + em_barge.decide."""

    def __init__(self, device: em_device.Device, model, pred_key: str, warmup, em_barge_mod, em_oww_models_mod, np_mod):
        self._device = device
        self._model = model
        self._pred_key = pred_key
        self._warmup = warmup
        self._em_barge = em_barge_mod
        self._em_oww_models = em_oww_models_mod
        self._np = np_mod
        self._prev_score = 0.0
        self._buf = bytearray()
        self._lock = asyncio.Lock()

    async def reset(self) -> None:
        async with self._lock:
            import em_wake_model
            await em_wake_model.reset_model(self._model)
            import em_oww_warmup
            self._warmup = em_oww_warmup.WarmupGate()
            self._prev_score = 0.0
            self._buf.clear()

    async def feed(self, frame: bytes) -> bool:
        """Score a 16 kHz S16_LE mono PCM frame; returns True if wake-word barge fired."""
        async with self._lock:
            if not _barge_permitted(self._device):
                return False
            loop = asyncio.get_event_loop()
            self._buf.extend(frame)
            while len(self._buf) >= em_wire.CHUNK_BYTES:
                chunk = bytes(self._buf[:em_wire.CHUNK_BYTES])
                del self._buf[:em_wire.CHUNK_BYTES]
                samples = self._np.frombuffer(chunk, dtype=self._np.int16)
                prediction = await loop.run_in_executor(None, self._model.predict, samples)
                score = self._em_oww_models.scalar_score(prediction.get(self._pred_key, 0.0))
                trusted = self._warmup.feed()
                fired, _note = self._em_barge.decide(
                    score=score,
                    prev_score=self._prev_score,
                    in_playback=True,
                    barge_threshold=getattr(self._device, "barge_threshold", 0.25),
                    wake_threshold=getattr(self._device, "oww_threshold", 0.5),
                )
                self._prev_score = score
                if fired and trusted and _barge_permitted(self._device):
                    return True
            return False


async def _acquire_barge_scorer(device: em_device.Device) -> _OwwBargeScorer | None:
    """Load EchoMuse's cached OWW barge model for wake-word interruption during playback."""
    try:
        import numpy as np
        import em_barge
        import em_oww_models
        import em_oww_warmup
        import em_wake_model

        name = getattr(device, "oww_model", None) or em_device.OWW_MODEL
        model = await em_wake_model.acquire_barge_model(device, name)
        pred_key = em_oww_models.prediction_key(name)
        await em_wake_model.reset_model(model)
        return _OwwBargeScorer(
            device, model, pred_key, em_oww_warmup.WarmupGate(), em_barge, em_oww_models, np
        )
    except Exception as exc:
        log.debug("[%s] OWW barge scorer unavailable for Solenoid duplex: %s", device.device_id, exc)
        return None


def _configured_url() -> str:
    return (os.environ.get("SOLENOID_SATELLITE_URL") or "").strip()


def _configured_token() -> str:
    return (os.environ.get("SOLENOID_SATELLITE_TOKEN") or "").strip()


def _configured_idle_timeout() -> float:
    raw = (os.environ.get("SOLENOID_IDLE_TIMEOUT_S") or "").strip()
    if not raw:
        return DEFAULT_IDLE_TIMEOUT_S
    try:
        return max(10.0, float(raw))
    except ValueError:
        return DEFAULT_IDLE_TIMEOUT_S


def _configured_max_session() -> float:
    raw = (os.environ.get("SOLENOID_MAX_SESSION_S") or "").strip()
    if not raw:
        return DEFAULT_MAX_SESSION_S
    try:
        return max(30.0, float(raw))
    except ValueError:
        return DEFAULT_MAX_SESSION_S


def _configured_stream_idle() -> float:
    raw = (os.environ.get("SOLENOID_STREAM_IDLE_S") or "").strip()
    if not raw:
        return DEFAULT_STREAM_IDLE_S
    try:
        return max(0.5, float(raw))
    except ValueError:
        return DEFAULT_STREAM_IDLE_S


def pcm16_rms(pcm: bytes) -> float:
    """Compute normalized RMS (0.0..1.0) of 16-bit little-endian mono PCM."""
    usable = (len(pcm) // 2) * 2
    if usable <= 0:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm[:usable])
    if sys.byteorder != "little":
        samples.byteswap()
    n = len(samples)
    if n == 0:
        return 0.0
    mean_sq = sum(s * s for s in samples) / n
    return math.sqrt(mean_sq) / 32768.0


def mic_activity_threshold(device: em_device.Device) -> float:
    """Adaptive mic RMS threshold anchored to the controller's tracked noise_floor."""
    noise_floor = float(getattr(device, "noise_floor", 0.0) or 0.0)
    return max(MIC_SPEECH_RMS_MIN, noise_floor * MIC_NOISE_FLOOR_MULTIPLIER)


def build_satellite_url(base_url: str, room: str | None = None) -> str:
    """Append `room`, `audio=binary` and the end-of-audio handshake request to the satellite WS URL."""
    parsed = urlparse(base_url)
    params = dict(parse_qsl(parsed.query))
    params["audio"] = "binary"
    params["playback_feedback"] = "1"
    if room:
        params["room"] = room
    return urlunparse(parsed._replace(query=urlencode(params)))


def resolve_device(selector: str) -> tuple[em_device.Device | None, str]:
    """
    Resolve a live EchoMuse Device by:
      - exact `device_id`,
      - case-insensitive DB label (e.g. "office", "kitchen"), or
      - `"last"` (the device that most recently ran a voice turn via `em_state.last_voice_device_id`,
        never heartbeat `last_seen`).
    Returns `(device, label)`.
    """
    sel = selector.strip()
    if not sel:
        return None, ""

    # 1. Exact device_id match
    live = em_state.devices.get(sel)
    if live is not None:
        row = db.get_device(sel) or {}
        return live, str(row.get("label") or sel)

    # 2. "last" -> device that most recently initiated a real voice turn
    if sel.lower() == "last":
        last_id = em_state.last_voice_device_id
        if not last_id:
            return None, ""
        live = em_state.devices.get(last_id)
        if live is None:
            return None, ""
        row = db.get_device(last_id) or {}
        return live, str(row.get("label") or last_id)

    # 3. Case-insensitive room label match
    needle = sel.lower()
    for row in db.get_all_devices():
        label = str(row.get("label") or "").strip()
        if label.lower() == needle:
            did = row["device_id"]
            return em_state.devices.get(did), label

    return None, ""


def is_active(device_id: str) -> bool:
    task = _active_tasks.get(device_id)
    return task is not None and not task.done()


def active_devices() -> list[str]:
    return [did for did, t in list(_active_tasks.items()) if not t.done()]


async def stop_session(device_id: str) -> bool:
    """Signal an active Solenoid duplex session on `device_id` to stop cleanly."""
    ev = _stop_events.get(device_id)
    task = _active_tasks.get(device_id)
    if ev is not None:
        ev.set()
    if task is None or task.done():
        return False
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
    except (asyncio.TimeoutError, asyncio.CancelledError):
        task.cancel()
        with contextlib.suppress(Exception):
            await task
    return True


async def start_session(
    device: em_device.Device,
    *,
    room: str = "",
    satellite_url: str | None = None,
    token: str | None = None,
    idle_timeout_s: float | None = None,
    max_session_s: float | None = None,
    allow_no_aec: bool = False,
) -> bool:
    """
    Launch an async Solenoid duplex session on `device`.
    Returns True if started, False if already active.
    Raises:
      - ValueError if SOLENOID_SATELLITE_URL is unset
      - PrivateListeningError if `device.private_listening` is True (ungated
        stream sends no audio outside a wake session in private listening mode)
      - AecDisabledError if on-device AEC is disabled and `allow_no_aec` is False
    """
    url = (satellite_url or _configured_url()).strip()
    if not url:
        raise ValueError("SOLENOID_SATELLITE_URL is not configured")

    if bool(getattr(device, "private_listening", False)):
        raise PrivateListeningError(
            f"Device {device.device_id} is in private-listening mode; full-duplex "
            "requires controller stream mode so continuous audio reaches Solenoid."
        )

    eff_cfg = db.get_effective_device_config(device.device_id) or {}
    aec_enabled = bool(eff_cfg.get("aecEnabled", True))
    if not aec_enabled:
        if not allow_no_aec:
            raise AecDisabledError(
                f"Device {device.device_id} has aecEnabled=False; enable AEC in EchoMuse "
                "before starting full-duplex mode to prevent self-interruption."
            )
        log.warning("[%s] Starting Solenoid duplex with aecEnabled=False (allow_no_aec=True)", device.device_id)

    if is_active(device.device_id):
        return False

    stop_ev = asyncio.Event()
    _stop_events[device.device_id] = stop_ev
    task = asyncio.create_task(
        _run_duplex_loop(
            device,
            ws_url=build_satellite_url(url, room or None),
            token=(token if token is not None else _configured_token()),
            idle_timeout_s=(idle_timeout_s if idle_timeout_s is not None else _configured_idle_timeout()),
            max_session_s=(max_session_s if max_session_s is not None else _configured_max_session()),
            stop_ev=stop_ev,
        ),
        name=f"solenoid-duplex-{device.device_id}",
    )
    _active_tasks[device.device_id] = task
    task.add_done_callback(lambda _t: _cleanup_refs(device.device_id, task, stop_ev))
    return True


def _cleanup_refs(device_id: str, task: asyncio.Task, stop_ev: asyncio.Event) -> None:
    if _active_tasks.get(device_id) is task:
        _active_tasks.pop(device_id, None)
    if _stop_events.get(device_id) is stop_ev:
        _stop_events.pop(device_id, None)
    cb = _on_session_end
    if cb is not None:
        with contextlib.suppress(Exception):
            cb(device_id)


def _drain_queue(q: asyncio.Queue) -> None:
    while not q.empty():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            break


async def _run_watchdog(
    *,
    device_id: str,
    started_at: float,
    get_last_activity,
    is_server_working,
    idle_timeout_s: float,
    max_session_s: float,
    stop_ev: asyncio.Event,
    tick_s: float = 1.0,
) -> str:
    """
    Monitors both the hard session cap (`max_session_s`) and the idle timeout
    (`idle_timeout_s`). The idle clock pauses while `is_server_working()` is True
    (e.g. during delegated Inkling runs or screen approval waits), while the hard
    cap always applies. Returns the stop reason ("max_session", "idle", or "stopped").
    """
    while not stop_ev.is_set():
        await asyncio.sleep(tick_s)
        if stop_ev.is_set():
            return "stopped"
        now = time.monotonic()
        if now - started_at >= max_session_s:
            log.info("[%s] Solenoid duplex max session cap reached (%.0fs)", device_id, max_session_s)
            stop_ev.set()
            return "max_session"
        if not is_server_working() and (now - get_last_activity() >= idle_timeout_s):
            log.info("[%s] Solenoid duplex idle timeout (%.0fs)", device_id, idle_timeout_s)
            stop_ev.set()
            return "idle"
    return "stopped"


async def _await_ready(device: em_device.Device, ready_ev: asyncio.Event, started_at: float) -> None:
    """
    Hold the mic until Solenoid's model is ready: it discards audio before then
    (0.45 s after the connect on 2026-12-19, the person already talking).
    Frames wait in voice_queue, 20 s deep, and go out in order afterwards;
    READY_WAIT_S is for a server that never says so.
    """
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(ready_ev.wait(), timeout=READY_WAIT_S)
    waited = device.voice_queue.qsize()
    log.info(
        "[%s] Solenoid %s %.2fs into the session; %d mic frames (%.2fs) waited for it",
        device.device_id,
        "ready" if ready_ev.is_set() else "NOT ready, sending anyway",
        time.monotonic() - started_at,
        waited,
        waited * 0.08,
    )


# Solenoid events that show the conversation is alive (idle watchdog).
_ACTIVITY_EVENTS = ("ready", "text", "user_text", "turn_complete", "interrupted", "reply_started", "audio_end")


class _Speaker:
    """
    The Echo's speaker during one duplex session: the open data stream, the
    playbacks still draining on the device, and the mic gate that follows them.

    A stream opens on a reply's first audio. It closes on `audio_end`; without
    that marker, once it has been quiet for `grace_s` after
    `audio_turn_complete`, or for `stream_idle_s` with no end in sight. The mic
    stays gated until the Echo reports each closed stream played out; only then
    is an `audio_end` answered `playback_drained`.
    """

    def __init__(
        self, device: em_device.Device, ws, scorer, *, tail_guard_s: float, stream_idle_s: float,
        grace_s: float = TURN_COMPLETE_GRACE_S, lead_s: float = em_wire.VOICE_LEAD_S,
    ):
        self.device = device
        self.did = device.device_id
        self.ws = ws
        self.scorer = scorer
        self.tail_guard_s = tail_guard_s
        self.stream_idle_s = stream_idle_s
        self.grace_s = grace_s
        self.lead_s = lead_s
        self.stream_open = False            # a speaker data stream is open
        self.text_done = False           # audio_turn_complete seen, no newer reply's text since
        self.gated = False               # live mic frames are replaced by silence
        self.dropping = False            # discarding the rest of a barged reply
        self.playbacks: list = []        # begun on the device, not yet retired
        self.pending = bytearray()
        self.streamed_bytes = 0
        self.preroll: deque[bytes] = deque(maxlen=BARGE_PREROLL_FRAMES)
        self.last_audio = 0.0            # last patch in or period out
        self._first_send: float | None = None   # this stream's first period, for pacing
        self._paced_s = 0.0
        self._cut = asyncio.Event()      # set by flush: ends any pacing wait
        self._undrained: list = []       # audio_end ids not yet answered
        self._drains: set[asyncio.Task] = set()
        self._lock = asyncio.Lock()      # mic pump, speaker pump and idle watch all change the stream

    def _gate(self, on: bool) -> None:
        if on != self.gated:
            self.gated = on
            log.info("[%s] Solenoid mic gate %s", self.did, "on" if on else "off")

    def _end_playback_obj(self, pb) -> None:
        end_fn = getattr(self.device, "end_playback", None)
        if end_fn is not None:
            with contextlib.suppress(Exception):
                end_fn(pb)

    def prune_completed_playbacks(self) -> None:
        """Retire only playbacks whose device report already arrived."""
        still_active = []
        for pb in self.playbacks:
            if pb.ended.is_set():
                self._end_playback_obj(pb)
            else:
                still_active.append(pb)
        self.playbacks[:] = still_active

    def retire_playbacks_through(self, target_pb) -> None:
        """Retire target_pb and any FIFO predecessors."""
        if target_pb is None:
            return
        try:
            idx = self.playbacks.index(target_pb)
        except ValueError:
            return
        for pb in self.playbacks[: idx + 1]:
            self._end_playback_obj(pb)
        del self.playbacks[: idx + 1]

    def retire_all_playbacks(self) -> None:
        """Retire all active playback waiters (on explicit flush or teardown)."""
        for pb in self.playbacks:
            self._end_playback_obj(pb)
        self.playbacks.clear()

    async def _reset_scorer(self) -> None:
        if self.scorer is not None:
            with contextlib.suppress(Exception):
                await self.scorer.reset()

    async def audio(self, data: bytes) -> None:
        """One 48 kHz patch from Solenoid; a reply's first opens the stream and gates the mic."""
        async with self._lock:
            self.last_audio = time.monotonic()
            if not self.stream_open:
                self.prune_completed_playbacks()
                begin_pb = getattr(self.device, "begin_playback", None)
                pb = begin_pb() if begin_pb is not None else None
                if pb is not None:
                    self.playbacks.append(pb)
                self.device.begin_data_stream()
                self.stream_open = True
                self._gate(True)
                self.preroll.clear()
                self.streamed_bytes = 0
                self._first_send = None
                self._paced_s = 0.0
                await self._reset_scorer()
                log.info("[%s] Solenoid speaker stream opened", self.did)
            self.pending.extend(data)
            cut = self._cut
        # Held to `lead_s` ahead of realtime, as the stock voice path is: the
        # Echo's channel is ~5.5 s deep and filling it blocks its reader until
        # the link drops (em_pacing). AmphionLive ran 4.75 s ahead on a 34 s reply.
        # ponytail: the speaker pump waits here, so a server `interrupted` is
        # read only after queued audio has paced through; that is as long as
        # the server runs past `lead_s` (0.75 s measured). Its own sender task
        # if that grows. A wake-word barge comes from the mic pump and is not delayed.
        while not cut.is_set():
            async with self._lock:
                if cut.is_set() or len(self.pending) < em_wire.SPEAKER_BYTES:
                    return
                now = time.monotonic()
                delay = 0.0 if self._first_send is None else em_pacing.lead_delay(
                    self.streamed_bytes / float(em_wire.SPEAKER_RATE * 2), now - self._first_send, self.lead_s
                )
                if delay <= 0:
                    if self._first_send is None:
                        self._first_send = now
                    period = bytes(self.pending[:em_wire.SPEAKER_BYTES])
                    del self.pending[:em_wire.SPEAKER_BYTES]
                    self.streamed_bytes += len(period)
                    self.last_audio = now
                    await self.device.send_data(bytes([em_wire.SPEAKER_FRAME_TYPE]) + period)
                    continue
            # Outside the lock, and ended by a flush: a barge must land inside
            # the wait, and what is still unsent of this patch goes with it.
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(cut.wait(), timeout=delay)
            self._paced_s += time.monotonic() - now

    async def close(self, cause: str, reply_id=None) -> None:
        """
        End the open stream, if any, and wait out the Echo's playback. With a
        `reply_id` (audio_end) the wait ends in `playback_drained`, stream or not:
        a reply with no audio, or one already closed, still owes its answer.
        """
        async with self._lock:
            await self._close_locked(cause, reply_id)

    def _log_closed(self, cause: str) -> None:
        log.info("[%s] Solenoid speaker stream closed cause=%s paced=%.1fs", self.did, cause, self._paced_s)

    async def _close_locked(self, cause: str, reply_id=None) -> None:
        target_pb = self.playbacks[-1] if self.playbacks else None
        audio_bytes = self.streamed_bytes
        if self.stream_open:
            if self.pending:
                pad = bytes(em_wire.SPEAKER_BYTES - len(self.pending))
                audio_bytes += em_wire.SPEAKER_BYTES
                await self.device.send_data(
                    bytes([em_wire.SPEAKER_FRAME_TYPE]) + bytes(self.pending) + pad
                )
                self.pending.clear()
            await self.device.send_data(bytes([em_wire.SPEAKER_EOS_TYPE]))
            self.stream_open = False
            self.streamed_bytes = 0
            self._log_closed(cause)
        elif reply_id is None:
            return
        if reply_id is not None:
            self._undrained.append(reply_id)
        task = em_tasks.spawn(
            self._drain(target_pb, audio_bytes, reply_id), name=f"solenoid-drain-{self.did}"
        )
        self._drains.add(task)
        task.add_done_callback(self._drains.discard)

    async def _drain(self, playback, audio_bytes: int, reply_id) -> None:
        """One closed stream: device report, reverb tail, then un-gate and answer."""
        audio_s = audio_bytes / float(em_wire.SPEAKER_RATE * 2)
        if playback is not None:
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    playback.ended.wait(),
                    timeout=max(4.0, audio_s + em_wire.SPEAKER_PRIME_SECONDS + 2.0),
                )
        if self.tail_guard_s > 0:
            await asyncio.sleep(self.tail_guard_s)
        self.retire_playbacks_through(playback)
        if not self.stream_open and not self.playbacks:
            self._gate(False)
            self.preroll.clear()
            await self._reset_scorer()
        await self._drained(reply_id)

    async def _drained(self, reply_id) -> None:
        if reply_id in self._undrained:
            self._undrained.remove(reply_id)
            with contextlib.suppress(Exception):
                await self.ws.send_str(json.dumps({"type": "playback_drained", "id": reply_id}))
            log.info("[%s] Solenoid playback_drained sent id=%s", self.did, reply_id)

    async def flush(self, cause: str, *, send_flush_ctrl: bool, drop_rest: bool = False) -> None:
        """
        Drop everything queued or playing (barge, yield, teardown). `drop_rest`
        also discards what is still to come of the reply being cut — decided
        here, under the lock, so only a stream open at this instant counts.
        """
        async with self._lock:
            if drop_rest and self.stream_open:
                self.dropping = True
            for task in list(self._drains):
                task.cancel()
            self._cut.set()                 # a patch waiting on pacing stops here
            self._cut = asyncio.Event()
            self.pending.clear()
            self.preroll.clear()
            self.streamed_bytes = 0
            if send_flush_ctrl:
                with contextlib.suppress(Exception):
                    await self.device.send_control({"type": "speaker_flush"})
            if self.stream_open or send_flush_ctrl:
                with contextlib.suppress(Exception):
                    await self.device.send_data(bytes([em_wire.SPEAKER_EOS_TYPE]))
                if self.stream_open:
                    self._log_closed(cause)
                self.stream_open = False
            self.retire_all_playbacks()
            self._gate(False)
            # Nothing more of these replies will play: answer them now.
            for reply_id in list(self._undrained):
                await self._drained(reply_id)

    async def event(self, ev_type, ev: dict) -> None:
        """A JSON event from Solenoid that bears on playback."""
        if ev_type == "ready":
            log.info(
                "[%s] Solenoid end-of-audio handshake %s",
                self.did,
                "active" if ev.get("playbackFeedback") else "legacy",
            )
        elif ev_type == "reply_started":
            # Audio from here on belongs to the new reply, not the barged one.
            self.dropping = False
            self.text_done = False
        elif ev_type == "text":
            # A reply is being written: all a legacy Solenoid says of a new one.
            self.text_done = False
        elif ev_type == "interrupted":
            log.info("[%s] AmphionLive barge-in yield -> flushing Echo speaker", self.did)
            self.dropping = False
            await self.flush("interrupted", send_flush_ctrl=True)
        elif ev_type == "audio_end":
            await self.close("audio_end", ev.get("id"))
        elif ev_type == "audio_turn_complete":
            # The reply's text is finished, not its audio: the idle watch closes
            # the stream. After an audio_end it is closed already.
            self.dropping = False
            self.text_done = True

    async def watch_idle(self, stop_ev: asyncio.Event) -> None:
        """
        Close a stream gone quiet: for `grace_s` once the reply's text is done,
        for `stream_idle_s` otherwise, the failsafe no missing marker gets past.
        """
        tick = min(0.1, self.grace_s / 2, self.stream_idle_s / 2)
        while not stop_ev.is_set():
            await asyncio.sleep(tick)
            async with self._lock:
                # Audio still waiting on the pacing in `audio` is not "no audio".
                if not self.stream_open or len(self.pending) >= em_wire.SPEAKER_BYTES:
                    continue
                limit, cause = (
                    (self.grace_s, "turn_complete") if self.text_done else (self.stream_idle_s, "failsafe")
                )
                if time.monotonic() - self.last_audio >= limit:
                    await self._close_locked(cause)


async def _run_duplex_loop(
    device: em_device.Device,
    *,
    ws_url: str,
    token: str,
    idle_timeout_s: float,
    max_session_s: float,
    stop_ev: asyncio.Event,
    session_factory=aiohttp.ClientSession,
    barge_scorer=None,
    playback_tail_guard_s: float = PLAYBACK_TAIL_GUARD_S,
    turn_complete_grace_s: float = TURN_COMPLETE_GRACE_S,
) -> None:
    did = device.device_id
    log.info(
        "[%s] Starting Solenoid duplex session -> %s (idle=%.0fs max=%.0fs)",
        did,
        ws_url,
        idle_timeout_s,
        max_session_s,
    )

    async with device.voice_lock:
        was_paused = device.oww_paused.is_set()
        device.oww_paused.set()
        _drain_queue(device.voice_queue)
        server_working = False
        started_at = time.monotonic()
        last_activity = started_at
        scorer = barge_scorer
        scorer_load_attempted = barge_scorer is not None

        headers: dict[str, str] = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        try:
            # The mic first, before anything slow: the person starts talking as
            # soon as the session is theirs, and its frames wait in voice_queue
            # until Solenoid is ready (pump_mic). Restarting the stream after the
            # model load put the restart inside their first words.
            # Stop any bounded lock_mic turn stream first so the subsequent
            # ungated `mic_start` doesn't no-op against it (see em_button_events.py).
            # Full-duplex needs the continuous ungated stream, NOT mic_start_turn(),
            # which has a 5-second noSpeechTimeout in device/internal/client/data.go.
            await device.mic_stop()
            device.mic_gated = False
            await device.send_control({"type": "mic_start"})

            if scorer is None and bool(getattr(device, "barge_in_enabled", False)):
                scorer_load_attempted = True
                scorer = await _acquire_barge_scorer(device)

            ready_ev = asyncio.Event()
            async with session_factory() as http_sess:
                async with http_sess.ws_connect(ws_url, headers=headers, heartbeat=20.0) as ws:
                    log.info("[%s] Connected to Solenoid satellite WS", did)
                    spk = _Speaker(
                        device, ws, scorer, tail_guard_s=playback_tail_guard_s,
                        stream_idle_s=_configured_stream_idle(), grace_s=turn_complete_grace_s,
                    )

                    async def pump_mic() -> None:
                        nonlocal last_activity, scorer_load_attempted
                        await _await_ready(device, ready_ev, started_at)
                        while not stop_ev.is_set():
                            try:
                                item = await asyncio.wait_for(device.voice_queue.get(), timeout=0.5)
                            except asyncio.TimeoutError:
                                continue
                            if not isinstance(item, (bytes, bytearray)) or len(item) == 0:
                                continue
                            frame = bytes(item)
                            # While Echo speaker is playing Solenoid audio (or an HA confirmation),
                            # send silence to Solenoid so nonlinear speaker echo never causes
                            # self-barge-in, while running OWW on the live mic for wake-word barge-in.
                            speaker_busy = getattr(device, "speaker_busy", 0) > 0
                            if spk.gated or speaker_busy:
                                if spk.gated and _barge_permitted(device):
                                    if spk.scorer is None and not scorer_load_attempted:
                                        scorer_load_attempted = True
                                        spk.scorer = await _acquire_barge_scorer(device)
                                    if spk.scorer is not None:
                                        try:
                                            barged = await spk.scorer.feed(frame)
                                        except Exception as exc:
                                            log.debug("[%s] Barge scorer error: %s", did, exc)
                                            barged = False
                                        if barged and _barge_permitted(device):
                                            log.info("[%s] Wake-word barge-in during Solenoid playback -> flushing speaker", did)
                                            last_activity = time.monotonic()
                                            preroll = list(spk.preroll)
                                            await spk.flush("barge", send_flush_ctrl=True, drop_rest=True)
                                            with contextlib.suppress(Exception):
                                                await spk.scorer.reset()
                                            for pframe in preroll:
                                                await ws.send_bytes(pframe)
                                            await ws.send_bytes(frame)
                                            continue
                                if spk.gated:
                                    spk.preroll.append(frame)
                                await ws.send_bytes(bytes(len(frame)))
                                continue

                            if pcm16_rms(frame) >= mic_activity_threshold(device):
                                last_activity = time.monotonic()
                            await ws.send_bytes(frame)

                    async def pump_speaker() -> None:
                        nonlocal server_working, last_activity
                        async for msg in ws:
                            if stop_ev.is_set():
                                break
                            if msg.type == aiohttp.WSMsgType.BINARY:
                                if spk.dropping:
                                    continue
                                # Count non-silent spoken audio toward activity so long
                                # replies don't time out, while silent patches still expire.
                                if pcm16_rms(msg.data) >= SPEAKER_SPEECH_RMS_THRESHOLD:
                                    last_activity = time.monotonic()
                                await spk.audio(msg.data)
                            elif msg.type == aiohttp.WSMsgType.TEXT:
                                try:
                                    ev = json.loads(msg.data)
                                except Exception:
                                    continue
                                ev_type = ev.get("type")
                                if ev_type == "ready":
                                    ready_ev.set()
                                if ev_type == "interaction_status":
                                    server_working = bool(ev.get("working"))
                                    last_activity = time.monotonic()
                                elif ev_type in _ACTIVITY_EVENTS:
                                    last_activity = time.monotonic()
                                if ev_type in ("session_ended", "close", "error"):
                                    log.info("[%s] Solenoid duplex ended by server (%s)", did, ev_type)
                                    stop_ev.set()
                                    break
                                await spk.event(ev_type, ev)
                            elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                stop_ev.set()
                                break

                    mic_task = asyncio.create_task(pump_mic(), name=f"solenoid-mic-{did}")
                    spk_task = asyncio.create_task(pump_speaker(), name=f"solenoid-spk-{did}")
                    wd_task = asyncio.create_task(
                        _run_watchdog(
                            device_id=did,
                            started_at=started_at,
                            get_last_activity=lambda: last_activity,
                            is_server_working=lambda: server_working,
                            idle_timeout_s=idle_timeout_s,
                            max_session_s=max_session_s,
                            stop_ev=stop_ev,
                        ),
                        name=f"solenoid-wd-{did}",
                    )
                    idle_task = asyncio.create_task(spk.watch_idle(stop_ev), name=f"solenoid-idle-{did}")
                    stop_wait = asyncio.create_task(stop_ev.wait())
                    try:
                        _, pending = await asyncio.wait(
                            [mic_task, spk_task, wd_task, idle_task, stop_wait],
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        stop_ev.set()
                        for t in pending:
                            t.cancel()
                        with contextlib.suppress(Exception):
                            await asyncio.gather(*pending, return_exceptions=True)
                        with contextlib.suppress(Exception):
                            await ws.send_str(json.dumps({"type": "stop"}))
                    finally:
                        # On every exit, a cancelled session included: a pump
                        # left running would keep feeding a closed socket.
                        for t in (mic_task, spk_task, wd_task, idle_task, stop_wait):
                            t.cancel()
                        await spk.flush("teardown", send_flush_ctrl=False)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("[%s] Solenoid duplex session failed: %s", did, exc)
        finally:
            # Upstream post-turn contract (em_button_events.py): always follow
            # mic_stop() with mic_start() so the Echo resumes wake-word listening
            # cleanly (mic_start() itself is gated by device.wake_word_enabled).
            with contextlib.suppress(Exception):
                await device.mic_stop()
            _drain_queue(device.voice_queue)
            if not was_paused:
                device.oww_paused.clear()
            with contextlib.suppress(Exception):
                await device.mic_start()
            log.info("[%s] Solenoid duplex session exited; back to wake-word mode", did)
