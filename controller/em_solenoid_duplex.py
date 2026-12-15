"""
On-demand full-duplex bridge from a rooted EchoMuse Echo Dot to Solenoid
Assistant's `/api/voice/satellite` WebSocket (AmphionLive-1.0 + Inkling).

Normal wake-word turns stay on stock Home Assistant Assist so everyday smart-home
commands stay snappy and single-turn. Calling `start_session(device_id_or_label)`
(via POST /api/devices/{id}/solenoid/start, or `{id} == "last"`) flips that
specific Echo Dot into continuous 80 ms full-duplex mode until:
  - AmphionLive invokes `end_conversation` (`{"type": "session_ended"}`),
  - POST /api/devices/{id}/solenoid/stop is called, or
  - the idle timeout expires (`SOLENOID_IDLE_TIMEOUT_S`, default 90s).

Wire formats match natively with zero resampling:
  - Upstream:   16 kHz S16_LE mono PCM (`em_wire.CHUNK_BYTES` = 2560 B / 80 ms)
  - Downstream: 48 kHz S16_LE mono PCM (`em_wire.SPEAKER_BYTES` = 4096 B periods)
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import time
from urllib.parse import urlencode, urlparse, urlunparse, parse_qsl

import aiohttp

import em_db as db
import em_device
import em_state
import em_wire

log = logging.getLogger("echomuse.solenoid")

DEFAULT_IDLE_TIMEOUT_S = 90.0

# Active duplex tasks keyed by device_id so stop/status can inspect or cancel them.
_active_tasks: dict[str, asyncio.Task] = {}
_stop_events: dict[str, asyncio.Event] = {}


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


def build_satellite_url(base_url: str, room: str | None = None) -> str:
    """Append `room` and `audio=binary` query parameters to the satellite WS URL."""
    parsed = urlparse(base_url)
    params = dict(parse_qsl(parsed.query))
    params["audio"] = "binary"
    if room:
        params["room"] = room
    return urlunparse(parsed._replace(query=urlencode(params)))


def resolve_device(selector: str) -> tuple[em_device.Device | None, str]:
    """
    Resolve a live EchoMuse Device by:
      - exact `device_id`,
      - case-insensitive DB label (e.g. "office", "kitchen"), or
      - `"last"` (most recently active online device by last_turn / connected).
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

    # 2. Label match or "last"
    rows = db.get_all_devices()
    if sel.lower() == "last":
        online_rows = [r for r in rows if r.get("device_id") in em_state.devices]
        if not online_rows:
            return None, ""
        online_rows.sort(key=lambda r: str(r.get("last_seen") or ""), reverse=True)
        chosen = online_rows[0]
        did = chosen["device_id"]
        return em_state.devices.get(did), str(chosen.get("label") or did)

    needle = sel.lower()
    for row in rows:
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
) -> bool:
    """
    Launch an async Solenoid duplex session on `device`.
    Returns True if started, False if already active or URL not configured.
    """
    url = (satellite_url or _configured_url()).strip()
    if not url:
        raise ValueError("SOLENOID_SATELLITE_URL is not configured")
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


def _drain_queue(q: asyncio.Queue) -> None:
    while not q.empty():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            break


async def _run_duplex_loop(
    device: em_device.Device,
    *,
    ws_url: str,
    token: str,
    idle_timeout_s: float,
    stop_ev: asyncio.Event,
) -> None:
    did = device.device_id
    log.info("[%s] Starting Solenoid duplex session -> %s", did, ws_url)

    async with device.voice_lock:
        was_paused = device.oww_paused.is_set()
        device.oww_paused.set()
        _drain_queue(device.voice_queue)
        speaking = False
        pending_speaker = bytearray()
        last_activity = time.monotonic()

        headers: dict[str, str] = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        try:
            await device.mic_start_turn()
            async with aiohttp.ClientSession() as http_sess:
                async with http_sess.ws_connect(ws_url, headers=headers, heartbeat=20.0) as ws:
                    log.info("[%s] Connected to Solenoid satellite WS", did)

                    async def flush_speaker(*, send_flush_ctrl: bool) -> None:
                        nonlocal speaking
                        pending_speaker.clear()
                        if send_flush_ctrl:
                            with contextlib.suppress(Exception):
                                await device.send_control({"type": "speaker_flush"})
                        if speaking or send_flush_ctrl:
                            with contextlib.suppress(Exception):
                                await device.send_data(bytes([em_wire.SPEAKER_EOS_TYPE]))
                            speaking = False

                    async def pump_mic() -> None:
                        nonlocal last_activity
                        while not stop_ev.is_set():
                            try:
                                item = await asyncio.wait_for(device.voice_queue.get(), timeout=0.5)
                            except asyncio.TimeoutError:
                                if time.monotonic() - last_activity >= idle_timeout_s:
                                    log.info("[%s] Solenoid duplex idle timeout (%.0fs)", did, idle_timeout_s)
                                    stop_ev.set()
                                    break
                                continue
                            if not isinstance(item, (bytes, bytearray)):
                                continue
                            if len(item) == 0:
                                continue
                            await ws.send_bytes(bytes(item))

                    async def pump_speaker() -> None:
                        nonlocal speaking, last_activity
                        async for msg in ws:
                            if stop_ev.is_set():
                                break
                            if msg.type == aiohttp.WSMsgType.BINARY:
                                last_activity = time.monotonic()
                                if not speaking:
                                    device.begin_data_stream()
                                    speaking = True
                                pending_speaker.extend(msg.data)
                                while len(pending_speaker) >= em_wire.SPEAKER_BYTES:
                                    period = bytes(pending_speaker[:em_wire.SPEAKER_BYTES])
                                    del pending_speaker[:em_wire.SPEAKER_BYTES]
                                    await device.send_data(bytes([em_wire.SPEAKER_FRAME_TYPE]) + period)
                            elif msg.type == aiohttp.WSMsgType.TEXT:
                                last_activity = time.monotonic()
                                try:
                                    ev = json.loads(msg.data)
                                except Exception:
                                    continue
                                ev_type = ev.get("type")
                                if ev_type == "interrupted":
                                    log.info("[%s] AmphionLive barge-in yield -> flushing Echo speaker", did)
                                    await flush_speaker(send_flush_ctrl=True)
                                elif ev_type == "audio_turn_complete":
                                    if pending_speaker:
                                        pad = bytes(em_wire.SPEAKER_BYTES - len(pending_speaker))
                                        await device.send_data(
                                            bytes([em_wire.SPEAKER_FRAME_TYPE]) + bytes(pending_speaker) + pad
                                        )
                                        pending_speaker.clear()
                                    if speaking:
                                        await device.send_data(bytes([em_wire.SPEAKER_EOS_TYPE]))
                                        speaking = False
                                elif ev_type in ("session_ended", "close", "error"):
                                    log.info("[%s] Solenoid duplex ended by server (%s)", did, ev_type)
                                    stop_ev.set()
                                    break
                            elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                stop_ev.set()
                                break

                    mic_task = asyncio.create_task(pump_mic(), name=f"solenoid-mic-{did}")
                    spk_task = asyncio.create_task(pump_speaker(), name=f"solenoid-spk-{did}")
                    stop_wait = asyncio.create_task(stop_ev.wait())
                    try:
                        done, pending = await asyncio.wait(
                            [mic_task, spk_task, stop_wait],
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
                        await flush_speaker(send_flush_ctrl=False)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("[%s] Solenoid duplex session failed: %s", did, exc)
        finally:
            with contextlib.suppress(Exception):
                await device.mic_stop()
            _drain_queue(device.voice_queue)
            if not was_paused:
                device.oww_paused.clear()
            log.info("[%s] Solenoid duplex session exited; back to wake-word mode", did)
