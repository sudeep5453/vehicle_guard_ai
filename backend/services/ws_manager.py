"""Thread-safe WebSocket connection manager with bounded per-client queues, binary framing & heartbeat."""

from __future__ import annotations

import asyncio
import json
import logging
import struct
from dataclasses import dataclass, field
from typing import Any

from fastapi import WebSocket

logger = logging.getLogger(__name__)

# Bounded per-client queue sizes; high-rate channels drop stale frames rather than buffering latency.
_DROP_OLDEST_CHANNELS = frozenset({"video", "detections", "stats"})


@dataclass(eq=False)
class _ClientSlot:
    ws: WebSocket
    channel: str
    encoding: str = "json"
    queue: asyncio.Queue[tuple[str, Any]] = field(default_factory=lambda: asyncio.Queue(maxsize=3))
    sender_task: asyncio.Task[None] | None = None


class WebSocketManager:
    def __init__(self) -> None:
        self._connections: dict[str, dict[WebSocket, _ClientSlot]] = {
            "video": {},
            "detections": {},
            "alerts": {},
            "stats": {},
            "training": {},
        }
        self._loop: asyncio.AbstractEventLoop | None = None

    def set_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def client_counts(self) -> dict[str, int]:
        return {ch: len(slots) for ch, slots in self._connections.items()}

    async def _sender_loop(self, slot: _ClientSlot) -> None:
        try:
            while True:
                kind, payload = await slot.queue.get()
                if kind == "close":
                    break
                if kind == "bytes":
                    await asyncio.wait_for(slot.ws.send_bytes(payload), timeout=2.5)
                elif kind == "text":
                    await asyncio.wait_for(slot.ws.send_text(payload), timeout=2.5)
                else:
                    await asyncio.wait_for(slot.ws.send_json(payload), timeout=2.5)
        except Exception:
            self.disconnect(slot.channel, slot.ws)

    async def connect(
        self, channel: str, websocket: WebSocket, encoding: str = "json"
    ) -> None:
        await websocket.accept()
        slots = self._connections.setdefault(channel, {})
        qsize = 20 if channel == "alerts" else 3
        slot = _ClientSlot(
            ws=websocket,
            channel=channel,
            encoding=encoding,
            queue=asyncio.Queue(maxsize=qsize),
        )
        slot.sender_task = asyncio.create_task(self._sender_loop(slot))
        slots[websocket] = slot
        logger.debug("WebSocket connected to '%s' (encoding=%s, total=%d)", channel, encoding, len(slots))

    def disconnect(self, channel: str, websocket: WebSocket) -> None:
        slots = self._connections.get(channel)
        if not slots:
            return
        slot = slots.pop(websocket, None)
        if slot and slot.sender_task and not slot.sender_task.done():
            slot.sender_task.cancel()

    async def close_all(self) -> None:
        for ch, slots in list(self._connections.items()):
            for ws, slot in list(slots.items()):
                if slot.sender_task and not slot.sender_task.done():
                    slot.sender_task.cancel()
                slots.pop(ws, None)
        self._loop = None

    def send_heartbeat(self, channel: str, websocket: WebSocket, text_only: str | None = None) -> None:
        slot = self._connections.get(channel, {}).get(websocket)
        if not slot:
            return
        if text_only is not None:
            self._enqueue_slot(slot, "text", text_only)
        else:
            self._enqueue_slot(slot, "text", json.dumps({"type": "heartbeat", "channel": channel}))

    def _enqueue_slot(self, slot: _ClientSlot, kind: str, payload: Any) -> None:
        if slot.queue.full():
            if slot.channel in _DROP_OLDEST_CHANNELS:
                try:
                    slot.queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            else:
                return
        try:
            slot.queue.put_nowait((kind, payload))
        except asyncio.QueueFull:
            pass

    async def broadcast(self, channel: str, payload: dict[str, Any]) -> None:
        slots = list(self._connections.get(channel, {}).values())
        if not slots:
            return
        serialized = json.dumps(payload, default=str)
        for slot in slots:
            self._enqueue_slot(slot, "text", serialized)

    async def broadcast_video_frame(
        self,
        frame_id: int,
        jpeg_bytes: bytes,
        json_fallback: dict[str, Any] | None = None,
    ) -> None:
        """Broadcast compressed JPEG frame cleanly: binary (4B frame_id + JPEG) or JSON base64."""
        slots = list(self._connections.get("video", {}).values())
        if not slots:
            return
        binary_packet: bytes | None = None
        json_text: str | None = None
        for slot in slots:
            if slot.encoding == "binary":
                if binary_packet is None:
                    binary_packet = struct.pack(">I", int(frame_id) & 0xFFFFFFFF) + jpeg_bytes
                self._enqueue_slot(slot, "bytes", binary_packet)
            elif json_fallback is not None:
                if json_text is None:
                    json_text = json.dumps(json_fallback, default=str)
                self._enqueue_slot(slot, "text", json_text)

    def broadcast_sync(self, channel: str, payload: dict[str, Any]) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        if not self._connections.get(channel):
            return
        try:
            asyncio.run_coroutine_threadsafe(self.broadcast(channel, payload), self._loop)
        except RuntimeError:
            pass

    def broadcast_video_sync(
        self,
        frame_id: int,
        jpeg_bytes: bytes,
        json_fallback: dict[str, Any] | None = None,
    ) -> None:
        if self._loop is None or self._loop.is_closed():
            return
        if not self._connections.get("video"):
            return
        try:
            asyncio.run_coroutine_threadsafe(
                self.broadcast_video_frame(frame_id, jpeg_bytes, json_fallback),
                self._loop,
            )
        except RuntimeError:
            pass


ws_manager = WebSocketManager()
