from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List

from fastapi import WebSocket


@dataclass
class ConnectedClient:
    id: str
    ws: WebSocket


class ChatService:
    """
    In-memory chat with broadcast over WebSockets.
    For coursework this is fine; swap with SQLite/Redis in production.
    """

    def __init__(self, max_history: int = 200) -> None:
        self._clients: Dict[str, ConnectedClient] = {}
        self._history: List[dict] = []
        self._max_history = max_history
        self._lock = asyncio.Lock()

    async def connect(self, ws: WebSocket) -> str:
        client_id = uuid.uuid4().hex
        async with self._lock:
            self._clients[client_id] = ConnectedClient(id=client_id, ws=ws)
        return client_id

    async def disconnect(self, client_id: str) -> None:
        async with self._lock:
            self._clients.pop(client_id, None)

    def get_history(self) -> List[dict]:
        return list(self._history)

    def add_message(self, kind: str, username: str, text: str, moderation: dict) -> dict:
        evt = {
            "id": uuid.uuid4().hex,
            "ts": int(time.time() * 1000),
            "kind": kind,
            "username": username,
            "text": text,
            "moderation": moderation,
        }
        self._history.append(evt)
        if len(self._history) > self._max_history:
            self._history = self._history[-self._max_history :]
        return evt

    async def broadcast(self, msg: dict) -> None:
        data = __import__("json").dumps(msg)
        async with self._lock:
            clients = list(self._clients.values())
        # Best-effort broadcast
        for c in clients:
            try:
                await c.ws.send_text(data)
            except Exception:
                pass

