from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect

from backend.app.schemas import WSClientMessage, WSServerMessage
from backend.app.services.chat_service import ChatService
from backend.app.services.container import ServiceContainer, get_container

router = APIRouter()


@router.websocket("/ws")
async def websocket_endpoint(ws: WebSocket, container: ServiceContainer = Depends(get_container)) -> None:
    await ws.accept()
    chat: ChatService = container.chat_service
    client_id = await chat.connect(ws)
    try:
        # Send history
        history = chat.get_history()
        await ws.send_text(WSServerMessage(type="history", payload={"messages": history}).model_dump_json())

        while True:
            raw = await ws.receive_text()
            try:
                msg = WSClientMessage.model_validate_json(raw)
            except Exception:
                await ws.send_text(WSServerMessage(type="error", payload={"message": "Invalid message"}).model_dump_json())
                continue

            if msg.type == "text":
                text = str((msg.payload or {}).get("text", "")).strip()
                username = str((msg.payload or {}).get("username", "Player")).strip() or "Player"
                if not text:
                    continue
                moderation = container.moderation_service.moderate_text(text)
                event = chat.add_message(
                    kind="text",
                    username=username,
                    text=text,
                    moderation=moderation.model_dump(),
                )
                await chat.broadcast(WSServerMessage(type="message", payload=event).model_dump())

            elif msg.type == "ping":
                await ws.send_text(WSServerMessage(type="pong", payload={}).model_dump_json())
            else:
                await ws.send_text(WSServerMessage(type="error", payload={"message": "Unsupported type"}).model_dump_json())
    except WebSocketDisconnect:
        await chat.disconnect(client_id)

