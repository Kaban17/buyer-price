"""Чтение CSV со диалогами. payload — JSON-массив сообщений."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

from buyer_price.metric import VERTICALS

@dataclass(frozen=True)
class Message:
    # False — покупатель, True — продавец.
    side: bool
    text: str


@dataclass(frozen=True)
class Chat:
    chat_id: str
    vertical: str
    messages: tuple[Message, ...]
    target: str | None = None


def load_chats(path: str | Path) -> list[Chat]:
    path = Path(path)
    chats: list[Chat] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "chat_id" not in reader.fieldnames:
            raise ValueError(f"{path} has no chat_id column")
        has_target = "target" in reader.fieldnames
        for row in reader:
            vertical = row["vertical"]
            if vertical not in VERTICALS:
                raise ValueError(f"unknown vertical {vertical!r} in chat {row['chat_id']}")
            payload = json.loads(row["payload"])
            messages = tuple(_message(item) for item in payload)
            chats.append(
                Chat(
                    chat_id=row["chat_id"],
                    vertical=vertical,
                    messages=messages,
                    target=row["target"] if has_target else None,
                )
            )
    return chats


def _message(item: dict) -> Message:
    side = item["side"]
    if not isinstance(side, bool):
        raise TypeError(f"message side must be bool, got {side!r}")
    return Message(side=side, text=str(item["text"]))
