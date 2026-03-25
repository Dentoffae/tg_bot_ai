"""
memory.py — управление состоянием каждого чата:
  - история сообщений (до MAX_HISTORY_MESSAGES пар user/assistant)
  - выбранный режим (ключ из prompts.json)
"""

from __future__ import annotations

from collections import defaultdict
from typing import TypedDict

from config import MAX_HISTORY_MESSAGES


# ── Типы ───────────────────────────────────────────────────────────────────────

class Message(TypedDict):
    role: str    # "user" | "assistant" | "system"
    content: str


class ChatState(TypedDict):
    mode: str
    history: list[Message]


# ── Хранилище (in-memory, одна копия на весь процесс) ─────────────────────────

_storage: dict[int, ChatState] = defaultdict(lambda: {
    "mode": "",          # заполняется при первом обращении
    "history": [],
})


# ── Публичный API ──────────────────────────────────────────────────────────────

def get_state(chat_id: int, default_mode: str) -> ChatState:
    state = _storage[chat_id]
    if not state["mode"]:
        state["mode"] = default_mode
    return state


def add_message(chat_id: int, role: str, content: str, default_mode: str) -> None:
    state = get_state(chat_id, default_mode)
    state["history"].append({"role": role, "content": content})

    # Храним не более MAX_HISTORY_MESSAGES сообщений (пар user+assistant)
    max_msgs = MAX_HISTORY_MESSAGES * 2
    if len(state["history"]) > max_msgs:
        state["history"] = state["history"][-max_msgs:]


def get_history(chat_id: int, default_mode: str) -> list[Message]:
    return get_state(chat_id, default_mode)["history"]


def get_mode(chat_id: int, default_mode: str) -> str:
    return get_state(chat_id, default_mode)["mode"]


def set_mode(chat_id: int, mode: str, default_mode: str) -> None:
    state = get_state(chat_id, default_mode)
    state["mode"] = mode


def reset(chat_id: int, default_mode: str) -> None:
    """Очищает историю, но сохраняет выбранный режим."""
    state = get_state(chat_id, default_mode)
    state["history"] = []
