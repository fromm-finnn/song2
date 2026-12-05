from collections import defaultdict, deque
from threading import RLock
from typing import Deque, Dict, List

from .schemas import ChatTurn


class SlidingWindowMemory:
    def __init__(self, max_turns: int = 10) -> None:
        self.max_turns = max(1, max_turns)
        self._lock = RLock()
        self._sessions: Dict[str, Deque[ChatTurn]] = defaultdict(
            lambda: deque(maxlen=self.max_turns)
        )

    def add(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            self._sessions[session_id].append(ChatTurn(role=role, content=content))

    def add_exchange(self, session_id: str, user_text: str, dialogue: str) -> None:
        """Commit only a successful, validated pair, atomically."""
        pair = [ChatTurn(role="user", content=user_text), ChatTurn(role="assistant", content=dialogue)]
        with self._lock:
            self._sessions[session_id].extend(pair)

    def get(self, session_id: str) -> List[ChatTurn]:
        with self._lock:
            return [turn.model_copy() for turn in self._sessions.get(session_id, [])]

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def format_context(self, session_id: str) -> str:
        return "\n".join(
            f"{turn.role}: {turn.content}" for turn in self.get(session_id)
        )

