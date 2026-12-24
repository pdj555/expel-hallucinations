import json
from collections.abc import Callable
from typing import Any

import pytest
from anthropic.types import Message


def message(
    text: str, stop_reason: str = "end_turn", model: str = "claude-opus-5-5", tokens: int = 1000
) -> Message:
    return Message.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig"},
                {"type": "text", "text": text},
            ],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {
                "input_tokens": tokens,
                "output_tokens": tokens,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            },
        }
    )


def spans(*items: dict[str, Any]) -> str:
    return json.dumps({"spans": list(items)})


class FakeClient:
    """Stands in for AsyncAnthropic: `respond(kwargs)` returns a Message or raises."""

    def __init__(self, respond: Callable[[dict[str, Any]], Message]) -> None:
        self.respond = respond
        self.calls: list[dict[str, Any]] = []
        self.messages = self

    async def create(self, **kwargs: Any) -> Message:
        self.calls.append(kwargs)
        return self.respond(kwargs)


@pytest.fixture
def fake() -> type[FakeClient]:
    return FakeClient
