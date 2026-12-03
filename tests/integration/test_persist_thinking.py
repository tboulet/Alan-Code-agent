"""persist_thinking: past turns' reasoning sent back as reasoning_content."""

import pytest

from alancode.agent import AlanCodeAgent
from alancode.compact.compact_auto import compaction_auto
from alancode.backends.base import (
    LLMBackend,
    ModelInfo,
    StreamMessageDelta,
    StreamMessageStart,
    StreamMessageStop,
    StreamTextDelta,
    StreamThinkingDelta,
)
from alancode.messages.types import AssistantMessage, TextBlock, ThinkingBlock


class RecordingBackend(LLMBackend):
    """Thinks on the first call; records the message history it receives."""

    def __init__(self):
        self.calls: list[list[dict]] = []

    async def stream(self, messages, system, tools, **kwargs):
        self.calls.append(messages)
        yield StreamMessageStart(model="recording")
        if len(self.calls) == 1:
            yield StreamThinkingDelta(thinking="my hidden plan")
            yield StreamTextDelta(text="Working on it.")
        else:
            yield StreamTextDelta(text="Done.")
        yield StreamMessageDelta(stop_reason="end_turn")
        yield StreamMessageStop()

    def get_model_info(self, model=None):
        return ModelInfo(context_window=131_072)


def _assistant_contents(messages):
    return [m.get("content", "") for m in messages if m.get("role") == "assistant"]


def _assistant_reasoning(messages):
    return [m.get("reasoning_content") for m in messages if m.get("role") == "assistant"]


async def _second_request(tmp_path, **agent_kwargs):
    backend = RecordingBackend()
    agent = AlanCodeAgent(backend=backend, cwd=str(tmp_path), **agent_kwargs)
    async for _ in agent.query_events_async("first"):
        pass
    async for _ in agent.query_events_async("second"):
        pass
    await agent.close()
    assert len(backend.calls) == 2
    return backend.calls[1]


@pytest.mark.asyncio
async def test_thinking_is_sent_back_as_reasoning_content_by_default(tmp_path):
    """The chat template decides which past reasoning the model sees: Qwen3.8
    and MiMo-V2.6 keep all of it, and saw an empty <think></think> on every
    past turn while Alan stripped it."""
    request = await _second_request(tmp_path)

    assert _assistant_reasoning(request) == ["my hidden plan"]
    assert _assistant_contents(request) == ["Working on it."]


@pytest.mark.asyncio
async def test_persist_thinking_off_strips_thinking(tmp_path):
    request = await _second_request(tmp_path, persist_thinking=False)

    assert "my hidden plan" not in str(request)
    assert _assistant_contents(request) == ["Working on it."]


def _reasoning_and_progress():
    return [
        AssistantMessage(
            content=[
                ThinkingBlock(thinking="reasoning that must survive"),
                TextBlock(text="visible progress"),
            ]
        )
    ]


@pytest.mark.asyncio
async def test_persist_thinking_reaches_compaction_summarizer():
    """Layer-C compaction must not erase persisted reasoning."""
    backend = RecordingBackend()

    result = await compaction_auto(_reasoning_and_progress(), backend, settings={})

    assert result is not None
    assert _assistant_reasoning(backend.calls[0]) == ["reasoning that must survive"]


@pytest.mark.asyncio
async def test_compaction_without_persist_thinking_omits_thinking():
    backend = RecordingBackend()

    result = await compaction_auto(
        _reasoning_and_progress(), backend, settings={"persist_thinking": False},
    )

    assert result is not None
    assert "reasoning that must survive" not in str(backend.calls[0])
    assert _assistant_contents(backend.calls[0]) == ["visible progress"]
