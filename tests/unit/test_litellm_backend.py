"""Focused tests for the LiteLLM streaming adapter."""

from types import SimpleNamespace

import pytest

from alancode.backends.base import (
    StreamError,
    StreamMessageDelta,
    StreamMessageStart,
    StreamToolUseStop,
)
from alancode.backends.litellm_backend import LiteLLMBackend


def _chunk(*, content=None, tool_calls=None, finish_reason=None, usage=None):
    delta = SimpleNamespace(
        content=content,
        reasoning_content=None,
        reasoning=None,
        tool_calls=tool_calls,
    )
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage)


def _tool_delta(*, index=0, call_id=None, name=None, arguments=None):
    function = SimpleNamespace(name=name, arguments=arguments)
    return SimpleNamespace(
        index=index,
        id=call_id,
        function=function,
    )


class FakeLiteLLM:
    def __init__(self, chunks=(), error=None):
        self.chunks = list(chunks)
        self.error = error
        self.calls = []

    def get_model_info(self, _model):
        return {
            "max_input_tokens": 131_072,
            "max_output_tokens": 16_384,
        }

    async def acompletion(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error

        async def response():
            for chunk in self.chunks:
                yield chunk

        return response()


async def _events(backend):
    return [event async for event in backend.stream([], [], [])]


@pytest.mark.asyncio
async def test_custom_endpoint_uses_long_auto_timeout(monkeypatch):
    fake = FakeLiteLLM([_chunk(content="ok", finish_reason="stop")])
    monkeypatch.setattr(
        "alancode.backends.litellm_backend._load_litellm",
        lambda: fake,
    )
    backend = LiteLLMBackend(
        model="openai/local",
        api_base="http://localhost:9876/v1",
    )

    events = await _events(backend)

    assert fake.calls[0]["timeout"] == 3_600
    assert fake.calls[0]["api_base"] == "http://localhost:9876/v1"
    assert isinstance(events[0], StreamMessageStart)


@pytest.mark.asyncio
async def test_explicit_request_timeout_wins(monkeypatch):
    fake = FakeLiteLLM([_chunk(finish_reason="stop")])
    monkeypatch.setattr(
        "alancode.backends.litellm_backend._load_litellm",
        lambda: fake,
    )
    backend = LiteLLMBackend(
        model="openai/local",
        api_base="http://localhost:9876/v1",
        request_timeout=90,
    )

    await _events(backend)

    assert fake.calls[0]["timeout"] == 90


def test_request_timeout_accepts_case_insensitive_auto():
    backend = LiteLLMBackend(
        model="openai/local",
        api_base="http://localhost:9876/v1",
        request_timeout="AUTO",
    )

    assert backend._request_timeout == 3_600


@pytest.mark.parametrize("invalid", [0, -1, True, "forever"])
def test_request_timeout_rejects_invalid_direct_values(invalid):
    with pytest.raises(ValueError, match="request_timeout"):
        LiteLLMBackend(model="openai/local", request_timeout=invalid)


@pytest.mark.asyncio
async def test_tool_call_is_finalized_without_finish_reason(monkeypatch):
    chunks = [
        _chunk(tool_calls=[_tool_delta(
            call_id="call_1",
            name="Echo",
            arguments='{\"text\":',
        )]),
        _chunk(tool_calls=[_tool_delta(arguments='\"hello\"}')]),
    ]
    fake = FakeLiteLLM(chunks)
    monkeypatch.setattr(
        "alancode.backends.litellm_backend._load_litellm",
        lambda: fake,
    )

    events = await _events(LiteLLMBackend(model="openai/local"))

    stops = [e for e in events if isinstance(e, StreamToolUseStop)]
    deltas = [e for e in events if isinstance(e, StreamMessageDelta)]
    assert len(stops) == 1
    assert stops[0].name == "Echo"
    assert stops[0].input == {"text": "hello"}
    assert deltas[0].stop_reason == "tool_use"


@pytest.mark.asyncio
async def test_malformed_tool_arguments_are_visible(monkeypatch):
    fake = FakeLiteLLM([
        _chunk(
            tool_calls=[_tool_delta(
                call_id="call_1",
                name="Echo",
                arguments="not-json",
            )],
            finish_reason="tool_calls",
        ),
    ])
    monkeypatch.setattr(
        "alancode.backends.litellm_backend._load_litellm",
        lambda: fake,
    )

    events = await _events(LiteLLMBackend(model="openai/local"))

    errors = [e for e in events if isinstance(e, StreamError)]
    assert len(errors) == 1
    assert errors[0].error_type == "invalid_tool_call"
    assert "invalid JSON" in errors[0].error
    assert not any(isinstance(e, StreamToolUseStop) for e in events)


@pytest.mark.asyncio
async def test_pre_stream_503_has_status_and_no_message_start(monkeypatch):
    class TemporaryFailure(Exception):
        status_code = 503

    fake = FakeLiteLLM(error=TemporaryFailure("service unavailable"))
    monkeypatch.setattr(
        "alancode.backends.litellm_backend._load_litellm",
        lambda: fake,
    )

    events = await _events(LiteLLMBackend(model="openai/local"))

    assert len(events) == 1
    assert isinstance(events[0], StreamError)
    assert events[0].error_type == "server_error"
    assert events[0].status_code == 503


class InternalServerError(Exception):
    status_code = 500


@pytest.mark.asyncio
async def test_unreachable_host_is_a_connection_error(monkeypatch):
    """Measured: LiteLLM raises InternalServerError 500 "OpenAIException -
    Connection error." when the host name does not resolve. Classed as a 5xx,
    it was taken for a possible hidden context overflow and answered with an
    emergency compaction."""
    error = InternalServerError(
        "litellm.InternalServerError: InternalServerError: OpenAIException - Connection error."
    )
    fake = FakeLiteLLM(error=error)
    monkeypatch.setattr(
        "alancode.backends.litellm_backend._load_litellm",
        lambda: fake,
    )
    backend = LiteLLMBackend(model="openai/local", api_base="http://no-such-host.invalid/v1")

    events = await _events(backend)

    errors = [e for e in events if isinstance(e, StreamError)]
    assert [e.error_type for e in errors] == ["connection_error"]


@pytest.mark.asyncio
async def test_a_real_5xx_stays_a_server_error(monkeypatch):
    fake = FakeLiteLLM(error=InternalServerError("upstream returned 503"))
    monkeypatch.setattr(
        "alancode.backends.litellm_backend._load_litellm",
        lambda: fake,
    )
    backend = LiteLLMBackend(model="openai/local", api_base="http://localhost:9876/v1")

    errors = [e for e in await _events(backend) if isinstance(e, StreamError)]
    assert [e.error_type for e in errors] == ["server_error"]


def _payload(fake):
    call = fake.calls[0]
    return call["messages"], call.get("tools") or []


@pytest.mark.asyncio
async def test_openai_compatible_servers_get_no_cache_markers(monkeypatch):
    """Albert serves mistral-small through a strict Mistral validator that
    answered 400 'Extra inputs are not permitted' to the cache_control key of
    every system block, so the run died on its first request."""
    fake = FakeLiteLLM([_chunk(content="ok", finish_reason="stop")])
    monkeypatch.setattr("alancode.backends.litellm_backend._load_litellm", lambda: fake)
    backend = LiteLLMBackend(model="openai/mistral-small", api_base="http://localhost:9876/v1")

    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yes"}]
    tool = SimpleNamespace(name="Bash", description="run", input_schema={"type": "object"})
    _ = [e async for e in backend.stream(history, ["You are an agent.", "\n\n# Tools"], [tool])]

    messages, tools = _payload(fake)
    assert messages[0] == {"role": "system", "content": "You are an agent.\n\n\n\n# Tools"}
    assert "cache_control" not in repr(messages) and "cache_control" not in repr(tools)


@pytest.mark.asyncio
async def test_anthropic_models_keep_their_cache_markers(monkeypatch):
    fake = FakeLiteLLM([_chunk(content="ok", finish_reason="stop")])
    monkeypatch.setattr("alancode.backends.litellm_backend._load_litellm", lambda: fake)
    backend = LiteLLMBackend(model="openrouter/anthropic/claude-sonnet-4-6")

    _ = [e async for e in backend.stream([{"role": "user", "content": "hi"}], ["You are an agent."], [])]

    messages, _ = _payload(fake)
    assert messages[0]["content"][-1]["cache_control"] == {"type": "ephemeral"}


class BadRequestError(Exception):
    status_code = 400


class RejectsReasoningLiteLLM(FakeLiteLLM):
    async def acompletion(self, **kwargs):
        if any("reasoning_content" in m for m in kwargs["messages"]):
            self.calls.append(kwargs)
            raise BadRequestError("think tokens are not available for this tokenizer.")
        return await super().acompletion(**kwargs)


REASONING_HISTORY = [
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "yes", "reasoning_content": "a greeting"},
    {"role": "user", "content": "again"},
]


@pytest.mark.asyncio
async def test_past_reasoning_is_dropped_when_the_server_rejects_it(monkeypatch):
    """Measured on Albert: ministral-3-8b-instruct-2512 (vLLM, Mistral
    tokenizer) answers 400 to an assistant message carrying reasoning."""
    fake = RejectsReasoningLiteLLM([_chunk(content="ok", finish_reason="stop")])
    monkeypatch.setattr("alancode.backends.litellm_backend._load_litellm", lambda: fake)
    backend = LiteLLMBackend(model="openai/ministral", api_base="http://localhost:9876/v1")

    first = [e async for e in backend.stream(list(REASONING_HISTORY), [], [])]
    second = [e async for e in backend.stream(list(REASONING_HISTORY), [], [])]

    assert not any(isinstance(e, StreamError) for e in first + second)
    sent = [[m for m in call["messages"] if m["role"] == "assistant"] for call in fake.calls]
    assert sent == [
        [REASONING_HISTORY[1]],
        [{"role": "assistant", "content": "yes"}],
        [{"role": "assistant", "content": "yes"}],
    ]


@pytest.mark.asyncio
async def test_a_bad_request_without_reasoning_is_not_retried(monkeypatch):
    fake = FakeLiteLLM(error=BadRequestError("invalid tool schema"))
    monkeypatch.setattr("alancode.backends.litellm_backend._load_litellm", lambda: fake)
    backend = LiteLLMBackend(model="openai/local", api_base="http://localhost:9876/v1")

    events = [e async for e in backend.stream([{"role": "user", "content": "hi"}], [], [])]

    assert [e.status_code for e in events if isinstance(e, StreamError)] == [400]
    assert len(fake.calls) == 1


class APIConnectionError(Exception):
    status_code = 500


def _missing_mcp_error():
    """LiteLLM's wrapper, raised while handling the ImportError, as it does."""
    try:
        try:
            raise ModuleNotFoundError("No module named 'mcp'", name="mcp")
        except ModuleNotFoundError:
            raise APIConnectionError(
                "litellm.APIConnectionError: APIConnectionError: OpenAIException - No module named 'mcp'"
            )
    except APIConnectionError as wrapper:
        return wrapper


@pytest.mark.asyncio
async def test_a_failed_import_inside_litellm_is_not_retried(monkeypatch):
    """Measured with litellm 1.106.0 and 1.106.12: every call with tools
    imports the optional mcp package, and LiteLLM reports the failure as
    APIConnectionError 500, which was retried as a lost connection."""
    from alancode.api.retry import stream_with_retry

    error = _missing_mcp_error()
    assert isinstance(error.__context__, ModuleNotFoundError)
    fake = FakeLiteLLM(error=error)
    monkeypatch.setattr("alancode.backends.litellm_backend._load_litellm", lambda: fake)
    backend = LiteLLMBackend(model="openai/local", api_base="http://localhost:9876/v1")

    with pytest.raises(RuntimeError, match="could not import the Python module 'mcp'"):
        _ = [e async for e in stream_with_retry(backend, [{"role": "user", "content": "hi"}], [], [])]
    assert len(fake.calls) == 1
