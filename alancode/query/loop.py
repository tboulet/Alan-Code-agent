"""The agentic query loop.

The heart of Alan Code — a while-true async generator that:
1. Prepares messages (compaction pipeline)
2. Calls the LLM (streaming)
3. Processes the response
4. Executes tools if requested
5. Loops back

See docs/architecture/query-loop.md for the phase-by-phase walkthrough.
"""

import asyncio
import dataclasses
import logging
import queue
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, AsyncGenerator

from alancode.messages.types import (
    AssistantContentBlock,
    CarriedReasoningBlock,
    AssistantMessage,
    Message,
    QueryYield,
    RequestStartEvent,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
    Usage,
    UserMessage,
    get_messages_after_compact_boundary,
    usage_from_stream,
)
from alancode.messages.factory import (
    create_assistant_error_message,
    create_compact_clear_boundary_message,
    create_attachment_message,
    create_tool_result_message,
    create_user_interruption_message,
    create_user_message,
)
from alancode.messages.normalization import EMPTY_RESPONSE_ERROR, normalize_messages_for_api
from alancode.messages.serialization import messages_to_openai_dicts
from alancode.backends.base import (
    LLMBackend,
    StreamError,
    StreamMessageDelta,
    StreamMessageStart,
    StreamTextDelta,
    StreamThinkingDelta,
    StreamToolUseInputDelta,
    StreamToolUseStart,
    StreamToolUseStop,
    ToolSchema,
)
from alancode.api.errors import (
    InvalidToolCallError,
    ServerError,
    classify_error,
    is_prompt_too_long,
)
from alancode.api.retry import stream_with_retry
from alancode.api.cost_tracker import CostTracker
from alancode.budget import ConfigError, clamp_output_budget, resolve_context_budget
from alancode.tools.base import Tool, ToolUseContext
from alancode.tools.registry import tools_to_schemas
from alancode.tools.orchestration import run_tools
from alancode.compact.compact_truncate import compaction_truncate_tool_results
from alancode.compact.compact_clear import compaction_clear_tool_results
from alancode.compact.compact_auto import compaction_auto
from alancode.compact.hard_truncate import (
    HardTruncationResult,
    build_hard_truncation_result as _build_hard_truncation_result,
    hard_truncate_messages,
)
from alancode.tools.text_tool_parser import (
    MAX_TEXT_TOOL_RETRIES,
    ParseResult,
    ToolCallFormat,
    _extract_thinking,
    extract_tool_calls_from_text,
    get_format,
)
from alancode.query.state import LoopState
from alancode.settings import SETTINGS_DEFAULTS
from alancode.skills.tool_filter import filter_tools_for_skill
from alancode.utils.tokens import predicted_next_call_tokens

logger = logging.getLogger(__name__)

_hard_truncate_fallback = hard_truncate_messages
MAX_NATIVE_TOOL_RETRIES = 2

TRUNCATION_NOTICE = (
    "<system-reminder>\n"
    "The generation above was cut off because it reached the output token "
    "budget. It is unfinished, and any tool call inside it was NOT executed. "
    "The budget is fixed and will not grow, so content that does not fit in "
    "one generation has to be produced over several turns.\n"
    "</system-reminder>"
)

CUT_CALLS_MARKER = (
    "[{n} tool call(s) cut off by the output token limit were removed; none ran.]"
)

EMPTY_RESPONSE_NUDGE = (
    "Your previous response contained no visible answer or tool call - the "
    "output was spent entirely on reasoning, and reasoning is NOT preserved "
    "between turns. Reply now with (1) a brief visible summary of your "
    "current plan and state, so it persists in the conversation, then (2) "
    "the answer or tool call."
)

CARRIED_REASONING_CUT_MARKER = "[earlier reasoning omitted]\n"

EMPTY_RESPONSE_NUDGE_REASONING_KEPT = (
    "Your previous response contained no visible answer or tool call - the "
    "output was spent entirely on reasoning. That reasoning is shown above "
    "and stays visible until your next tool call: do not redo it. Reply now "
    "with the answer or tool call."
)

# Under persist_thinking the chat template decides whether the model sees its
# reasoning, so neither wording above holds.
EMPTY_RESPONSE_NUDGE_REASONING_SENT = (
    "Your previous response contained no visible answer or tool call. "
    "Reply now with the answer or tool call."
)

NO_VERBALIZE_REMINDER = (
    "<system-reminder>\n"
    "Your last response called tools without any visible text. "
    "Reasoning is not preserved between turns, so state briefly "
    "what you are doing and why alongside your tool calls.\n"
    "</system-reminder>"
)

NO_VERBALIZE_REMINDER_REASONING_SENT = (
    "<system-reminder>\n"
    "Your last response called tools without any visible text. "
    "State briefly what you are doing and why alongside your tool calls.\n"
    "</system-reminder>"
)


def _carry_pending_reasoning(
    messages: list[Message], max_chars: int,
) -> list[Message]:
    """Show the model the reasoning of every reply made since its last tool
    call, each cut to its last ``max_chars`` unless the reply was cut at the
    output limit (the model is mid-plan, and the output limit already bounds
    it). Recomputed on each call, so a later tool call takes it out again;
    the stored messages are not touched."""
    last_call = max(
        (
            i for i, m in enumerate(messages)
            if isinstance(m, AssistantMessage) and m.has_tool_use
        ),
        default=-1,
    )
    view: list[Message] = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, AssistantMessage):
            view.append(msg)
            continue
        length_cut = msg.stop_reason == "max_tokens" or msg.api_error == "max_output_tokens"
        content: list[AssistantContentBlock] = []
        for block in msg.content:
            if isinstance(block, CarriedReasoningBlock):
                continue
            if i > last_call and isinstance(block, ThinkingBlock) and block.thinking:
                kept = block.thinking
                if len(kept) > max_chars and not length_cut:
                    kept = CARRIED_REASONING_CUT_MARKER + kept[-max_chars:]
                content.append(CarriedReasoningBlock(text=f"<think>{kept}</think>"))
            content.append(block)
        if len(content) == len(msg.content) and all(
            a is b for a, b in zip(content, msg.content)
        ):
            view.append(msg)
        else:
            view.append(dataclasses.replace(msg, content=content))
    return view


# ---------------------------------------------------------------------------
# System reminders — injected between iterations as <system-reminder> messages
# ---------------------------------------------------------------------------


def _build_turn_reminders(context: ToolUseContext) -> list[UserMessage]:
    """Build system reminders injected once at the start of each turn.

    Contains: current date + time (to the minute).
    These complement the system prompt's date (which is fixed for the session).
    Marked hide_in_ui=True. Can be safely dropped during compaction.
    """
    now = datetime.now(timezone.utc).astimezone()
    date_str = now.strftime("%Y-%m-%d %H:%M")

    reminder_text = (
        "<system-reminder>\n"
        f"# currentDateTime\nCurrent date and time: {date_str}\n"
        "</system-reminder>"
    )
    return [create_user_message(reminder_text, hide_in_ui=True)]

def _first_call_is_written(
    content: list[AssistantContentBlock], call_format: ToolCallFormat,
) -> bool:
    """Whether the reply streamed so far holds the one call its format runs.

    Text counts as visible only once reasoning is known to be over: sent on
    its own channel, or closed inline. Until then a fenced block may be a
    draft, which Phase 5.25 files under thinking.
    """
    text = "".join(b.text for b in content if isinstance(b, TextBlock))
    if not any(isinstance(b, ThinkingBlock) for b in content):
        if "</think>" not in text:
            return False
        text = _extract_thinking(text)[1]
    return call_format.first_call_is_complete(text)


def _effective_tools(params: "QueryParams") -> list[Tool]:
    if params.context.active_skill_filter:
        return filter_tools_for_skill(params.tools, params.context.active_skill_filter)
    return params.tools


def _drain_message_queue(msg_queue) -> list[UserMessage]:
    """Drain queued messages from inject_message() into user messages.

    Accepts either a ``queue.SimpleQueue`` or a plain list.
    Messages are consumed and wrapped as user messages.
    """
    if msg_queue is None:
        return []

    messages: list[UserMessage] = []
    if isinstance(msg_queue, queue.SimpleQueue):
        while not msg_queue.empty():
            try:
                text = msg_queue.get_nowait()
                messages.append(create_user_message(text))
            except queue.Empty:
                break
    elif isinstance(msg_queue, list):
        while msg_queue:
            text = msg_queue.pop(0)
            messages.append(create_user_message(text))

    return messages


# ---------------------------------------------------------------------------
# Query parameters
# ---------------------------------------------------------------------------


@dataclass
class QueryParams:
    """Parameters for the query loop."""
    messages: list[Message]
    system_prompt: list[str]
    backend: LLMBackend
    tools: list[Tool]
    context: ToolUseContext
    cost_tracker: CostTracker
    model: str | None = None
    system_static_boundary: int = 0
    max_iterations_per_turn: int | None = None
    max_output_tokens: int | None = None
    # Embedded agents should receive only caller-controlled conversation data.
    programmatic: bool = False
    # Memory mode
    memory_mode: str = "on"  # "on", "off", "intensive"
    # Permission callback
    permission_callback: Any = None  # async fn(tool, input, context) -> PermissionResult
    # Abort signal
    abort_event: asyncio.Event | None = None
    # Queued messages from ask_while_running / inject_message (shared list reference)
    message_queue: list[str] | None = None
    # Full settings dict (all parameters, flat)
    settings: dict = None  # type: ignore[assignment]
    # Seed values for the pre-call token estimate: the last API call's
    # reported usage (persisted across resume). Zero on a fresh agent.
    last_input_tokens_seed: int = 0
    last_output_tokens_seed: int = 0
    # LLM perspective callback (called with api_messages_dicts before each API call)
    llm_perspective_callback: Any = None  # Callable[[list[dict]], None] | None

    def __post_init__(self):
        if self.settings is None:
            self.settings = dict(SETTINGS_DEFAULTS)



# ---------------------------------------------------------------------------
# The agentic loop
# ---------------------------------------------------------------------------


def _record_completed_call(
    params: QueryParams,
    state: LoopState,
    usage: Usage,
    model: str | None,
) -> None:
    """Persist known usage and calibrate estimates for one model call.

    Successful responses can immediately continue into a corrective retry
    (malformed text tools or an empty-response nudge). Recording at the stream
    boundary ensures those calls are not lost before response reinterpretation.
    """
    params.cost_tracker.add_usage(usage, model or "")
    if usage.input_tokens > 0:
        state.last_input_tokens = usage.input_tokens
        state.last_output_tokens = usage.output_tokens
        state.messages_len_at_last_call = len(state.messages)
    else:
        # No usage reported (a reply ended by stop_at_first_call): the
        # previous floor describes an older payload.
        state.last_input_tokens = 0
        state.last_output_tokens = 0


async def query_loop(params: QueryParams) -> AsyncGenerator[QueryYield, None]:
    """The main agentic loop. Yields stream events and messages.

    The caller iterates this generator to completion. Each iteration of the
    inner while-loop corresponds to one LLM round-trip (possibly followed by
    tool execution).
    """
    state = LoopState(
        messages=list(params.messages),
        last_input_tokens=params.last_input_tokens_seed,
        last_output_tokens=params.last_output_tokens_seed,
        messages_len_at_last_call=(
            len(params.messages) if params.last_input_tokens_seed > 0 else 0
        ),
    )

    # -- Per-turn budget resolution ------------------------------------
    # Model geometry and settings are fixed for the whole turn, so every
    # derived limit (threshold, clear target, blocking, caps) is resolved
    # once here. See alancode/budget.py for the DAG.
    model_info = params.backend.get_model_info(params.model)
    try:
        budget = resolve_context_budget(model_info, params.settings)
    except ConfigError as e:
        yield create_assistant_error_message(
            "Invalid context/budget configuration.", error_details=str(e),
        )
        return
    threshold_tokens = budget.threshold_compaction
    blocking_limit = budget.max_context_size_allowed

    # -- Floor check (once per turn: inputs are fixed) -----------------
    # System prompt + tool schemas are sent on every call and cannot be
    # compacted. If they alone exceed the blocking limit, the turn is
    # unwinnable regardless of the conversation - fail fast with a
    # diagnosis instead of letting Phase 3 give misleading /compact advice.
    tool_schemas_for_floor = [
        t.to_schema() if hasattr(t, "to_schema") else t for t in params.tools
    ]
    floor_tokens = predicted_next_call_tokens(
        params.model,
        [],
        system=params.system_prompt,
        tools=tool_schemas_for_floor,
        last_input_tokens=0,
        last_output_tokens=0,
        new_messages_since_last_call=None,
    )
    if floor_tokens >= blocking_limit:
        yield create_assistant_error_message(
            f"Context window {budget.context_window} is too small "
            f"for this configuration.",
            error_details=(
                f"System prompt + tool schemas alone need "
                f"{floor_tokens} tokens, but the blocking limit is "
                f"{blocking_limit} ({budget.context_window} CW - "
                f"{budget.max_output_tokens} output budget - "
                f"{budget.safety_margin} margin). "
                f"Use a model with a larger context window."
            ),
        )
        return

    iteration = 0
    # Stored reasoning is in the payload only under persist_thinking.
    counts_thinking = bool(params.settings.get(
        "persist_thinking", SETTINGS_DEFAULTS["persist_thinking"],
    ))
    carries_reasoning = not counts_thinking and bool(
        params.settings.get("carry_reasoning_until_call")
    )

    while True:
        # -- Phase 1: Check abort ----------------------------------------
        if params.abort_event and params.abort_event.is_set():
            yield create_user_interruption_message(tool_use=False)
            return

        yield RequestStartEvent()

        # -- Phase 1.5: Inject system reminders --------------------------
        injected: list[UserMessage] = []

        # Turn reminders (date+time): only on the first iteration of the turn
        if iteration == 0 and not params.programmatic:
            for reminder in _build_turn_reminders(params.context):
                injected.append(reminder)
                yield reminder

        # Queued messages from inject_message(): every iteration
        for queued_msg in _drain_message_queue(params.message_queue):
            injected.append(queued_msg)
            yield queued_msg

        if injected:
            state.messages = state.messages + injected

        # -- Phase 2: Message preparation (compaction pipeline) ----------
        messages_for_query = get_messages_after_compact_boundary(state.messages)
        if carries_reasoning:
            messages_for_query = _carry_pending_reasoning(
                messages_for_query, budget.tool_result_cap_chars,
            )
        fallback_result: HardTruncationResult | None = None

        # Layer A: per-result size cap (always on, middle-out truncation)
        a_truncated = 0
        if params.settings.get("compaction_truncate_enabled", True):
            messages_for_query, a_truncated = compaction_truncate_tool_results(
                messages_for_query, max_chars=budget.tool_result_cap_chars,
            )

        # Layer B: damage control - clear old tool results down to the
        # clear target G (strictly above the compaction threshold T, so B
        # can never pre-empt Layer C, the information-preserving path).
        # Inactive in normal operation; fires only when C failed or could
        # not keep up.
        b_tokens_saved = 0
        if params.settings.get("compaction_clear_enabled", True):
            pre_clear_tokens = predicted_next_call_tokens(
                params.model,
                messages_for_query,
                include_thinking=counts_thinking,
                system=params.system_prompt,
                tools=[t.to_schema() if hasattr(t, "to_schema") else t for t in params.tools],
                last_input_tokens=0 if a_truncated else state.last_input_tokens,
                last_output_tokens=0 if a_truncated else state.last_output_tokens,
                new_messages_since_last_call=(
                    state.messages[state.messages_len_at_last_call:]
                    if state.last_input_tokens and not a_truncated
                    else None
                ),
            )
            messages_for_query, b_tokens_saved = compaction_clear_tool_results(
                messages_for_query,
                clear_target_tokens=budget.tool_result_clear_target,
                current_tokens=pre_clear_tokens,
            )
            if b_tokens_saved > 0:
                yield create_compact_clear_boundary_message(
                    trigger="auto",
                    pre_tokens=pre_clear_tokens,
                    tokens_saved=b_tokens_saved,
                    compacted_tool_ids=[],
                    cleared_attachment_uuids=[],
                )

        # Layer C: compaction_auto (summarize if at/over the threshold).
        # Pre-call token estimate: max(usage_based, full_estimate), where
        # usage_based = last call's exact usage + estimate of the delta.
        # When Layer A or B just removed content, the last call's usage
        # still counts it - the floor is stale - so we trust only the
        # direct estimate of the actual post-A/B payload.
        layers_modified = a_truncated > 0 or b_tokens_saved > 0
        seed_input, seed_output = (
            (0, 0)
            if layers_modified
            else (state.last_input_tokens, state.last_output_tokens)
        )
        new_since_last = (
            state.messages[state.messages_len_at_last_call :]
            if seed_input > 0
            else None
        )
        current_tokens = predicted_next_call_tokens(
            params.model,
            messages_for_query,
            include_thinking=counts_thinking,
            system=params.system_prompt,
            tools=[t.to_schema() if hasattr(t, "to_schema") else t for t in params.tools],
            last_input_tokens=seed_input,
            last_output_tokens=seed_output,
            new_messages_since_last_call=new_since_last,
        )
        if params.settings.get("compaction_auto_enabled", True) and current_tokens >= threshold_tokens:
            # Check circuit breaker
            failures = (state.auto_compact_tracking or {}).get("consecutive_failures", 0)
            max_failures = params.settings.get("max_consecutive_compact_failures", 3)
            if failures >= max_failures:
                fallback_result = _build_hard_truncation_result(
                    messages_for_query,
                    target_tokens=int(threshold_tokens * 0.8),
                    failures=failures,
                    include_thinking=counts_thinking,
                    model=params.model,
                )
            else:
                logger.info("Auto-compaction triggered")
                try:
                    result = await compaction_auto(
                        messages_for_query,
                        params.backend,
                        model=params.model,
                        memory_mode=params.memory_mode,
                        settings=params.settings,
                        budget=budget,
                        cost_tracker=params.cost_tracker,
                        current_tokens=current_tokens,
                        system_prompt=params.system_prompt,
                        tools=_effective_tools(params),
                        system_static_boundary=params.system_static_boundary,
                    )
                    if result:
                        # Yield compaction artefacts so the caller can display/store them
                        yield result.boundary_message
                        for msg in result.summary_messages:
                            yield msg
                        # Messages injected this iteration have not been
                        # answered yet: they follow the summary verbatim.
                        messages_for_query = (
                            [result.boundary_message] + result.summary_messages + injected
                        )
                        # The payload was just replaced wholesale - the
                        # usage floor is stale for Phase 3 too.
                        layers_modified = True
                        # Update tracking
                        state.auto_compact_tracking = {
                            "compacted": True,
                            "turn_counter": 0,
                            "consecutive_failures": 0,
                        }
                    else:
                        state.auto_compact_tracking = {
                            "compacted": False,
                            "turn_counter": 0,
                            "consecutive_failures": failures + 1,
                        }
                except Exception as e:
                    logger.warning("Auto-compact failed: %s", e)
                    state.auto_compact_tracking = {
                        "compacted": False,
                        "turn_counter": 0,
                        "consecutive_failures": failures + 1,
                    }

        # -- Phase 3: Blocking limit check -------------------------------
        # Same staleness rule as above: after any A/B/C modification this
        # iteration, the last call's usage no longer describes the payload.
        seed_input, seed_output = (
            (0, 0)
            if layers_modified
            else (state.last_input_tokens, state.last_output_tokens)
        )
        current_tokens = predicted_next_call_tokens(
            params.model,
            messages_for_query,
            include_thinking=counts_thinking,
            system=params.system_prompt,
            tools=[t.to_schema() if hasattr(t, "to_schema") else t for t in params.tools],
            last_input_tokens=seed_input,
            last_output_tokens=seed_output,
            new_messages_since_last_call=None,
        )

        # If the request still cannot legally be sent, use the deterministic
        # fallback now instead of ending the turn. A request over the blocking
        # limit cannot wait for later turns. This must not be gated on
        # compaction having FAILED: a summary that succeeds and still leaves the
        # payload over the limit is just as fatal, and that path used to fall
        # through to the blocking error and kill the session.
        if fallback_result is None and current_tokens >= blocking_limit:
            failures = (state.auto_compact_tracking or {}).get(
                "consecutive_failures", 1,
            )
            fallback_result = _build_hard_truncation_result(
                messages_for_query,
                target_tokens=int(threshold_tokens * 0.8),
                failures=failures,
                include_thinking=counts_thinking,
                model=params.model,
            )

        if fallback_result is not None:
            for fallback_message in fallback_result.messages:
                yield fallback_message
            messages_for_query = fallback_result.messages
            layers_modified = True
            state.auto_compact_tracking = {
                "compacted": False,
                "turn_counter": 0,
                "consecutive_failures": 0,
            }
            current_tokens = predicted_next_call_tokens(
                params.model,
                messages_for_query,
                include_thinking=counts_thinking,
                system=params.system_prompt,
                tools=[
                    t.to_schema() if hasattr(t, "to_schema") else t
                    for t in params.tools
                ],
            )
            logger.warning(
                "Compaction fallback hard-truncated %d message(s)",
                fallback_result.dropped_count,
            )

        if current_tokens >= blocking_limit:
            yield create_assistant_error_message(
                "Conversation too long. Please run /compact or start a new session."
            )
            return

        # -- Phase 4: API call (streaming) -------------------------------
        api_messages = normalize_messages_for_api(messages_for_query)
        api_messages_dicts = messages_to_openai_dicts(
            api_messages,
            include_thinking=counts_thinking,
            text_dialect=bool(params.settings.get("tool_call_format")),
        )

        # Notify LLM perspective observers (GUI)
        if params.llm_perspective_callback:
            params.llm_perspective_callback(api_messages_dicts, params.system_prompt)

        # Model-invoked skills may restrict the tool set for the rest of
        # the turn (see ToolUseContext.active_skill_filter).
        effective_tools = _effective_tools(params)

        # Don't pass tool schemas to the backend when using text-based
        # tool calling — tools are communicated via the system prompt instead.
        # Text formats also define stop sequences that end generation the
        # moment a tool call is complete (one call per turn).
        format_stop_sequences: list[str] | None = None
        if params.settings.get("tool_call_format"):
            tool_schemas = []
            format_stop_sequences = list(
                get_format(params.settings["tool_call_format"]).stop_sequences
            ) or None
        else:
            tool_schemas = [
                ToolSchema(**s) for s in tools_to_schemas(effective_tools)
            ]

        requested_max_tokens = (
            budget.max_output_tokens
        )
        max_tokens = clamp_output_budget(
            budget, current_tokens, requested_max_tokens,
        )

        # Accumulators for the streamed response
        assistant_content: list[AssistantContentBlock] = []
        tool_use_blocks: list[ToolUseBlock] = []
        current_usage = Usage()
        current_model = params.model
        stop_reason: str | None = None
        request_id: str | None = None

        first_call_format = (
            get_format(params.settings["tool_call_format"])
            if params.settings.get("tool_call_format")
            and params.settings.get("stop_at_first_call", True)
            else None
        )
        response_stream = stream_with_retry(
            params.backend,
            api_messages_dicts,
            params.system_prompt,
            tool_schemas,
            model=params.model,
            max_tokens=max_tokens,
            stop_sequences=format_stop_sequences,
            system_static_boundary=params.system_static_boundary,
        )

        try:
            async for event in response_stream:
                # --- StreamMessageStart ---
                if isinstance(event, StreamMessageStart):
                    current_model = event.model
                    request_id = event.request_id
                    if event.usage:
                        current_usage = usage_from_stream(event.usage)

                # --- Text delta ---
                elif isinstance(event, StreamTextDelta):
                    if assistant_content and isinstance(assistant_content[-1], TextBlock):
                        assistant_content[-1].text += event.text
                    else:
                        assistant_content.append(TextBlock(text=event.text))
                    # Yield a virtual message for real-time display
                    yield AssistantMessage(
                        content=[TextBlock(text=event.text)],
                        model=current_model,
                        hide_in_api=True,
                    )
                    # Nothing written after the call can change the turn:
                    # stop reading, which ends the server's generation.
                    if first_call_format is not None and _first_call_is_written(
                        assistant_content, first_call_format,
                    ):
                        stop_reason = "end_turn"
                        break

                # --- Tool use lifecycle ---
                elif isinstance(event, StreamToolUseStart):
                    pass  # Start tracked via StreamToolUseStop

                elif isinstance(event, StreamToolUseInputDelta):
                    pass  # Partial JSON tracked via StreamToolUseStop

                elif isinstance(event, StreamToolUseStop):
                    block = ToolUseBlock(
                        id=event.id, name=event.name, input=event.input
                    )
                    assistant_content.append(block)
                    tool_use_blocks.append(block)

                # --- Thinking delta ---
                elif isinstance(event, StreamThinkingDelta):
                    if assistant_content and isinstance(assistant_content[-1], ThinkingBlock):
                        assistant_content[-1].thinking += event.thinking
                    else:
                        assistant_content.append(ThinkingBlock(thinking=event.thinking))
                    # Yield a virtual message for real-time thinking display
                    yield AssistantMessage(
                        content=[ThinkingBlock(thinking=event.thinking)],
                        model=current_model,
                        hide_in_api=True,
                    )

                # --- Message-level metadata ---
                elif isinstance(event, StreamMessageDelta):
                    stop_reason = event.stop_reason
                    if event.usage:
                        current_usage.accumulate(usage_from_stream(event.usage))

                # --- Stream error ---
                elif isinstance(event, StreamError):
                    yield create_assistant_error_message(
                        event.error, api_error=event.error_type
                    )
                    return

        except InvalidToolCallError as e:
            # A provider may report input/cache usage in StreamMessageStart
            # before discovering malformed tool JSON. Preserve whatever it
            # reported even though no executable assistant message exists.
            _record_completed_call(
                params, state, current_usage, current_model,
            )
            if state.native_tool_retries < MAX_NATIVE_TOOL_RETRIES:
                state.native_tool_retries += 1
                logger.warning(
                    "Malformed native tool call (retry %d/%d): %s",
                    state.native_tool_retries,
                    MAX_NATIVE_TOOL_RETRIES,
                    e,
                )
                feedback = create_user_message(
                    "Your previous native tool call could not be executed: "
                    f"{e} Return the tool call again with a valid JSON object "
                    "for its arguments.",
                    hide_in_ui=False,
                )
                yield feedback
                state.messages = list(messages_for_query) + [feedback]
                state.transition = "native_tool_retry"
                continue

            logger.error(
                "Native tool call retries exhausted (%d): %s",
                MAX_NATIVE_TOOL_RETRIES,
                e,
            )
            error_msg = create_assistant_error_message(
                str(e), api_error="invalid_tool_call"
            )
            # Surface the final malformed call's reported usage so the outer
            # agent updates last_usage and persists the next-turn estimate
            # seed, not only the cumulative CostTracker total.
            error_msg.usage = current_usage
            yield error_msg
            return

        except Exception as e:
            partial_response = bool(
                getattr(e, "alan_response_content_yielded", False)
            )
            context_failure = (
                is_prompt_too_long(str(e)) and not partial_response
            )
            opaque_server_failure = (
                isinstance(e, ServerError) and not partial_response
            )
            if (
                (context_failure or opaque_server_failure)
                and not state.has_attempted_emergency_compact
            ):
                reason = (
                    "prompt too long"
                    if context_failure
                    else "persistent HTTP 5xx may hide a context overflow"
                )
                logger.info("Emergency compaction triggered (%s)", reason)
                state.has_attempted_emergency_compact = True
                try:
                    emergency_result = await compaction_auto(
                        messages_for_query,
                        params.backend,
                        model=params.model,
                        memory_mode=params.memory_mode,
                        settings=params.settings,
                        budget=budget,
                        cost_tracker=params.cost_tracker,
                        current_tokens=current_tokens,
                        system_prompt=params.system_prompt,
                        tools=_effective_tools(params),
                        system_static_boundary=params.system_static_boundary,
                    )
                    if emergency_result:
                        yield emergency_result.boundary_message
                        for msg in emergency_result.summary_messages:
                            yield msg
                        state.messages = (
                            [emergency_result.boundary_message]
                            + emergency_result.summary_messages
                            + injected
                        )
                        state.transition = "emergency_compact_retry"
                        continue
                except Exception as compact_error:
                    logger.warning(
                        "Emergency compaction failed: %s", compact_error,
                    )

            logger.error("Query error: %s", e)
            yield create_assistant_error_message(
                str(e), api_error=classify_error(e),
            )
            return

        finally:
            await response_stream.aclose()

        # The backend stream completed normally. Account exactly once before
        # response parsing, because several semantic recovery paths below
        # yield an intermediate assistant and immediately continue.
        _record_completed_call(params, state, current_usage, current_model)

        # -- Phase 5: Build final assistant message ----------------------
        assistant_msg = AssistantMessage(
            content=assistant_content,
            model=current_model,
            stop_reason=stop_reason,
            usage=current_usage,
            request_id=request_id,
        )
        # -- Phase 5.25: Extract thinking from text -------------------------
        # Some models (e.g. Qwen3 thinking variants via Ollama/LiteLLM) embed
        # <think>...</think> in the text content instead of using separate
        # thinking events. Extract it into a ThinkingBlock.
        thinking_source = (
            "server"
            if any(isinstance(b, ThinkingBlock) for b in assistant_content)
            else "none"
        )
        think_close_seen: bool | None = None
        if not any(isinstance(b, ThinkingBlock) for b in assistant_content):
            full_text_for_thinking = "".join(
                b.text for b in assistant_content if isinstance(b, TextBlock)
            )
            if "<think>" in full_text_for_thinking or "</think>" in full_text_for_thinking:
                thinking_source = "inline"
                think_close_seen = "</think>" in full_text_for_thinking
                thinking_text, remaining_text = _extract_thinking(full_text_for_thinking)
                if thinking_text:
                    new_blocks: list[AssistantContentBlock] = [
                        ThinkingBlock(thinking=thinking_text),
                    ]
                    if remaining_text:
                        new_blocks.append(TextBlock(text=remaining_text))
                    # Preserve non-text blocks (tool_use, etc.)
                    for b in assistant_content:
                        if not isinstance(b, TextBlock):
                            new_blocks.append(b)
                    assistant_content = new_blocks
                    assistant_msg = AssistantMessage(
                        content=assistant_content,
                        model=current_model,
                        stop_reason=stop_reason,
                        usage=current_usage,
                        request_id=request_id,
                    )

        # -- Phase 5.5: Text-based tool call extraction --------------------
        # If the model doesn't support native tool calling, extract tool
        # calls from the text output using the configured format parser.
        # On malformed tool calls, feed back an error and let the model retry.
        tool_call_format = params.settings.get("tool_call_format")
        if (
            tool_call_format
            and not tool_use_blocks
        ):
            full_text = "".join(
                b.text for b in assistant_content if isinstance(b, TextBlock)
            )
            full_thinking = "".join(
                b.thinking
                for b in assistant_content
                if isinstance(b, ThinkingBlock)
            )
            # A stop sequence strips the call's closing marker; restore it.
            # Never on max_tokens: a length-truncated call must not parse.
            fmt_obj = get_format(tool_call_format)
            if fmt_obj.stop_sequences and stop_reason != "max_tokens":
                if full_text:
                    full_text = fmt_obj.repair_stop_truncation(full_text)
                if full_thinking:
                    full_thinking = fmt_obj.repair_stop_truncation(full_thinking)
            parse_source: str | None = None
            parse_result = None
            if full_text:
                parse_source = "text"
                parse_result = extract_tool_calls_from_text(
                    full_text, format=tool_call_format,
                )

            # Some OpenAI-compatible reasoning models put their textual
            # tool-call protocol in reasoning_content instead of content.
            # Inspect thinking only when normal text did not already contain
            # a call (or a malformed attempt), and keep it as ThinkingBlock
            # content so private reasoning never leaks into the final answer.
            if (
                full_thinking
                and get_format(tool_call_format).parse_thinking
                and (
                    parse_result is None
                    or (not parse_result.tool_calls and not parse_result.error)
                )
            ):
                thinking_result = extract_tool_calls_from_text(
                    full_thinking, format=tool_call_format, source="thinking",
                )
                if thinking_result.tool_calls or thinking_result.error:
                    parse_source = "thinking"
                    parse_result = thinking_result

            # A reply that ends inside its reasoning, on a call and with
            # nothing visible, has written its action in the wrong channel.
            if (
                full_thinking
                and not full_text.strip()
                and stop_reason != "max_tokens"
                and params.settings.get("run_reasoning_closing_call", True)
                and (parse_result is None or not parse_result.tool_calls)
            ):
                closing = fmt_obj.closing_call(full_thinking)
                if closing is not None:
                    parse_source = "thinking"
                    parse_result = ParseResult(
                        tool_calls=[closing],
                        cleaned_text=full_thinking.replace(
                            closing.raw_match, "",
                        ).strip(),
                    )

            if parse_result is not None:

                if parse_result.tool_calls:
                    logger.info(
                        "Extracted %d tool call(s) from %s (format=%s)",
                        len(parse_result.tool_calls), parse_source,
                        tool_call_format,
                    )
                    new_content: list[AssistantContentBlock] = []
                    if parse_source == "thinking":
                        remaining_thinking = "\n\n".join(
                            part
                            for part in (
                                parse_result.thinking,
                                parse_result.cleaned_text,
                            )
                            if part
                        )
                        if remaining_thinking:
                            new_content.append(
                                ThinkingBlock(thinking=remaining_thinking)
                            )
                        new_content.extend(
                            block
                            for block in assistant_content
                            if not isinstance(block, ThinkingBlock)
                        )
                    else:
                        new_content.extend(
                            block
                            for block in assistant_content
                            if not isinstance(block, TextBlock)
                        )
                        if parse_result.thinking:
                            new_content.append(
                                ThinkingBlock(thinking=parse_result.thinking)
                            )
                        if parse_result.cleaned_text:
                            new_content.append(
                                TextBlock(text=parse_result.cleaned_text)
                            )
                    # A single-tool agent never drops a call over a garbled
                    # tool name - Kimi K2 emits opaque function-ids
                    # (text_de60e4f6) instead of the tool's name.
                    if len(effective_tools) == 1:
                        only_tool = effective_tools[0]
                        known_names = {
                            only_tool.name, *getattr(only_tool, "aliases", []),
                        }
                        for pc in parse_result.tool_calls:
                            if pc.name not in known_names:
                                logger.info(
                                    "Remapping unknown tool %r to the only "
                                    "registered tool %r", pc.name, only_tool.name,
                                )
                                pc.name = only_tool.name
                    for pc in parse_result.tool_calls:
                        call_id = f"text_{uuid.uuid4().hex[:8]}"
                        block = ToolUseBlock(
                            id=call_id,
                            name=pc.name,
                            input=pc.input,
                            raw_text=pc.raw_match,
                        )
                        new_content.append(block)
                        tool_use_blocks.append(block)

                    assistant_msg = AssistantMessage(
                        content=new_content,
                        model=current_model,
                        stop_reason=stop_reason,
                        usage=current_usage,
                        request_id=request_id,
                    )

                elif parse_result.error and stop_reason != "max_tokens":
                    # Model attempted a tool call but used wrong format.
                    # Feed back the error and retry (up to MAX_TEXT_TOOL_RETRIES).
                    # Not on a length truncation: a cut-off response can
                    # pattern-match a malformed call, and the Phase 7 length
                    # recovery must handle it, not a format-error retry.
                    retry_count = getattr(state, "_text_tool_retries", 0)
                    if retry_count < MAX_TEXT_TOOL_RETRIES:
                        state._text_tool_retries = retry_count + 1  # type: ignore[attr-defined]
                        logger.warning(
                            "Malformed text tool call (retry %d/%d): %s",
                            retry_count + 1, MAX_TEXT_TOOL_RETRIES,
                            parse_result.error[:100],
                        )
                        # Yield the malformed assistant message + error feedback
                        yield assistant_msg
                        error_msg = create_user_message(
                            parse_result.error,
                            hide_in_ui=False,
                        )
                        yield error_msg
                        state.messages = list(messages_for_query) + [assistant_msg, error_msg]
                        state.transition = "text_tool_retry"
                        continue
                    else:
                        logger.error("Text tool call retries exhausted (%d)", MAX_TEXT_TOOL_RETRIES)

                elif (
                    parse_source == "text"
                    and (
                        parse_result.thinking
                        or parse_result.cleaned_text != full_text
                    )
                ):
                    # No tool calls but thinking was extracted or text changed — rebuild
                    rebuilt_content: list[AssistantContentBlock] = [
                        block
                        for block in assistant_content
                        if not isinstance(block, TextBlock)
                    ]
                    if parse_result.thinking:
                        thinking_source = "inline"
                        rebuilt_content.append(ThinkingBlock(thinking=parse_result.thinking))
                    if parse_result.cleaned_text:
                        rebuilt_content.append(TextBlock(text=parse_result.cleaned_text))
                    assistant_msg = AssistantMessage(
                        content=rebuilt_content,
                        model=current_model,
                        stop_reason=stop_reason,
                        usage=current_usage,
                        request_id=request_id,
                    )

        # A response with no visible action - whether wholly empty or containing
        # only private reasoning (including inline <think> content) - must not
        # look like successful completion. Run this after text-tool parsing so
        # a tool call buried in reasoning still gets a chance to execute.
        has_visible_text = any(
            isinstance(block, TextBlock) and block.text.strip()
            for block in assistant_msg.content
        )
        has_thinking = any(
            isinstance(block, ThinkingBlock) for block in assistant_msg.content
        )
        if not has_visible_text and not tool_use_blocks:
            detail = "reasoning but " if has_thinking else ""
            logger.warning(
                "Model returned %sno visible answer or tool call "
                "(stop_reason=%s, thinking_chars=%d, thinking_source=%s, "
                "think_close_seen=%s)",
                detail, stop_reason,
                sum(
                    len(b.thinking)
                    for b in assistant_msg.content
                    if isinstance(b, ThinkingBlock)
                ),
                thinking_source, think_close_seen,
            )
            # Nudge and retry in-send before surfacing. Not on a length
            # truncation: the Phase 7 length recovery owns that case.
            empty_retry_limit = params.settings.get("empty_response_retries") or 0
            empty_retry_count = getattr(state, "_empty_response_retries", 0)
            if stop_reason != "max_tokens" and empty_retry_count < empty_retry_limit:
                state._empty_response_retries = empty_retry_count + 1  # type: ignore[attr-defined]
                yield assistant_msg
                if counts_thinking:
                    nudge_text = EMPTY_RESPONSE_NUDGE_REASONING_SENT
                elif carries_reasoning and has_thinking:
                    nudge_text = EMPTY_RESPONSE_NUDGE_REASONING_KEPT
                else:
                    nudge_text = EMPTY_RESPONSE_NUDGE
                nudge_msg = create_user_message(nudge_text, hide_in_ui=False)
                yield nudge_msg
                state.messages = list(messages_for_query) + [assistant_msg, nudge_msg]
                state.transition = "empty_response_retry"
                continue
            assistant_msg.content.append(
                TextBlock(
                    text=(
                        f"Model returned {detail}no visible answer or tool call."
                    )
                )
            )
            # Distinct signal, deliberately NOT is_api_error_message: the
            # backend answered fine; the model just never acted. api_error
            # carries the machine-readable marker for callers to route on,
            # and keeps the notice out of the model's view (normalization).
            assistant_msg.api_error = EMPTY_RESPONSE_ERROR

        # A cut reply's tool calls never run (Phase 7). A count stands in for
        # them, so a degenerate burst (hundreds of calls) does not ride along
        # in every later request.
        if tool_use_blocks and (
            stop_reason == "max_tokens"
            or assistant_msg.api_error == "max_output_tokens"
        ):
            assistant_msg.content = [
                block for block in assistant_msg.content
                if not isinstance(block, ToolUseBlock)
            ] + [TextBlock(text=CUT_CALLS_MARKER.format(n=len(tool_use_blocks)))]
            tool_use_blocks = []

        # Yield the (possibly rebuilt) assistant message
        yield assistant_msg

        # -- Phase 6: Check abort after yielding the response ------------
        if params.abort_event and params.abort_event.is_set():
            for block in tool_use_blocks:
                yield create_tool_result_message(
                    tool_use_id=block.id,
                    content="Tool execution was interrupted before it started.",
                    is_error=True,
                    source_tool_assistant_uuid=assistant_msg.uuid,
                )
            yield create_user_interruption_message(
                tool_use=bool(tool_use_blocks),
            )
            return

        # -- Phase 7: Length-truncation recovery / completion ------------
        if stop_reason == "max_tokens" or assistant_msg.api_error == "max_output_tokens":
            # A truncated response's tool calls cannot be trusted -- the
            # last one may be cut mid-argument yet still parse as complete
            # (text formats tolerate a missing closing tag) -- so none ran;
            # they were replaced by CUT_CALLS_MARKER above.
            # Consecutive truncations only: Phase 10 clears the count after
            # any iteration that completes, so a long task that keeps making
            # progress is never ended by a cumulative total.
            limit = params.settings.get("max_output_tokens_recovery_limit", 3)
            if state.max_output_tokens_recovery_count >= limit:
                return
            state.max_output_tokens_recovery_count += 1

            truncation_notice = create_user_message(TRUNCATION_NOTICE, hide_in_ui=True)
            yield truncation_notice
            state.messages = list(messages_for_query) + [assistant_msg, truncation_notice]
            state.transition = "max_output_tokens_recovery"
            continue

        # -- Phase 7b: No tool use -> normal completion ------------------
        if not tool_use_blocks:
            return

        # -- Phase 8: Tool execution -------------------------------------
        tool_results: list[UserMessage] = []
        completed_tool_ids: set[str] = set()

        async for update in run_tools(
            tool_use_blocks, effective_tools, params.context,
            max_concurrency=params.settings.get("max_tool_concurrency", 10),
            permission_callback=params.permission_callback,
        ):
            if update.message:
                yield update.message
                tool_results.append(update.message)
                completed_tool_ids.add(update.tool_use_id)

        # Check abort after tools
        if params.abort_event and params.abort_event.is_set():
            for block in tool_use_blocks:
                if block.id in completed_tool_ids:
                    continue
                yield create_tool_result_message(
                    tool_use_id=block.id,
                    content="Tool execution was interrupted before it completed.",
                    is_error=True,
                    source_tool_assistant_uuid=assistant_msg.uuid,
                )
            yield create_user_interruption_message(tool_use=True)
            return

        # -- Phase 8.5: Memory reminder (intensive mode) -----------------
        state.turns_since_memory_update += 1
        if (
            params.memory_mode == "intensive"
            and state.turns_since_memory_update >= params.settings.get("memory_reminder_threshold", 10)
        ):
            memory_reminder = create_user_message(
                "<system-reminder>\n"
                "Several turns have passed since the last memory update. "
                "Consider whether any recent corrections, decisions, or preferences "
                "are worth saving to memory.\n"
                "</system-reminder>",
                hide_in_ui=True,
            )
            tool_results.append(memory_reminder)
            yield memory_reminder
            state.turns_since_memory_update = 0

        # -- Phase 8.6: No-verbalization reminder ------------------------
        # Unlike the empty-response nudge this is not a retry: the tool calls
        # were valid and their results are kept.
        if (
            params.settings.get("no_verbalize_warning")
            and tool_use_blocks
            and not has_visible_text
        ):
            no_verbalize_reminder = create_user_message(
                NO_VERBALIZE_REMINDER_REASONING_SENT
                if counts_thinking
                else NO_VERBALIZE_REMINDER,
                hide_in_ui=True,
            )
            tool_results.append(no_verbalize_reminder)
            yield no_verbalize_reminder

        # -- Phase 9: Check completed tool-cycle cap ---------------------
        state.iteration_count += 1
        if params.max_iterations_per_turn and state.iteration_count >= params.max_iterations_per_turn:
            yield create_attachment_message(
                "max_iterations_per_turn_reached",
                metadata={
                    "max_iterations_per_turn": params.max_iterations_per_turn,
                    "iteration_count": state.iteration_count,
                },
            )
            return

        # -- Phase 10: Assemble next iteration ---------------------------
        state.messages = list(messages_for_query) + [assistant_msg] + tool_results
        state.max_output_tokens_recovery_count = 0
        state.transition = "next_iteration"
        iteration += 1
    # end while True
