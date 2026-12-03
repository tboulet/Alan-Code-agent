"""Auto-compaction — summarize conversation when context grows too large.

Layer C of the compaction hierarchy. Forks an LLM call that
produces an ``<analysis>`` + ``<summary>`` response; the summary
replaces the pre-boundary history.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from typing import Any

from alancode.messages.types import (
    Message,
    UserMessage,
    AssistantMessage,
    SystemMessage,
    Usage,
    get_messages_after_compact_boundary,
    usage_from_stream,
)
from alancode.backends.base import (
    ToolSchema,
    StreamError,
    StreamMessageDelta,
    StreamMessageStart,
    StreamTextDelta,
)
from alancode.messages.factory import (
    create_compact_boundary_message,
    create_user_message,
)
from alancode.messages.normalization import normalize_messages_for_api
from alancode.messages.serialization import messages_to_openai_dicts
from alancode.compact.prompt import (
    get_compact_prompt,
    format_compact_summary,
    get_post_compact_message,
    get_post_compact_notification,
)
from alancode.budget import DEFAULT_SUMMARY_MAX_TOKENS, MIN_SUMMARY_OUTPUT_TOKENS
from alancode.budget import clamp_output_budget
from alancode.compact.compact_truncate import compaction_truncate_tool_results
from alancode.settings import SETTINGS_DEFAULTS
from alancode.api.errors import is_prompt_too_long
from alancode.tools.registry import tools_to_schemas
from alancode.tools.text_tool_parser import get_format
from alancode.utils.tokens import (
    estimate_message_tokens,
    rough_token_count,
)

logger = logging.getLogger(__name__)


@dataclass
class CompactionResult:
    summary_messages: list[UserMessage]
    boundary_message: SystemMessage
    pre_compact_token_count: int
    post_compact_token_count: int




# ---------------------------------------------------------------------------
# PTL (Prompt Too Long) retry support
# ---------------------------------------------------------------------------


def _estimate_api_dict_tokens(api_messages_dicts: list[dict]) -> int:
    """Rough token estimate over already-serialized API message dicts."""
    total = 0
    for msg in api_messages_dicts:
        total += 4  # per-message overhead
        content = msg.get("content", "")
        total += rough_token_count(content if isinstance(content, str) else str(content))
    return total


def truncate_middle_for_ptl(
    messages: list[UserMessage | AssistantMessage],
) -> list[UserMessage | AssistantMessage] | None:
    """Cut ~20% from the middle, keeping start + end.

    System prompt is a separate parameter and is never touched.
    The first few messages (original context) and the last messages
    (recent work) are preserved. The middle is cut.

    Returns None if too few messages to cut.
    """
    if len(messages) <= 4:
        return None
    n = len(messages)
    cut_size = max(1, n // 5)  # ~20% of messages
    cut_start = (n - cut_size) // 2  # center the cut
    cut_end = cut_start + cut_size
    return messages[:cut_start] + messages[cut_end:]


# ---------------------------------------------------------------------------
# Main compaction entry point
# ---------------------------------------------------------------------------


async def compaction_auto(
    messages: list[Message],
    backend: Any,  # LLMBackend
    *,
    model: str | None = None,
    custom_instructions: str | None = None,
    session_id: str | None = None,
    memory_mode: str = "on",
    settings: dict | None = None,
    budget: Any = None,  # ContextBudget | None - sizes the summarizer call
    cost_tracker: Any = None,  # CostTracker | None - records the summarizer's own calls
    current_tokens: int | None = None,  # the loop's measure of the call being compacted
    system_prompt: list[str] | None = None,  # the loop's, so the request extends its last one
    tools: list | None = None,
    system_static_boundary: int = 0,
) -> CompactionResult | None:
    """Compact the conversation by summarizing it via LLM (Layer C).

    1. Reuse the loop's system prompt and tools when given, so a server with
       a prompt cache reads only the summary request; otherwise a
       replacement system prompt and no tools
    2. Build compact user message with 9-section template
    3. Normalize messages for API
    4. PTL retry loop: call backend, retry with truncation if prompt too long
    5. Extract summary via format_compact_summary
    6. Build CompactionResult with boundary + summary + notification

    Returns None if compaction fails after all retries.
    """

    # Get messages from last compact boundary onward
    relevant_messages = get_messages_after_compact_boundary(messages)

    pre_compact_token_count = (
        current_tokens
        if current_tokens is not None
        else estimate_message_tokens(
            relevant_messages,
            include_thinking=bool((settings or {}).get(
                "persist_thinking", SETTINGS_DEFAULTS["persist_thinking"],
            )),
        )
    )
    logger.info(
        "Starting compaction: %d messages, ~%d tokens",
        len(relevant_messages),
        pre_compact_token_count,
    )

    # 1. Pre-truncate oversized tool results before compaction
    # Without this, a single huge tool result (e.g., 216K chars) would be
    # included in the compaction request, exceeding the LLM's context window.
    truncated_messages, _ = compaction_truncate_tool_results(
        relevant_messages,
        max_chars=budget.tool_result_cap_chars if budget is not None else None,
        settings=settings,
    )

    truncated_messages = _without_format_feedback(truncated_messages, settings or {})

    # 2. System prompt and tools
    s = settings or {}
    shares_prefix = system_prompt is not None
    if shares_prefix:
        compact_system = system_prompt
        tool_schemas = (
            [] if s.get("tool_call_format")
            else [ToolSchema(**schema) for schema in tools_to_schemas(tools or [])]
        )
    else:
        compact_system = ["You are a helpful AI assistant tasked with summarizing conversations."]
        tool_schemas = []

    prompt_overhead = rough_token_count("\n".join(compact_system) + str(tool_schemas))

    # 3. Build compact user message
    compact_prompt = get_compact_prompt(custom_instructions)

    # 4. Normalize messages for API.  When persist_thinking is enabled, the
    # summarizer must see the same reasoning-bearing history as the main loop;
    # otherwise compaction silently breaks the promised cross-turn continuity.
    include_thinking = bool(s.get(
        "persist_thinking", SETTINGS_DEFAULTS["persist_thinking"],
    ))
    api_messages = normalize_messages_for_api(truncated_messages)
    api_messages_dicts = messages_to_openai_dicts(
        api_messages, include_thinking=include_thinking,
        text_dialect=bool(s.get("tool_call_format")),
        include_images=shares_prefix,
    )

    # Add compact prompt as the final user message
    api_messages_dicts.append({"role": "user", "content": compact_prompt})

    # 4. PTL retry loop
    max_ptl_retries = s.get("max_compact_ptl_retries", 3)
    compact_max_output_tokens = s.get(
        "compact_max_output_tokens", DEFAULT_SUMMARY_MAX_TOKENS
    )
    if not isinstance(compact_max_output_tokens, int):
        # "auto" without a resolved budget: legacy default
        compact_max_output_tokens = DEFAULT_SUMMARY_MAX_TOKENS

    response_text = ""
    kwargs: dict[str, Any] = {}
    if model is not None:
        kwargs["model"] = model
    # The <analysis> block is the summarizer's visible scratchpad; hidden
    # reasoning on top of it can consume the whole output budget on every
    # retry (measured: four attempts of ~4.5 min, all thinking to the cap).
    no_thinking = getattr(backend, "no_thinking_kwargs", None)
    if callable(no_thinking):
        kwargs.update(no_thinking())

    for attempt in range(max_ptl_retries + 1):
        # Size the summarizer's output so input + output + margin fits the window.
        if budget is not None:
            est_input = _estimate_api_dict_tokens(api_messages_dicts) + prompt_overhead
            call_max_tokens = clamp_output_budget(
                budget, est_input, budget.max_tokens_for_summary,
            )
        else:
            call_max_tokens = compact_max_output_tokens

        response_text = ""
        stop_reason: str | None = None
        call_usage = Usage()
        call_model = model
        try:
            if call_max_tokens < MIN_SUMMARY_OUTPUT_TOKENS:
                # No legal room for a useful summary: route through the same
                # middle-truncation retry as a backend PTL rather than emit
                # an over-budget call (I1).
                raise _PromptTooLongError("input leaves no legal output budget")
            async for event in backend.stream(
                api_messages_dicts,
                compact_system,
                tools=tool_schemas,
                max_tokens=call_max_tokens,
                system_static_boundary=system_static_boundary,
                **kwargs,
            ):
                if isinstance(event, StreamTextDelta):
                    response_text += event.text
                elif isinstance(event, StreamMessageStart):
                    call_model = event.model or call_model
                    if event.usage:
                        call_usage = usage_from_stream(event.usage)
                elif isinstance(event, StreamMessageDelta):
                    if event.stop_reason:
                        stop_reason = event.stop_reason
                    if event.usage:
                        call_usage.accumulate(usage_from_stream(event.usage))
                elif isinstance(event, StreamError):
                    error_msg = event.error or ""
                    if is_prompt_too_long(error_msg):
                        raise _PromptTooLongError(event.error)
                    if "chat_template_kwargs" in kwargs and _rejects_no_thinking(error_msg):
                        logger.warning(
                            "Server rejected summarizing without reasoning (%s); "
                            "summarizing with it for the rest of the session", error_msg,
                        )
                        reject = getattr(backend, "reject_no_thinking", None)
                        if callable(reject):
                            reject()
                        kwargs.pop("chat_template_kwargs")
                        response_text = ""
                        break
                    # Other errors: log and fail
                    logger.warning("Compaction stream error: %s", event.error)
                    response_text = ""
                    break

            if _summary_cut_off(response_text, stop_reason):
                # Same remedy as no room at all: a smaller input leaves
                # the summarizer more output budget on the retry.
                raise _PromptTooLongError("summary was cut off before it closed")
            if response_text.strip():
                break  # Success

        except _PromptTooLongError:
            if attempt >= max_ptl_retries:
                logger.error(
                    "Compaction failed: prompt too long after %d retries", max_ptl_retries
                )
                return None
            # Truncate and retry
            # Remove the compact prompt (last element), truncate, re-add
            # Re-normalize as UserMessage/AssistantMessage for truncation
            truncated = truncate_middle_for_ptl(api_messages)
            if truncated is None:
                logger.error("Too few messages to truncate for PTL retry")
                return None
            api_messages = truncated
            api_messages_dicts = messages_to_openai_dicts(
                api_messages, include_thinking=include_thinking,
                include_images=False,
            )
            api_messages_dicts.append({"role": "user", "content": compact_prompt})
            logger.info(
                "PTL retry %d: truncated to %d messages",
                attempt + 1,
                len(api_messages),
            )
            continue

        except Exception as e:
            logger.error("Compaction failed with exception: %s", e)
            return None

        finally:
            # The summarizer is billed like any other call, including the
            # attempts a PTL retry throws away. Cost only: this payload is not
            # the conversation, so it must never seed the loop's next-call
            # token estimate.
            if cost_tracker is not None and (
                call_usage.total_input or call_usage.output_tokens
            ):
                cost_tracker.add_usage(call_usage, call_model or "")

    if not response_text.strip():
        logger.error("LLM returned empty response for compaction")
        return None

    # 5. Extract summary
    summary = format_compact_summary(response_text)
    logger.info(
        "Compaction complete: summary is ~%d tokens",
        rough_token_count(summary),
    )

    # Transcript path is not available here (we don't have cwd).
    # The post-compact notification will omit it.
    transcript_path: str | None = None

    # 6. Build the boundary message
    boundary_message = create_compact_boundary_message(
        trigger="auto",
        pre_tokens=pre_compact_token_count,
        messages_summarized=len(relevant_messages),
    )

    # Build the summary user message (with post-compact wrapper)
    post_compact_text = get_post_compact_message(
        response_text,
        transcript_path=transcript_path,
        memory_mode=memory_mode,
    )
    summary_message = create_user_message(
        post_compact_text,
        is_compact_summary=True,
    )

    # Build notification message (system reminder for the model)
    notification_text = get_post_compact_notification(memory_mode=memory_mode)
    notification_message = create_user_message(
        notification_text,
        hide_in_ui=True,
    )

    # Calculate post-compact token count
    post_compact_messages = [boundary_message, summary_message, notification_message]
    post_compact_token_count = estimate_message_tokens(post_compact_messages)

    return CompactionResult(
        summary_messages=[summary_message, notification_message],
        boundary_message=boundary_message,
        pre_compact_token_count=pre_compact_token_count,
        post_compact_token_count=post_compact_token_count,
    )


# Stands in for the parser's format feedback in what the summarizer reads.
FORMAT_FEEDBACK_PLACEHOLDER = (
    "[The tool call above could not be parsed and was not run.]"
)


def _without_format_feedback(messages: list[Message], settings: dict) -> list[Message]:
    """Replace the parser's format feedback, which spells out the tool-call
    syntax. A summarizer cannot reproduce a model's special tokens as text:
    it wrote "Expected format: ..." with stand-in characters, and the model
    then called tools in the format its own summary showed."""
    tool_call_format = settings.get("tool_call_format")
    if not tool_call_format:
        return messages
    feedback = get_format(tool_call_format).format_error()
    return [
        replace(msg, content=FORMAT_FEEDBACK_PLACEHOLDER)
        if isinstance(msg, UserMessage) and msg.content == feedback
        else msg
        for msg in messages
    ]


# A chat template that refuses the no-reasoning switch fails the whole call
# (llama.cpp --jinja: HTTP 500 "Jinja Exception: Disabling thinking is not
# supported."); these mark that refusal apart from an ordinary server error.
_NO_THINKING_REJECTION_MARKERS = ("thinking", "chat_template", "jinja")


def _rejects_no_thinking(error: str) -> bool:
    lowered = error.lower()
    return any(marker in lowered for marker in _NO_THINKING_REJECTION_MARKERS)


def _summary_cut_off(text: str, stop_reason: str | None) -> bool:
    """A summary that ran out of budget, or opened its blocks and never closed
    the summary. Accepting one replaces the conversation with a fragment: a
    reasoning model spent its budget thinking and left 122 tokens ending
    mid-command, which was accepted and cost the agent everything it had read.
    A response with no tags at all is still accepted by the fallback."""
    if stop_reason == "max_tokens":
        return True
    opened = "<analysis>" in text or "<summary>" in text
    return opened and not re.search(r"<summary>[\s\S]*?</summary>", text)


class _PromptTooLongError(Exception):
    """Internal sentinel for prompt-too-long errors during compaction."""
    pass
