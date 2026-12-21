# Settings reference

Every key in `.alan/settings.json` with its default, type, and effect. See [guides/configuration.md](../guides/configuration.md) for how settings resolve through the priority chain.

## Quick reference table

| Key | Type | Default | Area |
|---|---|---|---|
| `backend` | string | `anthropic-native` | Backend |
| `model` | string | `claude-haiku-5-5` | Backend |
| `api_key` | string \| null | `null` (from env) | Backend — ephemeral, not persisted |
| `base_url` | string \| null | `null` | Backend |
| `request_timeout` | int \| `"auto"` | `"auto"` | Backend request timeout |
| `tool_call_format` | string \| null | `null` | Backend text-tool protocol |
| `permission_mode` | string | `edit` | Session |
| `max_iterations_per_turn` | int \| null | `null` (unlimited) | Session |
| `max_output_tokens` | int \| `"auto"` \| null | `null` | Session |
| `custom_system_prompt` | string \| null | `null` | System prompt |
| `append_system_prompt` | string \| null | `null` | System prompt |
| `memory` | string | `off` | Memory |
| `verbose` | bool | `false` | Logging |
| `hooks` | object | `{}` | Hooks |
| `context_window` | int \| `"auto"` | `"auto"` | Budget |
| `context_window_fallback` | int \| `null` | `null` | Budget |
| `compact_max_output_tokens` | int \| `"auto"` | `"auto"` | Compaction |
| `max_consecutive_compact_failures` | int | `3` | Compaction |
| `compaction_threshold_percent` | int \| `"auto"` | `"auto"` (80) | Compaction |
| `max_compact_ptl_retries` | int | `3` | Compaction |
| `max_output_tokens_recovery_limit` | int | `3` | Error recovery |
| `empty_response_retries` | int | `2` | Error recovery |
| `no_verbalize_warning` | bool | `false` | Error recovery |
| `max_tool_concurrency` | int | `10` | Tool execution |
| `bash_timeout_ms` | int | `120000` | Tool execution |
| `bash_memory_limit_mb` | int \| `null` | `null` | Tool execution |
| `vision` | bool | `false` | Tool execution |
| `stop_at_first_call` | bool | `true` | Tool execution |
| `inserted_example_bash_use` | bool | `false` | Tool execution |
| `run_reasoning_closing_call` | bool | `true` | Tool execution |
| `tool_result_max_chars` | int \| `"auto"` | `"auto"` | Tool execution |
| `persist_thinking` | bool | `true` | Thinking history |
| `carry_reasoning_until_call` | bool | `false` | Thinking history |
| `disable_thinking` | bool | `false` | Thinking history |
| `memory_reminder_threshold` | int | `10` | Memory |
| `max_scratchpad_sessions` | int | `5` | Sessions |
| `compaction_truncate_enabled` | bool | `true` | Compaction layer toggle |
| `compaction_clear_enabled` | bool | `true` | Compaction layer toggle |
| `compaction_auto_enabled` | bool | `true` | Compaction layer toggle |

Source of truth: `alancode/settings.py::SETTINGS_DEFAULTS`.

---

## Backend

### `backend`
Transport (advanced — inferred from `model` when not set explicitly).
- `"anthropic-native"` — direct Anthropic SDK (`cache_control`, native thinking, native `tool_use`). Default for bare `claude-*` model names.
- `"auto"` — universal LiteLLM transport (OpenAI, OpenRouter, Gemini, Vertex, Bedrock, Ollama, vLLM, SGLang, local servers). Default for everything else.
- `"scripted"` — deterministic test backend. See [reference/python-api.md](python-api.md).

### `model`
Model identifier. Bare names (`claude-sonnet-4-6`, `gpt-4o`) or LiteLLM-style `provider/model` prefixes (`openrouter/google/gemini-2.5-pro`, `ollama/llama3.1`, `anthropic/claude-sonnet-4-6`).

Changing `model` mid-session also re-infers `backend` (bare `claude-*` → `anthropic-native`, anything else → `auto`).

### `api_key`
If `null`, read from the model provider's environment variable at init time. **Never persisted to disk** (flagged ephemeral).

### `base_url`
Override the API endpoint. Set for local servers (`http://localhost:8000/v1`).

### `request_timeout`
Model-request timeout in seconds. `"auto"` uses the SDK default for normal cloud routes and 3,600 seconds for a custom `base_url`, which accommodates slow local inference. An explicit positive integer overrides either behavior.

### `tool_call_format`
Text-based tool-call protocol for models without reliable native function calling. Options: `"hermes"`, `"hermes_xml"`, `"glm"`, `"alan"`, `"meta_json"`, `"bash_block"`, `"kimi"`, `"kimi_k3"`, `"deepseek"`, `"minimax"`, and `"auto"`. When set, tool definitions are injected into the system prompt instead of being passed as API tool schemas. Most formats parse calls from visible text and reasoning content; `bash_block` deliberately treats reasoning blocks as drafts and never executes them. `auto` teaches `bash_block` while accepting any registered strict format. `null` (default) means native structured tool calls.

---

## Session

### `permission_mode`
- `"yolo"` — allow everything without asking.
- `"edit"` (default) - allow read/write, ask for exec.
- `"safe"` - allow reads, ask for write/exec.

### `max_iterations_per_turn`
Hard cap on completed model→tool execution cycles per user message. `null` = unlimited. Recovery-only calls (empty-response correction, malformed-call correction, max-output continuation, or emergency retry) do not increment this counter, so it is not a total API-call limit.

### `max_output_tokens`
Output budget per call. `null` or `"auto"` uses the model's declared output maximum capped at one quarter of the context window. It is a hard ceiling: a cut-off response is never retried at a larger budget. Every request is clamped so input, output, and safety margin fit the context window.

---

## System prompt

### `custom_system_prompt`
Replaces Alan's built-in prompt, skills, memory, scratchpad, and `ALAN.md` context. Required text-tool schemas still append when `tool_call_format` is set. Use with care: you lose Alan's normal tool guidance and safety instructions.

### `append_system_prompt`
Appended after the normal built-in/project prompt. If `custom_system_prompt` is also set, it appends directly after that replacement instead. This is the safer way to add a focused instruction without discarding Alan's defaults.

---

## Memory

### `memory`
- `"off"` (default) — no read/write of memory files.
- `"on"` — read on start, write only on explicit `/save` or user request.
- `"intensive"` — also proactively save after significant turns.

### `memory_reminder_threshold`
In `intensive` mode, iterations between memory-save reminders. Default 10.

---

## Logging

### `verbose`
If `true`, debug-level logging to stderr. Same effect as `--verbose`; it changes the level, not the format. CLI records always use:

```text
2026-08-08 14:32:10,123 [Alan Code] alancode.query.loop DEBUG: message
```

---

## Hooks

### `hooks`
Dict mapping hook-type name to list of hook configs. See [guides/hooks.md](../guides/hooks.md) for the schema and examples.

---

## Compaction

### `context_window`
Overrides the model's detected context window. `"auto"` (default) resolves it from the model registry, the serving endpoint's metadata, or a one-time probe (see `alancode/budget.py` and `alancode/backends/cw_probe.py`). Set an integer only when detection is wrong. If nothing resolves, Alan raises rather than guessing - see `context_window_fallback`.

### `context_window_fallback`
Window to assume when every discovery source fails. Unset (default) makes an undeterminable window a `ConfigError` naming the model and each source tried. Set an integer only to allow a deliberate guess; the resulting window is unverified and `context_window_source` reports `fallback`.

### `compaction_threshold_percent`
When Layer C (auto-compact) kicks in, as a percentage of the *usable input budget* (context window minus output reservation and margin). `"auto"` = 80.

### `tool_result_max_chars`
Layer A truncates any single tool result exceeding this (middle-out: head and tail kept, sentinel between). `"auto"` = `min(10 000, 10% of the compaction threshold in chars)`.

### `compact_max_output_tokens`
Output budget for the Layer C summarization call. `"auto"` = `min(20 000, what fits in the window)`; always clamped at call time so the summarizer request is legal.

### `max_consecutive_compact_failures`
Circuit-breaker threshold. After N failed compactions in a row, Alan hard-truncates the oldest history (deterministic, no LLM) with a visible notice and keeps the session alive. Default 3.

### `max_compact_ptl_retries`
Prompt-too-long retries during the compaction summarize step itself. Default 3.

### `compaction_truncate_enabled` / `compaction_clear_enabled` / `compaction_auto_enabled`
Independent toggles for compaction layers A/B/C. All `true` by default.

---

## Error recovery

### `max_output_tokens_recovery_limit`
How many CONSECUTIVE length-truncated generations to allow within one turn before ending it. The count resets after any iteration that completes, so a long task making progress is never ended by a cumulative total. Default 3.

### `empty_response_retries`
How many in-send corrective nudges to make when a model returns no visible answer or tool call, including a wholly empty or reasoning-only reply. Default 2; `0` disables retries. If exhausted, the final assistant message has `api_error="empty_response"` but is not classified as a transport/API failure.

### `no_verbalize_warning`
When `true`, a turn that calls tools without any visible text gets a `<system-reminder>` asking the model to narrate what it is doing. The reminder travels with the tool results into the next request. Default `false`. Unlike `empty_response_retries` this is not a retry: the tool calls were valid, so they still run and their results are kept.

---

## Tool execution

### `max_tool_concurrency`
Max parallel read-only tool executions. Write and exec tools always run serially. Default 10.

### `bash_timeout_ms`
Timeout of a Bash command when the model does not pass its own `timeout`. The command's whole process group is killed when it expires. Default 120000 (2 minutes). A harness whose commands legitimately run longer (for example a framework call with its own time cap) should set it above that cap; a hanging command holds the turn for the full limit, so keep it no larger than needed.

### `bash_memory_limit_mb`
Caps the virtual address space of each Bash command and everything it starts (`RLIMIT_AS`), in MiB. A command that needs more fails its allocation (a `MemoryError` in Python) instead of growing until the machine runs out of memory. It counts reserved address space, not resident memory, so set it well above what commands really use: some runtimes (the JVM, Go, CUDA) reserve far more than they touch. Linux only; elsewhere it is ignored with a warning in the log. Default `null` (no cap).

### `vision`
Set to `true` when the model can see images. It adds the [`ViewImage`](tools.md#viewimage) tool to the default tool set and lets it return images. Default `false`: a text-only server typically rejects a request that carries an image. An image is budgeted by its pixel count (about one token per 750 pixels, at most 1600; 1500 when its dimensions cannot be read), is cleared with its tool result by compaction, and is replaced by `[image]` in the text sent to the summarizer.

### `stop_at_first_call`
Under the `bash_block` format (and `auto` when a bash block is what parses), only the first closed block of a reply runs. With this setting on, Alan stops reading the reply as soon as that block is complete in the visible text and closes the connection, which ends the server's generation; the reply then counts as finished, not cut. It saves the time a model spends writing on after its call. It only acts once reasoning is known to be over - sent on its own channel, or closed inline with `</think>` - because before that a fenced block may be a draft. It needs streaming, and the server reports no token usage for a reply ended this way. Default `true`.

### `inserted_example_bash_use`
When `true`, the first turn of a new session starts with an example tool call: after the user's first message, an assistant turn saying "Let me look at the working directory first." calls `Bash` with `ls -la`, written in the session's tool-call format (`tool_call_format`; a structured call when it is unset), and the command really runs, so its result follows. The model then answers with that call already in its history, which shows it the format in use rather than only describing it. The turn is recorded with the model name `<synthetic>`, so harnesses and analyses can tell it from the model's own calls. It is not inserted again on later turns or when a session is resumed, and not at all when the `Bash` tool is unavailable. Default `false`.

### `run_reasoning_closing_call`
Under the `bash_block` format (and `auto`), a fenced block inside reasoning is a draft and never runs. One case is not a draft: the reply ends normally, nothing is written in the visible channel, and the reasoning's last element is a closed block. The model has then written its action in the wrong channel, and with this setting on Alan runs that block; the block is removed from the stored reasoning. A reply cut by the output limit never qualifies, nor does reasoning that goes on after the block. Default `true`; `false` treats such a reply as empty (see `empty_response_retries`).

---

## Thinking

### `persist_thinking`
When `true` (the default), each past assistant message is sent back with its reasoning as `reasoning_content`, in main-model and compaction requests. The server's chat template decides which of it the model sees, as in the model's training: Qwen3.8 and MiMo-V2.6 show all past reasoning, the original Qwen3 template only the reasoning since the last user message, and a template without reasoning support none. llama.cpp and vLLM pass the field to the template. A server that rejects it with a 400 (vLLM with a Mistral tokenizer that has no think tokens) gets the request again without it, and no reasoning for the rest of the session. `false` keeps reasoning in the transcript/events but omits it from later API history. This does not enable or budget provider-side extended thinking; it only controls sending back reasoning the backend already returned.

### `carry_reasoning_until_call`
When `true`, the reasoning of every reply made since the last tool call is sent back as inline `<think>...</think>` text, and leaves the history again once a tool call is issued. It covers the replies that end without acting: cut at the output limit while still reasoning, empty apart from reasoning, or a finished answer the caller follows with another message. Without it the model starts its analysis over on each of them. Each reply's reasoning is cut to its last characters, at the same size as the per-result cap (`tool_result_max_chars`), and counts toward the context while it is shown. It is never read for tool calls. Has no effect under `persist_thinking`, which sends all reasoning back; use it with `persist_thinking: false`. Default `false`.

### `disable_thinking`
When `true`, requests carry `chat_template_kwargs={"enable_thinking": false}`, which asks a server-side chat template to stop emitting reasoning. Default `false`. This only reaches the LiteLLM transport (`backend="auto"`); the native Anthropic backend has no chat template and is left untouched. An explicit `chat_template_kwargs` passed by the caller wins.

---

## Sessions

### `max_scratchpad_sessions`
How many scratchpad directories to keep. Older ones are GC'd. Default 5.

---

## Validation

The `/settings`, `/settings-project`, and explicitly declared constructor
options run their values through Alan's registered per-key validators (keys
without a registered validator still pass). Raw project/session JSON is merged
without a universal per-key validation pass; budget combinations are validated
when a turn resolves its `ContextBudget`, while a backend can reject invalid
transport values during construction. Retired no-op keys are ignored in loaded
mappings and omitted whenever settings are saved; merely loading a project file
does not rewrite that file in place.

Validators live in `alancode/settings.py::SETTING_VALIDATORS`.

## Related

- [guides/configuration.md](../guides/configuration.md) — priority chain, how to change settings at runtime.
- [reference/cli.md](cli.md) — CLI flags map 1-to-1 with the most common settings.
- [reference/slash-commands.md](slash-commands.md) — `/settings` and `/settings-project`.
