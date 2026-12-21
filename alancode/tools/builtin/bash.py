"""BashTool — execute shell commands via asyncio subprocess."""

import asyncio
import contextlib
import logging
import os
import signal
import sys
from typing import Any, Callable

from alancode.settings import SETTINGS_DEFAULTS
from alancode.tools.base import Tool, ToolResult, ToolUseContext

logger = logging.getLogger(__name__)

# A killed shell's children inherit its stdout pipe, so reaping can block on
# them for as long as they live. Cleanup is bounded rather than trusted.
KILL_REAP_TIMEOUT_S = 5.0
# Kept from one command's output, half from each end. Far above any model-facing
# cap (compaction Layer A), which only limits the view, not what is stored.
OUTPUT_MAX_BYTES = 8 * 1024 * 1024
OUTPUT_READ_CHUNK_BYTES = 64 * 1024


class BashTool(Tool):
    """Execute shell commands via asyncio subprocess."""

    @property
    def name(self) -> str:
        return "Bash"

    @property
    def description(self) -> str:
        return (
            "Executes a given bash command and returns its output.\n\n"
            "The working directory is set to the project root for each call. "
            "stdout and stderr are combined in the output."
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": (
                        "The command to execute in a bash shell. "
                        "Use '&&' to chain sequential commands. "
                        "Always quote file paths that contain spaces."
                    ),
                },
                "timeout": {
                    "type": "integer",
                    "description": (
                        "Optional timeout in milliseconds. If omitted, the session's "
                        "default applies (2 minutes unless configured). "
                        "The command will be killed if it exceeds this duration."
                    ),
                },
            },
            "required": ["command"],
        }

    def permission_level(self, args: dict[str, Any]) -> str:
        return "exec"

    async def call(self, args: dict[str, Any], context: ToolUseContext) -> ToolResult:
        command = args.get("command", "")
        if not command.strip():
            given_keys = list(args.keys())
            return ToolResult(
                data=f"Error: 'command' parameter is required but was not provided. "
                     f"Got parameters: {given_keys}. Put the shell command itself "
                     f"in 'command'.",
                is_error=True,
            )

        default_ms = (context.settings or {}).get(
            "bash_timeout_ms", SETTINGS_DEFAULTS["bash_timeout_ms"],
        )
        timeout_ms = args.get("timeout", default_ms)
        if not isinstance(timeout_ms, (int, float)) or timeout_ms <= 0:
            timeout_ms = default_ms
        timeout_s = timeout_ms / 1000.0
        memory_cap = _address_space_cap(
            (context.settings or {}).get("bash_memory_limit_mb"),
        )

        try:
            process = await asyncio.create_subprocess_shell(
                command,
                # Detached stdin: a stdin-reading command (bare `cat >`, `read`)
                # must get EOF, not block forever on the inherited pipe.
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
                cwd=context.cwd,
                # Own process group, so a timeout can kill the whole tree.
                start_new_session=True,
                preexec_fn=memory_cap,
            )
        except Exception as exc:
            return ToolResult(data=f"Failed to start process: {exc}", is_error=True)

        try:
            output = await asyncio.wait_for(_collect_output(process), timeout=timeout_s)
        except asyncio.TimeoutError:
            await _kill_process_tree(process)
            return ToolResult(
                data=f"Command timed out after {timeout_ms}ms and was killed.",
                is_error=True,
            )
        except Exception as exc:
            return ToolResult(data=f"Error during execution: {exc}", is_error=True)

        exit_code = process.returncode

        # Trim trailing whitespace but keep structure
        output = output.rstrip()

        if exit_code == 0:
            return ToolResult(data=output if output else "(no output)")
        else:
            text = output + (f"\n\nExit code: {exit_code}" if output else f"Exit code: {exit_code}")
            return ToolResult(data=text, is_error=(exit_code != 0))


def _address_space_cap(memory_mb: int | None) -> Callable[[], None] | None:
    """The preexec_fn that applies ``bash_memory_limit_mb``, or None for no cap."""
    if memory_mb is None:
        return None
    if not sys.platform.startswith("linux"):
        # macOS refuses to lower RLIMIT_AS below what a process has already reserved.
        logger.warning("bash_memory_limit_mb is ignored on %s", sys.platform)
        return None
    import resource

    limit = memory_mb * 1024 * 1024
    hard = resource.getrlimit(resource.RLIMIT_AS)[1]
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)

    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    return apply


async def _collect_output(process: asyncio.subprocess.Process) -> str:
    """Drain stdout to EOF, keeping only its two ends once it passes the limit."""
    head = bytearray()
    tail = bytearray()
    half = OUTPUT_MAX_BYTES // 2
    total = 0
    while chunk := await process.stdout.read(OUTPUT_READ_CHUNK_BYTES):
        total += len(chunk)
        room = half - len(head)
        head += chunk[:room]
        tail += chunk[room:]
        del tail[:-half]
    await process.wait()

    text = head.decode("utf-8", errors="replace")
    omitted = total - len(head) - len(tail)
    if omitted:
        text += (
            f"\n[{omitted} bytes of output omitted here. Redirect the command's "
            "output to a file to keep all of it.]\n"
        )
    return text + tail.decode("utf-8", errors="replace")


async def _kill_process_tree(process: asyncio.subprocess.Process) -> None:
    """SIGKILL the command's whole process group, then reap without hanging.

    Signalling the shell alone leaves its children running: they keep the
    inherited stdout pipe open, so the timeout is reported only once they
    happen to finish. Measured on a runaway agent script: a 300s timeout
    reported 87 minutes late while the child grew to 240 GB.
    """
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError):
        process.kill()
    with contextlib.suppress(asyncio.TimeoutError):
        await asyncio.wait_for(process.wait(), timeout=KILL_REAP_TIMEOUT_S)
