"""Live synthesis loop (plan M1): a host-mediated agent turns the staged
inputs into one runnable ``module.py``.

Contamination surfaces owned here (plan A5i, A12):

* **Tool confinement (A12).** The host tool-dispatcher is a boundary: reads and
  listings are confined to the staged root (relative paths only, ``..`` and
  absolute paths rejected, resolved paths must stay under the root so a symlink
  cannot escape), the only write is the harness-owned ``module.py`` (which
  lives OUTSIDE the staged root), and every call — including ones recovered by
  the text-form fallback parser — is validated against the tool schema before
  dispatch. A flaky model must not be able to make the trusted host read the
  oracle or the reference repo.
* **Errors-only repair channel (A5i).** The agent may iterate only on
  EXECUTION errors: exit code, timeout flag, and the traceback portion of
  stderr. It never sees ``results.json``, stdout, the oracle, or any computed
  metric — repairing toward the answer is tuning-to-the-answer and invalid.
  One-shot mode (``repair=False``) removes ``run_module`` entirely: the first
  successfully-written module is final.
* **Audit transcript.** Every model response and tool result is appended to a
  JSONL transcript so a post-hoc contamination audit (the ADR's backstop) can
  replay exactly what the agent saw and did.

The model side is ``model_client.ModelClient`` (never raises); the sandbox side
is injected as a callback so tests can fake execution without Docker.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .model_client import (
    RESPONSES_OUTPUT_ITEMS_KEY,
    ChatResult,
    ExtractedCalls,
    ModelClient,
    ToolCall,
    extract_tool_calls,
)

MODULE_NAME = "module.py"

READ_CHUNK_BYTES = 48_000
MODULE_MAX_BYTES = 200_000
LISTING_CAP = 500

# ARM-AGNOSTIC (red-team P1): this prompt is sent for every arm, so it must not
# name any input surface (paper, scaffold, profile) — in arms B/C that would
# leak the existence and role of a WITHHELD surface and invite recall-from-
# memory gaming. TASK.md (arm-aware, staged) is the only place inputs are named.
_SYSTEM_PROMPT = """\
You are a careful scientific reproduction engineer. A working directory holds
input files and raw data; TASK.md defines the task, the available inputs, and
the module contract. You must produce ONE standalone Python module that
computes the required numeric results from the data.

Work ONLY through the tools provided. Read TASK.md first, then the other
provided inputs, then write the complete module with write_module. Respond
with tool calls only — plain prose is ignored by the harness.
"""


@dataclass(frozen=True)
class RunFeedback:
    """Errors-only feedback from one sandboxed execution of the module.

    ``ok`` means: exit 0, no timeout, and the output file exists and parses as
    a JSON list. NOTHING about the output's contents crosses this boundary —
    ``detail`` carries only the execution-error evidence (traceback tail /
    malformed-output note), and it must be empty when ``ok``.
    """

    ok: bool
    detail: str = ""


# Injected by the CLI: runs module.py in the Docker sandbox on the staged real
# data and reports errors-only feedback. Tests fake it.
RunModule = Callable[[], RunFeedback]


@dataclass
class SynthConfig:
    max_calls: int = 40
    max_repairs: int = 3
    repair: bool = True  # False = one-shot: no run_module tool, first write is final
    temperature: float = 0.2
    max_tokens: int | None = 16_384
    call_timeout_s: float = 900.0
    reasoning_effort: str | None = None  # set -> reasoning model (GPT-5/o-series)


@dataclass(frozen=True)
class SynthResult:
    status: str  # module_ready | module_unverified | no_module | client_error
    module_path: Path
    model_calls: int
    repairs_used: int
    notes: list[str]
    transcript_path: Path
    # Summed over every model call (failed calls included), so a run's cost is
    # readable from synth_meta without re-parsing the transcript.
    total_input_tokens: int = 0
    total_output_tokens: int = 0


class ToolDispatcher:
    """A12-confined tool surface over the staged root.

    Never raises on agent input: every violation returns an error STRING the
    model can react to, while the confinement itself fails closed.
    """

    def __init__(
        self,
        staged_root: Path,
        module_path: Path,
        *,
        read_chunk_bytes: int = READ_CHUNK_BYTES,
    ) -> None:
        self.root = staged_root.resolve()
        if not self.root.is_dir():
            raise ValueError(f"staged root does not exist: {staged_root}")
        self.module_path = module_path.resolve()
        if self.module_path.is_relative_to(self.root):
            # The write target must live outside the read-only boundary dir.
            raise ValueError("module_path must be outside the staged root")
        if read_chunk_bytes < 256:
            raise ValueError("read_chunk_bytes must be >= 256")
        self.read_chunk_bytes = read_chunk_bytes
        self._read_spans: dict[tuple[str, int], tuple[int, int, int, bool]] = {}

    # -- schema ---------------------------------------------------------------

    def tools_schema(self, *, include_run: bool) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "description": "List every file in the working directory "
                    "(relative path and size in bytes).",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from the working directory. "
                    f"Returns up to {self.read_chunk_bytes} bytes from `offset`; "
                    "call again with a larger offset to continue.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {
                                "type": "string",
                                "description": "Relative path inside the "
                                "working directory (no absolute paths, no ..).",
                            },
                            "offset": {
                                "type": "integer",
                                "description": "Byte offset to start from (default 0).",
                            },
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_module",
                    "description": "Write the COMPLETE module.py (overwrites "
                    "any previous version). Must satisfy the contract in "
                    "TASK.md: `python module.py --out <path>`.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "content": {
                                "type": "string",
                                "description": "Full Python source of the module.",
                            }
                        },
                        "required": ["content"],
                    },
                },
            },
        ]
        if include_run:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "run_module",
                        "description": "Execute the written module.py in the "
                        "isolated sandbox against the real data. Returns ONLY "
                        "execution errors (exit code / traceback) — never the "
                        "computed results. A clean run ends the task.",
                        "parameters": {
                            "type": "object",
                            "properties": {},
                            "required": [],
                        },
                    },
                }
            )
        return tools

    # -- confinement ----------------------------------------------------------

    def _confine(self, rel: str) -> Path | str:
        """Resolve ``rel`` inside the staged root, or return an error string."""
        if not isinstance(rel, str) or not rel:
            return "error: path must be a non-empty string"
        p = Path(rel)
        if p.is_absolute():
            return f"error: absolute paths are not allowed: {rel!r}"
        if ".." in p.parts:
            return f"error: '..' is not allowed: {rel!r}"
        candidate = (self.root / p).resolve()
        # resolve() follows symlinks: even a staged symlink pointing outside
        # the root is caught here (fail closed, per A12).
        if not candidate.is_relative_to(self.root):
            return f"error: path escapes the working directory: {rel!r}"
        return candidate

    # -- tools ----------------------------------------------------------------

    def list_files(self) -> str:
        lines: list[str] = []
        for p in sorted(self.root.rglob("*")):
            if not p.is_file():
                continue
            lines.append(f"{p.relative_to(self.root)}\t{p.stat().st_size}")
            if len(lines) >= LISTING_CAP:
                lines.append(f"... listing capped at {LISTING_CAP} entries")
                break
        return "\n".join(lines) if lines else "(empty)"

    def read_file(self, path: str, offset: int = 0) -> str:
        confined = self._confine(path)
        if isinstance(confined, str):
            return confined
        if not confined.is_file():
            return f"error: no such file: {path!r}"
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            return "error: offset must be a non-negative integer"
        # Seek+read only the requested chunk — never load the whole file. A
        # large staged CSV would otherwise OOM the trusted host even for a small
        # requested slice.
        total = confined.stat().st_size
        seen = self._read_spans.get((path, offset))
        if seen is not None:
            prior_offset, prior_end, prior_total, prior_eof = seen
            return (
                "duplicate read: this request duplicates an earlier read of "
                f"{path!r} span offset={prior_offset} end={prior_end} "
                f"total={prior_total} eof={prior_eof}; not resending bytes"
            )
        with confined.open("rb") as fh:
            fh.seek(offset)
            chunk = fh.read(self.read_chunk_bytes)
        eof = offset + len(chunk) >= total
        self._read_spans[(path, offset)] = (offset, offset + len(chunk), total, eof)
        head = (
            f"<<file={path} offset={offset} bytes={len(chunk)} "
            f"total={total} eof={eof}>>\n"
        )
        return head + chunk.decode("utf-8", errors="replace")

    def write_module(self, content: str) -> str:
        if not isinstance(content, str) or not content.strip():
            return "error: content must be a non-empty string"
        raw = content.encode("utf-8")
        if len(raw) > MODULE_MAX_BYTES:
            return f"error: module too large ({len(raw)} > {MODULE_MAX_BYTES} bytes)"
        note = ""
        try:
            compile(content, MODULE_NAME, "exec")
        except SyntaxError as e:
            # Execution-error-class feedback (no results involved); surfacing
            # it now saves a doomed sandbox round-trip.
            note = f" WARNING: syntax error: line {e.lineno}: {e.msg}"
        self.module_path.parent.mkdir(parents=True, exist_ok=True)
        self.module_path.write_text(content, encoding="utf-8")
        return f"module.py written ({len(raw)} bytes).{note}"

    def dispatch(self, call: ToolCall, *, available: tuple[str, ...]) -> str:
        """Validate + run one tool call; returns the result string, never raises.

        ``available`` is the currently-advertised tool set so the unknown-tool
        error names only tools the model can actually call (in one-shot mode
        ``run_module`` is not advertised).
        """
        args = call.arguments
        if not isinstance(args, dict):
            return f"error: tool {call.name!r} arguments must be an object"
        try:
            if call.name == "list_files":
                return self.list_files()
            if call.name == "read_file":
                return self.read_file(args.get("path", ""), args.get("offset", 0) or 0)
            if call.name == "write_module":
                return self.write_module(args.get("content", ""))
            return f"error: unknown tool {call.name!r}; available: " + ", ".join(
                available
            )
        except Exception as e:  # noqa: BLE001 - the dispatcher must never crash the loop
            return f"error: tool failed internally: {type(e).__name__}"


class _Transcript:
    """Append-only JSONL audit log of everything the agent saw and did."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")

    def log(self, event: str, **payload: Any) -> None:
        rec = {"t": time.time(), "event": event, **payload}
        try:
            line = json.dumps(rec, ensure_ascii=False, default=repr)
        except (TypeError, ValueError, RecursionError):
            # RecursionError: a deeply-nested server-supplied message value would
            # otherwise escape json.dumps and crash the loop (the log must never
            # be the thing that raises).
            line = json.dumps({"t": time.time(), "event": event, "error": "unloggable"})
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def synthesize(
    client: ModelClient,
    dispatcher: ToolDispatcher,
    task_brief: str,
    *,
    run_module: RunModule | None,
    work_dir: Path,
    config: SynthConfig | None = None,
) -> SynthResult:
    """Drive the synthesis conversation until a module is ready or budget ends.

    ``run_module`` executes the current module.py in the sandbox and returns
    errors-only feedback; pass None only with ``config.repair=False``.
    """
    cfg = config or SynthConfig()
    if cfg.repair and run_module is None:
        raise ValueError("repair mode requires a run_module callback")
    transcript = _Transcript(work_dir / "transcript.jsonl")
    tools = dispatcher.tools_schema(include_run=cfg.repair)
    available_tools = tuple(t["function"]["name"] for t in tools)
    listing = dispatcher.list_files()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"{task_brief}\n\n## Working directory contents\n\n{listing}\n\n"
                "Begin by reading the provided input files, then write the "
                "module."
                + (
                    " After writing it, call run_module and repair any "
                    "execution errors."
                    if cfg.repair
                    else " You have exactly one write — make it complete."
                )
            ),
        },
    ]
    transcript.log("start", model=client.model, base_url=client.base_url)

    notes: list[str] = []
    repairs_used = 0
    module_written = False
    model_calls = 0
    total_input_tokens = 0
    total_output_tokens = 0

    while model_calls < cfg.max_calls:
        result: ChatResult = client.chat(
            messages,
            tools=tools,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            timeout_s=cfg.call_timeout_s,
            reasoning_effort=cfg.reasoning_effort,
        )
        model_calls += 1
        transcript.log(
            "chat",
            ok=result.ok,
            error=result.error,
            finish_reason=result.finish_reason,
            # Responses replay state for store:false lives inside message under
            # RESPONSES_OUTPUT_ITEMS_KEY; encrypted reasoning blobs in this audit
            # log are accepted so the stateless loop remains replayable.
            message=result.message,
            tokens={"input": result.tokens.input, "output": result.tokens.output},
        )
        total_input_tokens += result.tokens.input
        total_output_tokens += result.tokens.output
        if not result.ok:
            notes.append(f"model call failed: {result.error}")
            return _finish(
                "client_error",
                dispatcher,
                model_calls,
                repairs_used,
                notes,
                transcript,
                total_input_tokens,
                total_output_tokens,
            )

        extracted = extract_tool_calls(result.message)
        # Rebuild the assistant message from EXACTLY the valid extracted calls
        # (native path). This keeps every tool_call id aligned with the tool
        # reply we send below, and drops malformed entries so no unanswered
        # tool_call is left in history — either desync would 400 an
        # OpenAI-compatible frontier request on the next turn. When NO native
        # call is valid, we must not append an assistant message with an empty
        # `tool_calls` array (also invalid) — fall back to a plain text
        # assistant message so the re-emit nudge below is a legal history.
        if extracted.native and extracted.calls:
            assistant = _assistant_message(extracted)
            raw_output_items = result.message.get(RESPONSES_OUTPUT_ITEMS_KEY)
            if isinstance(raw_output_items, list):
                assistant[RESPONSES_OUTPUT_ITEMS_KEY] = raw_output_items
            messages.append(assistant)
        else:
            messages.append(
                {"role": "assistant", "content": extracted.text or "(no tool call)"}
            )

        if not extracted.calls:
            nudge = (
                "Your tool call was malformed; re-emit it exactly, in full: "
                + "; ".join(extracted.malformed)
                if extracted.malformed
                else "Respond ONLY with a tool call. Use write_module to submit "
                "the complete module."
            )
            transcript.log("nudge", reason=nudge)
            messages.append({"role": "user", "content": nudge})
            continue

        fallback_results: list[tuple[str, str]] = []
        done_status: str | None = None
        run_failed_at_budget = False
        for call in extracted.calls:
            if call.name == "run_module" and cfg.repair:
                assert run_module is not None
                if not module_written:
                    output = "error: no module.py written yet"
                else:
                    feedback = run_module()
                    transcript.log("run_module", ok=feedback.ok, detail=feedback.detail)
                    if feedback.ok:
                        output = "run OK"
                        done_status = "module_ready"
                    else:
                        repairs_used += 1
                        output = (
                            f"execution failed:\n{feedback.detail}\n"
                            f"(repair attempt {repairs_used}/{cfg.max_repairs})"
                        )
                        # Budget is spent by a FAILED run, not by merely having
                        # written a module: --max-repairs 0 still allows the
                        # verification run, it just forbids a second attempt.
                        if repairs_used >= cfg.max_repairs:
                            run_failed_at_budget = True
            else:
                output = dispatcher.dispatch(call, available=available_tools)
                if call.name == "write_module" and output.startswith("module.py"):
                    module_written = True
                    if not cfg.repair:
                        done_status = "module_ready"
            transcript.log(
                "tool", name=call.name, args_keys=sorted(call.arguments), result=output
            )
            if extracted.native:
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": output}
                )
            else:
                fallback_results.append((call.name, output))
            if done_status is not None:
                return _finish(
                    done_status,
                    dispatcher,
                    model_calls,
                    repairs_used,
                    notes,
                    transcript,
                    total_input_tokens,
                    total_output_tokens,
                )
        if fallback_results:
            blocks = "\n".join(
                f"<tool_response name={name}>\n{output}\n</tool_response>"
                for name, output in fallback_results
            )
            messages.append({"role": "user", "content": blocks})
        if extracted.malformed:
            messages.append(
                {
                    "role": "user",
                    "content": "Some calls were malformed and were IGNORED "
                    "(re-emit them in full): " + "; ".join(extracted.malformed),
                }
            )
        if run_failed_at_budget:
            notes.append("repair budget exhausted")
            return _finish(
                "module_unverified",
                dispatcher,
                model_calls,
                repairs_used,
                notes,
                transcript,
                total_input_tokens,
                total_output_tokens,
            )

    notes.append("model call budget exhausted")
    status = "module_unverified" if module_written else "no_module"
    return _finish(
        status,
        dispatcher,
        model_calls,
        repairs_used,
        notes,
        transcript,
        total_input_tokens,
        total_output_tokens,
    )


def _finish(
    status: str,
    dispatcher: ToolDispatcher,
    model_calls: int,
    repairs_used: int,
    notes: list[str],
    transcript: _Transcript,
    total_input_tokens: int = 0,
    total_output_tokens: int = 0,
) -> SynthResult:
    transcript.log("finish", status=status, model_calls=model_calls, notes=notes)
    return SynthResult(
        status=status,
        module_path=dispatcher.module_path,
        model_calls=model_calls,
        repairs_used=repairs_used,
        notes=list(notes),
        transcript_path=transcript.path,
        total_input_tokens=total_input_tokens,
        total_output_tokens=total_output_tokens,
    )


def _assistant_message(extracted: ExtractedCalls) -> dict[str, Any]:
    """Build a clean assistant message carrying EXACTLY the valid extracted
    calls, each with the id ``extract_tool_calls`` assigned. Malformed raw
    entries are omitted (they become a re-emit nudge instead), so the tool-role
    replies below map one-to-one onto these tool_calls — no orphaned or
    misindexed id can desync the replayed history."""
    return {
        "role": "assistant",
        "content": extracted.text or None,
        "tool_calls": [
            {
                "id": c.id,
                "type": "function",
                "function": {
                    "name": c.name,
                    "arguments": json.dumps(c.arguments),
                },
            }
            for c in extracted.calls
        ],
    }
