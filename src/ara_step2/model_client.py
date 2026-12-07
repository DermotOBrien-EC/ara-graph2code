"""Step-2 model client (plan A10): one model client for both backends.

The synthesis loop is host-mediated: the untrusted container never talks to a
model; the TRUSTED HOST makes the model calls, and its ONLY egress is the model
endpoint. That invariant is enforced here, per backend, fail-closed BEFORE any
socket is opened:

  * ``local``    — plain HTTP to the literal ``127.0.0.1`` only. The transport
    pins the socket to AF_INET (a ``localhost`` hostname could resolve to a v6
    peer) and is proxy-unaware by construction (``http.client`` never consults
    proxy env). Any other scheme/host is refused with no socket opened.
  * ``frontier`` — HTTPS to exactly the host named in ``base_url`` at client
    construction (certificate-verified via the default SSL context). Any URL
    whose host differs from the allowlisted one is refused with no socket.

This is an independent adaptation of the benchmark runner's Codex-reviewed
``local_client`` (loopback enforcement, "never raises", usage-parsing guards);
Step-2 must not import from ``experiments/``/``runner/`` (plan A11), so the
logic lives here.

GRACEFUL FAILURE: ``chat()`` never raises. Encode errors, transport errors,
non-200s, undecodable bodies, and malformed choices all return
``ChatResult(ok=False, error=...)`` so the synthesis loop can classify the
failure rather than crash mid-episode. Chat Completions remains the default
wire format; the frontier backend uses the Responses API only for the one
combination Chat Completions rejects: ``reasoning_effort`` with function tools.

Tool calls: ``extract_tool_calls`` consumes the assistant message and returns
both natively-structured ``tool_calls`` and, when those are absent, calls
parsed from the Qwen-style TEXT form (``<function=NAME><parameter=K>V
</parameter></function>``) that local servers emit when the reply starts with
prose. Parsing fails CLOSED: a suspected swallowed/truncated call is reported
as malformed (the loop nudges a re-emit) rather than silently dropped.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import re
import socket
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit


def _retry_after_seconds(body: bytes, attempt: int) -> float:
    """Backoff for a 429: parse the OpenAI ``try again in Ns`` hint when present,
    else exponential (10, 20, 40, …) capped at 60s."""
    fallback: float = min(60.0, 10.0 * (2**attempt))
    try:
        text = body.decode("utf-8", "replace")
    except Exception:  # noqa: BLE001 - never raise from a backoff helper
        return fallback
    m = re.search(r"try again in ([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b", text)
    if not m:
        return fallback
    value = float(m.group(1))
    seconds = value / 1000.0 if m.group(2) == "ms" else value
    return max(1.0, min(60.0, seconds + 0.5))


BACKENDS = ("local", "frontier", "cloud")
RESPONSES_OUTPUT_ITEMS_KEY = "_responses_output_items"


def _is_reasoning_model(model: str) -> bool:
    """True for OpenAI GPT-5 / o-series models, which require
    ``max_completion_tokens`` and reject a non-default ``temperature``."""
    m = model.lower()
    return m.startswith(("gpt-5", "o1", "o1-", "o3", "o3-", "o4", "o4-"))


@dataclass(frozen=True)
class TransportResponse:
    """One HTTP round-trip's raw outcome, reported BY VALUE (never raised).

    ``status`` is the HTTP status (0 when the request never completed);
    ``body`` the raw response bytes; ``error`` a short reason set only on a
    transport-level failure (refused endpoint, timeout, TLS failure), in which
    case ``status == 0`` and ``body == b""``.
    """

    status: int
    body: bytes
    error: str | None = None


# (url, body, headers, timeout_s) -> TransportResponse. The seam tests fake.
Transport = Callable[[str, bytes, dict[str, str], float], TransportResponse]


@dataclass(frozen=True)
class TokenCount:
    input: int = 0
    output: int = 0


@dataclass
class ChatResult:
    """A parsed chat completion (ok=True) or a classified failure (ok=False)."""

    ok: bool
    message: dict[str, Any] = field(default_factory=dict)
    tokens: TokenCount = field(default_factory=TokenCount)
    finish_reason: str | None = None
    status_code: int | None = None
    error: str | None = None


class _AFInetHTTPConnection(http.client.HTTPConnection):
    """``HTTPConnection`` pinned to AF_INET. The stock ``create_connection``
    honors whatever ``getaddrinfo`` returns (a ``localhost`` may yield the v6
    ``::1`` that a macOS sandbox loopback rule does not cover); forcing AF_INET
    guarantees the v4 path. Still proxy-unaware — ``HTTPConnection`` never
    reads proxy env."""

    def connect(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if self.timeout is not None:
            self.sock.settimeout(self.timeout)
        self.sock.connect((self.host, self.port))
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)


def loopback_transport(
    url: str, body: bytes, headers: dict[str, str], timeout_s: float
) -> TransportResponse:
    """Direct AF_INET POST to the literal ``127.0.0.1``; never raises.

    Rejects any non-loopback host fail-closed (no socket opened): forcing
    AF_INET pins the address FAMILY, not the destination, so without this check
    a misconfigured endpoint would egress the prompt/tool schema to an external
    server (and bypass any proxy, since ``http.client`` ignores proxy env).
    """
    parts = urlsplit(url)
    if parts.scheme != "http":
        return TransportResponse(
            status=0, body=b"", error=f"unsupported scheme {parts.scheme!r}"
        )
    if parts.hostname != "127.0.0.1":
        return TransportResponse(
            status=0,
            body=b"",
            error=f"non-loopback host {parts.hostname!r} refused (127.0.0.1-only)",
        )
    conn: _AFInetHTTPConnection | None = None
    try:
        # parts.port raises ValueError on an out-of-range port — keep the access
        # INSIDE the try so a malformed endpoint yields a graceful error.
        port = parts.port or 80
        path = parts.path or "/"
        if parts.query:
            path = f"{path}?{parts.query}"
        conn = _AFInetHTTPConnection("127.0.0.1", port, timeout=timeout_s)
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        return TransportResponse(status=resp.status, body=resp.read())
    except (OSError, http.client.HTTPException, ValueError) as e:
        return TransportResponse(status=0, body=b"", error=f"{type(e).__name__}: {e}")
    finally:
        if conn is not None:
            conn.close()


def make_https_transport(allowed_host: str) -> Transport:
    """Build the frontier transport: HTTPS, certificate-verified, and confined
    to exactly ``allowed_host`` — the single endpoint the trusted host may
    reach. Any other host/scheme is refused fail-closed, before any socket."""

    def https_transport(
        url: str, body: bytes, headers: dict[str, str], timeout_s: float
    ) -> TransportResponse:
        parts = urlsplit(url)
        if parts.scheme != "https":
            return TransportResponse(
                status=0, body=b"", error=f"unsupported scheme {parts.scheme!r}"
            )
        if parts.hostname != allowed_host:
            return TransportResponse(
                status=0,
                body=b"",
                error=(
                    f"host {parts.hostname!r} refused "
                    f"(allowlisted endpoint is {allowed_host!r})"
                ),
            )
        conn: http.client.HTTPSConnection | None = None
        try:
            port = parts.port or 443
            path = parts.path or "/"
            if parts.query:
                path = f"{path}?{parts.query}"
            conn = http.client.HTTPSConnection(
                allowed_host,
                port,
                timeout=timeout_s,
                context=ssl.create_default_context(),
            )
            conn.request("POST", path, body=body, headers=headers)
            resp = conn.getresponse()
            return TransportResponse(status=resp.status, body=resp.read())
        except (OSError, http.client.HTTPException, ValueError) as e:
            return TransportResponse(
                status=0, body=b"", error=f"{type(e).__name__}: {e}"
            )
        finally:
            if conn is not None:
                conn.close()

    return https_transport


@dataclass
class ModelClient:
    """OpenAI Chat Completions client for the Step-2 synthesis loop.

    Build via :meth:`for_backend`, which wires the fail-closed transport that
    matches the backend and resolves the API key. ``chat()`` never raises.
    """

    base_url: str
    model: str
    transport: Transport
    api_key: str = "not-needed"
    backend: str | None = None

    @classmethod
    def for_backend(
        cls,
        backend: str,
        *,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
    ) -> ModelClient:
        """Construct a client for ``backend`` ("local" | "frontier").

        Construction (unlike ``chat``) raises on misconfiguration — a wrong
        backend/URL/key is an operator error that must stop the run before any
        model traffic, not a per-call failure to classify.
        """
        parts = urlsplit(base_url)
        if backend == "local":
            if parts.scheme != "http" or parts.hostname != "127.0.0.1":
                raise ValueError(
                    "local backend requires an http://127.0.0.1:<port> base_url, "
                    f"got {base_url!r}"
                )
            key = "not-needed" if api_key_env is None else os.environ.get(api_key_env)
            if key is None:
                raise ValueError(f"api key env var {api_key_env!r} is not set")
            return cls(
                base_url=base_url,
                model=model,
                transport=loopback_transport,
                api_key=key,
                backend="local",
            )
        if backend == "frontier":
            if parts.scheme != "https" or not parts.hostname:
                raise ValueError(
                    f"frontier backend requires an https:// base_url, got {base_url!r}"
                )
            if not api_key_env:
                raise ValueError("frontier backend requires --api-key-env")
            key = os.environ.get(api_key_env)
            if not key:
                raise ValueError(f"api key env var {api_key_env!r} is not set")
            return cls(
                base_url=base_url,
                model=model,
                transport=make_https_transport(parts.hostname),
                api_key=key,
                backend="frontier",
            )
        if backend == "cloud":
            # A remote OpenAI-compatible endpoint serving OPEN models (e.g.
            # Ollama Cloud, OpenRouter). Same https+key transport as frontier,
            # but labeled distinctly so it is NEVER routed to OpenAI's Responses
            # API: open reasoning models reason via native think tokens under
            # plain Chat Completions tool-use, and reasoning_effort fails closed
            # (like local). Contamination is unaffected -- the model only ever
            # sees the four harness tools (no web), and the synthesized code
            # still runs offline in --network none Docker.
            if parts.scheme != "https" or not parts.hostname:
                raise ValueError(
                    f"cloud backend requires an https:// base_url, got {base_url!r}"
                )
            if not api_key_env:
                raise ValueError("cloud backend requires --api-key-env")
            key = os.environ.get(api_key_env)
            if not key:
                raise ValueError(f"api key env var {api_key_env!r} is not set")
            return cls(
                base_url=base_url,
                model=model,
                transport=make_https_transport(parts.hostname),
                api_key=key,
                backend="cloud",
            )
        raise ValueError(f"unknown backend {backend!r} (expected one of {BACKENDS})")

    def _is_frontier_backend(self) -> bool:
        if self.backend is not None:
            return self.backend == "frontier"
        return urlsplit(self.base_url).scheme == "https"

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.2,
        max_tokens: int | None = None,
        timeout_s: float = 600.0,
        reasoning_effort: str | None = None,
        max_429_retries: int = 4,
    ) -> ChatResult:
        """POST one chat completion and parse it. Returns ChatResult; NEVER raises.

        When ``reasoning_effort`` is set (a GPT-5 / o-series reasoning model), the
        Chat Completions payload uses ``max_completion_tokens`` and
        ``reasoning_effort`` and OMITS ``temperature`` — those models reject
        ``max_tokens`` and a non-default temperature. On the frontier backend,
        ``reasoning_effort`` with function tools is translated to the Responses
        API because OpenAI's Chat Completions rejects that combination. The
        cloud backend passes ``reasoning_effort`` straight through on Chat
        Completions, keeping the plain payload shape (temperature +
        max_tokens): Ollama-style OpenAI-compatible servers accept the
        combination with tools (validated live against ollama.com 2026-07-16,
        which honors none/low/medium/high/max and 400s unknown values). Local
        backends still fail closed because they do not implement
        ``/v1/responses``. A 429 (rate limit) is retried with bounded backoff
        rather than surfaced as a terminal failure."""
        if reasoning_effort is not None and tools and self.backend != "cloud":
            if self._is_frontier_backend():
                return self._responses_chat(
                    messages,
                    tools=tools,
                    max_tokens=max_tokens,
                    timeout_s=timeout_s,
                    reasoning_effort=reasoning_effort,
                    max_429_retries=max_429_retries,
                )
            return ChatResult(
                ok=False,
                error="reasoning_effort_with_tools_unsupported: local backend "
                "does not implement the Responses API; Chat Completions rejects "
                "reasoning_effort alongside function tools; refusing instead of "
                "silently running "
                "at default reasoning",
            )
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": _chat_completion_messages(messages),
            "stream": False,
        }
        if self.backend == "cloud":
            # Keep the exact payload shape every prior cloud batch used
            # (temperature + max_tokens) so effort lanes stay comparable;
            # reasoning_effort rides alongside when requested.
            payload["temperature"] = temperature
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens
            if reasoning_effort is not None:
                payload["reasoning_effort"] = reasoning_effort
        elif reasoning_effort is not None or _is_reasoning_model(self.model):
            # GPT-5 / o-series need max_completion_tokens and reject a
            # non-default temperature — detected by name OR explicit effort.
            if max_tokens is not None:
                payload["max_completion_tokens"] = max_tokens
            if reasoning_effort is not None:
                payload["reasoning_effort"] = reasoning_effort
        else:
            payload["temperature"] = temperature
            if max_tokens is not None:
                payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = tools
        try:
            body = json.dumps(payload).encode("utf-8")
        except (TypeError, ValueError) as e:
            return ChatResult(
                ok=False, error=f"request_encode_error {type(e).__name__}: {e}"
            )
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        url = self.base_url.rstrip("/") + "/chat/completions"
        result = ChatResult(ok=False, error="no_attempt")
        for attempt in range(max_429_retries + 1):
            try:
                resp = self.transport(url, body, headers, timeout_s)
            except Exception as e:  # noqa: BLE001 - a bad transport must not crash
                return ChatResult(
                    ok=False, error=f"transport_raised {type(e).__name__}: {e}"
                )
            try:
                result = self._parse(resp)
            except Exception as e:  # noqa: BLE001 - a bad transport's payload, ditto
                return ChatResult(
                    ok=False, error=f"parse_error {type(e).__name__}: {e}"
                )
            if result.status_code != 429 or attempt == max_429_retries:
                return result
            # Rate limited: back off (honor the response's hint when present) and
            # retry, so a per-minute TPM cap paces the loop instead of failing it.
            time.sleep(_retry_after_seconds(resp.body, attempt))
        return result

    def _responses_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        max_tokens: int | None,
        timeout_s: float,
        reasoning_effort: str,
        max_429_retries: int,
    ) -> ChatResult:
        try:
            payload: dict[str, Any] = {
                "model": self.model,
                "input": _messages_to_responses_input(messages),
                "tools": _tools_to_responses_tools(tools),
                "reasoning": {"effort": reasoning_effort},
                "include": ["reasoning.encrypted_content"],
                "store": False,
            }
            if max_tokens is not None:
                payload["max_output_tokens"] = max_tokens
            body = json.dumps(payload).encode("utf-8")
        except (TypeError, ValueError) as e:
            return ChatResult(
                ok=False, error=f"request_encode_error {type(e).__name__}: {e}"
            )
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        url = self.base_url.rstrip("/") + "/responses"
        result = ChatResult(ok=False, error="no_attempt")
        for attempt in range(max_429_retries + 1):
            try:
                resp = self.transport(url, body, headers, timeout_s)
            except Exception as e:  # noqa: BLE001 - a bad transport must not crash
                return ChatResult(
                    ok=False, error=f"transport_raised {type(e).__name__}: {e}"
                )
            try:
                result = self._parse_responses(resp)
            except Exception as e:  # noqa: BLE001 - a bad transport's payload, ditto
                return ChatResult(
                    ok=False, error=f"parse_error {type(e).__name__}: {e}"
                )
            if result.status_code != 429 or attempt == max_429_retries:
                return result
            time.sleep(_retry_after_seconds(resp.body, attempt))
        return result

    def _parse(self, resp: TransportResponse) -> ChatResult:
        if resp.error is not None:
            return ChatResult(ok=False, error=f"transport_error: {resp.error}")
        if not isinstance(resp.body, bytes | bytearray):
            return ChatResult(
                ok=False,
                status_code=resp.status,
                error="malformed_response: non-bytes body",
            )
        if resp.status != 200:
            snippet = resp.body[:200].decode("utf-8", "replace")
            return ChatResult(
                ok=False,
                status_code=resp.status,
                error=f"http_status_{resp.status}: {snippet}",
            )
        try:
            obj = json.loads(resp.body)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            return ChatResult(
                ok=False, status_code=resp.status, error=f"json_decode_error: {e}"
            )
        if not isinstance(obj, dict):
            return ChatResult(
                ok=False,
                status_code=resp.status,
                error="malformed_response: not an object",
            )
        choices = obj.get("choices")
        if not isinstance(choices, list) or not choices:
            return ChatResult(
                ok=False,
                status_code=resp.status,
                error="malformed_response: no choices",
            )
        choice = choices[0]
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict):
            return ChatResult(
                ok=False,
                status_code=resp.status,
                error="malformed_response: choice has no message object",
            )
        # Key PRESENCE decides (Codex [medium/high], M4 rounds 3-4): only an
        # OMITTED finish_reason maps to None (a local server legitimately
        # leaving the field out). Any PRESENT non-string value — a drifted
        # ["length"], and equally an explicit JSON null, which in OpenAI
        # semantics is the "not finished yet" streaming state — becomes the
        # canonical 'malformed:<typename>' string, so a fail-closed consumer
        # (extract-oracle) retries/fails it instead of tolerating it as an
        # omission. Type name only: no server-controlled bytes ride along.
        if "finish_reason" not in choice:
            finish_reason = None
        else:
            finish_reason = choice["finish_reason"]
            if not isinstance(finish_reason, str):
                finish_reason = f"malformed:{type(finish_reason).__name__}"
        return ChatResult(
            ok=True,
            message=message,
            tokens=_usage_to_tokens(obj.get("usage")),
            finish_reason=finish_reason,
            status_code=resp.status,
        )

    def _parse_responses(self, resp: TransportResponse) -> ChatResult:
        if resp.error is not None:
            return ChatResult(ok=False, error=f"transport_error: {resp.error}")
        if not isinstance(resp.body, bytes | bytearray):
            return ChatResult(
                ok=False,
                status_code=resp.status,
                error="malformed_response: non-bytes body",
            )
        if resp.status != 200:
            snippet = resp.body[:200].decode("utf-8", "replace")
            return ChatResult(
                ok=False,
                status_code=resp.status,
                error=f"http_status_{resp.status}: {snippet}",
            )
        try:
            obj = json.loads(resp.body)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            return ChatResult(
                ok=False, status_code=resp.status, error=f"json_decode_error: {e}"
            )
        if not isinstance(obj, dict):
            return ChatResult(
                ok=False,
                status_code=resp.status,
                error="malformed_response: not an object",
            )
        output = obj.get("output")
        if not isinstance(output, list):
            return ChatResult(
                ok=False,
                status_code=resp.status,
                error="malformed_response: output is not an array",
            )

        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        saw_message = False
        for i, item in enumerate(output):
            if not isinstance(item, dict):
                return ChatResult(
                    ok=False,
                    status_code=resp.status,
                    error=f"malformed_response: output[{i}] is not an object",
                )
            item_type = item.get("type")
            if item_type == "reasoning":
                continue
            if item_type == "function_call":
                call_id = item.get("call_id")
                name = item.get("name")
                arguments = item.get("arguments")
                if not isinstance(call_id, str) or not call_id:
                    return ChatResult(
                        ok=False,
                        status_code=resp.status,
                        error=f"malformed_response: output[{i}] function_call "
                        "has no call_id",
                    )
                if not isinstance(name, str) or not name:
                    return ChatResult(
                        ok=False,
                        status_code=resp.status,
                        error=f"malformed_response: output[{i}] function_call "
                        "has no name",
                    )
                if not isinstance(arguments, str):
                    return ChatResult(
                        ok=False,
                        status_code=resp.status,
                        error=f"malformed_response: output[{i}] function_call "
                        "arguments is not a string",
                    )
                tool_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": arguments},
                    }
                )
                continue
            if item_type == "message":
                saw_message = True
                content = item.get("content")
                if not isinstance(content, list):
                    return ChatResult(
                        ok=False,
                        status_code=resp.status,
                        error=f"malformed_response: output[{i}] message content "
                        "is not an array",
                    )
                for j, part in enumerate(content):
                    if not isinstance(part, dict):
                        return ChatResult(
                            ok=False,
                            status_code=resp.status,
                            error=f"malformed_response: output[{i}].content[{j}] "
                            "is not an object",
                        )
                    if part.get("type") != "output_text":
                        continue
                    text = part.get("text")
                    if not isinstance(text, str):
                        return ChatResult(
                            ok=False,
                            status_code=resp.status,
                            error=f"malformed_response: output[{i}].content[{j}] "
                            "output_text has no text",
                        )
                    text_parts.append(text)
                continue
            return ChatResult(
                ok=False,
                status_code=resp.status,
                error=f"malformed_response: unsupported output type {item_type!r}",
            )

        if not saw_message and not tool_calls:
            return ChatResult(
                ok=False,
                status_code=resp.status,
                error="malformed_response: output has no message or function_call",
            )

        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_parts) if saw_message else None,
            RESPONSES_OUTPUT_ITEMS_KEY: output,
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        finish_reason: str | None
        if tool_calls:
            finish_reason = "tool_calls"
        else:
            status = obj.get("status")
            status_reason = "stop" if status == "completed" else status
            finish_reason = status_reason if isinstance(status_reason, str) else None
        return ChatResult(
            ok=True,
            message=message,
            tokens=_responses_usage_to_tokens(obj.get("usage")),
            finish_reason=finish_reason,
            status_code=resp.status,
        )


def _usage_to_tokens(usage: Any) -> TokenCount:
    """OpenAI ``usage`` -> TokenCount, guarding server-supplied junk so a valid
    completion is never downgraded to an error by a bad usage field."""
    if not isinstance(usage, dict):
        return TokenCount()

    return TokenCount(
        input=_usage_int(usage, "prompt_tokens"),
        output=_usage_int(usage, "completion_tokens"),
    )


def _responses_usage_to_tokens(usage: Any) -> TokenCount:
    """Responses ``usage`` -> TokenCount, using the same untrusted-number guard
    as Chat Completions usage parsing."""
    if not isinstance(usage, dict):
        return TokenCount()
    return TokenCount(
        input=_usage_int(usage, "input_tokens"),
        output=_usage_int(usage, "output_tokens"),
    )


def _usage_int(usage: dict[Any, Any], key: str) -> int:
    v = usage.get(key, 0)
    # bool is an int subclass: a stray true/false is not a count.
    if isinstance(v, bool):
        return 0
    # int is always finite; feeding a huge int to math.isfinite raises
    # OverflowError ("int too large to convert to float"), so branch first.
    if isinstance(v, int):
        return v
    # json.loads parses Infinity/NaN by default; int() would raise on them.
    if isinstance(v, float) and math.isfinite(v):
        return int(v)
    return 0


def _chat_completion_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {k: v for k, v in msg.items() if k != RESPONSES_OUTPUT_ITEMS_KEY}
        for msg in messages
    ]


def _answered_tool_call_ids(messages: list[dict[str, Any]]) -> set[str]:
    answered: set[str] = set()
    for msg in messages:
        if msg.get("role") != "tool":
            continue
        call_id = msg.get("tool_call_id")
        if isinstance(call_id, str) and call_id:
            answered.add(call_id)
    return answered


def _should_replay_responses_output_item(
    item: Any, answered_call_ids: set[str]
) -> bool:
    if not isinstance(item, dict) or item.get("type") != "function_call":
        return True
    call_id = item.get("call_id")
    return isinstance(call_id, str) and call_id in answered_call_ids


def _messages_to_responses_input(messages: list[dict[str, Any]]) -> list[Any]:
    answered_call_ids = _answered_tool_call_ids(messages)
    input_items: list[Any] = []
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            raw_output_items = msg.get(RESPONSES_OUTPUT_ITEMS_KEY)
            if isinstance(raw_output_items, list):
                input_items.extend(
                    item
                    for item in raw_output_items
                    if _should_replay_responses_output_item(item, answered_call_ids)
                )
                continue
            if msg.get("tool_calls"):
                content = msg.get("content")
                if isinstance(content, str) and content:
                    input_items.append({"role": "assistant", "content": content})
                raw_calls = msg.get("tool_calls")
                if isinstance(raw_calls, list):
                    for i, raw_call in enumerate(raw_calls):
                        if not isinstance(raw_call, dict):
                            continue
                        function = raw_call.get("function")
                        if not isinstance(function, dict):
                            continue
                        raw_call_id = raw_call.get("id")
                        call_id = (
                            raw_call_id
                            if isinstance(raw_call_id, str) and raw_call_id
                            else f"call_{i}"
                        )
                        if call_id not in answered_call_ids:
                            continue
                        arguments = function.get("arguments", "")
                        if not isinstance(arguments, str):
                            arguments = json.dumps(arguments)
                        input_items.append(
                            {
                                "type": "function_call",
                                "call_id": call_id,
                                "name": function.get("name", ""),
                                "arguments": arguments,
                            }
                        )
                    continue
        if role == "tool":
            tool_call_id = msg.get("tool_call_id")
            input_items.append(
                {
                    "type": "function_call_output",
                    "call_id": tool_call_id if isinstance(tool_call_id, str) else "",
                    "output": msg.get("content", ""),
                }
            )
            continue
        input_items.append({"role": role, "content": msg.get("content", "")})
    return input_items


def _tools_to_responses_tools(tools: list[dict[str, Any]]) -> list[Any]:
    responses_tools: list[Any] = []
    for tool in tools:
        if not isinstance(tool, dict):
            responses_tools.append(tool)
            continue
        function = tool.get("function")
        if tool.get("type") != "function" or not isinstance(function, dict):
            responses_tools.append(tool)
            continue
        flat: dict[str, Any] = {"type": "function"}
        for key in ("name", "description", "parameters", "strict"):
            if key in function:
                flat[key] = function[key]
        responses_tools.append(flat)
    return responses_tools


# --- tool-call extraction -----------------------------------------------------


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str | None = None


@dataclass(frozen=True)
class ExtractedCalls:
    """Tool calls recovered from an assistant message.

    ``native`` is True when the calls came from the structured ``tool_calls``
    array (reply with ``role:"tool"`` messages) and False when they were parsed
    from the text form (reply with a user-role ``<tool_response>`` block — the
    server's chat template has no matching structured call to pair a tool role
    with). ``malformed`` lists fail-closed parse rejections: the loop must
    nudge a re-emit, never guess at a dropped/truncated call.
    """

    calls: list[ToolCall]
    malformed: list[str]
    native: bool
    text: str


_FUNC_RE = re.compile(r"<function=([\w.-]+)>(.*?)</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([\w.-]+)>(.*?)</parameter>", re.DOTALL)
_OPEN_RES = (re.compile(r"<function=[\w.-]*>?"), re.compile(r"<parameter=[\w.-]*>?"))
_CLOSE_RES = (re.compile(r"</function>"), re.compile(r"</parameter>"))


def extract_tool_calls(message: dict[str, Any]) -> ExtractedCalls:
    """Recover tool calls from an assistant message; never raises.

    Native ``tool_calls`` win. When absent, fall back to the Qwen text form —
    local servers' parsers only fire when the reply STARTS with the call, so a
    prose-then-call reply lands here as plain content (a known mlx_lm.server
    behavior). Fail closed on anything suspicious.
    """
    calls: list[ToolCall] = []
    malformed: list[str] = []
    content = message.get("content")
    text = content if isinstance(content, str) else ""

    raw_calls = message.get("tool_calls")
    if isinstance(raw_calls, list) and raw_calls:
        for i, rc in enumerate(raw_calls):
            # Every native call gets a non-null id keyed to its RAW index. The
            # loop rebuilds the assistant message from these same ToolCalls, so
            # each tool-role reply's id matches — a server that omits ids (or a
            # dropped malformed entry) can no longer desync the two, which would
            # 400 an OpenAI-compatible frontier request.
            if not isinstance(rc, dict):
                malformed.append(f"tool_calls[{i}]: not an object")
                continue
            fn = rc.get("function")
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                malformed.append(f"tool_calls[{i}]: no function name")
                continue
            args_raw = fn.get("arguments")
            if isinstance(args_raw, dict):
                args: Any = args_raw
            elif isinstance(args_raw, str):
                try:
                    args = json.loads(args_raw) if args_raw.strip() else {}
                except (json.JSONDecodeError, RecursionError, ValueError) as e:
                    # RecursionError: a deeply-nested valid-JSON args string
                    # (json.loads recurses); it must be classified, not raised.
                    malformed.append(
                        f"tool_calls[{i}] {fn['name']}: bad JSON args: "
                        f"{type(e).__name__}"
                    )
                    continue
            else:
                args = {}
            if not isinstance(args, dict):
                malformed.append(f"tool_calls[{i}] {fn['name']}: args not an object")
                continue
            call_id = rc.get("id")
            calls.append(
                ToolCall(
                    name=fn["name"],
                    arguments=args,
                    id=call_id if isinstance(call_id, str) and call_id else f"call_{i}",
                )
            )
        return ExtractedCalls(calls=calls, malformed=malformed, native=True, text=text)

    # Text-form fallback.
    consumed: list[tuple[int, int]] = []
    for m in _FUNC_RE.finditer(text):
        consumed.append(m.span())
        body = m.group(2)
        args = {}
        param_spans: list[tuple[int, int]] = []
        bad = False
        for pm in _PARAM_RE.finditer(body):
            param_spans.append(pm.span())
            value = pm.group(2)
            # A value carrying EITHER open delimiter means the non-greedy match
            # merged an adjacent/nested call into this value (e.g. a missing
            # inner </parameter> lets the regex swallow the next <parameter=…>).
            # Fail closed on either (not only when BOTH appear) — a swallowed
            # value silently corrupts the call, and this grammar genuinely
            # cannot carry a value that embeds its own delimiters, so a nudge to
            # re-emit (natively, ideally) beats a wrong call. This is why code
            # whose source legitimately contains these tokens must go via the
            # native tool_calls path, not the text form.
            if "<function=" in value or "<parameter=" in value:
                malformed.append(
                    f"{m.group(1)}: parameter {pm.group(1)!r} contains a tool "
                    "delimiter (swallowed/adjacent call or literal delimiter)"
                )
                bad = True
                break
            args[pm.group(1)] = _trim_block(value)
        if bad:
            continue
        # An unmatched delimiter OUTSIDE the parsed parameter spans means a
        # dropped/truncated value — flag it rather than silently truncate.
        leftover = _outside_spans(body, param_spans)
        if _has_delimiter(leftover):
            malformed.append(f"{m.group(1)}: unmatched delimiter in call body")
            continue
        calls.append(ToolCall(name=m.group(1), arguments=args))
    leftover = _outside_spans(text, consumed)
    if _has_delimiter(leftover):
        malformed.append("unmatched <function=/</function> delimiter outside calls")
    return ExtractedCalls(calls=calls, malformed=malformed, native=False, text=text)


def _trim_block(value: str) -> str:
    """Strip exactly one leading and one trailing newline (tag formatting),
    preserving all other whitespace — indentation in code values is
    load-bearing; a general ``.strip()`` would corrupt it."""
    if value.startswith("\n"):
        value = value[1:]
    elif value.startswith("\r\n"):
        value = value[2:]
    if value.endswith("\n"):
        value = value[:-1]
        if value.endswith("\r"):
            value = value[:-1]
    return value


def _outside_spans(text: str, spans: list[tuple[int, int]]) -> str:
    parts = []
    pos = 0
    for start, end in sorted(spans):
        parts.append(text[pos:start])
        pos = max(pos, end)
    parts.append(text[pos:])
    return "".join(parts)


def _has_delimiter(text: str) -> bool:
    return any(r.search(text) for r in (*_OPEN_RES, *_CLOSE_RES))
