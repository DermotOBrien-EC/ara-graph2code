"""M1 live-path tests for ara_step2: model client, tool confinement, synthesis
loop, staging guards, and the Docker sandbox.

Tiers mirror the harness tests:
  * Core — dependency-free, no network, no Docker: fake transports drive the
    client; a scripted fake client drives the loop; command construction is
    asserted without a daemon. Always runs in CI.
  * Gated — ``needs_docker`` (a reachable daemon; runs real containers) and
    ``real_client`` (a live local model server; the full M1 acceptance).
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

import pytest

from ara_step2.execute import ExecuteResult
from ara_step2.model_client import (
    RESPONSES_OUTPUT_ITEMS_KEY,
    ChatResult,
    ModelClient,
    TokenCount,
    ToolCall,
    TransportResponse,
    extract_tool_calls,
    loopback_transport,
    make_https_transport,
)
from ara_step2.sandbox_docker import (
    build_image,
    docker_available,
    run_module_sandboxed,
    sandbox_probe,
    sandbox_run_command,
)
from ara_step2.staging import TASK_BRIEF, StagingError, stage_arm_a
from ara_step2.subproc import ProcResult
from ara_step2.synth import (
    RunFeedback,
    SynthConfig,
    ToolDispatcher,
    synthesize,
)

REPO = Path(__file__).resolve().parents[1]


def _ok_response(message: dict) -> TransportResponse:
    body = json.dumps(
        {
            "choices": [{"message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
    ).encode()
    return TransportResponse(status=200, body=body)


def _responses_response(
    output: list[dict], usage: dict | None = None, status: str = "completed"
) -> TransportResponse:
    response_usage = (
        usage if usage is not None else {"input_tokens": 10, "output_tokens": 5}
    )
    body = json.dumps(
        {
            "status": status,
            "output": output,
            "usage": response_usage,
        }
    ).encode()
    return TransportResponse(status=200, body=body)


def _client(transport) -> ModelClient:
    return ModelClient(
        base_url="http://127.0.0.1:9/v1", model="test-model", transport=transport
    )


def _frontier_client(transport) -> ModelClient:
    return ModelClient(
        base_url="https://api.test/v1",
        model="gpt-5.5",
        transport=transport,
        backend="frontier",
    )


# --- model client: transports refuse everything but their endpoint -----------


def test_loopback_transport_refuses_non_loopback() -> None:
    for url in (
        "http://example.com/v1/chat/completions",
        "http://localhost:8080/v1/chat/completions",  # could resolve to ::1
        "http://[::1]:8080/v1/chat/completions",
        "https://127.0.0.1:8080/v1/chat/completions",  # wrong scheme
    ):
        resp = loopback_transport(url, b"{}", {}, 1.0)
        assert resp.status == 0 and resp.error is not None, url


def test_https_transport_refuses_other_hosts() -> None:
    t = make_https_transport("api.example.com")
    for url in (
        "https://evil.example.net/v1/chat/completions",
        "http://api.example.com/v1/chat/completions",  # wrong scheme
        "https:///v1/chat/completions",  # no host
    ):
        resp = t(url, b"{}", {}, 1.0)
        assert resp.status == 0 and resp.error is not None, url


def test_for_backend_local_validates_url() -> None:
    with pytest.raises(ValueError):
        ModelClient.for_backend("local", base_url="http://localhost:8080/v1", model="m")
    with pytest.raises(ValueError):
        ModelClient.for_backend(
            "local", base_url="https://127.0.0.1:8080/v1", model="m"
        )
    c = ModelClient.for_backend("local", base_url="http://127.0.0.1:8080/v1", model="m")
    assert c.transport is loopback_transport


def test_for_backend_frontier_needs_https_and_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError):
        ModelClient.for_backend(
            "frontier",
            base_url="http://api.example.com/v1",
            model="m",
            api_key_env="X",
        )
    with pytest.raises(ValueError):
        ModelClient.for_backend(
            "frontier", base_url="https://api.example.com/v1", model="m"
        )
    monkeypatch.delenv("ARA_TEST_KEY", raising=False)
    with pytest.raises(ValueError):
        ModelClient.for_backend(
            "frontier",
            base_url="https://api.example.com/v1",
            model="m",
            api_key_env="ARA_TEST_KEY",
        )
    monkeypatch.setenv("ARA_TEST_KEY", "sk-test")
    c = ModelClient.for_backend(
        "frontier",
        base_url="https://api.example.com/v1",
        model="m",
        api_key_env="ARA_TEST_KEY",
    )
    assert c.api_key == "sk-test"

    with pytest.raises(ValueError):
        ModelClient.for_backend("h200", base_url="https://x/v1", model="m")


def test_for_backend_cloud_needs_https_and_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A remote OpenAI-compatible endpoint for OPEN models (Ollama Cloud,
    # OpenRouter): https + key like frontier, but labeled "cloud" so it never
    # routes to the Responses API.
    with pytest.raises(ValueError):
        ModelClient.for_backend(
            "cloud", base_url="http://ollama.com/v1", model="m", api_key_env="X"
        )
    with pytest.raises(ValueError):
        ModelClient.for_backend("cloud", base_url="https://ollama.com/v1", model="m")
    monkeypatch.delenv("ARA_TEST_KEY", raising=False)
    with pytest.raises(ValueError):
        ModelClient.for_backend(
            "cloud",
            base_url="https://ollama.com/v1",
            model="m",
            api_key_env="ARA_TEST_KEY",
        )
    monkeypatch.setenv("ARA_TEST_KEY", "sk-cloud")
    c = ModelClient.for_backend(
        "cloud",
        base_url="https://ollama.com/v1",
        model="glm-4.6",
        api_key_env="ARA_TEST_KEY",
    )
    assert c.api_key == "sk-cloud" and c.backend == "cloud"


def test_cloud_reasoning_effort_with_tools_passes_through() -> None:
    """Cloud must NOT route to the (unimplemented) Responses API and must NOT
    fail closed: Ollama-style servers accept reasoning_effort with tools on
    Chat Completions (validated live 2026-07-16), so the flag rides along in
    the PLAIN payload shape every prior cloud batch used (temperature +
    max_tokens, never max_completion_tokens)."""
    seen: dict = {}

    def transport(url, body, headers, timeout):
        seen["url"] = url
        seen["payload"] = json.loads(body)
        return _ok_response({"role": "assistant", "content": "hi"})

    c = ModelClient(
        base_url="https://ollama.com/v1",
        model="glm-5.2",
        transport=transport,
        api_key="sk-cloud",
        backend="cloud",
    )
    r = c.chat(
        [{"role": "user", "content": "x"}],
        tools=[{"type": "function", "function": {"name": "f"}}],
        reasoning_effort="max",
        max_tokens=40000,
    )
    assert r.ok
    assert seen["url"].endswith("/chat/completions")
    assert seen["payload"]["reasoning_effort"] == "max"
    assert seen["payload"]["temperature"] == 0.2
    assert seen["payload"]["max_tokens"] == 40000
    assert "max_completion_tokens" not in seen["payload"]


def test_cloud_without_reasoning_effort_payload_unchanged() -> None:
    """Omitting the flag on cloud must produce the historical payload exactly:
    no reasoning_effort key at all (the serve default stays in charge)."""
    seen: dict = {}

    def transport(url, body, headers, timeout):
        seen["payload"] = json.loads(body)
        return _ok_response({"role": "assistant", "content": "hi"})

    c = ModelClient(
        base_url="https://ollama.com/v1",
        model="glm-5.2",
        transport=transport,
        api_key="sk-cloud",
        backend="cloud",
    )
    r = c.chat([{"role": "user", "content": "x"}], max_tokens=40000)
    assert r.ok
    assert "reasoning_effort" not in seen["payload"]
    assert seen["payload"]["temperature"] == 0.2
    assert seen["payload"]["max_tokens"] == 40000


# --- model client: chat never raises ------------------------------------------


def test_chat_happy_path() -> None:
    c = _client(
        lambda url, b, h, t: _ok_response({"role": "assistant", "content": "hi"})
    )
    r = c.chat([{"role": "user", "content": "x"}])
    assert r.ok and r.message["content"] == "hi"
    assert r.tokens == TokenCount(input=10, output=5)


def test_chat_finish_reason_absent_vs_malformed() -> None:
    """Absent finish_reason stays None; a present-but-non-string one becomes
    the canonical 'malformed:<type>' string (type name only — no server
    bytes), so a fail-closed consumer can tell schema drift from an omitted
    field (Codex [medium], M4 round 3)."""

    def _resp(choice_extra: dict) -> TransportResponse:
        body = json.dumps(
            {
                "choices": [
                    {"message": {"role": "assistant", "content": "x"}} | choice_extra
                ]
            }
        ).encode()
        return TransportResponse(status=200, body=body)

    absent = _client(lambda *a: _resp({})).chat([])
    assert absent.ok and absent.finish_reason is None
    stop = _client(lambda *a: _resp({"finish_reason": "stop"})).chat([])
    assert stop.ok and stop.finish_reason == "stop"
    drifted = _client(lambda *a: _resp({"finish_reason": ["length"]})).chat([])
    assert drifted.ok and drifted.finish_reason == "malformed:list"
    # An explicit JSON null is PRESENT drift (Codex [high], round 4) — only
    # a missing KEY may map to None.
    null = _client(lambda *a: _resp({"finish_reason": None})).chat([])
    assert null.ok and null.finish_reason == "malformed:NoneType"


def test_chat_classifies_failures_without_raising() -> None:
    cases = [
        TransportResponse(status=0, body=b"", error="ConnectionRefusedError: x"),
        TransportResponse(status=500, body=b"boom"),
        TransportResponse(status=200, body=b"not json"),
        TransportResponse(status=200, body=b"[]"),
        TransportResponse(status=200, body=json.dumps({"choices": []}).encode()),
        TransportResponse(
            status=200, body=json.dumps({"choices": [{"message": 3}]}).encode()
        ),
        TransportResponse(status=200, body="not-bytes"),  # type: ignore[arg-type]
    ]
    for resp in cases:
        r = _client(lambda url, b, h, t, resp=resp: resp).chat([])
        assert not r.ok and r.error, resp

    def _raises(url, b, h, t):
        raise RuntimeError("bad transport")

    r = _client(_raises).chat([])
    assert not r.ok and "transport_raised" in (r.error or "")

    r = _client(lambda url, b, h, t: _ok_response({"role": "assistant"})).chat(
        [{"role": "user", "content": object()}]  # unserializable
    )
    assert not r.ok and "request_encode_error" in (r.error or "")


def test_chat_reasoning_model_payload_by_name() -> None:
    """A GPT-5/o-series model (detected by NAME) must get max_completion_tokens
    and no temperature/max_tokens — those models reject both."""
    seen: dict = {}

    def transport(url, body, headers, timeout):
        seen["payload"] = json.loads(body)
        return _ok_response({"role": "assistant", "content": "hi"})

    c = ModelClient(
        base_url="http://127.0.0.1:9/v1", model="gpt-5.5", transport=transport
    )
    r = c.chat([{"role": "user", "content": "x"}], max_tokens=1234)
    assert r.ok
    assert seen["payload"]["max_completion_tokens"] == 1234
    assert "max_tokens" not in seen["payload"]
    assert "temperature" not in seen["payload"]
    assert "reasoning_effort" not in seen["payload"]  # none requested


def test_chat_reasoning_effort_sent_without_tools() -> None:
    """An explicit reasoning_effort (no tools) is sent and switches the payload
    to reasoning style even for a non-reasoning model name."""
    seen: dict = {}

    def transport(url, body, headers, timeout):
        seen["payload"] = json.loads(body)
        return _ok_response({"role": "assistant", "content": "hi"})

    r = _client(transport).chat(
        [{"role": "user", "content": "x"}], max_tokens=99, reasoning_effort="high"
    )
    assert r.ok
    assert seen["payload"]["reasoning_effort"] == "high"
    assert seen["payload"]["max_completion_tokens"] == 99
    assert "temperature" not in seen["payload"]


def test_chat_refuses_reasoning_effort_with_tools_on_local() -> None:
    """Local servers do not implement /v1/responses, so reasoning_effort+tools
    stays a classified refusal and the transport is never reached."""
    calls: list = []

    def transport(url, body, headers, timeout):
        calls.append(url)
        return _ok_response({"role": "assistant", "content": "hi"})

    r = _client(transport).chat(
        [{"role": "user", "content": "x"}],
        tools=[{"type": "function", "function": {"name": "f"}}],
        reasoning_effort="high",
    )
    assert not r.ok
    assert "reasoning_effort_with_tools_unsupported" in (r.error or "")
    assert calls == []  # refused before any egress


def test_chat_reasoning_effort_with_tools_frontier_uses_responses_shape() -> None:
    seen: dict = {}

    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a value.",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"],
                },
                "strict": True,
            },
        }
    ]
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "look up x"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_lookup",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"q":"x"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_lookup", "content": '{"value": 2}'},
        {"role": "assistant", "content": "prior final answer"},
    ]

    def transport(url, body, headers, timeout):
        seen["url"] = url
        seen["payload"] = json.loads(body)
        return _responses_response(
            [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "done"}],
                }
            ]
        )

    r = _frontier_client(transport).chat(
        messages,
        tools=tools,
        max_tokens=123,
        reasoning_effort="low",
        temperature=0.9,
    )
    assert r.ok and r.message["content"] == "done"
    assert seen["url"] == "https://api.test/v1/responses"
    payload = seen["payload"]
    assert payload["reasoning"] == {"effort": "low"}
    assert payload["max_output_tokens"] == 123
    assert payload["store"] is False
    assert payload["include"] == ["reasoning.encrypted_content"]
    assert "temperature" not in payload
    assert "max_completion_tokens" not in payload
    assert payload["tools"] == [
        {
            "type": "function",
            "name": "lookup",
            "description": "Look up a value.",
            "parameters": tools[0]["function"]["parameters"],
            "strict": True,
        }
    ]
    assert payload["input"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "look up x"},
        {
            "type": "function_call",
            "call_id": "call_lookup",
            "name": "lookup",
            "arguments": '{"q":"x"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call_lookup",
            "output": '{"value": 2}',
        },
        {"role": "assistant", "content": "prior final answer"},
    ]


def test_responses_replays_raw_reasoning_and_function_call_items_next_turn() -> None:
    payloads: list[dict[str, object]] = []
    reasoning_item = {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [],
        "encrypted_content": "encrypted-replay-token",
    }
    function_call_item = {
        "type": "function_call",
        "id": "fc_1",
        "call_id": "call_lookup",
        "name": "lookup",
        "arguments": '{"q":"x"}',
        "status": "completed",
    }
    outputs = [
        [reasoning_item, function_call_item],
        [
            {
                "type": "message",
                "id": "msg_2",
                "content": [{"type": "output_text", "text": "done"}],
            }
        ],
    ]

    def transport(url, body, headers, timeout):
        payloads.append(json.loads(body))
        return _responses_response(outputs[len(payloads) - 1])

    tools = [{"type": "function", "function": {"name": "lookup"}}]
    messages = [{"role": "user", "content": "look up x"}]

    first = _frontier_client(transport).chat(
        messages,
        tools=tools,
        reasoning_effort="low",
    )
    assert first.ok, first.error
    assert first.message[RESPONSES_OUTPUT_ITEMS_KEY] == [
        reasoning_item,
        function_call_item,
    ]

    messages.append(first.message)
    messages.append(
        {
            "role": "tool",
            "tool_call_id": "call_lookup",
            "content": '{"value": 2}',
        }
    )
    second = _frontier_client(transport).chat(
        messages,
        tools=tools,
        reasoning_effort="low",
    )

    assert second.ok, second.error
    assert payloads[0]["include"] == ["reasoning.encrypted_content"]
    assert payloads[1]["include"] == ["reasoning.encrypted_content"]
    assert payloads[1]["input"] == [
        {"role": "user", "content": "look up x"},
        reasoning_item,
        function_call_item,
        {
            "type": "function_call_output",
            "call_id": "call_lookup",
            "output": '{"value": 2}',
        },
    ]


def test_responses_replay_filters_unanswered_malformed_function_call() -> None:
    payloads: list[dict[str, object]] = []
    reasoning_item = {
        "type": "reasoning",
        "id": "rs_partial",
        "summary": [],
        "encrypted_content": "encrypted-replay-token",
    }
    valid_call_item = {
        "type": "function_call",
        "id": "fc_valid",
        "call_id": "call_valid",
        "name": "lookup",
        "arguments": '{"q":"x"}',
        "status": "completed",
    }
    dropped_call_item = {
        "type": "function_call",
        "id": "fc_dropped",
        "call_id": "call_dropped",
        "name": "lookup",
        "arguments": "{not json",
        "status": "completed",
    }
    outputs = [
        [reasoning_item, valid_call_item, dropped_call_item],
        [
            {
                "type": "message",
                "id": "msg_final",
                "content": [{"type": "output_text", "text": "done"}],
            }
        ],
    ]

    def transport(url, body, headers, timeout):
        payloads.append(json.loads(body))
        return _responses_response(outputs[len(payloads) - 1])

    tools = [{"type": "function", "function": {"name": "lookup"}}]
    messages = [{"role": "user", "content": "look up x"}]

    first = _frontier_client(transport).chat(
        messages,
        tools=tools,
        reasoning_effort="low",
    )
    assert first.ok, first.error
    extracted = extract_tool_calls(first.message)
    assert [call.id for call in extracted.calls] == ["call_valid"]
    assert extracted.malformed

    messages.append(first.message)
    messages.append(
        {
            "role": "tool",
            "tool_call_id": "call_valid",
            "content": '{"value": 2}',
        }
    )
    second = _frontier_client(transport).chat(
        messages,
        tools=tools,
        reasoning_effort="low",
    )

    assert second.ok, second.error
    assert payloads[1]["input"] == [
        {"role": "user", "content": "look up x"},
        reasoning_item,
        valid_call_item,
        {
            "type": "function_call_output",
            "call_id": "call_valid",
            "output": '{"value": 2}',
        },
    ]
    assert all(
        not isinstance(item, dict) or item.get("call_id") != "call_dropped"
        for item in payloads[1]["input"]
    )


def test_responses_fallback_reconstructs_prose_alongside_tool_calls() -> None:
    seen: dict[str, object] = {}
    messages = [
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "content": "I will call lookup.",
            "tool_calls": [
                {
                    "id": "call_lookup",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"q":"x"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_lookup", "content": '{"value": 2}'},
    ]

    def transport(url, body, headers, timeout):
        seen["payload"] = json.loads(body)
        return _responses_response(
            [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "ok"}],
                }
            ]
        )

    r = _frontier_client(transport).chat(
        messages,
        tools=[{"type": "function", "function": {"name": "lookup"}}],
        reasoning_effort="low",
    )
    assert r.ok, r.error
    assert seen["payload"]["input"] == [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "I will call lookup."},
        {
            "type": "function_call",
            "call_id": "call_lookup",
            "name": "lookup",
            "arguments": '{"q":"x"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call_lookup",
            "output": '{"value": 2}',
        },
    ]


def test_responses_malformed_raw_output_key_falls_back_to_reconstruction() -> None:
    seen: dict[str, object] = {}
    messages = [
        {
            "role": "assistant",
            "content": "I will call lookup.",
            RESPONSES_OUTPUT_ITEMS_KEY: "not-a-list",
            "tool_calls": [
                {
                    "id": "call_lookup",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"q":"x"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_lookup", "content": '{"value": 2}'},
    ]

    def transport(url, body, headers, timeout):
        seen["payload"] = json.loads(body)
        return _responses_response(
            [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "ok"}],
                }
            ]
        )

    r = _frontier_client(transport).chat(
        messages,
        tools=[{"type": "function", "function": {"name": "lookup"}}],
        reasoning_effort="low",
    )
    assert r.ok, r.error
    assert seen["payload"]["input"] == [
        {"role": "assistant", "content": "I will call lookup."},
        {
            "type": "function_call",
            "call_id": "call_lookup",
            "name": "lookup",
            "arguments": '{"q":"x"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call_lookup",
            "output": '{"value": 2}',
        },
    ]


def test_responses_fallback_drops_unanswered_reconstructed_tool_call() -> None:
    seen: dict[str, object] = {}
    messages = [
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "content": "I will call lookup.",
            "tool_calls": [
                {
                    "id": "call_answered",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"q":"x"}'},
                },
                {
                    "id": "call_orphan",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"q":"y"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_answered", "content": '{"value": 2}'},
    ]

    def transport(url, body, headers, timeout):
        seen["payload"] = json.loads(body)
        return _responses_response(
            [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "ok"}],
                }
            ]
        )

    r = _frontier_client(transport).chat(
        messages,
        tools=[{"type": "function", "function": {"name": "lookup"}}],
        reasoning_effort="low",
    )
    assert r.ok, r.error
    assert seen["payload"]["input"] == [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "I will call lookup."},
        {
            "type": "function_call",
            "call_id": "call_answered",
            "name": "lookup",
            "arguments": '{"q":"x"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call_answered",
            "output": '{"value": 2}',
        },
    ]
    assert all(
        not isinstance(item, dict) or item.get("call_id") != "call_orphan"
        for item in seen["payload"]["input"]
    )


def test_responses_function_call_items_feed_extract_tool_calls() -> None:
    output = [
        {
            "type": "reasoning",
            "summary": [],
            "encrypted_content": "encrypted-replay-token",
        },
        {
            "type": "function_call",
            "call_id": "call_read",
            "name": "read_file",
            "arguments": '{"path":"TASK.md"}',
        },
    ]

    def transport(url, body, headers, timeout):
        return _responses_response(
            output,
            usage={"input_tokens": 21, "output_tokens": 8},
        )

    r = _frontier_client(transport).chat(
        [{"role": "user", "content": "read"}],
        tools=[{"type": "function", "function": {"name": "read_file"}}],
        reasoning_effort="low",
    )
    assert r.ok and r.tokens == TokenCount(input=21, output=8)
    assert r.message[RESPONSES_OUTPUT_ITEMS_KEY] == output
    extracted = extract_tool_calls(r.message)
    assert extracted.native
    assert extracted.calls == [
        ToolCall(name="read_file", arguments={"path": "TASK.md"}, id="call_read")
    ]


def test_responses_message_text_and_hostile_usage_values() -> None:
    hostile_usages = [
        {"input_tokens": True, "output_tokens": "5"},
        {"input_tokens": float("inf"), "output_tokens": float("nan")},
    ]

    for usage in hostile_usages:

        def transport(url, body, headers, timeout, usage=usage):
            return _responses_response(
                [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "hello "},
                            {"type": "output_text", "text": "world"},
                        ],
                    }
                ],
                usage=usage,
            )

        r = _frontier_client(transport).chat(
            [{"role": "user", "content": "x"}],
            tools=[{"type": "function", "function": {"name": "noop"}}],
            reasoning_effort="low",
        )
        assert r.ok and r.message["content"] == "hello world"
        assert r.tokens == TokenCount(0, 0)


def test_responses_classifies_failures_without_raising() -> None:
    cases = [
        TransportResponse(status=500, body=b"boom"),
        TransportResponse(status=200, body=b"not json"),
        TransportResponse(status=200, body=json.dumps({"output": {}}).encode()),
        TransportResponse(status=200, body=json.dumps({"output": [3]}).encode()),
        TransportResponse(
            status=200,
            body=json.dumps({"output": [{"type": "function_call"}]}).encode(),
        ),
    ]
    for resp in cases:
        r = _frontier_client(lambda url, b, h, t, resp=resp: resp).chat(
            [{"role": "user", "content": "x"}],
            tools=[{"type": "function", "function": {"name": "noop"}}],
            reasoning_effort="low",
        )
        assert not r.ok and r.error, resp


def test_responses_retries_429_then_succeeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ara_step2.model_client as mc

    sleeps: list[float] = []
    monkeypatch.setattr(mc.time, "sleep", lambda s: sleeps.append(s))
    responses = [
        TransportResponse(status=429, body=b"rate limit: try again in 250 ms"),
        _responses_response(
            [
                {
                    "type": "message",
                    "content": [{"type": "output_text", "text": "ok"}],
                }
            ]
        ),
    ]
    calls: list[str] = []

    def transport(url, body, headers, timeout):
        calls.append(url)
        return responses.pop(0)

    r = _frontier_client(transport).chat(
        [{"role": "user", "content": "x"}],
        tools=[{"type": "function", "function": {"name": "noop"}}],
        reasoning_effort="low",
        max_429_retries=2,
    )
    assert r.ok and r.message["content"] == "ok"
    assert calls == ["https://api.test/v1/responses", "https://api.test/v1/responses"]
    assert sleeps == [1.0]


def test_chat_tools_without_reasoning_still_uses_chat_completions_payload() -> None:
    seen: dict = {}
    messages = [{"role": "user", "content": "x"}]
    tools = [{"type": "function", "function": {"name": "noop"}}]

    def transport(url, body, headers, timeout):
        seen["url"] = url
        seen["payload"] = json.loads(body)
        return _ok_response({"role": "assistant", "content": "hi"})

    client = ModelClient(
        base_url="https://api.test/v1",
        model="test-model",
        transport=transport,
        backend="frontier",
    )
    r = client.chat(messages, tools=tools, temperature=0.7, max_tokens=55)
    assert r.ok
    assert seen["url"] == "https://api.test/v1/chat/completions"
    assert seen["payload"] == {
        "model": "test-model",
        "messages": messages,
        "stream": False,
        "temperature": 0.7,
        "max_tokens": 55,
        "tools": tools,
    }


def test_chat_completions_strips_responses_output_items_without_mutation() -> None:
    seen: dict = {}
    messages = [
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "content": "prior",
            RESPONSES_OUTPUT_ITEMS_KEY: [
                {
                    "type": "reasoning",
                    "encrypted_content": "encrypted-replay-token",
                }
            ],
        },
    ]

    def transport(url, body, headers, timeout):
        seen["payload"] = json.loads(body)
        return _ok_response({"role": "assistant", "content": "hi"})

    r = _client(transport).chat(messages)

    assert r.ok
    assert seen["payload"]["messages"] == [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "prior"},
    ]
    assert RESPONSES_OUTPUT_ITEMS_KEY not in seen["payload"]["messages"][1]
    assert RESPONSES_OUTPUT_ITEMS_KEY in messages[1]


def test_chat_non_reasoning_payload_unchanged() -> None:
    """The default (non-reasoning) payload keeps temperature + max_tokens."""
    seen: dict = {}

    def transport(url, body, headers, timeout):
        seen["payload"] = json.loads(body)
        return _ok_response({"role": "assistant", "content": "hi"})

    r = _client(transport).chat(
        [{"role": "user", "content": "x"}], temperature=0.7, max_tokens=55
    )
    assert r.ok
    assert seen["payload"]["temperature"] == 0.7
    assert seen["payload"]["max_tokens"] == 55
    assert "max_completion_tokens" not in seen["payload"]


def test_chat_retries_429_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 429 is retried with bounded backoff (honoring the response's 'try
    again in Ns' hint) instead of failing the run."""
    import ara_step2.model_client as mc

    sleeps: list[float] = []
    monkeypatch.setattr(mc.time, "sleep", lambda s: sleeps.append(s))
    responses = [
        TransportResponse(status=429, body=b"rate limit: try again in 250 ms"),
        TransportResponse(status=429, body=b"rate limit, no hint"),
        _ok_response({"role": "assistant", "content": "hi"}),
    ]
    r = _client(lambda url, b, h, t: responses.pop(0)).chat(
        [{"role": "user", "content": "x"}]
    )
    assert r.ok and r.message["content"] == "hi"
    assert len(sleeps) == 2
    assert sleeps[0] == 1.0  # 250 ms hint -> floor of 1s
    assert sleeps[1] == 20.0  # exponential fallback for attempt 1
    assert all(0 < s <= 60.0 for s in sleeps)


def test_chat_429_exhaustion_returns_last_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bounded: after max_429_retries the last 429 is returned as a classified
    failure, not retried forever."""
    import ara_step2.model_client as mc

    monkeypatch.setattr(mc.time, "sleep", lambda s: None)
    calls: list[int] = []

    def transport(url, body, headers, timeout):
        calls.append(1)
        return TransportResponse(status=429, body=b"rate limited")

    r = _client(transport).chat([{"role": "user", "content": "x"}], max_429_retries=3)
    assert not r.ok and r.status_code == 429
    assert len(calls) == 4  # initial attempt + 3 retries


def test_chat_guards_junk_usage() -> None:
    body = (
        json.dumps(
            {
                "choices": [{"message": {"role": "assistant", "content": "x"}}],
                "usage": {"prompt_tokens": True, "completion_tokens": None},
            }
        )
        .replace("null", "Infinity")
        .encode()
    )
    r = _client(lambda url, b, h, t: TransportResponse(status=200, body=body)).chat([])
    assert r.ok and r.tokens == TokenCount(0, 0)


def test_chat_survives_huge_int_token_count() -> None:
    # math.isfinite(a huge int) raises OverflowError; a valid completion must
    # not be downgraded to client_error by a garbage usage field.
    huge = "9" * 400
    body = (
        '{"choices":[{"message":{"role":"assistant","content":"x"}}],'
        f'"usage":{{"prompt_tokens":{huge},"completion_tokens":1}}}}'
    ).encode()
    r = _client(lambda url, b, h, t: TransportResponse(status=200, body=body)).chat([])
    assert r.ok and r.tokens.output == 1


def test_extract_survives_deeply_nested_args() -> None:
    # A deeply-nested valid-JSON arguments string makes json.loads recurse;
    # the RecursionError must be classified as malformed, not raised.
    deep = "[" * 40000 + "]" * 40000
    msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"function": {"name": "read_file", "arguments": deep}}],
    }
    ex = extract_tool_calls(msg)
    assert not ex.calls and ex.malformed


# --- tool-call extraction ------------------------------------------------------


def test_extract_native_tool_calls() -> None:
    msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "c1",
                "function": {"name": "read_file", "arguments": '{"path": "a.txt"}'},
            },
            {"function": {"name": "list_files", "arguments": {}}},
            {"function": {"name": "bad", "arguments": "{not json"}},
        ],
    }
    ex = extract_tool_calls(msg)
    assert ex.native
    assert [c.name for c in ex.calls] == ["read_file", "list_files"]
    assert ex.calls[0].arguments == {"path": "a.txt"} and ex.calls[0].id == "c1"
    assert len(ex.malformed) == 1


def test_extract_text_form_fallback_preserves_value() -> None:
    content = (
        "I'll write the module now.\n"
        "<function=write_module>\n"
        "<parameter=content>\n"
        "def f():\n    return 1\n"
        "</parameter>\n"
        "</function>"
    )
    ex = extract_tool_calls({"role": "assistant", "content": content})
    assert not ex.native and not ex.malformed
    assert len(ex.calls) == 1
    # Exactly one leading/trailing newline trimmed; indentation preserved.
    assert ex.calls[0].arguments["content"] == "def f():\n    return 1"


def test_extract_text_form_fails_closed_on_swallow_and_leftovers() -> None:
    swallowed = (
        "<function=write_module><parameter=content>x"
        "<function=read_file><parameter=path>y</parameter>"
        "</parameter></function></function>"
    )
    ex = extract_tool_calls({"role": "assistant", "content": swallowed})
    assert ex.malformed  # swallow or leftover flagged — never silently parsed

    truncated = "<function=read_file>\n<parameter=path>a.txt</parameter>"
    ex2 = extract_tool_calls({"role": "assistant", "content": truncated})
    assert not ex2.calls and ex2.malformed


# --- A12 tool confinement -------------------------------------------------------


@pytest.fixture()
def staged(tmp_path: Path) -> tuple[ToolDispatcher, Path]:
    root = tmp_path / "staged"
    root.mkdir()
    (root / "TASK.md").write_text("brief")
    (root / "data").mkdir()
    (root / "data" / "d.csv").write_text("x\n1\n")
    (tmp_path / "secret_oracle.json").write_text('{"answer": 42}')
    (root / "escape").symlink_to(tmp_path / "secret_oracle.json")
    module = tmp_path / "module.py"
    return ToolDispatcher(root, module), module


def test_dispatcher_confines_reads(staged: tuple[ToolDispatcher, Path]) -> None:
    d, _ = staged
    assert "error" not in d.read_file("TASK.md")[:20]
    for bad in ("../secret_oracle.json", "/etc/passwd", "data/../../x", "escape"):
        out = d.read_file(bad)
        assert out.startswith("error:"), (bad, out[:80])
    assert d.read_file("nope.txt").startswith("error:")
    assert d.read_file("TASK.md", offset=-1).startswith("error:")


def test_dispatcher_read_chunks(staged: tuple[ToolDispatcher, Path]) -> None:
    d, _ = staged
    out = d.read_file("data/d.csv", offset=2)
    assert "eof=True" in out and out.endswith("1\n")


def test_dispatcher_read_chunk_size_is_instance_setting(tmp_path: Path) -> None:
    root = tmp_path / "staged"
    root.mkdir()
    (root / "data.csv").write_text("a" * 300, encoding="utf-8")
    d = ToolDispatcher(root, tmp_path / "module.py", read_chunk_bytes=256)

    out = d.read_file("data.csv")

    assert "bytes=256" in out and out.endswith("a" * 256)
    schema = d.tools_schema(include_run=False)
    read_tool = next(t for t in schema if t["function"]["name"] == "read_file")
    assert "256 bytes" in read_tool["function"]["description"]


def test_dispatcher_deduplicates_identical_read_span(
    staged: tuple[ToolDispatcher, Path],
) -> None:
    d, _ = staged
    first = d.read_file("data/d.csv", offset=0)
    second = d.read_file("data/d.csv", offset=0)

    assert "<<file=data/d.csv" in first
    assert second == (
        "duplicate read: this request duplicates an earlier read of "
        "'data/d.csv' span offset=0 end=4 total=4 eof=True; not resending bytes"
    )


def test_dispatcher_read_streams_large_file(
    staged: tuple[ToolDispatcher, Path],
) -> None:
    # A small requested chunk must NOT load the whole (large) file into memory:
    # patch READ_CHUNK_BYTES tiny and write a big file, then assert the returned
    # chunk is bounded and reports the true total.
    _, module = staged
    d = ToolDispatcher(module.parent / "staged", module, read_chunk_bytes=256)
    big = d.root / "data" / "big.csv"
    big.write_text("h\n" + "0123456789\n" * 5000)  # ~55 KB
    out = d.read_file("data/big.csv", offset=0)
    body = out.split(">>\n", 1)[1]
    assert len(body) <= 256 and "eof=False" in out
    assert f"total={big.stat().st_size}" in out


def test_dispatcher_write_module(staged: tuple[ToolDispatcher, Path]) -> None:
    d, module = staged
    res = d.write_module("print('hi')\n")
    assert res.startswith("module.py written") and "WARNING" not in res
    assert module.read_text() == "print('hi')\n"
    assert "WARNING: syntax error" in d.write_module("def broken(:\n")
    assert d.write_module("").startswith("error:")
    assert d.write_module("x" * 300_000).startswith("error:")


def test_dispatcher_rejects_module_inside_root(tmp_path: Path) -> None:
    root = tmp_path / "staged"
    root.mkdir()
    with pytest.raises(ValueError):
        ToolDispatcher(root, root / "module.py")


def test_dispatcher_unknown_tool(staged: tuple[ToolDispatcher, Path]) -> None:
    d, _ = staged
    avail = ("list_files", "read_file", "write_module")
    out = d.dispatch(ToolCall(name="rm_rf", arguments={}), available=avail)
    assert out.startswith("error:")
    # The error names only advertised tools — not run_module in one-shot mode.
    assert "run_module" not in out
    # Non-dict arguments are rejected, not crashed.
    bad = d.dispatch(ToolCall(name="read_file", arguments={}), available=avail)
    assert isinstance(bad, str)


# --- synthesis loop (scripted fake client) --------------------------------------


class _FakeClient:
    """Scripted stand-in for ModelClient: returns canned messages in order."""

    model = "fake"
    base_url = "http://127.0.0.1:9/v1"

    def __init__(self, messages: list[dict]) -> None:
        self._queue = list(messages)
        self.seen: list[list[dict]] = []

    def chat(self, messages, **kw) -> ChatResult:
        self.seen.append([dict(m) for m in messages])
        if not self._queue:
            return ChatResult(ok=False, error="script exhausted")
        return ChatResult(ok=True, message=self._queue.pop(0))


def _tc(name: str, args: dict, cid: str = "c1") -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": cid, "function": {"name": name, "arguments": json.dumps(args)}}
        ],
    }


MODULE_SRC = "import json, sys\nprint('ok')\n"


def test_synthesize_repair_loop_reaches_module_ready(tmp_path: Path) -> None:
    root = tmp_path / "staged"
    root.mkdir()
    (root / "TASK.md").write_text("brief")
    d = ToolDispatcher(root, tmp_path / "module.py")
    runs: list[int] = []

    def fake_run() -> RunFeedback:
        runs.append(1)
        if len(runs) == 1:
            return RunFeedback(ok=False, detail="exit code 1\nTraceback ...")
        return RunFeedback(ok=True)

    client = _FakeClient(
        [
            _tc("write_module", {"content": MODULE_SRC}),
            _tc("run_module", {}),
            _tc("write_module", {"content": MODULE_SRC + "# fixed\n"}, cid="c2"),
            _tc("run_module", {}, cid="c3"),
        ]
    )
    res = synthesize(
        client,  # type: ignore[arg-type]
        d,
        "brief",
        run_module=fake_run,
        work_dir=tmp_path / "work",
        config=SynthConfig(max_calls=10, max_repairs=3),
    )
    assert res.status == "module_ready" and res.repairs_used == 1
    assert len(runs) == 2
    # The failed run's feedback reached the model via a tool message.
    flat = json.dumps(client.seen[-1])
    assert "Traceback" in flat and "repair attempt 1/3" in flat
    # Transcript recorded the events.
    events = [
        json.loads(line)["event"]
        for line in res.transcript_path.read_text().splitlines()
    ]
    assert events[0] == "start" and events[-1] == "finish"
    assert "run_module" in events


def test_synthesize_accumulates_token_totals(tmp_path: Path) -> None:
    """Token usage is summed over every model call into SynthResult, so a run's
    cost is readable from synth_meta without re-parsing the transcript."""
    root = tmp_path / "staged"
    root.mkdir()
    (root / "TASK.md").write_text("brief")
    d = ToolDispatcher(root, tmp_path / "module.py")

    class _TokClient(_FakeClient):
        def __init__(self, scripted: list[tuple[dict, tuple[int, int]]]) -> None:
            super().__init__([m for m, _ in scripted])
            self._toks = [t for _, t in scripted]

        def chat(self, messages, **kw) -> ChatResult:  # noqa: ANN001, ANN003
            self.seen.append([dict(m) for m in messages])
            msg = self._queue.pop(0)
            i, o = self._toks.pop(0)
            return ChatResult(
                ok=True, message=msg, tokens=TokenCount(input=i, output=o)
            )

    client = _TokClient(
        [
            (_tc("write_module", {"content": MODULE_SRC}), (10, 5)),
            (_tc("run_module", {}, cid="c2"), (7, 3)),
        ]
    )
    res = synthesize(
        client,  # type: ignore[arg-type]
        d,
        "brief",
        run_module=lambda: RunFeedback(ok=True),
        work_dir=tmp_path / "work",
        config=SynthConfig(max_calls=10, max_repairs=3),
    )
    assert res.status == "module_ready"
    assert res.total_input_tokens == 17
    assert res.total_output_tokens == 8


def test_synthesize_prompts_are_arm_agnostic(tmp_path: Path) -> None:
    """Red-team P1: the system prompt and the user-message tail are sent for
    EVERY arm, so they must never name an input surface. Before the fix, arm B
    (paper withheld) was told 'you are given a paper ... reproduce the paper's
    reported numbers' — leaking the withheld surface's existence and inviting
    the recall-from-memory gaming observed live. Drive a real arm-B staging
    through synthesize() and inspect the composed messages."""
    from ara_step2.staging import stage_arm_b

    scaffold = tmp_path / "scaffold.py"
    scaffold.write_text("def sink():\n    pass\n", encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
    staged = stage_arm_b(scaffold=scaffold, data_dir=data, dest=tmp_path / "staged")

    d = ToolDispatcher(staged.root, tmp_path / "module.py")
    client = _FakeClient([_tc("write_module", {"content": MODULE_SRC})])
    synthesize(
        client,  # type: ignore[arg-type]
        d,
        staged.task.read_text(encoding="utf-8"),
        run_module=None,
        work_dir=tmp_path / "work",
        config=SynthConfig(repair=False),
    )
    system_msg, user_msg = client.seen[0][0], client.seen[0][1]
    assert system_msg["role"] == "system"
    assert "paper" not in system_msg["content"].lower()
    assert "scaffold" not in system_msg["content"].lower()
    # The ENTIRE composed arm-B user message (brief + listing + tail) must be
    # paper-free (Codex [high]): the withheld surface must not be named or
    # primed anywhere the arm-B model reads.
    assert "paper" not in user_msg["content"].lower()


def test_synthesize_one_shot_stops_after_write(tmp_path: Path) -> None:
    root = tmp_path / "staged"
    root.mkdir()
    d = ToolDispatcher(root, tmp_path / "module.py")
    client = _FakeClient([_tc("write_module", {"content": MODULE_SRC})])
    res = synthesize(
        client,  # type: ignore[arg-type]
        d,
        "brief",
        run_module=None,
        work_dir=tmp_path / "work",
        config=SynthConfig(repair=False, max_calls=5),
    )
    assert res.status == "module_ready" and res.model_calls == 1
    assert (tmp_path / "module.py").is_file()


def test_synthesize_nudges_prose_then_exhausts(tmp_path: Path) -> None:
    root = tmp_path / "staged"
    root.mkdir()
    d = ToolDispatcher(root, tmp_path / "module.py")
    prose = {"role": "assistant", "content": "Sure! Here is my plan..."}
    client = _FakeClient([prose, prose, prose])
    res = synthesize(
        client,  # type: ignore[arg-type]
        d,
        "brief",
        run_module=lambda: RunFeedback(ok=True),
        work_dir=tmp_path / "work",
        config=SynthConfig(max_calls=3),
    )
    assert res.status == "no_module" and res.model_calls == 3
    # Each prose reply got a nudge appended.
    assert any(
        "Respond ONLY with a tool call" in json.dumps(m) for m in client.seen[-1]
    )


def test_synthesize_malformed_text_call_gets_reemit_nudge(tmp_path: Path) -> None:
    root = tmp_path / "staged"
    root.mkdir()
    d = ToolDispatcher(root, tmp_path / "module.py")
    truncated = {
        "role": "assistant",
        "content": "<function=write_module>\n<parameter=content>\nx = 1",
    }
    client = _FakeClient([truncated])
    res = synthesize(
        client,  # type: ignore[arg-type]
        d,
        "brief",
        run_module=lambda: RunFeedback(ok=True),
        work_dir=tmp_path / "work",
        config=SynthConfig(max_calls=1),
    )
    assert res.status == "no_module"
    lines = [json.loads(line) for line in res.transcript_path.read_text().splitlines()]
    nudges = [rec for rec in lines if rec["event"] == "nudge"]
    assert nudges and "malformed" in nudges[0]["reason"]


def test_synthesize_repair_budget_exhaustion(tmp_path: Path) -> None:
    root = tmp_path / "staged"
    root.mkdir()
    d = ToolDispatcher(root, tmp_path / "module.py")
    client = _FakeClient(
        [
            _tc("write_module", {"content": MODULE_SRC}),
            _tc("run_module", {}),
        ]
    )
    res = synthesize(
        client,  # type: ignore[arg-type]
        d,
        "brief",
        run_module=lambda: RunFeedback(ok=False, detail="exit code 1"),
        work_dir=tmp_path / "work",
        config=SynthConfig(max_calls=10, max_repairs=1),
    )
    assert res.status == "module_unverified" and res.repairs_used == 1


def test_synthesize_client_error_fails_closed(tmp_path: Path) -> None:
    root = tmp_path / "staged"
    root.mkdir()
    d = ToolDispatcher(root, tmp_path / "module.py")
    client = _FakeClient([])  # first call already fails
    res = synthesize(
        client,  # type: ignore[arg-type]
        d,
        "brief",
        run_module=lambda: RunFeedback(ok=True),
        work_dir=tmp_path / "work",
    )
    assert res.status == "client_error"


def test_assistant_message_id_alignment_with_dropped_malformed() -> None:
    # A server returns an id-less message: entry 0's args are bad JSON (dropped
    # as malformed), entry 1 is a valid write_module. The rebuilt assistant
    # message must contain ONLY the valid call, with an id the loop's tool reply
    # can match — otherwise an OpenAI-compatible frontier request 400s.
    from ara_step2.synth import _assistant_message

    msg = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"function": {"name": "read_file", "arguments": "{not json"}},
            {
                "function": {
                    "name": "write_module",
                    "arguments": '{"content": "x=1\\n"}',
                }
            },
        ],
    }
    ex = extract_tool_calls(msg)
    assert len(ex.calls) == 1 and ex.calls[0].name == "write_module"
    assistant = _assistant_message(ex)
    ids_in_msg = [tc["id"] for tc in assistant["tool_calls"]]
    reply_ids = [c.id for c in ex.calls]
    assert ids_in_msg == reply_ids  # every tool_call has a matching reply id
    assert all(i for i in ids_in_msg)  # and none is null/empty


def test_all_malformed_native_calls_no_empty_tool_calls_replay(tmp_path: Path) -> None:
    """Codex C4 regression: when EVERY native ``tool_calls`` entry is malformed,
    the loop must not replay an assistant message carrying an empty
    ``tool_calls`` array (invalid — an OpenAI-compatible frontier request 400s).
    It must fall back to a plain-text assistant message and nudge a re-emit."""
    all_bad = {
        "role": "assistant",
        "content": "here you go",
        "tool_calls": [
            {"function": {"name": "read_file", "arguments": "{not json"}},
            {"not": "an object either"},
        ],
    }
    ex = extract_tool_calls(all_bad)
    assert ex.native and not ex.calls and ex.malformed  # all dropped

    root = tmp_path / "staged"
    root.mkdir()
    (root / "TASK.md").write_text("brief")
    d = ToolDispatcher(root, tmp_path / "module.py")
    # Two turns: the second chat call sees the replayed history from the first,
    # which is where an empty tool_calls array would have been appended.
    client = _FakeClient([all_bad, {"role": "assistant", "content": "still prose"}])
    res = synthesize(
        client,  # type: ignore[arg-type]
        d,
        "brief",
        run_module=lambda: RunFeedback(ok=True),
        work_dir=tmp_path / "work",
        config=SynthConfig(max_calls=2),
    )
    assert res.status == "no_module"
    # The replayed assistant message must be plain text — never one with an
    # empty (or malformed-only) tool_calls array.
    replayed = client.seen[-1]  # history at the 2nd call
    assistant_msgs = [m for m in replayed if m.get("role") == "assistant"]
    assert assistant_msgs, "expected the first turn's assistant message replayed"
    for m in assistant_msgs:
        assert "tool_calls" not in m or m["tool_calls"], (
            "replayed an assistant message with an empty tool_calls array"
        )


def test_synthesize_preserves_responses_output_items_across_native_cleanup(
    tmp_path: Path,
) -> None:
    raw_output_items = [
        {
            "type": "reasoning",
            "summary": [],
            "encrypted_content": "encrypted-replay-token",
        },
        {
            "type": "function_call",
            "call_id": "call_list",
            "name": "list_files",
            "arguments": "{}",
        },
    ]
    first_message = {
        "role": "assistant",
        "content": None,
        RESPONSES_OUTPUT_ITEMS_KEY: raw_output_items,
        "tool_calls": [
            {
                "id": "call_list",
                "type": "function",
                "function": {"name": "list_files", "arguments": "{}"},
            }
        ],
    }
    root = tmp_path / "staged"
    root.mkdir()
    (root / "TASK.md").write_text("brief", encoding="utf-8")
    dispatcher = ToolDispatcher(root, tmp_path / "module.py")
    client = _FakeClient(
        [first_message, {"role": "assistant", "content": "still prose"}]
    )

    res = synthesize(
        client,  # type: ignore[arg-type]
        dispatcher,
        "brief",
        run_module=lambda: RunFeedback(ok=True),
        work_dir=tmp_path / "work",
        config=SynthConfig(max_calls=2),
    )

    assert res.status == "no_module"
    replayed = client.seen[-1]
    assistant_msgs = [m for m in replayed if m.get("role") == "assistant"]
    assert assistant_msgs[-1][RESPONSES_OUTPUT_ITEMS_KEY] == raw_output_items


def test_synthesize_max_repairs_zero_still_verifies(tmp_path: Path) -> None:
    # --max-repairs 0 means "verify but allow no repair", NOT "never run".
    root = tmp_path / "staged"
    root.mkdir()
    d = ToolDispatcher(root, tmp_path / "module.py")
    ran: list[int] = []

    def fake_run() -> RunFeedback:
        ran.append(1)
        return RunFeedback(ok=False, detail="exit code 1")

    client = _FakeClient(
        [_tc("write_module", {"content": MODULE_SRC}), _tc("run_module", {}, "c2")]
    )
    res = synthesize(
        client,  # type: ignore[arg-type]
        d,
        "brief",
        run_module=fake_run,
        work_dir=tmp_path / "work",
        config=SynthConfig(max_calls=10, max_repairs=0),
    )
    # The verification run DID happen, and only then budget-exhausted.
    assert ran == [1] and res.status == "module_unverified"


# --- staging guards --------------------------------------------------------------


def _mk_inputs(tmp_path: Path) -> dict[str, Path]:
    paper = tmp_path / "paper.txt"
    paper.write_text("the paper")
    scaffold = tmp_path / "scaffold_src.py"
    scaffold.write_text("# stub scaffold")
    data = tmp_path / "data_src"
    data.mkdir()
    (data / "a.csv").write_text("x\n1\n")
    return {"paper": paper, "scaffold": scaffold, "data": data}


def test_stage_arm_a_happy_path(tmp_path: Path) -> None:
    src = _mk_inputs(tmp_path)
    staged = stage_arm_a(
        paper_txt=src["paper"],
        scaffold=src["scaffold"],
        data_dir=src["data"],
        dest=tmp_path / "staged",
    )
    assert staged.paper.read_text() == "the paper"
    assert staged.task.read_text() == TASK_BRIEF
    copied = staged.data_dir / "a.csv"
    assert copied.is_file() and not copied.is_symlink()
    # Refuses to stage over a non-empty dest.
    with pytest.raises(StagingError):
        stage_arm_a(
            paper_txt=src["paper"],
            scaffold=src["scaffold"],
            data_dir=src["data"],
            dest=tmp_path / "staged",
        )


def test_stage_arm_a_guards(tmp_path: Path) -> None:
    src = _mk_inputs(tmp_path)
    (src["data"] / "helper.py").write_text("code")
    with pytest.raises(StagingError, match="code-free"):
        stage_arm_a(
            paper_txt=src["paper"],
            scaffold=src["scaffold"],
            data_dir=src["data"],
            dest=tmp_path / "s1",
        )
    (src["data"] / "helper.py").unlink()

    (src["data"] / "oracle.json").write_text("{}")
    with pytest.raises(StagingError, match="must not be staged as data"):
        stage_arm_a(
            paper_txt=src["paper"],
            scaffold=src["scaffold"],
            data_dir=src["data"],
            dest=tmp_path / "s2",
        )
    (src["data"] / "oracle.json").unlink()

    (src["data"] / "link.csv").symlink_to(src["paper"])
    with pytest.raises(StagingError, match="symlink"):
        stage_arm_a(
            paper_txt=src["paper"],
            scaffold=src["scaffold"],
            data_dir=src["data"],
            dest=tmp_path / "s3",
        )


# --- sandbox: A8 flags asserted without a daemon ---------------------------------


def test_sandbox_command_carries_a8_flags(tmp_path: Path) -> None:
    cmd = sandbox_run_command("img", tmp_path / "exec", "ara-vol")
    joined = " ".join(cmd)
    for flag in (
        "--network none",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--read-only",
        "--pids-limit 512",
        "--user 65534:65534",
        ":/work/staged:ro",
        "-w /work/staged",
    ):
        assert flag in joined, flag
    # The module writes --out directly to a VM-internal named volume; NO host
    # directory is mounted writable (the staged input is :ro).
    assert "--mount type=volume,src=ara-vol,dst=/work/out" in joined
    assert "/work/final" not in joined  # no host output bind mount anymore
    assert "sh" not in cmd  # no shell wrapper
    assert cmd[-2:] == ["--out", "/work/out/results.json"]


def test_sandbox_probe_uses_run_flags_without_staged_mount_or_volume(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ara_step2.sandbox_docker as sandbox_docker

    calls: list[list[str]] = []

    def fake_run_timed(cmd, **kwargs):  # noqa: ANN001, ANN003
        calls.append(list(cmd))
        return ProcResult(
            returncode=0,
            stdout="",
            stderr="",
            timed_out=False,
            duration_s=0.1,
        )

    monkeypatch.setattr(sandbox_docker, "run_timed", fake_run_timed)
    res = sandbox_probe("img", memory="2g", cpus="1.5", timeout_s=9.0)

    assert res.returncode == 0
    assert len(calls) == 1
    cmd = calls[0]
    joined = " ".join(cmd)
    for flag in (
        "--rm",
        "--network none",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--read-only",
        "--pids-limit 512",
        "--memory 2g",
        "--cpus 1.5",
        "--user 65534:65534",
        "--tmpfs /tmp:rw,noexec,nosuid,size=256m",
    ):
        assert flag in joined, flag
    assert "-v" not in cmd
    assert not any(part.startswith("type=volume,") for part in cmd)
    assert cmd[-4:] == ["img", "python", "-c", "pass"]


def test_run_names_unique_per_full_path(tmp_path: Path) -> None:
    from ara_step2.sandbox_docker import _run_names

    # Same basename, different runs -> different (container, volume) names (else
    # a timeout in one would reap the other's container/volume).
    (tmp_path / "runA" / "exec_repair").mkdir(parents=True)
    (tmp_path / "runB" / "exec_repair").mkdir(parents=True)
    ca, va = _run_names(tmp_path / "runA" / "exec_repair")
    cb, vb = _run_names(tmp_path / "runB" / "exec_repair")
    assert ca != cb and va != vb
    assert ca.startswith("ara-step2-exec_repair-") and va == f"{ca}-out"


def test_build_image_missing_lock(tmp_path: Path) -> None:
    res = build_image(tmp_path / "nope.lock", tag="x")
    assert res.returncode != 0 and "not found" in res.stderr


def test_sandbox_volume_create_failure_is_setup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ara_step2.sandbox_docker as sandbox_docker

    calls: list[list[str]] = []

    def fake_run_timed(cmd, **kwargs):  # noqa: ANN001, ANN003
        calls.append(list(cmd))
        if cmd[:3] == ["docker", "volume", "create"]:
            return ProcResult(
                returncode=7,
                stdout="",
                stderr="volume driver failed",
                timed_out=False,
                duration_s=0.1,
            )
        return ProcResult(
            returncode=0, stdout="", stderr="", timed_out=False, duration_s=0.1
        )

    monkeypatch.setattr(sandbox_docker, "run_timed", fake_run_timed)
    run = run_module_sandboxed("img", tmp_path / "exec", tmp_path / "out")

    assert run.proc.returncode == 7
    assert run.proc.stderr.startswith("sandbox_setup:volume_create:")
    assert run.setup_error is not None
    assert run.setup_error.startswith("sandbox_setup:volume_create:")
    assert not any(cmd[:2] == ["docker", "run"] for cmd in calls)


def test_sandbox_chown_failure_is_setup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ara_step2.sandbox_docker as sandbox_docker

    calls: list[list[str]] = []

    def fake_run_timed(cmd, **kwargs):  # noqa: ANN001, ANN003
        calls.append(list(cmd))
        if cmd[:3] == ["docker", "volume", "create"]:
            return ProcResult(
                returncode=0, stdout="", stderr="", timed_out=False, duration_s=0.1
            )
        if cmd[:2] == ["docker", "run"]:
            return ProcResult(
                returncode=125,
                stdout="",
                stderr="image missing",
                timed_out=False,
                duration_s=0.1,
            )
        return ProcResult(
            returncode=0, stdout="", stderr="", timed_out=False, duration_s=0.1
        )

    monkeypatch.setattr(sandbox_docker, "run_timed", fake_run_timed)
    run = run_module_sandboxed("img", tmp_path / "exec", tmp_path / "out")

    assert run.proc.returncode == 125
    assert run.proc.stderr.startswith("sandbox_setup:volume_chown:")
    assert run.setup_error is not None
    assert run.setup_error.startswith("sandbox_setup:volume_chown:")
    module_runs = [cmd for cmd in calls if cmd[:2] == ["docker", "run"]]
    assert len(module_runs) == 1
    assert not any("module.py" in cmd for cmd in calls)


def test_module_cannot_spoof_sandbox_setup_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A hostile module that prints a "sandbox_setup:" marker on its own stderr
    # must still be classified as a module failure: classification keys on the
    # harness-authored SandboxRun.setup_error, never on module-authored bytes
    # (which would otherwise also flow into the errors-only repair channel).
    import ara_step2.sandbox_docker as sandbox_docker
    from ara_step2.execute import execute_sandboxed

    def fake_run(image, exec_dir, out_dir, **kwargs):  # noqa: ANN001, ANN003
        return sandbox_docker.SandboxRun(
            proc=ProcResult(
                returncode=1,
                stdout="",
                stderr="sandbox_setup:volume_create: docker volume_create exit 1",
                timed_out=False,
                duration_s=0.1,
            ),
            results_path=out_dir / "results.json",
        )

    monkeypatch.setattr(sandbox_docker, "run_module_sandboxed", fake_run)
    module = tmp_path / "module.py"
    module.write_text("", encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()

    res = execute_sandboxed(
        module, data, tmp_path / "exec", tmp_path / "out", image="img"
    )

    assert res.error == "nonzero_exit:1"


def test_sandbox_command_has_fsize_ulimit_and_name(tmp_path: Path) -> None:
    cmd = sandbox_run_command("img", tmp_path / "exec", tmp_path / "out", name="ara-x")
    joined = " ".join(cmd)
    assert "--ulimit fsize=" in joined
    assert "--name ara-x" in joined


# --- contamination: errors-only repair channel redacts computed metrics ---------


def _failed_run(stderr: str, *, returncode: int = 1) -> ExecuteResult:
    return ExecuteResult(
        returncode=returncode,
        stdout="",
        stderr=stderr,
        timed_out=False,
        duration_s=1.0,
        out_path=Path("/x"),
        wrote_output=False,
        records=None,
        error=f"nonzero_exit:{returncode}",
    )


def test_error_feedback_surfaces_harness_quoted_module_line() -> None:
    from ara_step2.cli import _error_feedback

    tb = (
        "Traceback (most recent call last):\n"
        '  File "/work/staged/module.py", line 3, in <module>\n'
        "    df = load_df(path)\n"
        "NameError: name 'load_df' is not defined\n"
    )
    module_source = "import pandas as pd\npath = 'data.csv'\ndf = load_df(path)\n"

    fb = _error_feedback(_failed_run(tb), module_source)

    assert "NameError" in fb
    assert "line 3" in fb
    assert "df = load_df(path)" in fb


def test_error_feedback_quotes_harness_copy_not_traceback_echo() -> None:
    from ara_step2.cli import _error_feedback

    tb = (
        "Traceback (most recent call last):\n"
        '  File "/work/staged/module.py", line 3, in <module>\n'
        "    TOTALLY_DIFFERENT_TEXT\n"
        "NameError: name 'load_df' is not defined\n"
    )
    module_source = "import pandas as pd\npath = 'data.csv'\ndf = load_df(path)\n"

    fb = _error_feedback(_failed_run(tb), module_source)

    assert "df = load_df(path)" in fb
    assert "TOTALLY_DIFFERENT_TEXT" not in fb


def test_error_feedback_blocks_out_of_range_module_frame_line() -> None:
    from ara_step2.cli import _error_feedback

    forged = (
        "Traceback (most recent call last):\n"
        '  File "/work/staged/module.py", line 448306, in <module>\n'
        "ValueError\n"
    )
    module_source = "a\nb\nc\nd\ne\n"

    fb = _error_feedback(_failed_run(forged), module_source)

    assert "448306" not in fb
    assert "at module.py line" not in fb
    assert fb == "module exited with an error (ValueError)"


def test_error_feedback_survives_unbounded_forged_line_digit_run() -> None:
    """Finding: an unbounded ``int()`` on the forged frame's digit run raises
    past Python's 4300-digit str-to-int conversion limit — module-controlled
    stderr must never crash the harness, only fail closed to no hint."""
    from ara_step2.cli import _error_feedback

    forged = (
        "Traceback (most recent call last):\n"
        f'  File "/work/staged/module.py", line {"1" * 5000}, in <module>\n'
        "ValueError\n"
    )
    module_source = "a\nb\nc\nd\ne\n"

    fb = _error_feedback(_failed_run(forged), module_source)

    assert "at module.py line" not in fb
    assert "1111" not in fb
    assert fb == "module exited with an error (ValueError)"


def test_error_feedback_ignores_forged_non_staged_frame_paths() -> None:
    from ara_step2.cli import _error_feedback

    module_source = "first_line()\nsecond_line()\n"
    for path in ("/work/out/module.py", "<string>"):
        tb = (
            "Traceback (most recent call last):\n"
            f'  File "{path}", line 2, in <module>\n'
            "ValueError\n"
        )

        fb = _error_feedback(_failed_run(tb), module_source)

        assert "line 2" not in fb
        assert "second_line()" not in fb
        assert fb == "module exited with an error (ValueError)"


def test_error_feedback_with_module_line_still_blocks_exception_message() -> None:
    from ara_step2.cli import _error_feedback

    tb = (
        "Traceback (most recent call last):\n"
        '  File "/work/staged/module.py", line 2, in <module>\n'
        "    missing_symbol\n"
        "NameError: DISTINCTIVE_TOKEN_938271 should not cross\n"
    )
    module_source = "import math\nmissing_symbol\n"

    fb = _error_feedback(_failed_run(tb), module_source)

    assert "NameError" in fb
    assert "missing_symbol" in fb
    assert "DISTINCTIVE_TOKEN_938271" not in fb
    assert "938271" not in fb


def test_error_feedback_uses_deepest_module_frame() -> None:
    from ara_step2.cli import _error_feedback

    tb = (
        "Traceback (most recent call last):\n"
        '  File "/work/staged/module.py", line 2, in outer\n'
        "    outer_call()\n"
        '  File "/work/staged/module.py", line 7, in inner\n'
        "    inner_call()\n"
        "NameError: name 'inner_call' is not defined\n"
    )
    module_source = "\n".join(
        [
            "setup()",
            "outer_call()",
            "middle_a()",
            "middle_b()",
            "middle_c()",
            "middle_d()",
            "inner_call()",
        ]
    )

    fb = _error_feedback(_failed_run(tb), module_source)

    assert "line 7" in fb
    assert "inner_call()" in fb
    assert "outer_call()" not in fb


def test_error_feedback_skips_empty_module_source_line() -> None:
    from ara_step2.cli import _error_feedback

    tb = (
        "Traceback (most recent call last):\n"
        '  File "/work/staged/module.py", line 2, in <module>\n'
        "ValueError\n"
    )
    module_source = "first_line()\n   \nthird_line()\n"

    fb = _error_feedback(_failed_run(tb), module_source)

    assert "at module.py line" not in fb
    assert fb == "module exited with an error (ValueError)"


def test_error_feedback_module_source_none_preserves_old_message() -> None:
    from ara_step2.cli import _error_feedback

    tb = (
        "Traceback (most recent call last):\n"
        '  File "/work/staged/module.py", line 2, in <module>\n'
        "    missing_symbol\n"
        "NameError: name 'missing_symbol' is not defined\n"
    )

    assert _error_feedback(_failed_run(tb), None) == _error_feedback(_failed_run(tb))


def test_error_feedback_can_surface_frame_without_whitelisted_type() -> None:
    from ara_step2.cli import _error_feedback

    tb = (
        "Traceback (most recent call last):\n"
        '  File "/work/staged/module.py", line 2, in <module>\n'
        "CustomModuleError: hidden text\n"
    )
    module_source = "first_line()\nsecond_line()\n"

    fb = _error_feedback(_failed_run(tb), module_source)

    assert fb == "module exited with an error (at module.py line 2: second_line())"
    assert "CustomModuleError" not in fb
    assert "hidden text" not in fb


def test_error_feedback_forwards_only_closed_vocabulary() -> None:
    """The errors-only repair channel (A5i) must carry ONLY a harness-controlled
    closed vocabulary — the untrusted, model-authored module must not be able to
    exfiltrate its computed metric back to the model (which knows the paper's
    target) and tune to the answer. It keeps the whitelisted exception TYPE as a
    genuine repair hint."""
    from ara_step2.cli import _error_feedback

    # A metric routed into the exception message: type kept, digits/text dropped.
    tb = (
        "Traceback (most recent call last):\n"
        '  File "/work/staged/module.py", line 42, in <module>\n'
        "    raise ValueError(msg)\n"
        "ValueError: computed mse=0.376 mae=0.399\n"
    )
    fb = _error_feedback(_failed_run(tb))
    assert "0.376" not in fb and "0.399" not in fb  # metric never crosses
    assert "ValueError" in fb  # the useful, closed-vocabulary hint survives
    assert "42" not in fb  # (finding) line number is NOT forwarded
    assert "mse" not in fb and "mae" not in fb  # message body dropped entirely


def test_error_feedback_blocks_frame_line_number_channel() -> None:
    """Finding: a module forges a traceback frame whose LINE NUMBER encodes its
    computed metric (runtime-controllable via ``exec('\\n'*N + 'raise ...')``,
    to arbitrary precision). The channel must be closed — no frame line number
    reaches the model."""
    from ara_step2.cli import _error_feedback

    forged = (
        "Traceback (most recent call last):\n"
        '  File "<string>", line 376199, in <module>\n'
        "ValueError\n"
    )
    fb = _error_feedback(_failed_run(forged))
    assert "376199" not in fb
    # And a header-less forged frame (the stderr-tail path) is equally closed.
    tail = '  File "m", line 448306, in run\n'
    assert "448306" not in _error_feedback(_failed_run(tail))


def test_error_feedback_blocks_exit_code_channel() -> None:
    """Finding: the raw process exit code was forwarded unredacted, giving a
    module-controlled numeric readout (``sys.exit(round(mse*100))``). The exit
    code must never appear in the feedback."""
    from ara_step2.cli import _error_feedback

    # mse=0.38 -> exit 38; the number must not surface anywhere.
    fb = _error_feedback(_failed_run("", returncode=38))
    assert "38" not in fb
    assert "exit code" not in fb.lower()


def test_error_feedback_blocks_nondigit_metric_encoding() -> None:
    """Finding: digit-only redaction let a module encode its metric in LETTERS
    (or message length). The message body is dropped wholesale, so a letter
    codebook cannot ride through."""
    from ara_step2.cli import _error_feedback

    # "ADHG" is a hand-rolled letter encoding of 0-3-7-6; it must not survive.
    tb = "Traceback (most recent call last):\nValueError: dbg ADHG\n"
    fb = _error_feedback(_failed_run(tb))
    assert "ADHG" not in fb
    assert "dbg" not in fb
    assert "ValueError" in fb  # only the closed-vocabulary type


def test_error_feedback_blocks_crafted_frame_filename_metric() -> None:
    """Finding (Codex C2 regression): a metric embedded in a crafted frame
    FILENAME (``compile(code, f'mse={mse}', 'exec')``) must not leak."""
    from ara_step2.cli import _error_feedback

    tb = (
        "Traceback (most recent call last):\n"
        '  File "mse=0.376", line 1, in <module>\n'
        "KeyError: 'HUFL'\n"
    )
    fb = _error_feedback(_failed_run(tb))
    assert "0.376" not in fb
    assert "HUFL" not in fb  # the message body (even a real-looking one) drops
    assert "KeyError" in fb


def test_error_feedback_keeps_errno_repair_hint() -> None:
    """The closed vocabulary still gives a real repair hint: OSError + a
    whitelisted errno phrase (the demo's actual repair need — a write to the
    read-only staged mount), with no module bytes."""
    from ara_step2.cli import _error_feedback

    tb = (
        "Traceback (most recent call last):\n"
        '  File "/work/staged/module.py", line 286, in main\n'
        "    with open('results.json', 'w') as f:\n"
        "OSError: [Errno 30] Read-only file system: 'results.json'\n"
    )
    fb = _error_feedback(_failed_run(tb))
    assert "OSError" in fb and "read-only filesystem" in fb
    assert "286" not in fb  # still no line number
    assert "results.json" not in fb  # still no module path/text


def test_error_feedback_keeps_bare_exception_type() -> None:
    """A message-less raise (``raise ValueError`` / ``assert False``) ends the
    traceback with a bare ``ValueError`` / ``AssertionError`` line — no colon.
    The closed-vocabulary type hint must still survive (Codex P3)."""
    from ara_step2.cli import _error_feedback

    bare = (
        "Traceback (most recent call last):\n"
        '  File "/work/staged/module.py", line 12, in <module>\n'
        "    assert False\n"
        "AssertionError\n"
    )
    assert "AssertionError" in _error_feedback(_failed_run(bare))
    bare_ve = "Traceback (most recent call last):\nValueError\n"
    assert "ValueError" in _error_feedback(_failed_run(bare_ve))


def test_error_feedback_no_traceback_tail_leaks_nothing() -> None:
    """A no-traceback stderr tail carrying the metric verbatim must forward no
    module bytes at all."""
    from ara_step2.cli import _error_feedback

    assert "0.30603" not in _error_feedback(_failed_run("0.30603\n", returncode=2))


def test_output_rejection_feedback_is_categorical() -> None:
    """A rejected-output verdict is mapped to a fixed category — the harness's
    ``kind:detail`` detail (which can embed module bytes/positions) is dropped."""
    from ara_step2.cli import _error_feedback

    res = ExecuteResult(
        returncode=0,
        stdout="",
        stderr="",
        timed_out=False,
        duration_s=1.0,
        out_path=Path("/x"),
        wrote_output=True,
        records=None,
        error="invalid_json:Expecting value: line 1 column 5 (char 4)",
    )
    fb = _error_feedback(res)
    assert "column" not in fb and "char 4" not in fb
    assert fb == "module output rejected: output was not valid JSON"


# --- gated: real containers -------------------------------------------------------

_DATA_DEP_MODULE = """\
import argparse, csv, json, socket
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
a = p.parse_args()

# 1) network must be unreachable (--network none)
try:
    socket.create_connection(("1.1.1.1", 80), timeout=2)
    raise SystemExit("EGRESS POSSIBLE - sandbox broken")
except OSError:
    pass

# 2) the staged mount must be read-only
try:
    Path(__file__).resolve().parent.joinpath("x").write_text("w")
    raise SystemExit("STAGED DIR WRITABLE - sandbox broken")
except OSError:
    pass

data = Path(__file__).resolve().parent / "data" / "tiny.csv"
total = 0.0
with data.open() as fh:
    for row in csv.DictReader(fh):
        total += float(row["x"])
rec = {"dataset": "tiny", "horizon": 1, "metric": "sum", "scale": "raw", "value": total}
Path(a.out).write_text(json.dumps([rec]))
"""


@pytest.mark.needs_docker
def test_sandbox_run_isolates_and_returns_results() -> None:
    if not docker_available():
        pytest.skip("docker daemon unreachable")
    # NOT pytest's tmp_path: bind mounts only work for paths the Docker VM
    # shares (colima shares $HOME; /private/var/folders mounts as EMPTY).
    import shutil
    import tempfile

    base = Path.home() / ".cache" / "ara-step2-tests"
    base.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(dir=base))
    try:
        exec_dir = scratch / "exec"
        (exec_dir / "data").mkdir(parents=True)
        (exec_dir / "module.py").write_text(_DATA_DEP_MODULE)
        (exec_dir / "data" / "tiny.csv").write_text("x\n1\n2\n3\n")
        # cpus/memory sized to the smallest host this runs on (a 2-CPU CI
        # runner rejects the default --cpus 4 outright, error 125); this test
        # checks ISOLATION + retrieval, not resource limits (the A8 flag tests
        # cover the command line).
        run = run_module_sandboxed(
            "python:3.11-slim",
            exec_dir,
            scratch / "out",
            timeout_s=300,
            memory="1g",
            cpus="1",
        )
        assert run.proc.returncode == 0, run.proc.stderr[-800:]
        records = json.loads(run.results_path.read_text())
        assert records[0]["value"] == 6.0
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# --- gated: the M1 acceptance (live local model, full pipeline) --------------------


def _local_server_up(port: int = 8080) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1):
            return True
    except OSError:
        return False


@pytest.mark.real_client
def test_responses_reasoning_tool_live_smoke() -> None:
    """Manual OpenAI Responses smoke: reasoning_effort + two-turn tool round-trip.

    Skipped by default because it spends provider budget and requires network.
    """
    if os.environ.get("ARA_STEP2_RUN_OPENAI_RESPONSES_SMOKE") != "1":
        pytest.skip("set ARA_STEP2_RUN_OPENAI_RESPONSES_SMOKE=1 after approval")
    api_key_env = os.environ.get("ARA_STEP2_OPENAI_API_KEY_ENV", "OPENAI_API_KEY")
    if not os.environ.get(api_key_env):
        pytest.skip(f"set {api_key_env} for the live OpenAI Responses smoke")

    client = ModelClient.for_backend(
        "frontier",
        base_url=os.environ.get(
            "ARA_STEP2_OPENAI_BASE_URL", "https://api.openai.com/v1"
        ),
        model=os.environ.get("ARA_STEP2_OPENAI_MODEL", "gpt-5.5"),
        api_key_env=api_key_env,
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "increment",
                "description": "Return n plus one.",
                "parameters": {
                    "type": "object",
                    "properties": {"n": {"type": "integer"}},
                    "required": ["n"],
                },
            },
        }
    ]
    messages = [
        {
            "role": "user",
            "content": (
                "Call increment with n=41. After I provide the tool output, "
                "answer with only the final number."
            ),
        }
    ]
    first = client.chat(
        messages, tools=tools, reasoning_effort="low", max_tokens=512, timeout_s=60
    )
    assert first.ok, first.error
    extracted = extract_tool_calls(first.message)
    assert extracted.calls and extracted.calls[0].name == "increment"
    call = extracted.calls[0]
    assert isinstance(call.arguments.get("n"), int)
    result = call.arguments["n"] + 1
    assert RESPONSES_OUTPUT_ITEMS_KEY in first.message
    messages.append(first.message)
    messages.append(
        {
            "role": "tool",
            "tool_call_id": call.id,
            "content": json.dumps({"result": result}),
        }
    )
    final = client.chat(
        messages, tools=tools, reasoning_effort="low", max_tokens=512, timeout_s=60
    )
    assert final.ok, final.error
    assert str(result) in (final.message.get("content") or "")


@pytest.mark.real_client
@pytest.mark.needs_docker
def test_synth_live_local_end_to_end(tmp_path: Path) -> None:
    """The M1 gate: live synthesis against the local server reaches a verdict.

    Requires: docker daemon + built ``ara-step2-exec`` image + a local
    OpenAI-compatible server on 127.0.0.1:8080 + real ETT data. Slow (many
    model calls + sandboxed science); run deliberately, not in CI.
    """
    if not docker_available():
        pytest.skip("docker daemon unreachable")
    if not _local_server_up():
        pytest.skip("no local model server on 127.0.0.1:8080")
    data = REPO / "out" / "repro_linear_2403" / "data"
    if not (data / "ETTh1.csv").is_file():
        pytest.skip("real ETT data absent")
    paper_txt = REPO / "fixtures" / "step2" / "linear_2403_14587" / "paper.txt"
    if not paper_txt.is_file():
        pytest.skip("extracted paper.txt absent")

    from ara_step2.cli import main as cli_main

    model = os.environ.get(
        "ARA_LOCAL_MODEL", "mlx-community/Qwen3-Coder-30B-A3B-Instruct-6bit"
    )
    rc = cli_main(
        [
            "synth",
            "--fixture",
            str(REPO / "fixtures" / "step2" / "linear_2403_14587"),
            "--paper-txt",
            str(paper_txt),
            "--scaffold",
            str(REPO / "out" / "test_linear_2403" / "linear_2403_14587.py"),
            "--profile",
            str(REPO / "out" / "test_linear_2403" / "profile.json"),
            "--data",
            str(data),
            "--work",
            str(tmp_path / "work"),
            "--backend",
            "local",
            "--base-url",
            "http://127.0.0.1:8080/v1",
            "--model",
            model,
        ]
    )
    assessment = json.loads((tmp_path / "work" / "assessment.json").read_text())
    assert assessment["outcome"] in {
        "reproducible",
        "paper_misreported",
        "faithful_to_flawed",
        "irreproducible",
    }
    assert rc in (0, 1)


# --- output size cap (host-side, before json.loads) ------------------------------


def test_collect_rejects_oversized_output(tmp_path: Path) -> None:
    from ara_step2 import execute as ex_mod
    from ara_step2.subproc import ProcResult

    out = tmp_path / "big.json"
    out.write_bytes(b"[" + b"0," * 10 + b"0]")
    proc = ProcResult(
        returncode=0, stdout="", stderr="", timed_out=False, duration_s=0.1
    )
    # Below the cap: parses fine.
    r = ex_mod._collect(proc, out)
    assert r.ok and r.records is not None
    # Above the cap: rejected BEFORE read, no records materialized.
    orig = ex_mod.MAX_RESULTS_BYTES
    ex_mod.MAX_RESULTS_BYTES = 4
    try:
        r2 = ex_mod._collect(proc, out)
    finally:
        ex_mod.MAX_RESULTS_BYTES = orig
    assert not r2.ok and r2.records is None and "too_large" in (r2.error or "")
