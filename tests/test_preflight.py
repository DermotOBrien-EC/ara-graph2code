"""Walking-skeleton tests for the graph2code preflight slice."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, cast

import ara_step1_graph2code as graph2code
from tests.conftest import requires_upstream

FIXTURES = Path(__file__).parent / "fixtures"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROVIDER_MODULES = ("google.genai", "google.generativeai", "openai")


def _load_fixture(name: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads((FIXTURES / name).read_text("utf-8")))


@requires_upstream
def test_load_build_graph_uses_file_path_without_package_or_sdk_imports() -> None:
    before = set(sys.modules)

    build_graph = graph2code.load_build_graph()

    assert callable(build_graph)
    assert callable(graph2code.load_build_graph(PROJECT_ROOT))
    assert callable(graph2code.load_build_graph(PROJECT_ROOT / "upstream_ara"))
    assert "ara_pipeline" not in sys.modules
    loaded = set(sys.modules) - before
    assert not (loaded & set(PROVIDER_MODULES))
    assert not (set(sys.modules) & set(PROVIDER_MODULES))


def test_malformed_profile_returns_preflight_without_graph_build(
    monkeypatch,
) -> None:
    def fail_if_called(*args, **kwargs):
        raise AssertionError("graph builder should not be reached on malformed input")

    monkeypatch.setattr(graph2code, "load_build_graph", fail_if_called)

    result = graph2code.generate(_load_fixture("profile_malformed.json"))

    assert result.module_text is None
    assert result.ir is None
    assert any(
        anomaly.kind.startswith("preflight")
        and anomaly.path == "nodes_source[0].node_id"
        for anomaly in result.anomaly_report
    )


@requires_upstream
def test_trivial_profile_generates_module_and_dry_runs() -> None:
    profile = _load_fixture("profile_trivial.json")

    result = graph2code.generate(profile)

    assert result.module_text is not None
    assert isinstance(result.anomaly_report, list)
    expected_node_ids = {
        node["node_id"]
        for section in ("nodes_source", "nodes_process", "nodes_sink")
        for node in profile[section]
    }
    assert {item.node_id for item in result.provenance} == expected_node_ids

    outputs = graph2code.dry_run(result.module_text)

    assert isinstance(outputs, dict)
    assert set(outputs["node_outputs"]) == expected_node_ids
    assert set(outputs["sink_outputs"]) == {"sink_fig1"}
