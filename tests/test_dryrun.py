"""Slice 0003 tests for executable dry-run scaffolds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

import ara_step1_graph2code as graph2code
from tests.conftest import requires_upstream

pytestmark = requires_upstream

FIXTURES = Path(__file__).parent / "fixtures"

EdgeTuple = tuple[str, str, str]

REAL_PROFILE_CASES: tuple[tuple[str, set[EdgeTuple], set[str]], ...] = (
    (
        "profile_2022_22_minimal.json",
        {
            ("src_german_credit", "src_german_credit", "meth_01"),
            ("src_compas", "src_compas", "meth_01"),
            ("src_drug_consumption", "src_drug_consumption", "meth_01"),
            ("meth_01", "train_german_credit", "meth_02"),
            ("meth_01", "train_compas", "meth_02"),
            ("meth_01", "train_drug_consumption", "meth_02"),
            ("meth_02", "poisoned_german_credit", "meth_03"),
            ("meth_02", "poisoned_compas", "meth_03"),
            ("meth_02", "poisoned_drug_consumption", "meth_03"),
            ("meth_03", "sink_fig2", "sink_fig2"),
            ("meth_03", "sink_fig3", "sink_fig3"),
        },
        {"sink_fig2", "sink_fig3"},
    ),
    (
        "profile_reprobench_paper_100_minimal.json",
        {
            ("src_benchmark_tasks", "src_benchmark_tasks", "meth_01"),
            ("meth_01", "train_split", "meth_02"),
            ("meth_01", "eval_split", "meth_03"),
            ("meth_02", "trained_model", "meth_03"),
            ("meth_03", "sink_fig1", "sink_fig1"),
            ("meth_03", "sink_tab1", "sink_tab1"),
        },
        {"sink_fig1", "sink_tab1"},
    ),
    (
        "profile_rescience_2016_06_minimal.json",
        {
            ("src_code_archive", "src_code_archive", "meth_01"),
            ("src_observations", "src_observations", "meth_02"),
            ("meth_01", "environment_config", "meth_02"),
            ("meth_01", "environment_config", "meth_03"),
            ("meth_02", "clean_observations", "meth_03"),
            ("meth_03", "sink_fig2", "sink_fig2"),
            ("meth_03", "sink_tab1", "sink_tab1"),
        },
        {"sink_fig2", "sink_tab1"},
    ),
)


def _load_fixture(name: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads((FIXTURES / name).read_text("utf-8")))


def _profile_node_ids(profile: dict[str, Any]) -> list[str]:
    return [
        node["node_id"]
        for section in ("nodes_source", "nodes_process", "nodes_sink")
        for node in profile[section]
    ]


def _edge_tuples(edges: list[graph2code.IREdge]) -> set[EdgeTuple]:
    return {
        (edge.producer_node_id, edge.label.raw, edge.consumer_node_id)
        for edge in edges
        if edge.producer_node_id is not None
    }


def _producer_output_for_edge(
    ir: graph2code.IR,
    edge: graph2code.IREdge,
    dry_run: dict[str, Any],
) -> object:
    producer = next(node for node in ir.nodes if node.node_id == edge.producer_node_id)
    output_label = next(
        label for label in producer.outputs if label.canonical == edge.label.canonical
    )
    return dry_run["node_outputs"][producer.node_id][output_label.raw]


@pytest.mark.parametrize(
    "fixture_name",
    [
        "profile_trivial.json",
        "profile_2022_22_minimal.json",
    ],
)
def test_generated_module_dry_runs_every_node_in_stable_order(
    fixture_name: str,
) -> None:
    profile = _load_fixture(fixture_name)

    result = graph2code.generate(profile)

    assert result.module_text is not None
    assert result.ir is not None
    outputs = graph2code.dry_run(result.module_text)

    assert list(outputs) == result.ir.order
    assert set(outputs) == set(_profile_node_ids(profile))
    for node in result.ir.nodes:
        assert set(outputs[node.node_id]) == {label.raw for label in node.outputs}
    for sink in profile["nodes_sink"]:
        sink_output = outputs[sink["node_id"]][sink["node_id"]]
        assert sink_output.producer == sink["node_id"]


@pytest.mark.parametrize(
    ("fixture_name", "expected_edges", "expected_sinks"),
    REAL_PROFILE_CASES,
)
def test_real_profile_dry_run_threads_every_execution_edge(
    fixture_name: str,
    expected_edges: set[EdgeTuple],
    expected_sinks: set[str],
) -> None:
    result = graph2code.generate(_load_fixture(fixture_name))

    assert result.module_text is not None
    assert result.ir is not None
    assert _edge_tuples(result.ir.execution_edges) == expected_edges

    dry_run = graph2code.dry_run(result.module_text)

    assert set(dry_run["sink_outputs"]) == expected_sinks
    assert dry_run["executed_node_ids"] == result.ir.order
    for edge in result.ir.execution_edges:
        assert edge.producer_node_id is not None
        assert dry_run["node_inputs"][edge.consumer_node_id][edge.label.raw] is (
            _producer_output_for_edge(result.ir, edge, dry_run)
        )


def test_dry_run_threads_specific_upstream_artifacts_by_label_name() -> None:
    profile = _load_fixture("profile_2022_22_minimal.json")

    result = graph2code.generate(profile)

    assert result.module_text is not None
    outputs = graph2code.dry_run(result.module_text)

    assert (
        outputs["meth_02"]["poisoned_german_credit"].inputs["train_german_credit"]
        is outputs["meth_01"]["train_german_credit"]
    )
    assert (
        outputs["meth_02"]["poisoned_compas"].inputs["train_compas"]
        is outputs["meth_01"]["train_compas"]
    )
    assert (
        outputs["meth_03"]["sink_fig2"].inputs["poisoned_german_credit"]
        is outputs["meth_02"]["poisoned_german_credit"]
    )
    assert (
        outputs["sink_fig2"]["sink_fig2"].inputs["sink_fig2"]
        is outputs["meth_03"]["sink_fig2"]
    )


def test_dry_run_uses_producer_raw_label_for_normalized_consumer_label() -> None:
    profile = {
        "paper_id": "normalized_labels",
        "nodes_source": [
            {"node_id": "src_demo", "name": "Demo"},
        ],
        "nodes_process": [
            {
                "node_id": "meth_01",
                "process_type": "method",
                "name": "Produce artifact",
                "input_ids": ["src_demo"],
                "outcomes": ["Train Data"],
            },
            {
                "node_id": "meth_02",
                "process_type": "method",
                "name": "Consume artifact",
                "input_ids": ["traindata"],
                "outcomes": ["sink_fig1"],
            },
        ],
        "nodes_sink": [
            {"node_id": "sink_fig1", "name": "Figure 1", "input_ids": []},
        ],
    }

    result = graph2code.generate(profile)

    assert result.module_text is not None
    outputs = graph2code.dry_run(result.module_text)
    assert (
        outputs["meth_02"]["sink_fig1"].inputs["traindata"]
        is outputs["meth_01"]["Train Data"]
    )


def test_cycle_generates_module_but_dry_run_raises_cycle_anomaly_id() -> None:
    profile = {
        "paper_id": "cycle",
        "nodes_source": [],
        "nodes_process": [
            {
                "node_id": "meth_01",
                "process_type": "method",
                "name": "First",
                "input_ids": ["artifact_b"],
                "outcomes": ["artifact_a"],
            },
            {
                "node_id": "meth_02",
                "process_type": "method",
                "name": "Second",
                "input_ids": ["artifact_a"],
                "outcomes": ["artifact_b"],
            },
        ],
        "nodes_sink": [],
    }

    result = graph2code.generate(profile)

    cycle = next(
        anomaly for anomaly in result.anomaly_report if anomaly.kind == "cycle"
    )
    assert result.module_text is not None
    with pytest.raises(RuntimeError, match=cycle.id):
        graph2code.dry_run(result.module_text)


def test_duplicate_producers_are_reported_non_executable() -> None:
    profile = {
        "paper_id": "duplicate_producers",
        "nodes_source": [
            {"node_id": "src_demo", "name": "Demo"},
        ],
        "nodes_process": [
            {
                "node_id": "meth_01",
                "process_type": "method",
                "name": "First producer",
                "input_ids": ["src_demo"],
                "outcomes": ["shared_artifact"],
            },
            {
                "node_id": "meth_02",
                "process_type": "method",
                "name": "Second producer",
                "input_ids": ["src_demo"],
                "outcomes": ["shared_artifact"],
            },
            {
                "node_id": "meth_03",
                "process_type": "experiment",
                "name": "Consumer",
                "input_ids": ["shared_artifact"],
                "outcomes": ["sink_fig1"],
            },
        ],
        "nodes_sink": [
            {"node_id": "sink_fig1", "name": "Figure 1", "input_ids": []},
        ],
    }

    result = graph2code.generate(profile)

    assert result.ir is not None
    assert result.module_text is None
    duplicate = next(
        anomaly
        for anomaly in result.anomaly_report
        if anomaly.kind == "duplicate_producer"
    )
    assert duplicate.label == "shared_artifact"
    assert duplicate.node_ids == ["meth_01", "meth_02"]
    assert "non-executable" in duplicate.message


def test_same_node_canonical_output_collision_is_non_executable() -> None:
    profile = {
        "paper_id": "same_node_duplicate_outputs",
        "nodes_source": [
            {"node_id": "src_demo", "name": "Demo"},
        ],
        "nodes_process": [
            {
                "node_id": "meth_01",
                "process_type": "method",
                "name": "Ambiguous producer",
                "input_ids": ["src_demo"],
                "outcomes": ["score total", "score  total"],
            },
        ],
        "nodes_sink": [],
    }

    result = graph2code.generate(profile)

    assert result.ir is not None
    assert result.module_text is None
    duplicate = next(
        anomaly
        for anomaly in result.anomaly_report
        if anomaly.kind == "duplicate_producer"
    )
    assert duplicate.label == "score total"
    assert duplicate.node_ids == ["meth_01"]
    assert "non-executable" in duplicate.message


def test_source_and_process_canonical_output_collision_is_non_executable() -> None:
    profile = {
        "paper_id": "source_process_output_collision",
        "nodes_source": [
            {"node_id": "src_demo", "name": "Demo"},
        ],
        "nodes_process": [
            {
                "node_id": "meth_01",
                "process_type": "method",
                "name": "Colliding producer",
                "input_ids": ["src_demo"],
                "outcomes": ["src_demo"],
            },
            {
                "node_id": "meth_02",
                "process_type": "experiment",
                "name": "Source consumer",
                "input_ids": ["src_demo"],
                "outcomes": ["sink_fig1"],
            },
        ],
        "nodes_sink": [
            {"node_id": "sink_fig1", "name": "Figure 1", "input_ids": []},
        ],
    }

    result = graph2code.generate(profile)

    assert result.ir is not None
    assert result.module_text is None
    duplicate = next(
        anomaly
        for anomaly in result.anomaly_report
        if anomaly.kind == "duplicate_producer"
    )
    assert duplicate.label == "src_demo"
    assert duplicate.node_ids == ["src_demo", "meth_01"]
    assert "non-executable" in duplicate.message
