"""Slice 0004 tests for deterministic graph anomaly detection."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import pytest

import ara_step1_graph2code as graph2code
from tests.conftest import requires_upstream

FIXTURES = Path(__file__).parent / "fixtures"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_fixture(name: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads((FIXTURES / name).read_text("utf-8")))


def _detect(profile: dict) -> list[graph2code.Anomaly]:
    graph = graph2code.load_build_graph()(profile)
    return graph2code.detect_anomalies(profile, graph)


def _kinds(anomalies: list[graph2code.Anomaly]) -> list[str]:
    return [anomaly.kind for anomaly in anomalies]


def _base_profile(*, process: dict | None = None, sink: dict | None = None) -> dict:
    return {
        "paper_id": "base",
        "nodes_source": [
            {
                "node_id": "src_demo",
                "name": "Demo source",
                "source_quote": "source quote",
            }
        ],
        "nodes_process": [
            process
            or {
                "node_id": "meth_01",
                "process_type": "method",
                "name": "Method",
                "input_ids": ["src_demo"],
                "outcomes": ["sink_fig1"],
                "source_quote": "method quote",
            }
        ],
        "nodes_sink": [
            sink
            or {
                "node_id": "sink_fig1",
                "name": "Figure 1",
                "input_ids": [],
                "source_quote": "sink quote",
            }
        ],
    }


@requires_upstream
def test_minimal_2022_22_reports_unresolved_metric_sink_inputs_with_evidence() -> None:
    profile = _load_fixture("profile_2022_22_minimal.json")

    anomalies = _detect(profile)

    unresolved = [
        anomaly for anomaly in anomalies if anomaly.kind == "unresolved_sink_input"
    ]
    assert [anomaly.label for anomaly in unresolved] == [
        "metrics_german_credit",
        "metrics_compas",
        "metrics_drug_consumption",
    ]
    assert unresolved[0].node_ids == ["sink_fig2"]
    assert unresolved[0].evidence == [
        "Figure 2 reports the German Credit and COMPAS metrics."
    ]


@requires_upstream
def test_generate_includes_anomaly_report_for_well_formed_profiles() -> None:
    profile = _load_fixture("profile_2022_22_minimal.json")

    result = graph2code.generate(profile)

    assert {anomaly.kind for anomaly in result.anomaly_report} >= {
        "unresolved_sink_input",
        "dead_end_outcome",
    }


@requires_upstream
def test_dangling_process_input_is_reported_with_consumer_quote() -> None:
    profile = _base_profile(
        process={
            "node_id": "meth_01",
            "process_type": "method",
            "name": "Needs missing input",
            "input_ids": ["missing_artifact"],
            "outcomes": ["sink_fig1"],
            "source_quote": "missing input quote",
        }
    )

    anomalies = _detect(profile)

    dangling = next(
        anomaly for anomaly in anomalies if anomaly.kind == "dangling_process_input"
    )
    assert dangling.label == "missing_artifact"
    assert dangling.node_ids == ["meth_01"]
    assert dangling.evidence == ["missing input quote"]


@requires_upstream
def test_sink_input_taxonomy_distinguishes_unresolved_source_and_dropped_refs() -> None:
    profile = _base_profile(
        process={
            "node_id": "meth_01",
            "process_type": "method",
            "name": "Produces sink and metrics",
            "input_ids": ["src_demo"],
            "outcomes": ["metric_value", "sink_fig1"],
            "source_quote": "method quote",
        },
        sink={
            "node_id": "sink_fig1",
            "name": "Figure 1",
            "input_ids": ["missing_metric", "src_demo", "metric_value"],
            "source_quote": "sink quote",
        },
    )

    anomalies = _detect(profile)

    by_label = {(anomaly.kind, anomaly.label) for anomaly in anomalies}
    assert ("unresolved_sink_input", "missing_metric") in by_label
    assert ("stage_crossing_collision", "src_demo") in by_label
    assert ("dropped_sink_input", "metric_value") in by_label
    assert ("dead_end_outcome", "metric_value") not in by_label


@requires_upstream
def test_unconsumed_source_unproduced_sink_and_dead_end_outcome_are_reported() -> None:
    profile = {
        "paper_id": "structural_gaps",
        "nodes_source": [
            {
                "node_id": "src_unused",
                "name": "Unused source",
                "source_quote": "unused source quote",
            },
            {
                "node_id": "src_used",
                "name": "Used source",
                "source_quote": "used source quote",
            },
        ],
        "nodes_process": [
            {
                "node_id": "meth_01",
                "process_type": "method",
                "name": "Dead end",
                "input_ids": ["src_used"],
                "outcomes": ["intermediate_artifact"],
                "source_quote": "dead end quote",
            }
        ],
        "nodes_sink": [
            {
                "node_id": "sink_missing",
                "name": "Missing figure",
                "input_ids": [],
                "source_quote": "missing sink quote",
            }
        ],
    }

    anomalies = _detect(profile)

    assert ("unconsumed_source", "src_unused") in {
        (anomaly.kind, anomaly.label) for anomaly in anomalies
    }
    assert ("unproduced_sink", "sink_missing") in {
        (anomaly.kind, anomaly.label) for anomaly in anomalies
    }
    assert ("dead_end_outcome", "intermediate_artifact") in {
        (anomaly.kind, anomaly.label) for anomaly in anomalies
    }


@requires_upstream
def test_duplicate_and_empty_taxonomy_tags_are_reported() -> None:
    profile = {
        "paper_id": "duplicates_and_empty",
        "nodes_source": [
            {"node_id": "src_demo", "source_quote": "first source"},
            {"node_id": "src_demo", "source_quote": "second source"},
        ],
        "nodes_process": [
            {
                "node_id": "meth_01",
                "process_type": "method",
                "name": "Empty process",
                "input_ids": [],
                "outcomes": [],
                "source_quote": "empty quote",
            },
            {
                "node_id": "meth_02",
                "process_type": "method",
                "name": "Slug collision",
                "input_ids": ["src_demo"],
                "outcomes": ["score total", "score-total"],
                "source_quote": "collision quote",
            },
        ],
        "nodes_sink": [],
    }

    anomalies = _detect(profile)

    assert {
        "duplicate_node_id",
        "orphan_node",
        "empty_inputs",
        "empty_outcomes",
        "duplicate_identifier",
    } <= set(_kinds(anomalies))


@requires_upstream
def test_duplicate_producers_remain_non_executable_anomalies() -> None:
    profile = {
        "paper_id": "duplicate_producers",
        "nodes_source": [{"node_id": "src_demo", "source_quote": "source quote"}],
        "nodes_process": [
            {
                "node_id": "meth_01",
                "process_type": "method",
                "name": "First producer",
                "input_ids": ["src_demo"],
                "outcomes": ["shared_artifact"],
                "source_quote": "first quote",
            },
            {
                "node_id": "meth_02",
                "process_type": "method",
                "name": "Second producer",
                "input_ids": ["src_demo"],
                "outcomes": ["shared_artifact"],
                "source_quote": "second quote",
            },
        ],
        "nodes_sink": [],
    }

    result = graph2code.generate(profile)

    duplicate = next(
        anomaly
        for anomaly in result.anomaly_report
        if anomaly.kind == "duplicate_producer"
    )
    assert result.module_text is None
    assert duplicate.node_ids == ["meth_01", "meth_02"]
    assert duplicate.evidence == ["first quote", "second quote"]


@requires_upstream
def test_cycle_and_normalization_mismatch_are_reported() -> None:
    profile = {
        "paper_id": "cycle_and_norm",
        "nodes_source": [{"node_id": "SRC Demo", "source_quote": "source quote"}],
        "nodes_process": [
            {
                "node_id": "meth_01",
                "process_type": "method",
                "name": "First",
                "input_ids": ["artifact_b"],
                "outcomes": ["artifact_a"],
                "source_quote": "first quote",
            },
            {
                "node_id": "meth_02",
                "process_type": "method",
                "name": "Second",
                "input_ids": ["artifact_a"],
                "outcomes": ["artifact_b"],
                "source_quote": "second quote",
            },
        ],
        "nodes_sink": [{"node_id": "Sink Fig1", "source_quote": "sink quote"}],
    }

    anomalies = _detect(profile)

    assert "cycle" in _kinds(anomalies)
    assert ("normalization_mismatch", "SRC Demo") in {
        (anomaly.kind, anomaly.label) for anomaly in anomalies
    }
    assert ("normalization_mismatch", "Sink Fig1") in {
        (anomaly.kind, anomaly.label) for anomaly in anomalies
    }


def test_materialized_real_profile_census_if_available() -> None:
    profile_paths = [
        path
        for path in PROJECT_ROOT.rglob("*.profile.json")
        if "tests" not in path.parts
        and "runs" not in path.parts
        and ".venv" not in path.parts
    ]
    if len(profile_paths) < 3:
        pytest.skip("three real profile samples are not materialized in this checkout")

    loaded = [
        (path, json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(profile_paths)
    ]
    smallest = next(
        (
            profile
            for path, profile in loaded
            if "2022_22" in path.name or profile.get("paper_id") == "2022_22"
        ),
        None,
    )
    if smallest is None:
        pytest.skip("2022_22 real profile sample is not materialized")

    smallest_unresolved = [
        anomaly
        for anomaly in _detect(smallest)
        if anomaly.kind == "unresolved_sink_input"
    ]
    assert len(smallest_unresolved) == 6

    largest = max(
        (profile for _path, profile in loaded),
        key=lambda profile: sum(
            len(profile.get(section, []))
            for section in ("nodes_source", "nodes_process", "nodes_sink")
        ),
    )
    largest_sink_reference_anomalies = [
        anomaly
        for anomaly in _detect(largest)
        if anomaly.kind in {"unresolved_sink_input", "stage_crossing_collision"}
        and any(node_id.startswith("sink_") for node_id in anomaly.node_ids)
    ]
    assert len(largest_sink_reference_anomalies) >= 9
    assert any(
        anomaly.kind == "stage_crossing_collision"
        and anomaly.label is not None
        and anomaly.label.startswith("src_")
        for anomaly in largest_sink_reference_anomalies
    )


@requires_upstream
def test_anomaly_report_serializes_deterministically() -> None:
    profile = _load_fixture("profile_2022_22_minimal.json")

    first = json.dumps(
        [asdict(anomaly) for anomaly in _detect(profile)], sort_keys=True
    )
    second = json.dumps(
        [asdict(anomaly) for anomaly in _detect(json.loads(json.dumps(profile)))],
        sort_keys=True,
    )

    assert first == second
