"""Slice 0002 tests for the readable graph scaffold."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import ara_step1_graph2code as graph2code
from tests.conftest import requires_upstream

pytestmark = requires_upstream

FIXTURES = Path(__file__).parent / "fixtures"


def _load_fixture(name: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads((FIXTURES / name).read_text("utf-8")))


def _edge_tuples(edges: list[graph2code.IREdge]) -> set[tuple[str | None, str, str]]:
    return {
        (edge.producer_node_id, edge.label.raw, edge.consumer_node_id) for edge in edges
    }


def test_minimal_2022_22_scaffold_preserves_order_and_two_edge_relations() -> None:
    profile = _load_fixture("profile_2022_22_minimal.json")

    result = graph2code.generate(profile)

    assert result.module_text is not None
    assert result.ir is not None
    assert [node.node_id for node in result.ir.nodes] == [
        "src_german_credit",
        "src_compas",
        "src_drug_consumption",
        "meth_01",
        "meth_02",
        "meth_03",
        "sink_fig2",
        "sink_fig3",
    ]

    function_order = [
        result.module_text.index("def src_german_credit("),
        result.module_text.index("def src_compas("),
        result.module_text.index("def src_drug_consumption("),
        result.module_text.index("def meth_01("),
        result.module_text.index("def meth_02("),
        result.module_text.index("def meth_03("),
        result.module_text.index("def sink_fig2("),
        result.module_text.index("def sink_fig3("),
    ]
    assert function_order == sorted(function_order)

    assert _edge_tuples(result.ir.execution_edges) == {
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
    }
    assert {
        edge.label.raw
        for edge in result.ir.declared_label_edges
        if edge.consumer_node_id.startswith("sink_") and edge.producer_node_id is None
    } == {
        "metrics_german_credit",
        "metrics_compas",
        "metrics_drug_consumption",
    }

    assert "# Source quote: We evaluate the final poisoned models" in result.module_text
    assert "# TODO[stub:meth_03]: implement Final Evaluation and Results." in (
        result.module_text
    )
    meth_03_provenance = next(
        item for item in result.provenance if item.node_id == "meth_03"
    )
    assert meth_03_provenance.origin == "stub"
    assert "Figure 2 and Figure 3" in meth_03_provenance.source_quote


def test_identifier_slug_collisions_get_stable_suffixes() -> None:
    profile = {
        "paper_id": "slug_collision",
        "nodes_source": [
            {"node_id": "src_demo", "name": "Demo"},
        ],
        "nodes_process": [
            {
                "node_id": "meth_01",
                "process_type": "method",
                "name": "Collision producer",
                "input_ids": ["src_demo"],
                "outcomes": ["score total", "score-total", "score_total"],
            }
        ],
        "nodes_sink": [],
    }

    result = graph2code.generate(profile)

    assert result.ir is not None
    process = next(node for node in result.ir.nodes if node.node_id == "meth_01")
    assert [label.identifier for label in process.outputs] == [
        "score_total",
        "score_total_2",
        "score_total_3",
    ]


def test_process_input_keeps_declared_label_when_normalized_to_output() -> None:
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

    assert result.ir is not None
    producer = next(node for node in result.ir.nodes if node.node_id == "meth_01")
    consumer = next(node for node in result.ir.nodes if node.node_id == "meth_02")
    assert producer.outputs[0].raw == "Train Data"
    assert consumer.inputs[0].raw == "traindata"
    assert ("meth_01", "traindata", "meth_02") in _edge_tuples(
        result.ir.declared_label_edges
    )
