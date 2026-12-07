"""Slice 0006 tests for evidence-gated fake-client fills."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import ara_step1_graph2code as graph2code
from tests.conftest import requires_upstream

pytestmark = requires_upstream

FIXTURES = Path(__file__).parent / "fixtures"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROVIDER_MODULES = ("google.genai", "google.generativeai", "openai")


class FakeFillClient:
    def __init__(self) -> None:
        self.calls: list[graph2code.FillRequest] = []

    def fill_node(self, request: graph2code.FillRequest) -> str:
        self.calls.append(request)
        return f"FAKE_FILL[{request.node_id}] relied_on={','.join(request.relied_on)}"


def _load_fixture(name: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads((FIXTURES / name).read_text("utf-8")))


def _fill_profile(paper_id: str = "fill_gate_or_profile") -> dict:
    return {
        "paper_id": paper_id,
        "nodes_source": [
            {
                "node_id": "src_demo",
                "name": "Demo source",
                "source_quote": "source quote",
            }
        ],
        "nodes_process": [
            {
                "node_id": "meth_01",
                "process_type": "method",
                "name": "Tool-backed step",
                "input_ids": ["src_demo"],
                "outcomes": ["tool_artifact"],
                "tools_mentioned": ["pandas"],
                "source_quote": "tool quote",
            },
            {
                "node_id": "meth_02",
                "process_type": "method",
                "name": "Parameter-backed step",
                "input_ids": ["tool_artifact"],
                "outcomes": ["parameter_artifact"],
                "parameters_mentioned": {"alpha": "0.1"},
                "source_quote": "parameter quote",
            },
            {
                "node_id": "meth_03",
                "process_type": "method",
                "name": "Tool-and-parameter-backed step",
                "input_ids": ["parameter_artifact"],
                "outcomes": ["both_artifact"],
                "tools_mentioned": ["numpy"],
                "parameters_mentioned": {"beta": "0.2"},
                "source_quote": "both quote",
            },
            {
                "node_id": "meth_04",
                "process_type": "experiment",
                "name": "Evidence-empty step",
                "input_ids": ["both_artifact"],
                "outcomes": ["sink_fig1"],
                "tools_mentioned": [],
                "parameters_mentioned": {},
                "source_quote": "empty quote",
            },
        ],
        "nodes_sink": [
            {
                "node_id": "sink_fig1",
                "name": "Figure 1",
                "input_ids": [],
                "source_quote": "sink quote",
            }
        ],
    }


def _run_cli(args: list[str]) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    src_path = str(PROJECT_ROOT / "src")
    env["PYTHONPATH"] = (
        src_path
        if not env.get("PYTHONPATH")
        else f"{src_path}{os.pathsep}{env['PYTHONPATH']}"
    )
    return subprocess.run(
        [sys.executable, "-m", "ara_step1_graph2code", *args],
        cwd=PROJECT_ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_fake_fill_uses_or_gate_provenance_and_dry_run() -> None:
    profile = _fill_profile()
    fake = FakeFillClient()

    result = graph2code.generate(profile, llm=fake)

    assert [request.node_id for request in fake.calls] == [
        "meth_01",
        "meth_02",
        "meth_03",
    ]
    assert fake.calls[0].relied_on == ("tools_mentioned",)
    assert fake.calls[1].relied_on == ("parameters_mentioned",)
    assert fake.calls[2].relied_on == ("tools_mentioned", "parameters_mentioned")
    assert result.module_text is not None
    assert "FAKE_FILL[meth_01] relied_on=tools_mentioned" in result.module_text
    assert "FAKE_FILL[meth_02] relied_on=parameters_mentioned" in result.module_text
    assert (
        "FAKE_FILL[meth_03] relied_on=tools_mentioned,parameters_mentioned"
        in result.module_text
    )
    assert "FAKE_FILL[meth_04]" not in result.module_text
    assert "# Provenance: origin=llm" in result.module_text
    assert "# TODO[stub:meth_04]: implement Evidence-empty step." in result.module_text

    provenance = {item.node_id: item for item in result.provenance}
    assert provenance["meth_01"].origin == "llm"
    assert provenance["meth_01"].relied_on == ["tools_mentioned"]
    assert provenance["meth_02"].origin == "llm"
    assert provenance["meth_02"].relied_on == ["parameters_mentioned"]
    assert provenance["meth_03"].origin == "llm"
    assert provenance["meth_03"].relied_on == [
        "tools_mentioned",
        "parameters_mentioned",
    ]
    assert provenance["meth_04"].origin == "stub"

    outputs = graph2code.dry_run(result.module_text)
    assert set(outputs) == {
        "src_demo",
        "meth_01",
        "meth_02",
        "meth_03",
        "meth_04",
        "sink_fig1",
    }


def test_fill_cache_reuses_content_hash_without_second_fake_call() -> None:
    profile = _fill_profile("fill_cache_profile")
    fake = FakeFillClient()

    first = graph2code.generate(profile, llm=fake)
    second = graph2code.generate(deepcopy(profile), llm=fake)

    assert [request.node_id for request in fake.calls] == [
        "meth_01",
        "meth_02",
        "meth_03",
    ]
    assert first.module_text == second.module_text


def test_generate_without_client_keeps_scaffold_bytes_and_imports_no_sdks() -> None:
    profile = _load_fixture("profile_2022_22_minimal.json")
    before = set(sys.modules)

    result = graph2code.generate(profile)
    graph = graph2code.load_build_graph()(profile)
    scaffold = graph2code.render_module(graph2code.build_ir(profile, graph))

    assert result.module_text == scaffold
    assert result.module_text is not None
    assert "FAKE_FILL" not in result.module_text
    assert "# Provenance: origin=stub" in result.module_text
    loaded = set(sys.modules) - before
    assert not (loaded & set(PROVIDER_MODULES))
    assert not (set(sys.modules) & set(PROVIDER_MODULES))


def test_cli_fill_flag_stays_offline_scaffold_only(tmp_path: Path) -> None:
    output_dir = tmp_path / "filled_cli"

    result = _run_cli(
        [
            "generate",
            str(FIXTURES / "profile_2022_22_minimal.json"),
            "--out-dir",
            str(output_dir),
            "--fill",
        ]
    )

    assert result.returncode == 0, result.stderr
    module_text = (output_dir / "profile_2022_22_minimal.py").read_text(
        encoding="utf-8"
    )
    provenance = json.loads((output_dir / "provenance.json").read_text("utf-8"))
    assert "FAKE_FILL" not in module_text
    assert {item["origin"] for item in provenance} == {"stub"}
