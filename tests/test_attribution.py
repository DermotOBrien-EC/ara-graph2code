"""Slice 0007 tests for optional graph anomaly attribution."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import ara_step1_graph2code as graph2code
from tests.conftest import requires_upstream

pytestmark = requires_upstream

FIXTURES = Path(__file__).parent / "fixtures"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROVIDER_MODULES = ("google.genai", "google.generativeai", "openai")


class FakeAttributionClient:
    def __init__(self) -> None:
        self.calls: list[graph2code.AttributionRequest] = []

    def classify_anomaly(self, request: graph2code.AttributionRequest) -> str:
        self.calls.append(request)
        joined_evidence = " ".join(request.evidence)
        if "Figure" in joined_evidence or request.kind == "duplicate_producer":
            return "pipeline"
        return "paper"


def _load_fixture(name: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads((FIXTURES / name).read_text("utf-8")))


def _report_json(report: list[graph2code.Anomaly]) -> str:
    return f"{json.dumps([asdict(anomaly) for anomaly in report], sort_keys=True)}\n"


def _detection_key(anomaly: graph2code.Anomaly) -> tuple:
    return (
        anomaly.id,
        anomaly.kind,
        anomaly.path,
        anomaly.message,
        tuple(anomaly.node_ids),
        anomaly.label,
        tuple(anomaly.evidence or []),
    )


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


def test_fake_classifier_adds_advisory_attribution_without_changing_detection() -> None:
    profile = _load_fixture("profile_2022_22_minimal.json")
    fake = FakeAttributionClient()

    flag_only = graph2code.generate(profile)
    attributed = graph2code.generate(profile, attribution_client=fake)

    assert attributed.module_text == flag_only.module_text
    assert [_detection_key(anomaly) for anomaly in attributed.anomaly_report] == [
        _detection_key(anomaly) for anomaly in flag_only.anomaly_report
    ]
    assert [request.anomaly_id for request in fake.calls] == [
        anomaly.id for anomaly in flag_only.anomaly_report
    ]
    assert all(request.evidence for request in fake.calls)
    assert {anomaly.attribution for anomaly in attributed.anomaly_report} == {
        "paper",
        "pipeline",
    }
    unresolved = [
        anomaly
        for anomaly in attributed.anomaly_report
        if anomaly.kind == "unresolved_sink_input"
    ]
    assert unresolved
    assert {anomaly.attribution for anomaly in unresolved} == {"pipeline"}


def test_attribution_cache_reuses_content_hash_without_second_fake_call() -> None:
    profile = _load_fixture("profile_2022_22_minimal.json")
    profile["paper_id"] = "attribution_cache_profile"
    fake = FakeAttributionClient()

    first = graph2code.generate(profile, attribution_client=fake)
    second = graph2code.generate(deepcopy(profile), attribution_client=fake)

    assert len(fake.calls) == len(first.anomaly_report)
    assert _report_json(first.anomaly_report) == _report_json(second.anomaly_report)


def test_no_classifier_keeps_flag_only_report_bytes_and_imports_no_sdks() -> None:
    profile = _load_fixture("profile_2022_22_minimal.json")
    before = set(sys.modules)

    first = graph2code.generate(profile)
    second = graph2code.generate(deepcopy(profile), attribution_client=None)

    assert _report_json(first.anomaly_report) == _report_json(second.anomaly_report)
    assert {anomaly.attribution for anomaly in first.anomaly_report} == {None}
    loaded = set(sys.modules) - before
    assert not (loaded & set(PROVIDER_MODULES))
    assert not (set(sys.modules) & set(PROVIDER_MODULES))


def test_cli_attribute_flag_degrades_to_flag_only_report(tmp_path: Path) -> None:
    profile_path = FIXTURES / "profile_2022_22_minimal.json"
    flag_only_dir = tmp_path / "flag_only"
    attribute_dir = tmp_path / "attribute"

    flag_only = _run_cli(
        ["generate", str(profile_path), "--out-dir", str(flag_only_dir)]
    )
    attributed = _run_cli(
        ["generate", str(profile_path), "--out-dir", str(attribute_dir), "--attribute"]
    )

    assert flag_only.returncode == 0, flag_only.stderr
    assert attributed.returncode == 0, attributed.stderr
    assert (
        flag_only_dir.joinpath("anomaly_report.json").read_bytes()
        == attribute_dir.joinpath("anomaly_report.json").read_bytes()
    )
    assert (
        flag_only_dir.joinpath("profile_2022_22_minimal.py").read_bytes()
        == attribute_dir.joinpath("profile_2022_22_minimal.py").read_bytes()
    )
