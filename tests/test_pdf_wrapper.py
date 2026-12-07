"""Slice 0008 tests for the PDF-to-code edge wrapper."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import pytest

import ara_step1_graph2code as graph2code
import ara_step1_graph2code.cli as cli
from ara_step1_graph2code.pdf_wrapper import generate_from_pdf
from tests.conftest import requires_upstream

FIXTURES = Path(__file__).parent / "fixtures"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROVIDER_MODULES = ("google.genai", "google.generativeai", "openai")


class FakeAnalyst:
    def __init__(self, profile: object) -> None:
        self.profile = profile
        self.calls: list[tuple[Path, bool]] = []

    def analyze(self, pdf_path: str | Path, verbose: bool = True) -> object:
        self.calls.append((Path(pdf_path), verbose))
        return self.profile


class CountingValidator:
    def __init__(self) -> None:
        self.calls: list[object] = []

    def __call__(self, profile: object) -> object:
        self.calls.append(profile)
        return profile


class FakeFillClient:
    def __init__(self) -> None:
        self.calls: list[graph2code.FillRequest] = []

    def fill_node(self, request: graph2code.FillRequest) -> str:
        self.calls.append(request)
        return f"PDF_FILL[{request.node_id}]"


class FakeAttributionClient:
    def __init__(self) -> None:
        self.calls: list[graph2code.AttributionRequest] = []

    def classify_anomaly(self, request: graph2code.AttributionRequest) -> str:
        self.calls.append(request)
        return "pipeline"


def _load_fixture(name: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads((FIXTURES / name).read_text("utf-8")))


def _anomaly_json(report: list[graph2code.Anomaly]) -> str:
    return json.dumps([asdict(anomaly) for anomaly in report], sort_keys=True)


def _provenance_json(provenance: list[graph2code.Provenance]) -> str:
    return json.dumps([asdict(item) for item in provenance], sort_keys=True)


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


@requires_upstream
def test_from_pdf_fake_analyst_writes_same_envelope_as_direct_generate(
    tmp_path: Path,
) -> None:
    profile = _load_fixture("profile_2022_22_minimal.json")
    analyst = FakeAnalyst(profile)
    validator = CountingValidator()
    pdf_path = tmp_path / "paper.pdf"

    wrapped = generate_from_pdf(
        pdf_path,
        analyst=analyst,
        profile_validator=validator,
        out_dir=tmp_path / "out",
        verbose=False,
    )
    direct = graph2code.generate(profile)

    assert analyst.calls == [(pdf_path, False)]
    assert validator.calls == [profile]
    assert wrapped.profile == profile
    assert wrapped.codegen_result.module_text == direct.module_text
    assert _anomaly_json(wrapped.codegen_result.anomaly_report) == _anomaly_json(
        direct.anomaly_report
    )
    assert _provenance_json(wrapped.codegen_result.provenance) == _provenance_json(
        direct.provenance
    )

    out_dir = tmp_path / "out"
    assert json.loads(out_dir.joinpath("profile.json").read_text("utf-8")) == profile
    assert out_dir.joinpath("paper.py").read_text("utf-8") == direct.module_text
    assert json.loads(out_dir.joinpath("anomaly_report.json").read_text("utf-8")) == [
        asdict(anomaly) for anomaly in direct.anomaly_report
    ]
    assert json.loads(out_dir.joinpath("provenance.json").read_text("utf-8")) == [
        asdict(item) for item in direct.provenance
    ]


@requires_upstream
def test_from_pdf_edge_validation_once_and_generate_remains_core_only() -> None:
    profile = _load_fixture("profile_trivial.json")
    validator = CountingValidator()

    wrapped = generate_from_pdf(
        Path("fake.pdf"),
        analyst=FakeAnalyst(profile),
        profile_validator=validator,
        verbose=False,
    )
    direct = graph2code.generate(profile)

    assert validator.calls == [profile]
    assert wrapped.codegen_result.module_text == direct.module_text
    assert len(validator.calls) == 1


def test_from_pdf_malformed_profile_returns_preflight_diagnostic(
    tmp_path: Path,
) -> None:
    malformed = _load_fixture("profile_malformed.json")
    validator = CountingValidator()

    wrapped = generate_from_pdf(
        tmp_path / "bad.pdf",
        analyst=FakeAnalyst(malformed),
        profile_validator=validator,
        out_dir=tmp_path / "bad_out",
        verbose=False,
    )

    assert validator.calls == [malformed]
    assert wrapped.profile == malformed
    assert wrapped.codegen_result.ir is None
    assert wrapped.codegen_result.module_text is None
    assert any(
        anomaly.kind.startswith("preflight")
        and anomaly.path == "nodes_source[0].node_id"
        for anomaly in wrapped.codegen_result.anomaly_report
    )
    assert tmp_path.joinpath("bad_out", "profile.json").is_file()
    assert tmp_path.joinpath("bad_out", "anomaly_report.json").is_file()
    assert not tmp_path.joinpath("bad_out", "bad.py").exists()
    assert not tmp_path.joinpath("bad_out", "provenance.json").exists()


@requires_upstream
def test_pdf_wrapper_and_core_import_no_provider_sdks() -> None:
    before = set(sys.modules)

    wrapped = generate_from_pdf(
        Path("fake.pdf"),
        analyst=FakeAnalyst(_load_fixture("profile_trivial.json")),
        profile_validator=CountingValidator(),
        verbose=False,
    )

    assert wrapped.codegen_result.module_text is not None
    loaded = set(sys.modules) - before
    assert not (loaded & set(PROVIDER_MODULES))
    assert not (set(sys.modules) & set(PROVIDER_MODULES))


def test_cli_from_pdf_without_real_client_gate_does_not_traceback(
    tmp_path: Path,
) -> None:
    result = _run_cli(
        [
            "from-pdf",
            str(tmp_path / "paper.pdf"),
            "--out-dir",
            str(tmp_path / "out"),
            "--fill",
            "--attribute",
        ]
    )

    assert result.returncode != 0
    assert "--confirm-real-client" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "out").exists()


@requires_upstream
def test_cli_from_pdf_confirmed_path_wires_fill_and_attribution_clients(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = _load_fixture("profile_2022_22_minimal.json")
    profile["paper_id"] = "pdf_cli_real_wiring"
    analyst = FakeAnalyst(profile)
    fill_client = FakeFillClient()
    attribution_client = FakeAttributionClient()
    factory_calls: dict[str, dict[str, object]] = {}

    def fake_analyst_factory(**kwargs: object) -> FakeAnalyst:
        factory_calls["analyst"] = kwargs
        return analyst

    def fake_fill_factory(**kwargs: object) -> FakeFillClient:
        factory_calls["fill"] = kwargs
        return fill_client

    def fake_attribution_factory(**kwargs: object) -> FakeAttributionClient:
        factory_calls["attribution"] = kwargs
        return attribution_client

    monkeypatch.setattr(cli, "make_real_pdf_analyst", fake_analyst_factory)
    monkeypatch.setattr(cli, "make_real_fill_client", fake_fill_factory)
    monkeypatch.setattr(
        cli,
        "make_real_attribution_client",
        fake_attribution_factory,
    )

    pdf_path = tmp_path / "real paper.pdf"
    out_dir = tmp_path / "out"
    args = cli._build_parser().parse_args(
        [
            "from-pdf",
            str(pdf_path),
            "--out-dir",
            str(out_dir),
            "--provider",
            "gpt",
            "--api-key",
            "test-key",
            "--model",
            "test-model",
            "--temperature",
            "0.25",
            "--confirm-real-client",
            "--fill",
            "--attribute",
        ]
    )

    stderr = io.StringIO()
    assert cli._from_pdf_command(args, stderr=stderr) == 0

    expected_factory_kwargs = {
        "provider": "gpt",
        "api_key": "test-key",
        "model": "test-model",
        "temperature": 0.25,
    }
    assert stderr.getvalue() == ""
    assert factory_calls == {
        "analyst": expected_factory_kwargs,
        "fill": expected_factory_kwargs,
        "attribution": expected_factory_kwargs,
    }
    assert analyst.calls == [(pdf_path, True)]
    assert [request.node_id for request in fill_client.calls] == ["meth_02"]
    assert [request.relied_on for request in fill_client.calls] == [
        ("parameters_mentioned",)
    ]
    assert [request.anomaly_id for request in attribution_client.calls]
    assert "PDF_FILL[meth_02]" in out_dir.joinpath("real_paper.py").read_text(
        encoding="utf-8"
    )
    anomaly_report = json.loads(
        out_dir.joinpath("anomaly_report.json").read_text(encoding="utf-8")
    )
    assert {anomaly["attribution"] for anomaly in anomaly_report} == {"pipeline"}


@pytest.mark.real_client
def test_real_client_from_pdf_smoke(tmp_path: Path) -> None:
    """Manual smoke scaffold only; do not run in normal offline validation."""

    if os.environ.get("ARA_GRAPH2CODE_RUN_REAL_CLIENT") != "1":
        pytest.skip(
            "set ARA_GRAPH2CODE_RUN_REAL_CLIENT=1 and "
            "ARA_GRAPH2CODE_REAL_PDF after explicit owner approval"
        )
    pdf_path = os.environ.get("ARA_GRAPH2CODE_REAL_PDF")
    if not pdf_path:
        pytest.fail("Set ARA_GRAPH2CODE_REAL_PDF to the approved PDF path.")
    provider = os.environ.get("ARA_GRAPH2CODE_REAL_PROVIDER", "gemini")
    if provider not in {"gemini", "gpt"}:
        pytest.fail("ARA_GRAPH2CODE_REAL_PROVIDER must be 'gemini' or 'gpt'.")

    args = [
        "from-pdf",
        pdf_path,
        "--out-dir",
        str(tmp_path / "real_client_out"),
        "--provider",
        provider,
        "--confirm-real-client",
        "--fill",
        "--attribute",
    ]
    api_key = os.environ.get("ARA_GRAPH2CODE_REAL_API_KEY")
    model = os.environ.get("ARA_GRAPH2CODE_REAL_MODEL")
    if api_key:
        args.extend(["--api-key", api_key])
    if model:
        args.extend(["--model", model])

    result = _run_cli(args)

    assert result.returncode == 0, result.stderr
    assert tmp_path.joinpath("real_client_out", "profile.json").is_file()
    assert tmp_path.joinpath("real_client_out", "anomaly_report.json").is_file()
    assert list(tmp_path.joinpath("real_client_out").glob("*.py"))
