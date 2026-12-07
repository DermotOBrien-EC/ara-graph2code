"""Slice 0009 tests for offline Step-2 execution validation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

import ara_step1_graph2code as graph2code
from tests.conftest import requires_upstream

FIXTURES = Path(__file__).parent / "fixtures"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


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


def _load_fixture(name: str) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads((FIXTURES / name).read_text("utf-8")))


def _generated_scaffold_text() -> str:
    result = graph2code.generate(_load_fixture("profile_trivial.json"))
    assert result.module_text is not None
    return result.module_text


def test_validate_execution_passes_tiny_handwritten_module() -> None:
    module_text = """
def run(*, dry_run=True):
    assert dry_run is False
    return {"status": "ok"}
"""

    report = graph2code.validate_execution(module_text)

    assert report.passed is True
    assert report.stage == "run"
    assert report.exception_type is None
    assert report.message is None
    assert report.result_repr == "{'status': 'ok'}"


@requires_upstream
def test_validate_execution_generated_scaffold_reports_not_implemented() -> None:
    report = graph2code.validate_execution(_generated_scaffold_text())

    assert report.passed is False
    assert report.stage == "run"
    assert report.exception_type == "NotImplementedError"
    assert "dry_run=True" in (report.message or "")


@pytest.mark.parametrize(
    ("module_text", "stage", "exception_type"),
    [
        ("def run(:\n    return None\n", "compile", "SyntaxError"),
        ("raise RuntimeError('import boom')\n", "import", "RuntimeError"),
        ("VALUE = 1\n", "missing_run", "MissingRunError"),
        (
            "def run(*, dry_run=True):\n    raise ValueError('run boom')\n",
            "run",
            "ValueError",
        ),
    ],
)
def test_validate_execution_structures_failure_modes(
    module_text: str,
    stage: str,
    exception_type: str,
) -> None:
    report = graph2code.validate_execution(module_text)

    assert report.passed is False
    assert report.stage == stage
    assert report.exception_type == exception_type
    assert report.message
    assert report.result_repr is None


def test_cli_validate_execution_writes_pass_report(tmp_path: Path) -> None:
    module_path = tmp_path / "passes.py"
    module_path.write_text(
        "def run(*, dry_run=True):\n    return {'dry_run': dry_run}\n",
        encoding="utf-8",
    )
    output_dir = tmp_path / "report"

    result = _run_cli(
        ["validate-execution", str(module_path), "--out-dir", str(output_dir)]
    )

    assert result.returncode == 0, result.stderr
    report = json.loads((output_dir / "execution_report.json").read_text("utf-8"))
    assert report["passed"] is True
    assert report["stage"] == "run"
    assert report["exception_type"] is None


@requires_upstream
def test_cli_validate_execution_writes_fail_report_without_traceback(
    tmp_path: Path,
) -> None:
    module_path = tmp_path / "scaffold.py"
    module_path.write_text(_generated_scaffold_text(), encoding="utf-8")
    output_dir = tmp_path / "report"

    result = _run_cli(
        ["validate-execution", str(module_path), "--out-dir", str(output_dir)]
    )

    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    report = json.loads((output_dir / "execution_report.json").read_text("utf-8"))
    assert report["passed"] is False
    assert report["stage"] == "run"
    assert report["exception_type"] == "NotImplementedError"
