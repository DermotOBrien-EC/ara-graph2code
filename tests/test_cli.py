"""Slice 0005 tests for the deterministic CLI envelope."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from tests.conftest import requires_upstream

FIXTURES = Path(__file__).parent / "fixtures"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run_cli(args: list[str], *, hash_seed: str = "0") -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONHASHSEED"] = hash_seed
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


def _profile_node_ids(profile: dict) -> set[str]:
    return {
        node["node_id"]
        for section in ("nodes_source", "nodes_process", "nodes_sink")
        for node in profile[section]
    }


def _import_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _file_bytes(root: Path) -> dict[str, bytes]:
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@requires_upstream
def test_generate_writes_module_report_and_provenance(tmp_path: Path) -> None:
    profile_path = FIXTURES / "profile_2022_22_minimal.json"
    output_dir = tmp_path / "generated"

    result = _run_cli(["generate", str(profile_path), "--out-dir", str(output_dir)])

    assert result.returncode == 0, result.stderr
    module_path = output_dir / "profile_2022_22_minimal.py"
    report_path = output_dir / "anomaly_report.json"
    provenance_path = output_dir / "provenance.json"
    assert module_path.is_file()
    assert report_path.is_file()
    assert provenance_path.is_file()

    module = _import_module(module_path)
    outputs = module.run(dry_run=True)
    assert set(outputs) == _profile_node_ids(_load_fixture(profile_path.name))

    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    assert {item["node_id"] for item in provenance} == _profile_node_ids(
        _load_fixture(profile_path.name)
    )
    assert {item["origin"] for item in provenance} == {"stub"}
    assert all(item["source_quote"] is not None for item in provenance)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert any(item["kind"] == "unresolved_sink_input" for item in report)


@requires_upstream
def test_report_only_writes_only_anomaly_report(tmp_path: Path) -> None:
    profile_path = FIXTURES / "profile_2022_22_minimal.json"
    output_dir = tmp_path / "report_only"

    result = _run_cli(
        [
            "generate",
            str(profile_path),
            "--out-dir",
            str(output_dir),
            "--report-only",
        ]
    )

    assert result.returncode == 0, result.stderr
    assert (output_dir / "anomaly_report.json").is_file()
    assert not (output_dir / "provenance.json").exists()
    assert not list(output_dir.glob("*.py"))


@requires_upstream
def test_generate_outputs_are_byte_stable_across_hash_seeds(tmp_path: Path) -> None:
    profile_path = FIXTURES / "profile_2022_22_minimal.json"
    out_seed_1 = tmp_path / "seed_1"
    out_seed_2 = tmp_path / "seed_2"

    first = _run_cli(
        ["generate", str(profile_path), "--out-dir", str(out_seed_1)],
        hash_seed="1",
    )
    second = _run_cli(
        ["generate", str(profile_path), "--out-dir", str(out_seed_2)],
        hash_seed="2",
    )

    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert _file_bytes(out_seed_1) == _file_bytes(out_seed_2)


@requires_upstream
def test_batch_writes_per_profile_triples_and_corpus_summary(
    tmp_path: Path,
) -> None:
    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir()
    for name in (
        "profile_trivial.json",
        "profile_2022_22_minimal.json",
        "profile_trivial_copy.json",
    ):
        source_name = "profile_trivial.json" if name.endswith("_copy.json") else name
        profile_dir.joinpath(name).write_text(
            (FIXTURES / source_name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    output_dir = tmp_path / "batch"

    result = _run_cli(["batch", str(profile_dir), "--out-dir", str(output_dir)])

    assert result.returncode == 0, result.stderr
    summary = json.loads((output_dir / "corpus_summary.json").read_text("utf-8"))
    assert summary["profile_count"] == 3
    assert summary["generated_count"] == 3
    assert summary["failed_count"] == 0
    assert [item["profile_name"] for item in summary["profiles"]] == [
        "profile_2022_22_minimal.json",
        "profile_trivial.json",
        "profile_trivial_copy.json",
    ]

    for item in summary["profiles"]:
        profile_output = output_dir / Path(item["output_dir"])
        module_path = profile_output / item["module_path"]
        assert module_path.is_file()
        assert (profile_output / "anomaly_report.json").is_file()
        assert (profile_output / "provenance.json").is_file()
        assert hasattr(_import_module(module_path), "run")


@requires_upstream
def test_batch_uses_unique_stems_for_colliding_profile_names(tmp_path: Path) -> None:
    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir()
    for name in ("paper-1.json", "paper_1.json", "paper_1_2.json"):
        profile_dir.joinpath(name).write_text(
            (FIXTURES / "profile_trivial.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    output_dir = tmp_path / "batch"

    result = _run_cli(["batch", str(profile_dir), "--out-dir", str(output_dir)])

    assert result.returncode == 0, result.stderr
    summary = json.loads((output_dir / "corpus_summary.json").read_text("utf-8"))
    assert [
        (item["profile_name"], item["output_dir"], item["module_path"])
        for item in summary["profiles"]
    ] == [
        ("paper-1.json", "paper_1", "paper_1.py"),
        ("paper_1.json", "paper_1_2", "paper_1_2.py"),
        ("paper_1_2.json", "paper_1_2_2", "paper_1_2_2.py"),
    ]
    assert (output_dir / "paper_1" / "paper_1.py").is_file()
    assert (output_dir / "paper_1_2" / "paper_1_2.py").is_file()
    assert (output_dir / "paper_1_2_2" / "paper_1_2_2.py").is_file()
    assert (output_dir / "paper_1" / "provenance.json").is_file()
    assert (output_dir / "paper_1_2" / "provenance.json").is_file()
    assert (output_dir / "paper_1_2_2" / "provenance.json").is_file()


def test_malformed_profile_exits_nonzero_with_diagnostics_no_traceback(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "malformed"

    result = _run_cli(
        [
            "generate",
            str(FIXTURES / "profile_malformed.json"),
            "--out-dir",
            str(output_dir),
        ]
    )

    assert result.returncode != 0
    assert "preflight.node_id" in result.stderr
    assert "Traceback" not in result.stderr
    assert (output_dir / "anomaly_report.json").is_file()
    assert not list(output_dir.glob("*.py"))
    assert not (output_dir / "provenance.json").exists()
