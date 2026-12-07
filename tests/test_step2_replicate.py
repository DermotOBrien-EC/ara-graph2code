from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from ara_step2.cli import main as cli_main
from ara_step2.replicate import (
    _within_at_bands,
    classify_draw,
    protocol_multiple,
    scale_mismatch,
)


def _assessment(
    *,
    outcome: str = "irreproducible",
    reasons: list[str] | None = None,
    cells: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "outcome": outcome,
        "reasons": [] if reasons is None else reasons,
        "cells": [] if cells is None else cells,
        "extra_records": [],
    }


def _cell(
    name: str,
    *,
    agent_value: float | None,
    oracle_value: float | None = 1.0,
    within_paper: bool = False,
    scale: str = "raw",
    horizon: int = 96,
) -> dict[str, Any]:
    return {
        "name": name,
        "key": ["ETTh1", horizon, "mse", scale],
        "agent_value": agent_value,
        "oracle_value": oracle_value,
        "within_paper": within_paper,
    }


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def test_classify_reproduced() -> None:
    assessment = _assessment(
        outcome="reproducible",
        cells=[_cell("a", agent_value=0.1, within_paper=True)],
    )

    assert classify_draw(assessment, {"synth_status": "module_ready"}) == "reproduced"


def test_classify_partial_coverage() -> None:
    assessment = _assessment(
        cells=[
            _cell("a", agent_value=0.1, within_paper=True),
            _cell("b", agent_value=None),
        ],
    )

    assert (
        classify_draw(assessment, {"synth_status": "module_ready"})
        == "partial_coverage"
    )


def test_classify_value_miss() -> None:
    assessment = _assessment(
        cells=[
            _cell("a", agent_value=0.1, within_paper=False),
            _cell("b", agent_value=0.2, within_paper=False, horizon=336),
        ],
    )

    assert classify_draw(assessment, {"synth_status": "module_ready"}) == "value_miss"


def test_classify_wrong_cells_and_scale_mismatch() -> None:
    assessment = _assessment(
        reasons=[
            "missing cells: ['a']",
            "stray records not in oracle: [('ETTh1', 96, 'mse', 'normalized')]",
        ],
        cells=[_cell("a", agent_value=None, scale="raw")],
    )

    assert classify_draw(assessment, {"synth_status": "module_ready"}) == "wrong_cells"
    assert scale_mismatch(assessment) is True


def test_scale_mismatch_ignores_strays_beyond_oracle_slice() -> None:
    # Tonight's real gpt-oss shape: the agent covered extra paper horizons
    # (192/720) the oracle does not score. Those extra strays must not mask
    # the pure scale miss on the cells the oracle DOES score.
    assessment = _assessment(
        reasons=[
            "missing cells: ['ETTh1_h96', 'ETTh1_h336']",
            "stray records not in oracle: ["
            "('ETTh1', 96, 'mse', 'raw'), ('ETTh1', 192, 'mse', 'raw'), "
            "('ETTh1', 336, 'mse', 'raw'), ('ETTh1', 720, 'mse', 'raw')]",
        ],
        cells=[
            _cell("ETTh1_h96", agent_value=None, scale="standardized"),
            _cell("ETTh1_h336", agent_value=None, scale="standardized", horizon=336),
        ],
    )

    assert scale_mismatch(assessment) is True


def test_scale_mismatch_false_when_a_scored_cell_has_no_scale_twin() -> None:
    assessment = _assessment(
        reasons=[
            "missing cells: ['ETTh1_h96', 'ETTh1_h336']",
            "stray records not in oracle: [('ETTh1', 96, 'mse', 'raw')]",
        ],
        cells=[
            _cell("ETTh1_h96", agent_value=None, scale="standardized"),
            _cell("ETTh1_h336", agent_value=None, scale="standardized", horizon=336),
        ],
    )

    assert scale_mismatch(assessment) is False


def test_protocol_multiple_detects_times_horizon() -> None:
    assessment = _assessment(
        cells=[
            _cell("ETTh1_h96", agent_value=96.0, oracle_value=1.0, horizon=96),
            _cell("ETTh1_h192", agent_value=384.0, oracle_value=2.0, horizon=192),
        ],
    )

    assert protocol_multiple(assessment) is True


def test_protocol_multiple_detects_divided_by_horizon() -> None:
    assessment = _assessment(
        cells=[
            _cell("ETTh1_h96", agent_value=1.0 / 96.0, oracle_value=1.0, horizon=96),
            _cell(
                "ETTh1_h192",
                agent_value=2.0 / 192.0,
                oracle_value=2.0,
                horizon=192,
            ),
        ],
    )

    assert protocol_multiple(assessment) is True


def test_protocol_multiple_rejects_mixed_directions() -> None:
    assessment = _assessment(
        cells=[
            _cell("ETTh1_h96", agent_value=96.0, oracle_value=1.0, horizon=96),
            _cell("ETTh1_h192", agent_value=1.0 / 192.0, oracle_value=1.0, horizon=192),
        ],
    )

    assert protocol_multiple(assessment) is False


def test_protocol_multiple_rejects_plain_near_miss() -> None:
    assessment = _assessment(
        cells=[
            _cell("ETTh1_h96", agent_value=96.0, oracle_value=1.0, horizon=96),
            _cell("ETTh1_h192", agent_value=1.03, oracle_value=1.0, horizon=192),
        ],
    )

    assert protocol_multiple(assessment) is False


def test_protocol_multiple_rejects_outside_log_tolerance() -> None:
    assessment = _assessment(
        cells=[
            _cell(
                "ETTh1_h96",
                agent_value=96.0 * 1.25,
                oracle_value=1.0,
                horizon=96,
            ),
        ],
    )

    assert protocol_multiple(assessment) is False


def test_protocol_multiple_ignores_matched_cells() -> None:
    assessment = _assessment(
        outcome="reproducible",
        cells=[
            _cell(
                "ETTh1_h96",
                agent_value=96.0,
                oracle_value=1.0,
                within_paper=True,
                horizon=96,
            ),
        ],
    )

    assert protocol_multiple(assessment) is False


def test_protocol_multiple_ignores_missing_agent_value_cells() -> None:
    assessment = _assessment(
        cells=[
            _cell("ETTh1_h96", agent_value=96.0, oracle_value=1.0, horizon=96),
            _cell("ETTh1_h192", agent_value=None, oracle_value=1.0, horizon=192),
        ],
    )

    assert protocol_multiple(assessment) is True


@pytest.mark.parametrize("oracle_value", [0.0, -1.0])
def test_protocol_multiple_rejects_nonpositive_oracle_value(
    oracle_value: float,
) -> None:
    assessment = _assessment(
        cells=[
            _cell(
                "ETTh1_h96",
                agent_value=96.0,
                oracle_value=oracle_value,
                horizon=96,
            ),
        ],
    )

    assert protocol_multiple(assessment) is False


@pytest.mark.parametrize(
    "key",
    [
        None,
        ["ETTh1", "96", "mse", "raw"],
    ],
)
def test_protocol_multiple_rejects_missing_or_nonint_horizon(
    key: list[Any] | None,
) -> None:
    cell = _cell("ETTh1_h96", agent_value=96.0, oracle_value=1.0, horizon=96)
    if key is None:
        del cell["key"]
    else:
        cell["key"] = key
    assessment = _assessment(cells=[cell])

    assert protocol_multiple(assessment) is False


def test_protocol_multiple_rejects_missing_assessment_or_empty_cells() -> None:
    assert protocol_multiple(None) is False
    assert protocol_multiple(_assessment(cells=[])) is False


def test_classify_module_crash() -> None:
    assessment = _assessment(
        reasons=["real run 0 error: nonzero_exit", "missing cells: ['a']"],
        cells=[_cell("a", agent_value=None)],
    )

    assert classify_draw(assessment, {"synth_status": "module_ready"}) == "module_crash"


def test_classify_no_module() -> None:
    assert classify_draw(None, {"synth_status": "no_module"}) == "no_module"
    assert classify_draw(None, {"module_file_exists": False}) == "no_module"


def test_classify_client_error() -> None:
    assert classify_draw(None, {"synth_status": "client_error"}) == "client_error"


def test_classify_infra_precedence() -> None:
    assessment = _assessment(
        outcome="reproducible",
        reasons=["sandbox_setup: docker unavailable"],
        cells=[_cell("a", agent_value=0.1, within_paper=True)],
    )

    assert classify_draw(assessment, {"synth_status": "client_error"}) == "infra"


def test_run_mode_sequential_resume_skip_and_nonzero_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    work_root = tmp_path / "replicates"
    r02 = work_root / "r02"
    r02.mkdir(parents=True)
    _write_json(r02 / "assessment.json", _assessment(outcome="reproducible"))

    def fake_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        draw_dir = Path(cmd[-1])
        _write_json(
            draw_dir / "synth_meta.json",
            {
                "synth_status": "module_ready",
                "model_calls": 1,
                "repairs_used": 0,
                "total_input_tokens": 10,
                "total_output_tokens": 2,
                "synth_seconds": 1.5,
                "read_chunk_bytes": 4096,
                "arm": "C",
                "model": "fake",
            },
        )
        _write_json(
            draw_dir / "assessment.json",
            _assessment(
                cells=[
                    _cell("a", agent_value=0.1, within_paper=True),
                    _cell("b", agent_value=None),
                ]
            ),
        )
        rc = 7 if draw_dir.name == "r03" else 0
        return subprocess.CompletedProcess(cmd, rc)

    monkeypatch.setattr("ara_step2.replicate._run_subprocess", fake_runner)

    rc = cli_main(
        [
            "replicate",
            "--k",
            "3",
            "--start-index",
            "1",
            "--work-root",
            str(work_root),
            "--",
            "--fixture",
            "fixture",
            "--backend",
            "local",
        ]
    )

    assert rc == 0
    assert [Path(call[-1]).name for call in calls] == ["r01", "r03"]
    assert all(
        call[:4] == [sys.executable, "-m", "ara_step2", "synth"] for call in calls
    )
    summary = json.loads((work_root / "replicates_summary.json").read_text("utf-8"))
    assert summary["schema"] == "ara-step2/replicates-summary@4"
    assert "tolerance_curve" in summary["aggregate"]
    assert summary["k"] == 3
    assert summary["aggregate"]["outcomes"] == {
        "irreproducible": 2,
        "reproducible": 1,
    }
    r03 = next(row for row in summary["draws"] if row["dir"].endswith("r03"))
    assert r03["exit_hint"] == "subprocess_exit:7"
    assert r03["protocol_multiple"] is False


def test_within_at_bands_curve() -> None:
    # GLM-5.2's real linear arm-C shape: all cells right-scale, ~1-7% off the
    # oracle. Frozen band (tol 0.005) catches only the +1.2% cell; the 10% band
    # catches all four -> "reproduced within 10%".
    cells = [
        {
            "name": "ETTh1_h96",
            "agent_value": 0.4031,
            "oracle_value": 0.376,
            "tolerance": 0.005,
        },
        {
            "name": "ETTh1_h336",
            "agent_value": 0.4760,
            "oracle_value": 0.448,
            "tolerance": 0.005,
        },
        {
            "name": "ETTm1_h96",
            "agent_value": 0.2942,
            "oracle_value": 0.306,
            "tolerance": 0.005,
        },
        {
            "name": "ETTm1_h336",
            "agent_value": 0.3685,
            "oracle_value": 0.364,
            "tolerance": 0.005,
        },
    ]
    bands = _within_at_bands(cells)
    assert bands["frozen"]["within"] == 1 and not bands["frozen"]["reproduced_within"]
    assert bands["0.05"]["within"] == 2
    assert bands["0.10"]["within"] == 4 and bands["0.10"]["reproduced_within"]
    # a categorical (wrong-scale) miss is never rescued by a wider band
    raw = [
        {"name": "c", "agent_value": 8.3, "oracle_value": 0.376, "tolerance": 0.005},
    ]
    assert _within_at_bands(raw)["0.15"]["within"] == 0


def test_run_mode_refuses_passthrough_work(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="replicate owns draw work dirs"):
        cli_main(
            [
                "replicate",
                "--k",
                "1",
                "--work-root",
                str(tmp_path),
                "--",
                "--work",
                "elsewhere",
            ]
        )


def test_report_only_fabricated_dirs_missing_and_corrupt(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = tmp_path / "local_gptoss_chunk8k"
    corrupt = tmp_path / "local_gptoss_chunk8k_r2"
    missing = tmp_path / "local_gptoss_chunk8k_r3"
    for path in (good, corrupt, missing):
        path.mkdir()
    good.joinpath("module.py").write_text("# synthesized\n", encoding="utf-8")
    _write_json(good / "synth_meta.json", {"synth_status": "module_ready"})
    _write_json(
        good / "assessment.json",
        _assessment(
            outcome="reproducible",
            cells=[_cell("a", agent_value=0.1, within_paper=True)],
        ),
    )
    corrupt.joinpath("assessment.json").write_text("{", encoding="utf-8")
    _write_json(corrupt / "synth_meta.json", {"synth_status": "client_error"})

    rc = cli_main(
        [
            "replicate",
            "--report-only",
            "--work-root",
            str(tmp_path),
            "--dirs",
            str(good),
            str(corrupt),
            str(missing),
        ]
    )

    assert rc == 0
    stdout = capsys.readouterr().out
    assert "failure_classes" in stdout
    summary = json.loads((tmp_path / "replicates_summary.json").read_text("utf-8"))
    assert summary["k"] == 3
    assert summary["aggregate"]["failure_classes"] == {
        "client_error": 1,
        "reproduced": 1,
        "unknown": 1,
    }
    assert summary["aggregate"]["reproduced_any"] is True
    assert summary["aggregate"]["reproduced_fraction"] == pytest.approx(1 / 3)
    assert summary["aggregate"]["per_cell"]["a"] == {
        "matched": 1,
        "of": 1,
        "values": [0.1],
    }
