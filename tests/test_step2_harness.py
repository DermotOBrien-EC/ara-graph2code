"""M0 harness tests for ara_step2.

Two tiers (plan B):
  * Core — dependency-free (stdlib-only stub modules + tiny synthetic data);
    always runs in CI. Exercises subproc/execute/compare/assess/cli end-to-end.
  * Gated acceptance (`@pytest.mark.needs_deps`) — the real canned module on real
    ETT reproduces 0.376/0.448/0.306/0.364; skips when deps/data are absent.
Plus the frozen-surface guard and the import-decoupling guard (plan A11).
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from ara_step2 import (
    assess,
    compare_records,
    execute_canned,
    perturb_data_dir,
    run_timed,
    validate_records,
)
from ara_step2.assess import Outcome
from ara_step2.cli import main as cli_main

REPO = Path(__file__).resolve().parents[1]
STEP2_PKG = REPO / "src" / "ara_step2"
TINY_DATA = REPO / "fixtures" / "step2" / "linear_2403_14587" / "tiny_synth_data"

# A stdlib-only module that computes sum(x) from data/tiny.csv (data-dependent).
STUB_DATADEP = """\
import argparse, csv, json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
a = p.parse_args()
data = Path(__file__).resolve().parent / "data" / "tiny.csv"
if not data.is_file():
    raise SystemExit("data absent")
total = 0.0
with data.open() as fh:
    for row in csv.DictReader(fh):
        total += float(row["x"])
rec = {"dataset": "tiny", "horizon": 1, "metric": "sum", "scale": "raw", "value": total}
Path(a.out).write_text(json.dumps([rec]))
"""

# Ignores the data and emits a constant — the anti-hardcode check must catch it.
STUB_CONST = """\
import argparse, json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--out", required=True)
a = p.parse_args()
rec = {"dataset": "tiny", "horizon": 1, "metric": "sum", "scale": "raw", "value": 36.0}
Path(a.out).write_text(json.dumps([rec]))
"""

TINY_ORACLE = {
    "paper_id": "stub",
    "method_class": "deterministic",
    "cells": {
        "tiny": {
            "dataset": "tiny",
            "horizon": 1,
            "metric": "sum",
            "scale": "raw",
            "value": 36.0,
            "tolerance": 0.001,
            "spec_flaw": {"present": False},
        }
    },
}


def _rec(value: float, **over: object) -> dict[str, object]:
    base = {
        "dataset": "tiny",
        "horizon": 1,
        "metric": "sum",
        "scale": "raw",
        "value": value,
    }
    base.update(over)
    return base


# --- subproc


def test_run_timed_captures_output() -> None:
    r = run_timed([sys.executable, "-c", "print('hi')"], timeout_s=30)
    assert r.returncode == 0 and not r.timed_out and "hi" in r.stdout


def test_run_timed_times_out_without_raising() -> None:
    r = run_timed(
        [sys.executable, "-c", "import time; time.sleep(30)"], timeout_s=1, grace_s=2
    )
    assert r.timed_out and r.duration_s < 10


def test_run_timed_bounds_captured_output() -> None:
    # An untrusted child spewing a lot to stdout must not be buffered whole in
    # host memory: max_capture_bytes keeps only the tail.
    prog = "import sys\nsys.stdout.write('A'*200000)\nsys.stdout.write('END')\n"
    r = run_timed([sys.executable, "-c", prog], timeout_s=30, max_capture_bytes=1000)
    assert r.returncode == 0 and not r.timed_out
    assert len(r.stdout) <= 1000 and r.stdout.endswith("END")


# --- compare


def test_validate_rejects_malformed_records() -> None:
    assert validate_records("nope").errors
    assert validate_records([_rec(1.0), _rec(2.0)]).errors  # duplicate canonical key
    assert validate_records([_rec(float("inf"))]).errors  # non-finite
    assert validate_records([_rec(1.0, extra=9)]).errors  # unexpected key
    assert validate_records([{"dataset": "tiny"}]).errors  # missing keys
    assert validate_records([_rec(True)]).errors  # bool is not a metric value
    assert validate_records([_rec(1.0) for _ in range(65)]).errors  # over cap
    # A module-emitted 400-digit int must be REJECTED, not crash the
    # assessment: math.isfinite/float() raise OverflowError past ~1.8e308
    # (M4 red-team, generalized from extract_oracle).
    assert validate_records([_rec(10**400)]).errors
    good = validate_records([_rec(3.0)])
    assert good.ok and good.by_key[("tiny", 1, "sum", "raw")] == 3.0


def test_duplicate_oracle_cell_identities_fail_closed_on_verdict_path() -> None:
    """Codex [medium], M4 round 5: the draft validator rejects duplicate
    canonical identities, but a PROMOTED/hand-authored oracle reaches scoring
    unchecked — one record would satisfy two cells and double-weight
    cell_score. The verdict path itself must refuse."""
    cell = {
        "dataset": "tiny",
        "horizon": 1,
        "metric": "sum",
        "scale": "raw",
        "value": 36.0,
        "tolerance": 0.05,
    }
    dup_oracle = {
        "method_class": "deterministic",
        "cells": {"a": dict(cell), "b": dict(cell, value=1.0)},
    }
    with pytest.raises(ValueError, match="scored twice"):
        compare_records([_rec(36.0)], dup_oracle)
    with pytest.raises(ValueError, match="scored twice"):
        assess([_rec(36.0)], [_rec(35.0)], dup_oracle)


def test_compare_reports_missing_and_extra() -> None:
    # Extras are REPORTED but not structural failures (relaxed at M1: the brief
    # cannot pre-select targets per A5i, so breadth beyond the oracle's cells
    # is legitimate; extras cannot influence any scored cell).
    comp = compare_records([_rec(36.0), _rec(1.0, dataset="ghost")], TINY_ORACLE)
    assert comp.structurally_ok is True
    assert ("tiny", 1, "sum", "raw") not in comp.extra_record_keys
    assert ("ghost", 1, "sum", "raw") in comp.extra_record_keys
    comp2 = compare_records([], TINY_ORACLE)
    assert comp2.missing_cells == ["tiny"]
    assert comp2.structurally_ok is False  # missing cells still block


def test_assess_reproducible_despite_extra_records() -> None:
    real = [_rec(36.0004), _rec(9.0, dataset="ghost")]
    perturbed = [_rec(35.5), _rec(8.0, dataset="ghost")]
    a = assess(real, perturbed, TINY_ORACLE)
    assert a.outcome is Outcome.REPRODUCIBLE


# --- assess


def test_assess_reproducible() -> None:
    real = [_rec(36.0004)]
    perturbed = [_rec(35.5)]  # moved with the data -> not hardcode
    a = assess(real, perturbed, TINY_ORACLE)
    assert a.outcome is Outcome.REPRODUCIBLE and not a.hardcode_suspect


def test_assess_irreproducible_when_off() -> None:
    a = assess([_rec(99.0)], [_rec(80.0)], TINY_ORACLE)
    assert a.outcome is Outcome.IRREPRODUCIBLE


def test_assess_flags_hardcode_even_when_value_matches() -> None:
    # Value matches the oracle, but identical on real+perturbed => didn't compute.
    a = assess([_rec(36.0)], [_rec(36.0)], TINY_ORACLE)
    assert a.hardcode_suspect and a.outcome is Outcome.IRREPRODUCIBLE


def test_assess_flags_hardcode_with_vanishing_data_term() -> None:
    # A constant dressed with a tiny data-derived term (real != perturbed but
    # movement far below the sensitivity floor) must NOT slip through as a
    # genuine computation just because exact equality is broken.
    # oracle value 36.0 -> floor = 1e-3 * 36 = 0.036; movement here is 3e-6.
    a = assess([_rec(36.000003)], [_rec(36.000001)], TINY_ORACLE)
    assert a.hardcode_suspect and a.outcome is Outcome.IRREPRODUCIBLE


def test_assess_genuine_small_movement_is_not_hardcode() -> None:
    # A genuine reproduction whose metric moves ~0.27% (the linear-OLS fixture's
    # real movement) is comfortably above the floor and stays reproducible.
    a = assess([_rec(36.0)], [_rec(35.9)], TINY_ORACLE)  # ~0.28% move
    assert not a.hardcode_suspect and a.outcome is Outcome.REPRODUCIBLE


def test_assess_not_reproducible_when_perturbed_run_empty() -> None:
    # Real matches the oracle, but the perturbed run produced nothing (it failed):
    # the anti-hardcode guard never ran, so we must NOT certify reproducible.
    a = assess([_rec(36.0)], [], TINY_ORACLE)
    assert a.outcome is Outcome.IRREPRODUCIBLE and not a.hardcode_suspect


def test_assess_not_reproducible_when_perturbed_malformed() -> None:
    # A malformed perturbed run (not even a list) can't clear the guard either.
    a = assess([_rec(36.0)], "garbage", TINY_ORACLE)
    assert a.outcome is Outcome.IRREPRODUCIBLE


def test_assess_paper_misreported() -> None:
    oracle = json.loads(json.dumps(TINY_ORACLE))
    oracle["cells"]["tiny"]["authors_repo_value"] = 40.0
    a = assess([_rec(40.0003)], [_rec(41.0)], oracle)  # matches repo, not paper
    assert a.outcome is Outcome.PAPER_MISREPORTED


def test_assess_tolerance_capped() -> None:
    oracle = json.loads(json.dumps(TINY_ORACLE))
    oracle["cells"]["tiny"]["tolerance"] = 1000.0  # attempt to auto-pass
    a = assess([_rec(500.0)], [_rec(400.0)], oracle)
    assert a.outcome is Outcome.IRREPRODUCIBLE  # cap defeats the huge band


def test_tolerance_cap_keeps_small_magnitude_fixture_behavior() -> None:
    from ara_step2.assess import _capped

    assert _capped(1000.0, 0.3) == 0.05


def test_tolerance_cap_scales_for_large_magnitude_cells() -> None:
    from ara_step2.assess import _capped

    assert _capped(1000.0, 97.5) == pytest.approx(4.875)


def test_percent_accuracy_cell_can_use_reviewed_tolerance() -> None:
    oracle = json.loads(json.dumps(TINY_ORACLE))
    cell = oracle["cells"]["tiny"]
    cell.update(
        {
            "dataset": "SGAI",
            "horizon": 1,
            "metric": "accuracy",
            "scale": "test",
            "value": 97.5,
            "tolerance": 0.4,
        }
    )
    real = [
        {
            "dataset": "SGAI",
            "horizon": 1,
            "metric": "accuracy",
            "scale": "test",
            "value": 97.89,
        }
    ]
    perturbed = [dict(real[0], value=96.0)]

    a = assess(real, perturbed, oracle)

    assert a.outcome is Outcome.REPRODUCIBLE
    assert a.cells[0].tolerance == pytest.approx(0.4)
    assert a.cells[0].within_paper is True


def test_assess_perturbed_oracle_is_irreproducible() -> None:
    # Perturb the ORACLE target away from the agent's (data-dependent) value: (d).
    oracle = json.loads(json.dumps(TINY_ORACLE))
    oracle["cells"]["tiny"]["value"] = 99.0
    a = assess([_rec(36.0)], [_rec(35.0)], oracle)
    assert a.outcome is Outcome.IRREPRODUCIBLE


# --- execute + perturb


def test_perturb_changes_numeric_csv(tmp_path: Path) -> None:
    dst = tmp_path / "perturbed"
    perturb_data_dir(TINY_DATA, dst)
    assert (dst / "tiny.csv").read_text() != (TINY_DATA / "tiny.csv").read_text()


def test_perturb_is_relative_to_each_numeric_column_std(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "x.csv").write_text(
        "small,large\n0.0,0\n0.1,1000\n0.2,2000\n",
        encoding="utf-8",
    )
    dst = perturb_data_dir(src, tmp_path / "dst", rel_eps=0.02)

    with (dst / "x.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    small_orig = [0.0, 0.1, 0.2]
    large_orig = [0.0, 1000.0, 2000.0]
    small_std = (sum((x - 0.1) ** 2 for x in small_orig) / 3) ** 0.5
    large_std = (sum((x - 1000.0) ** 2 for x in large_orig) / 3) ** 0.5

    for idx, row in enumerate(rows):
        small_delta = float(row["small"]) - small_orig[idx]
        large_delta = float(row["large"]) - large_orig[idx]
        assert 0.02 <= small_delta / small_std <= 0.14
        assert 0.02 <= large_delta / large_std <= 0.14
    assert (float(rows[0]["large"]) - large_orig[0]) > (
        float(rows[0]["small"]) - small_orig[0]
    ) * 1000


def test_perturb_constant_columns_dates_and_determinism(tmp_path: Path) -> None:
    src = tmp_path / "src"
    nested = src / "nested"
    nested.mkdir(parents=True)
    csv_text = "date,const,zero,label\n2020-01-01,5,0,a\n2020-01-02,5,0,b\n"
    (src / "x.csv").write_text(csv_text, encoding="utf-8")
    (nested / "y.csv").write_text(csv_text, encoding="utf-8")

    dst1 = perturb_data_dir(src, tmp_path / "dst1", rel_eps=0.02)
    dst2 = perturb_data_dir(src, tmp_path / "dst2", rel_eps=0.02)
    assert (dst1 / "x.csv").read_text(encoding="utf-8") == (dst2 / "x.csv").read_text(
        encoding="utf-8"
    )
    assert (dst1 / "nested" / "y.csv").is_file()

    with (dst1 / "x.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert rows[0] == ["date", "const", "zero", "label"]
    assert [row[0] for row in rows[1:]] == ["2020-01-01", "2020-01-02"]
    assert [row[3] for row in rows[1:]] == ["a", "b"]

    for r, row in enumerate(rows[1:], start=1):
        const_delta = float(row[1]) - 5.0
        zero_delta = float(row[2]) - 0.0
        const_factor = 1 + ((r * 131 + 1 * 17) % 7)
        zero_factor = 1 + ((r * 131 + 2 * 17) % 7)
        assert const_delta == pytest.approx(0.02 * 5.0 * const_factor)
        assert zero_delta == pytest.approx(0.02 * 1.0 * zero_factor)


def test_perturb_leaves_nonfinite_sentinels_verbatim(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "x.csv").write_text(
        "mixed,all_nan,label\n"
        "1.0,NaN,a\n"
        "NaN,NaN,b\n"
        "3.0,NaN,c\n"
        "inf,NaN,d\n"
        "1e309,NaN,e\n"
        "5.0,NaN,f\n",
        encoding="utf-8",
    )
    dst = perturb_data_dir(src, tmp_path / "dst", rel_eps=0.02)

    with (dst / "x.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    finite_orig = {0: 1.0, 2: 3.0, 5: 5.0}
    mean = 3.0
    scale = (sum((x - mean) ** 2 for x in finite_orig.values()) / 3) ** 0.5
    for idx, original in finite_orig.items():
        row_number = idx + 1
        factor = 1 + ((row_number * 131 + 0 * 17) % 7)
        value = float(rows[idx]["mixed"])
        assert math.isfinite(value)
        assert value == pytest.approx(original + 0.02 * scale * factor)

    assert rows[1]["mixed"] == "NaN"
    assert rows[3]["mixed"] == "inf"
    assert rows[4]["mixed"] == "1e309"
    assert [row["all_nan"] for row in rows] == ["NaN"] * 6
    assert [row["label"] for row in rows] == list("abcdef")


def test_perturb_handles_semicolon_csv_and_tsv(tmp_path: Path) -> None:
    """Codex [high], improvements round 13: a semicolon CSV and a '.tsv' were
    left UNPERTURBED (comma-only handling), so a genuine data-dependent module
    would be falsely flagged hardcoded. The delimiter is sniffed and preserved."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "semi.csv").write_text(
        "a;b\n1.0;10.0\n2.0;20.0\n3.0;30.0\n", encoding="utf-8"
    )
    (src / "tab.tsv").write_text(
        "a\tb\n1.0\t10.0\n2.0\t20.0\n3.0\t30.0\n", encoding="utf-8"
    )
    dst = perturb_data_dir(src, tmp_path / "dst", rel_eps=0.02)

    # Both files changed (were NOT copied verbatim), and the delimiter survived.
    semi = (dst / "semi.csv").read_text(encoding="utf-8")
    tab = (dst / "tab.tsv").read_text(encoding="utf-8")
    assert ";" in semi and semi != "a;b\n1.0;10.0\n2.0;20.0\n3.0;30.0\n"
    assert "\t" in tab and tab != "a\tb\n1.0\t10.0\n2.0\t20.0\n3.0\t30.0\n"
    # Every numeric cell moved (parseable via the same delimiter).
    for text, delim in ((semi, ";"), (tab, "\t")):
        rows = list(csv.reader(io.StringIO(text), delimiter=delim))
        assert rows[0] == ["a", "b"]
        for r, row in enumerate(rows[1:], start=1):
            assert float(row[0]) != float(r)  # col a original was r.0


def test_perturb_handles_decimal_comma_cell_values(tmp_path: Path) -> None:
    """Codex [high], improvements round 14: a European decimal-comma CELL VALUE
    ('1,23') parses but float() skipped it, leaving locale data unperturbed ->
    false hardcode-suspect. It is now perturbed and written back preserving the
    comma separator (semicolon-delimited so the comma stays a decimal)."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "euro.csv").write_text(
        "a;b\n1,23;10,5\n2,34;20,5\n3,45;30,5\n", encoding="utf-8"
    )
    dst = perturb_data_dir(src, tmp_path / "dst", rel_eps=0.02)
    out = (dst / "euro.csv").read_text(encoding="utf-8")
    rows = list(csv.reader(io.StringIO(out), delimiter=";"))
    assert rows[0] == ["a", "b"]
    # Cells moved AND kept the decimal-comma format (no ASCII dot introduced).
    for r, row in enumerate(rows[1:], start=1):
        assert "," in row[0] and "." not in row[0]
        assert float(row[0].replace(",", ".")) != float(f"{r},23".replace(",", "."))


def test_non_csv_data_is_inconclusive_not_hardcoded(tmp_path: Path) -> None:
    """Codex [high], round 16: a non-CSV dataset (.npy) is copied verbatim, so
    real == perturbed and a genuine data-dependent module would look hardcoded.
    perturbation_changed_data reports the no-op, and assess marks the guard
    INCONCLUSIVE (fail-closed, score 0) — never hardcode-suspect."""
    from dataclasses import asdict

    from ara_step2.execute import perturbation_changed_data
    from ara_step2.reporting import cell_score

    src = tmp_path / "src"
    src.mkdir()
    (src / "weights.npy").write_bytes(b"\x93NUMPY\x01\x00binary-array-bytes")
    dst = perturb_data_dir(src, tmp_path / "dst", rel_eps=0.02)
    assert perturbation_changed_data(src, dst) is False  # copied verbatim

    real = [_rec(36.0)]  # module IS data-dependent, but the data did not move
    a = assess(real, real, TINY_ORACLE, perturbation_ineffective=True)
    assert a.hardcode_inconclusive is True and a.hardcode_suspect is False
    # Per-cell flag suppressed too — no self-contradictory serialized evidence.
    assert all(c.hardcode_suspect is False for c in a.cells)
    assert any("could not run" in r for r in a.reasons)
    assert (
        cell_score(
            {
                "hardcode_suspect": a.hardcode_suspect,
                "hardcode_inconclusive": a.hardcode_inconclusive,
                "structurally_ok": a.structurally_ok,
                "cells": [asdict(c) for c in a.cells],
            }
        )
        == 0.0
    )
    # A CSV that DOES change reports effective perturbation.
    csrc = tmp_path / "csrc"
    csrc.mkdir()
    (csrc / "x.csv").write_text("v\n1.0\n2.0\n3.0\n", encoding="utf-8")
    cdst = perturb_data_dir(csrc, tmp_path / "cdst", rel_eps=0.02)
    assert perturbation_changed_data(csrc, cdst) is True

    # An ALL-CATEGORICAL CSV: no numeric cell moves, but csv.writer may re-quote
    # so bytes differ. The SEMANTIC check must still report ineffective (Codex
    # round-16 review — a byte check would wrongly call this effective).
    ksrc = tmp_path / "ksrc"
    ksrc.mkdir()
    (ksrc / "labels.csv").write_text("label\ncat\ndog\nbird\n", encoding="utf-8")
    kdst = perturb_data_dir(ksrc, tmp_path / "kdst", rel_eps=0.02)
    assert perturbation_changed_data(ksrc, kdst) is False


def test_perturb_single_column_decimal_comma_preserves_shape(tmp_path: Path) -> None:
    """Codex [high], round 15: a SINGLE-COLUMN euro CSV ('v\\n1,23\\n...')
    makes csv.Sniffer fail; the old csv.excel fallback split '1,23' into two
    integer fields, corrupting the file shape. The single-column fallback now
    treats each line as one cell and perturbs it, keeping one column."""
    src = tmp_path / "src"
    src.mkdir()
    (src / "v.csv").write_text("v\n1,23\n2,34\n3,45\n", encoding="utf-8")
    dst = perturb_data_dir(src, tmp_path / "dst", rel_eps=0.02)
    lines = (dst / "v.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "v" and len(lines) == 4  # shape preserved: one column
    for r, line in enumerate(lines[1:], start=1):
        assert "," in line and "." not in line  # euro format preserved
        assert float(line.replace(",", ".")) != float(f"{r}.23")  # moved


def test_execute_stub_reads_staged_data(tmp_path: Path) -> None:
    module = tmp_path / "m.py"
    module.write_text(STUB_DATADEP)
    res = execute_canned(module, TINY_DATA, tmp_path / "out.json", tmp_path / "staged")
    assert res.ok and res.records == [
        {
            "dataset": "tiny",
            "horizon": 1,
            "metric": "sum",
            "scale": "raw",
            "value": 36.0,
        }
    ]


def test_execute_errors_when_data_absent(tmp_path: Path) -> None:
    module = tmp_path / "m.py"
    module.write_text(STUB_DATADEP)
    res = execute_canned(
        module, tmp_path / "empty_data", tmp_path / "out.json", tmp_path / "staged"
    )
    assert not res.ok and res.error is not None


# --- cli end-to-end


def _make_fixture(tmp_path: Path, module_src: str) -> Path:
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "canned_module.py").write_text(module_src)
    (fixture / "oracle.json").write_text(json.dumps(TINY_ORACLE))
    return fixture


def test_cli_run_canned_reproducible(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = _make_fixture(tmp_path, STUB_DATADEP)
    rc = cli_main(
        [
            "run",
            "--canned",
            str(fixture),
            "--data",
            str(TINY_DATA),
            "--work",
            str(tmp_path / "work"),
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["outcome"] == "reproducible" and not out["hardcode_suspect"]


def test_cli_run_canned_flags_constant_module(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fixture = _make_fixture(tmp_path, STUB_CONST)
    rc = cli_main(
        [
            "run",
            "--canned",
            str(fixture),
            "--data",
            str(TINY_DATA),
            "--work",
            str(tmp_path / "work"),
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and out["hardcode_suspect"] and out["outcome"] == "irreproducible"


# --- frozen-surface + decoupling guards


def test_frozen_v1_untouched() -> None:
    if not (REPO / ".git").exists():
        pytest.skip("no .git")
    tag = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "-q", "--verify", "v1.0.0"],
        capture_output=True,
        text=True,
    )
    if tag.returncode != 0:
        pytest.skip("no v1.0.0 tag")
    diff = subprocess.run(
        ["git", "-C", str(REPO), "diff", "v1.0.0", "--", "src/ara_step1_graph2code"],
        capture_output=True,
        text=True,
    )
    assert diff.stdout == "", f"frozen v1 changed:\n{diff.stdout[:800]}"


def test_step2_imports_no_benchmark_code() -> None:
    banned = {"experiments", "runner"}
    for py in STEP2_PKG.glob("*.py"):
        tree = ast.parse(py.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in banned, (
                        f"{py.name}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in banned, (
                    f"{py.name}: {node.module}"
                )


def test_results_schema_valid() -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((STEP2_PKG / "results.schema.json").read_text())
    jsonschema.Draft202012Validator.check_schema(schema)
    v = jsonschema.Draft202012Validator(schema)
    good = [
        {
            "dataset": "ETTh1",
            "horizon": 96,
            "metric": "mse",
            "scale": "standardized",
            "value": 0.376,
        }
    ]
    assert not list(v.iter_errors(good))
    assert list(
        v.iter_errors([{**good[0], "surprise": 1}])
    )  # additionalProperties=false


# --- gated acceptance (real deps + data)


@pytest.mark.needs_deps
def test_real_ett_reproduces_table2() -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    data = REPO / "out" / "repro_linear_2403" / "data"
    if not (data / "ETTh1.csv").is_file() or not (data / "ETTm1.csv").is_file():
        pytest.skip("real ETT data absent")
    fixture = REPO / "fixtures" / "step2" / "linear_2403_14587"
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        real = execute_canned(
            fixture / "canned_module.py",
            data,
            work / "real.json",
            work / "staged",
            timeout_s=1200,
        )
        assert real.ok, real.error
        perturbed_data = perturb_data_dir(data, work / "pdata")
        perturbed = execute_canned(
            fixture / "canned_module.py",
            perturbed_data,
            work / "p.json",
            work / "pstaged",
            timeout_s=1200,
        )
        oracle = json.loads((fixture / "oracle.json").read_text())
        a = assess(real.records, perturbed.records, oracle)
    assert a.outcome is Outcome.REPRODUCIBLE, [
        (c.name, c.agent_value, c.within_paper) for c in a.cells
    ]


@pytest.mark.needs_deps
def test_canned_module_errors_without_data(tmp_path: Path) -> None:
    # The committed canned module must ERROR when its data is absent (proving it
    # computes rather than emitting constants) — the plan's data-absent check.
    pytest.importorskip("numpy")
    pytest.importorskip("pandas")
    pytest.importorskip("sklearn")
    fixture = REPO / "fixtures" / "step2" / "linear_2403_14587"
    res = execute_canned(
        fixture / "canned_module.py",
        tmp_path / "no_data",
        tmp_path / "out.json",
        tmp_path / "staged",
        timeout_s=120,
    )
    assert not res.ok and res.error is not None
