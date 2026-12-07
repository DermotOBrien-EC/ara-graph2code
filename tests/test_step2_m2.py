"""M2 tests for ara_step2: whole-staged-dir redaction + the hard leak guard.

Dependency-free (stdlib only): staging copies files and scrubs text surfaces;
no model, no Docker, no heavy deps. Always runs in CI.

The load-bearing contamination piece of M2 (plan A5ii): the paper-REDACTED arm
must remove the paper's reported result values from every readable surface of the
staged dir — while leaving the raw DATA untouched (a metric value that
coincidentally equals a data cell is not "the answer leaking", and redacting the
data would corrupt the reproduction). A hard test asserts no oracle value /
redacted span appears anywhere the agent would read it as a stated result.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ara_step2.staging import (
    _ALLOW_BULK_MIN_NUMERIC_CELLS,
    RedactionManifest,
    StagingError,
    _segment_aware_glob_match,
    find_leaks,
    redact_text,
    redaction_manifest_from_oracle,
    stage_arm_a,
)

REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "fixtures" / "step2" / "linear_2403_14587"
ORACLE_VALUES = (0.376, 0.448, 0.306, 0.364)


def _oracle() -> dict:
    return json.loads((FIXTURE / "oracle.json").read_text(encoding="utf-8"))


def _write_bulk_matrix(path: Path, target_values: tuple[str, ...]) -> None:
    ncols = 4
    rows = max(300, _ALLOW_BULK_MIN_NUMERIC_CELLS // ncols + 1)
    pending = list(target_values)
    lines = ["row," + ",".join(f"x{i}" for i in range(ncols))]
    for r in range(rows):
        cells: list[str] = []
        for c in range(ncols):
            if pending:
                cells.append(pending.pop(0))
            else:
                cells.append(f"{100 + ((r * ncols + c) % 37)}.0")
        lines.append(f"r{r}," + ",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_training_history(path: Path) -> None:
    lines = ["epoch,train_loss,val_loss,train_acc,val_acc,lr"]
    for epoch in range(150):
        val_acc = "89.0" if epoch == 149 else f"{80 + (epoch % 9) / 10:.1f}"
        lines.append(
            f"{epoch},{1 / (epoch + 1):.6f},{1 / (epoch + 2):.6f},"
            f"{70 + (epoch % 7) / 10:.1f},{val_acc},0.001"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_manifest_from_oracle_covers_every_cell_value() -> None:
    m = redaction_manifest_from_oracle(_oracle())
    for v in ORACLE_VALUES:
        assert v in m.values, f"{v} missing from redaction manifest"


def test_redact_text_scrubs_values_and_counts() -> None:
    m = RedactionManifest(values=(0.376, 0.448), spans=(), placeholder="[R]")
    text = "Table 2: ETTh1 96 0.376, 336 0.448, and again 0.376."
    out, n = redact_text(text, m)
    assert "0.376" not in out and "0.448" not in out
    assert out.count("[R]") == 3 and n == 3


def test_redact_matches_any_spelling_of_the_value() -> None:
    """Matching is by PARSED float, so every spelling of the reported value is
    caught: leading-dot, trailing zeros, and scientific/exponent-case forms."""
    m = RedactionManifest(values=(0.376, 1.23e-05), spans=(), placeholder="[R]")
    out, _ = redact_text("forms: 0.376 .376 0.3760 1.23e-5 1.23E-05 0.0000123", m)
    assert "0.376" not in out and ".376" not in out and "0.3760" not in out
    assert "1.23e-5" not in out and "1.23E-05" not in out and "0.0000123" not in out


def test_redact_leaves_different_magnitudes_sharing_digits() -> None:
    """A DIFFERENT number of a different MAGNITUDE that merely shares digits — a
    longer literal, an exponent variant, or a coarser rounding — parses to a
    different magnitude and must be left intact (else intact − redacted measures
    lost methodology, not answer leakage). Same-magnitude signed forms ARE
    redacted (the hyphen-delimiter fix)."""
    m = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    text = "keep 10.3764 and 0.376e-2 and 0.38 but scrub 0.376 and -0.376"
    out, n = redact_text(text, m)
    assert n == 2  # the standalone 0.376 and -0.376 (same magnitude)
    assert "10.3764" in out and "0.376e-2" in out and "0.38" in out
    assert out == "keep 10.3764 and 0.376e-2 and 0.38 but scrub [R] and [R]"


def test_redact_bare_integer_only_as_whole_token() -> None:
    """An integral reported value scrubs its standalone token but never a digit
    inside a larger number (``5`` in ``15`` or ``0.5``)."""
    m = RedactionManifest(values=(5.0,), spans=(), placeholder="[R]")
    out, n = redact_text("value 5 but not 15 nor 0.5 nor 25", m)
    assert out == "value [R] but not 15 nor 0.5 nor 25"
    assert n == 1


def test_redact_hyphen_delimited_value() -> None:
    """Codex P1: a delimiter hyphen glued to a positive reported value
    (``MSE-0.376``, a PDF/table extraction artifact) tokenizes as ``-0.376``;
    magnitude matching must still scrub it so the digits do not survive."""
    m = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    out, _ = redact_text("row MSE-0.376 end and 96-0.306 too", m)
    assert "0.376" not in out
    m2 = RedactionManifest(values=(0.376, 0.306), spans=(), placeholder="[R]")
    out2, _ = redact_text("row MSE-0.376 end and 96-0.306 too", m2)
    assert "0.376" not in out2 and "0.306" not in out2


def test_integer_value_does_not_corrupt_identifiers() -> None:
    """Codex P2: an integral reported value (1.0) must scrub only the standalone
    number, never digits embedded in identifiers/labels (ETTh1, M4, h1)."""
    m = RedactionManifest(values=(1.0,), spans=(), placeholder="[R]")
    out, n = redact_text("ETTh1 M4 h1 report the value 1 for horizon", m)
    assert out == "ETTh1 M4 h1 report the value [R] for horizon"
    assert n == 1


def test_redact_separator_bound_value() -> None:
    """Codex P1: a decimal value glued to a separator/letter (``mse_0.376``, a
    table/filename extraction form) IS a value, not an identifier — it must be
    scrubbed, while a bare identifier digit (``ETTh1``) is not."""
    m = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    out, _ = redact_text("row mse_0.376 for ETTh1 series", m)
    assert "0.376" not in out and "ETTh1" in out
    # And in a path name (visible via list_files).
    m2 = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    assert redact_text("data/mse_0.376.csv", m2)[0] == "data/mse_[R].csv"


def test_redact_text_spans_take_precedence() -> None:
    m = RedactionManifest(
        values=(0.376,), spans=("MSE of 0.376 on ETTh1",), placeholder="[R]"
    )
    out, _ = redact_text("We report an MSE of 0.376 on ETTh1.", m)
    assert "0.376" not in out and "MSE of" not in out


def test_find_leaks_flags_planted_leak(tmp_path: Path) -> None:
    root = tmp_path / "staged"
    (root / "data").mkdir(parents=True)
    (root / "paper.txt").write_text("the reported MSE is 0.376 here", encoding="utf-8")
    # A value inside a longer number must NOT be flagged (whole-token matching).
    (root / "scaffold.py").write_text(
        "# value 10.3764 is unrelated\n", encoding="utf-8"
    )
    # A raw .csv data cell equal to a metric is NOT a text-surface leak (it's a
    # data coincidence, handled separately) — find_leaks scans text + path names.
    (root / "data" / "x.csv").write_text("v\n0.376\n", encoding="utf-8")
    m = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    leaks = find_leaks(root, m)
    assert leaks == [("paper.txt", "0.376")]


def test_find_leaks_flags_value_in_path_name(tmp_path: Path) -> None:
    """Codex P1: the agent sees relative paths via list_files, so a reported value
    in a file/dir NAME is a leak even if no file content contains it."""
    root = tmp_path / "staged"
    (root / "data").mkdir(parents=True)
    (root / "paper.txt").write_text("methods only, no numbers\n", encoding="utf-8")
    (root / "data" / "0.376.csv").write_text("v\n1\n2\n", encoding="utf-8")
    m = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    leaks = find_leaks(root, m)
    assert ("data/0.376.csv", "0.376") in leaks


def _mk_min_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """A minimal (paper, scaffold) pair with no reported values, for data tests."""
    paper = tmp_path / "paper.txt"
    paper.write_text("a methods-only paper, no results here\n", encoding="utf-8")
    scaffold = tmp_path / "scaffold.py"
    scaffold.write_text("def src():\n    pass\n", encoding="utf-8")
    return paper, scaffold


def test_data_text_sidecar_is_a_leak_surface(tmp_path: Path) -> None:
    """Codex P1 (both rounds): a prose/markup sidecar under data/ — a README, a
    metrics.json, or a plain .txt notes file — is a readable-result surface, not
    raw data. It must be redacted + hard-scanned so a reported value there cannot
    leak; only genuine matrix formats (.csv/binary) get the coincidence
    tolerance."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "series.csv").write_text("v\n1\n2\n", encoding="utf-8")
    (data / "README.md").write_text("Reported MSE: 0.376\n", encoding="utf-8")
    (data / "notes.txt").write_text("headline result 0.376\n", encoding="utf-8")
    (data / "meta.json").write_text('{"mse": 0.376}\n', encoding="utf-8")
    manifest = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")

    staged = stage_arm_a(
        paper_txt=paper,
        scaffold=scaffold,
        data_dir=data,
        dest=tmp_path / "staged",
        redact=manifest,
    )
    # Every text sidecar (incl. the .txt) was scrubbed and no leak survives.
    for name in ("README.md", "notes.txt", "meta.json"):
        assert "0.376" not in (staged.data_dir / name).read_text(encoding="utf-8")
    assert find_leaks(staged.root, manifest) == []


def test_uncertified_data_coincidence_fails_closed(tmp_path: Path) -> None:
    """Codex P1: a reported value in a raw data file fails CLOSED by default (even
    a single one — a lone-cell result table must not slip by); tolerance requires
    an explicit fixture certification."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "series.csv").write_text("v\n0.448\n1.0\n2.0\n", encoding="utf-8")
    manifest = redaction_manifest_from_oracle(_oracle())  # 0.448 NOT allowed
    with pytest.raises(StagingError, match="allow_data_values"):
        stage_arm_a(
            paper_txt=paper,
            scaffold=scaffold,
            data_dir=data,
            dest=tmp_path / "staged",
            redact=manifest,
        )


def test_certified_data_coincidence_is_tolerated(tmp_path: Path) -> None:
    """A raw-data cell whose magnitude the fixture certified via
    allow_data_values is tolerated in a bulk raw matrix (incl. its sign variants
    — matched by magnitude), and the data is left verbatim."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    _write_bulk_matrix(data / "series.csv", ("0.448", "-0.448"))
    manifest = redaction_manifest_from_oracle(
        _oracle(), allow_data_values=((0.448, "series.csv"),)
    )
    staged = stage_arm_a(
        paper_txt=paper,
        scaffold=scaffold,
        data_dir=data,
        dest=tmp_path / "staged",
        redact=manifest,
    )
    body = (staged.data_dir / "series.csv").read_text(encoding="utf-8")
    assert "0.448" in body and "-0.448" in body  # verbatim, both preserved


def test_allowed_data_value_in_small_matrix_fails_closed(tmp_path: Path) -> None:
    """Audit regression: an allowed magnitude in a small result-like CSV is not
    certified raw data, so the redacted stage fails closed."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "metrics.csv").write_text(
        "dataset,metric,value\nFashion-MNIST,accuracy,89.0\n",
        encoding="utf-8",
    )
    manifest = RedactionManifest(
        values=(89.0,), allow_data_values=((89.0, "metrics.csv"),)
    )

    with pytest.raises(StagingError) as excinfo:
        stage_arm_a(
            paper_txt=paper,
            scaffold=scaffold,
            data_dir=data,
            dest=tmp_path / "staged",
            redact=manifest,
        )
    message = str(excinfo.value)
    assert "too small to certify as bulk raw data" in message
    assert "data/metrics.csv" in message
    assert str(_ALLOW_BULK_MIN_NUMERIC_CELLS) in message


def test_allowed_data_value_in_bulk_matrix_is_tolerated(tmp_path: Path) -> None:
    """Audit regression: the same allowed magnitude is tolerated once the file
    is bulk-sized raw matrix data."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    _write_bulk_matrix(data / "pixels.csv", ("89.0",))
    manifest = RedactionManifest(
        values=(89.0,), allow_data_values=((89.0, "pixels.csv"),)
    )

    staged = stage_arm_a(
        paper_txt=paper,
        scaffold=scaffold,
        data_dir=data,
        dest=tmp_path / "staged",
        redact=manifest,
    )
    assert "89.0" in (staged.data_dir / "pixels.csv").read_text(encoding="utf-8")


def test_certified_value_in_other_bulk_file_fails_closed(tmp_path: Path) -> None:
    """Round-2 audit regression: a certified pixel-file magnitude must not waive
    the same reported value in a bulky training-history result artifact."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    _write_bulk_matrix(data / "Fashion-MNIST.csv", ("89.0",))
    _write_training_history(data / "training_history.csv")
    manifest = RedactionManifest(
        values=(89.0,), allow_data_values=((89.0, "Fashion-MNIST.csv"),)
    )

    with pytest.raises(StagingError) as excinfo:
        stage_arm_a(
            paper_txt=paper,
            scaffold=scaffold,
            data_dir=data,
            dest=tmp_path / "staged",
            redact=manifest,
        )
    message = str(excinfo.value)
    assert "outside every certified allow_data_values glob" in message
    assert "data/training_history.csv" in message
    assert "Fashion-MNIST.csv" in message


def test_allow_data_value_star_glob_does_not_cross_segments(
    tmp_path: Path,
) -> None:
    """Round-3 audit regression: `*` in an allowance glob is one path segment
    only, so Fashion-MNIST/*.csv does not waive a nested result artifact."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    nested = data / "Fashion-MNIST" / "runs"
    nested.mkdir(parents=True)
    _write_training_history(nested / "training_history.csv")
    manifest = RedactionManifest(
        values=(89.0,), allow_data_values=((89.0, "Fashion-MNIST/*.csv"),)
    )

    with pytest.raises(StagingError) as excinfo:
        stage_arm_a(
            paper_txt=paper,
            scaffold=scaffold,
            data_dir=data,
            dest=tmp_path / "staged",
            redact=manifest,
        )
    message = str(excinfo.value)
    assert "outside every certified allow_data_values glob" in message
    assert "data/Fashion-MNIST/runs/training_history.csv" in message
    assert "Fashion-MNIST/*.csv" in message


def test_allow_data_value_double_star_glob_matches_nested_bulk_file(
    tmp_path: Path,
) -> None:
    """Round-3 audit regression: a whole `**` segment is the explicit recursive
    allowance for nested bulk matrices."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    nested = data / "Fashion-MNIST" / "runs"
    nested.mkdir(parents=True)
    _write_training_history(nested / "training_history.csv")
    manifest = RedactionManifest(
        values=(89.0,), allow_data_values=((89.0, "Fashion-MNIST/**/*.csv"),)
    )

    staged = stage_arm_a(
        paper_txt=paper,
        scaffold=scaffold,
        data_dir=data,
        dest=tmp_path / "staged",
        redact=manifest,
    )
    assert (
        staged.data_dir / "Fashion-MNIST" / "runs" / "training_history.csv"
    ).exists()


def test_consecutive_double_star_glob_non_match_returns_fast() -> None:
    """Round-4 audit regression: stacked `**` segments in a NON-matching glob
    must fail closed promptly (collapse + memoization), not backtrack
    exponentially — an un-memoized matcher takes minutes on this input."""
    pattern = "/".join(["**"] * 12 + ["z.csv"])
    path = "/".join(f"seg{i}" for i in range(24)) + "/training_history.csv"
    assert _segment_aware_glob_match(pattern, path) is False
    # Collapsing keeps `**/**` semantically identical to `**`.
    assert _segment_aware_glob_match("**/**/x.csv", "a/b/x.csv") is True
    assert _segment_aware_glob_match("a/**/b.csv", "a/b.csv") is True


def test_numeric_literal_span_in_bulk_data_fails_closed_even_if_value_allowed(
    tmp_path: Path,
) -> None:
    """Round-3 audit regression: a literal manifest span remains fail-closed
    even when the same numeric spelling would otherwise satisfy an allowance."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    _write_bulk_matrix(data / "series.csv", ("0.38",))
    manifest = RedactionManifest(
        values=(0.38,),
        spans=("0.38",),
        allow_data_values=((0.38, "series.csv"),),
    )

    with pytest.raises(StagingError) as excinfo:
        stage_arm_a(
            paper_txt=paper,
            scaffold=scaffold,
            data_dir=data,
            dest=tmp_path / "staged",
            redact=manifest,
        )
    message = str(excinfo.value)
    assert "redacted span leaked into data file" in message
    assert "0.38" in message


def test_results_table_staged_as_data_fails_closed(tmp_path: Path) -> None:
    """A results table masquerading as data — even certifying one cell, the OTHER
    uncertified reported values still fail closed."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    # A raw-looking CSV that actually carries the answer table.
    (data / "table.csv").write_text(
        "dataset,mse\nETTh1,0.376\nETTm1,0.306\n", encoding="utf-8"
    )
    manifest = redaction_manifest_from_oracle(_oracle())
    with pytest.raises(StagingError, match="allow_data_values"):
        stage_arm_a(
            paper_txt=paper,
            scaffold=scaffold,
            data_dir=data,
            dest=tmp_path / "staged",
            redact=manifest,
        )


def test_wide_matrix_data_scan_has_no_phantom_multidot_blob(tmp_path: Path) -> None:
    """Regression (S-GAI tabular fixture): a WIDE numeric matrix (785+ cols)
    defeats csv.Sniffer (its 8 KiB sample is a single header row). The old
    whole-row splitlines() fallback then scanned each ROW as one European-decimal
    cell, mapping its field-delimiter commas to dots into a giant multi-dot blob
    that failed the redaction data-scan closed on any wide tabular fixture
    (integer or float pixels alike). Detecting the real delimiter parses proper
    cells: a wide matrix with no reported-value coincidence scans CLEAN, while a
    reported value actually sitting in a cell is STILL caught — the fix removes a
    false positive without weakening leak detection."""
    from ara_step2.staging import find_data_coincidences

    manifest = RedactionManifest(values=(0.376, 89.0))
    ncols = 800  # wide enough that one row exceeds the 8 KiB sniff sample

    def _staged(root: Path, first_cell: str) -> Path:
        d = root / "data"
        d.mkdir(parents=True)
        header = "split,label," + ",".join(f"px{i}" for i in range(ncols))
        # pixel values 100.0..139.0 avoid every oracle magnitude
        tail = ",".join(f"{(i % 40) + 100}.0" for i in range(ncols - 1))
        row = f"train,class_5,{first_cell},{tail}"
        (d / "MNIST.csv").write_text(
            "\n".join([header, row, row]) + "\n", encoding="utf-8"
        )
        return root

    # (a) No coincidence -> no phantom blob; scans clean.
    clean = _staged(tmp_path / "clean", "100.0")
    assert find_data_coincidences(clean, manifest) == []

    # (b) A real reported value (89.0) in a cell is STILL caught (fail-closed intact).
    leaky = _staged(tmp_path / "leaky", "89.0")
    hits = find_data_coincidences(leaky, manifest)
    assert hits and any("89" in token for _rel, token, _kind, _cells in hits)


def test_wide_ambiguous_delimiter_decimal_comma_still_caught(tmp_path: Path) -> None:
    """Codex [critical]: a wide matrix can be consistent under more than one
    delimiter. A semicolon-delimited matrix of EUROPEAN-decimal cells
    ('52,11;0,0;...') is consistent under both ';' and ',', so choosing one
    delimiter could parse under ',' and split '52,11' into '52'/'11', never
    scanning the magnitude 52.11 — a data-guard FALSE NEGATIVE. The scanner must
    parse under EVERY qualifying delimiter so the in-cell decimal comma is still
    caught."""
    from ara_step2.staging import find_data_coincidences

    manifest = RedactionManifest(values=(52.11,))
    ncells = 900  # wide enough to exercise the wide-delimiter path
    # Every cell is a European decimal 'a,b'; the first spells the oracle 52.11.
    row = ";".join(["52,11"] + [f"{i % 40},0" for i in range(ncells - 1)])

    def _hits(root: Path, text: str) -> list:
        d = root / "data"
        d.mkdir(parents=True)
        (d / "M.csv").write_text(text, encoding="utf-8")
        return find_data_coincidences(root, manifest)

    plain = _hits(tmp_path / "plain", "\n".join([row, row, row]) + "\n")
    assert plain and any("52" in token for _rel, token, _kind, _cells in plain), plain

    # Codex round 2: a comma-looking PREAMBLE before the real semicolon data block
    # must not let the delimiter detection miss the later block (no sampling
    # horizon — the whole file is scanned under every delimiter that occurs).
    preamble = "\n".join(f"meta{i}, x" for i in range(12))
    pre = _hits(tmp_path / "pre", preamble + "\n" + "\n".join([row, row]) + "\n")
    assert pre and any("52" in token for _rel, token, _kind, _cells in pre), pre

    # Codex round 3: the comma test is PER CELL, not per row — a real '52,11'
    # decimal cell must still be scanned even beside a free-text sibling that
    # holds two commas (a row-wide skip would have dropped the leak).
    sib = _hits(
        tmp_path / "sib",
        "52,11;alpha,beta,gamma\n52,11;alpha,beta,gamma\n",
    )
    assert sib and any("52" in token for _rel, token, _kind, _cells in sib), sib

    # Codex round 4: a result cell with uncertainty ('52,11 ± 0,82') holds TWO
    # commas but is a plainly agent-readable value; it must be scanned (a
    # one-comma-only rule would drop it). Under semicolon / pipe / TSV delimiters.
    for name, text in (
        ("unc_semi", "a;b\n52,11 ± 0,82;x\n52,11 ± 0,82;x\n"),
        ("unc_pipe", "a|b\n52,11 (0,82)|x\n52,11 (0,82)|x\n"),
        ("unc_tsv", "a\tb\n52,11 ± 0,82\tx\n52,11 ± 0,82\tx\n"),
    ):
        got = _hits(tmp_path / name, text)
        assert got and any("52" in token for _rel, token, _kind, _cells in got), (
            name,
            got,
        )


def test_unrecognized_text_sidecar_is_scanned(tmp_path: Path) -> None:
    """Codex P2: a readable sidecar with no allowlisted suffix (data/DESCRIPTION,
    data/metrics, .jsonl) is still a leak surface — content sniffing classifies
    it as text, so a reported value there is redacted, not silently skipped."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "series.csv").write_text("v\n1\n", encoding="utf-8")
    (data / "DESCRIPTION").write_text("headline MSE 0.376\n", encoding="utf-8")
    (data / "metrics").write_text("the number is 0.306\n", encoding="utf-8")
    (data / "log.jsonl").write_text('{"mse": 0.448}\n', encoding="utf-8")
    manifest = redaction_manifest_from_oracle(_oracle())

    staged = stage_arm_a(
        paper_txt=paper,
        scaffold=scaffold,
        data_dir=data,
        dest=tmp_path / "staged",
        redact=manifest,
    )
    for name in ("DESCRIPTION", "metrics", "log.jsonl"):
        body = (staged.data_dir / name).read_text(encoding="utf-8")
        assert "0.376" not in body and "0.306" not in body and "0.448" not in body
    assert find_leaks(staged.root, manifest) == []


def test_non_ascii_utf8_sidecar_is_scanned(tmp_path: Path) -> None:
    """Codex P2: a valid-UTF-8 sidecar with many non-ASCII chars (a non-English
    README) is still readable text the agent sees — it must be scanned/redacted,
    not misclassified as opaque by a byte-ratio heuristic."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "series.csv").write_text("v\n1\n", encoding="utf-8")
    # Heavily non-ASCII but valid UTF-8, and it leaks a value.
    (data / "LISEZMOI").write_text(
        "Résultat: erreur quadratique moyenne 0.376 — trés bon\n" * 5,
        encoding="utf-8",
    )
    manifest = redaction_manifest_from_oracle(_oracle())
    staged = stage_arm_a(
        paper_txt=paper,
        scaffold=scaffold,
        data_dir=data,
        dest=tmp_path / "staged",
        redact=manifest,
    )
    assert "0.376" not in (staged.data_dir / "LISEZMOI").read_text(encoding="utf-8")
    assert find_leaks(staged.root, manifest) == []


def test_zero_valued_cell_fails_closed(tmp_path: Path) -> None:
    """Codex P2: a reported value of exactly 0.0 cannot be auto-redacted (a bare-0
    target erases every zero) and must not be silently dropped (the guard could
    not then detect a leaked 0) — the factory FAILS CLOSED, requiring explicit
    handling."""
    oracle = {
        "cells": {
            "c0": {
                "dataset": "D",
                "horizon": 1,
                "metric": "mse",
                "scale": "raw",
                "value": 0.0,
            }
        }
    }
    with pytest.raises(StagingError, match="0.0"):
        redaction_manifest_from_oracle(oracle)
    # With explicit handling (a covering span), it builds and excludes the bare 0.
    m = redaction_manifest_from_oracle(
        oracle, extra_spans=("MSE of 0 on D",), allow_zero_cells=True
    )
    assert m.values == () and m.spans == ("MSE of 0 on D",)
    out, n = redact_text("the baseline is 0 exactly", m)
    assert n == 0 and out == "the baseline is 0 exactly"


def test_non_numeric_cell_value_fails_closed() -> None:
    """2026-07-22 audit: a string-typed value ("0.376") was silently skipped,
    so --redact staged the paper fully intact while synth_meta recorded
    redacted=True — the one fail-open hole in the redaction design. A present
    but non-numeric target now refuses the manifest outright."""
    for key, cell in (
        ("value", {"dataset": "D", "value": "0.376"}),
        ("value", {"dataset": "D", "value": True}),
        ("value", {"dataset": "D", "value": float("nan")}),
        ("authors_repo_value", {"dataset": "D", "value": 0.5, "authors_repo_value": "0.42"}),
        ("alternate_value", {"dataset": "D", "value": 0.5, "spec_flaw": {"alternate_value": "0.41"}}),
    ):
        oracle = {"cells": {"c0": cell}}
        with pytest.raises(StagingError, match="non-numeric"):
            redaction_manifest_from_oracle(oracle)
    # A MIXED oracle (one good cell, one missing its value) must also refuse:
    # the nonempty manifest would silently omit the malformed target.
    mixed = {
        "cells": {
            "good": {"dataset": "D", "value": 0.5},
            "bad": {"dataset": "D", "horizon": 1},
        }
    }
    with pytest.raises(StagingError, match="no 'value'"):
        redaction_manifest_from_oracle(mixed)
    # Optional keys treat null as absent (the scorer's contract in compare.py).
    m = redaction_manifest_from_oracle(
        {"cells": {"c0": {"dataset": "D", "value": 0.5, "authors_repo_value": None}}}
    )
    assert m.values == (0.5,)


def test_empty_manifest_fails_closed() -> None:
    """Same audit: an oracle contributing no redactable target at all (empty
    cells, cells not a dict, or every cell missing its value key) must not
    build a silent no-op manifest for the redacted arm."""
    for oracle, pattern in (
        ({"cells": {}}, "nonempty object"),
        ({"cells": []}, "nonempty object"),
        ({}, "nonempty object"),
        ({"cells": {"c0": {"dataset": "D", "horizon": 1}}}, "no 'value'"),
        ({"cells": {"c0": "not-a-dict"}}, "not an object"),
    ):
        with pytest.raises(StagingError, match=pattern):
            redaction_manifest_from_oracle(oracle)
    # A malformed cells container refuses even WITH a span (Codex 2026-07-22
    # finding 4: a span must not paper over dropped numeric targets)...
    with pytest.raises(StagingError, match="nonempty object"):
        redaction_manifest_from_oracle(
            {"cells": []}, extra_spans=("literal target",)
        )
    # ...while the zero-cell escape hatch (a REAL cell + covering span) works.
    m = redaction_manifest_from_oracle(
        {"cells": {"c0": {"dataset": "D", "value": 0.0}}},
        extra_spans=("MSE of 0 on D",),
        allow_zero_cells=True,
    )
    assert m.values == () and m.spans == ("MSE of 0 on D",)


def test_opaque_binary_data_left_verbatim(tmp_path: Path) -> None:
    """Codex P2: a binary/archive/image data blob (.npy, .gz, .jpg, .xlsx) is
    opaque — it must be copied byte-for-byte, never decoded-and-rewritten (which
    would corrupt it) and never scanned."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    blob = bytes(range(256)) * 4  # non-UTF-8 bytes, incl. a value-like run
    (data / "array.npy").write_bytes(blob)
    (data / "series.csv").write_text("v\n1\n2\n", encoding="utf-8")
    manifest = redaction_manifest_from_oracle(_oracle())

    staged = stage_arm_a(
        paper_txt=paper,
        scaffold=scaffold,
        data_dir=data,
        dest=tmp_path / "staged",
        redact=manifest,
    )
    # Byte-identical: no decode/re-encode corruption.
    assert (staged.data_dir / "array.npy").read_bytes() == blob


def test_redacted_text_files_unchanged_are_not_rewritten(tmp_path: Path) -> None:
    """A text surface with nothing to redact is left byte-for-byte (no gratuitous
    decode/re-encode round-trip)."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    original = "just notes, no numbers worth hiding\r\nsecond line\n"
    (data / "notes.txt").write_bytes(original.encode("utf-8"))
    manifest = redaction_manifest_from_oracle(_oracle())

    staged = stage_arm_a(
        paper_txt=paper,
        scaffold=scaffold,
        data_dir=data,
        dest=tmp_path / "staged",
        redact=manifest,
    )
    # CRLF preserved — the file was not rewritten (nothing to redact).
    assert (staged.data_dir / "notes.txt").read_bytes() == original.encode("utf-8")


def test_span_in_data_file_fails_closed(tmp_path: Path) -> None:
    """Codex P2: a literal extra_spans hit landing in a raw data file must FAIL
    CLOSED with a StagingError, not crash on float(span)."""
    paper, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "series.csv").write_text(
        "note,v\nour headline result,1.0\n", encoding="utf-8"
    )
    manifest = RedactionManifest(
        values=(), spans=("headline result",), placeholder="[R]"
    )
    with pytest.raises(StagingError, match="span"):
        stage_arm_a(
            paper_txt=paper,
            scaffold=scaffold,
            data_dir=data,
            dest=tmp_path / "staged",
            redact=manifest,
        )


def test_stage_arm_a_redacted_fail_closed_on_residual_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If a leak survives redaction (e.g. a value form the scrubber missed), the
    staging guard must FAIL CLOSED rather than hand the agent a leaky dir."""
    import ara_step2.staging as staging

    paper = tmp_path / "paper.txt"
    paper.write_text("reported MSE 0.376\n", encoding="utf-8")
    scaffold = tmp_path / "scaffold.py"
    scaffold.write_text("pass\n", encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("v\n1\n", encoding="utf-8")

    # Simulate an incomplete scrubber: redact_text is a no-op, so the leak remains.
    monkeypatch.setattr(staging, "redact_text", lambda text, manifest: (text, 0))
    manifest = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    with pytest.raises(StagingError, match="leak"):
        stage_arm_a(
            paper_txt=paper,
            scaffold=scaffold,
            data_dir=data,
            dest=tmp_path / "staged",
            redact=manifest,
        )


def test_stage_arm_a_intact_is_unchanged_by_default(tmp_path: Path) -> None:
    """Back-compat: with no redact manifest (M1's path), the paper is staged
    verbatim — the oracle values remain (the intact arm)."""
    paper = tmp_path / "paper.txt"
    paper.write_text("reported MSE 0.376\n", encoding="utf-8")
    scaffold = tmp_path / "scaffold.py"
    scaffold.write_text("pass\n", encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
    staged = stage_arm_a(
        paper_txt=paper, scaffold=scaffold, data_dir=data, dest=tmp_path / "staged"
    )
    assert "0.376" in staged.paper.read_text(encoding="utf-8")


# --- CLI wiring: `ara-step2 synth --redact` stages the redacted arm ------------


def _synth_argv(
    tmp_path: Path,
    work: Path,
    *extra: str,
    paper: bool = True,
    scaffold: bool = True,
) -> list[str]:
    """A minimal `synth` argv over the real fixture oracle and tmp inputs.
    ``paper``/``scaffold`` control which input flags are passed (arms B/C)."""
    inputs: list[str] = []
    if paper:
        paper_path = tmp_path / "paper.txt"
        paper_path.write_text(
            "We report MSE 0.376 on ETTh1 and 0.448 at horizon 336.\n",
            encoding="utf-8",
        )
        inputs += ["--paper-txt", str(paper_path)]
    if scaffold:
        scaffold_path = tmp_path / "scaffold.py"
        scaffold_path.write_text(
            "def sink():\n    # Source quote: MSE 0.306 / 0.364 on ETTm1\n    pass\n",
            encoding="utf-8",
        )
        inputs += ["--scaffold", str(scaffold_path)]
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    # A raw cell coincidentally equal to a reported metric (the real-ETT case).
    _write_bulk_matrix(data / "series.csv", ("0.448",))
    return [
        "synth",
        "--fixture",
        str(FIXTURE),
        *inputs,
        "--data",
        str(data),
        "--work",
        str(work),
        "--backend",
        "frontier",
        "--base-url",
        "https://api.openai.com/v1",
        "--model",
        "test-model",
        "--api-key-env",
        "ARA_TEST_KEY",
        *extra,
    ]


def _stub_synth_boundary(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub everything past staging: Docker is 'available', the client is inert,
    and synthesis writes no module (so the CLI stops before the sandbox runs)."""
    import ara_step2.model_client as model_client
    import ara_step2.sandbox_docker as sandbox_docker
    import ara_step2.synth as synth_mod
    from ara_step2.subproc import ProcResult

    monkeypatch.setattr(sandbox_docker, "docker_available", lambda: True)
    monkeypatch.setattr(sandbox_docker, "docker_image_available", lambda image: True)
    monkeypatch.setattr(
        sandbox_docker,
        "sandbox_probe",
        lambda *a, **k: ProcResult(
            returncode=0, stdout="", stderr="", timed_out=False, duration_s=0.1
        ),
    )
    monkeypatch.setattr(
        model_client.ModelClient,
        "for_backend",
        classmethod(lambda cls, *a, **k: object()),
    )

    def _no_module_synthesize(*a, **k):  # noqa: ANN002, ANN003, ANN202
        return synth_mod.SynthResult(
            status="no_module",
            module_path=Path("unused"),
            model_calls=0,
            repairs_used=0,
            notes=[],
            transcript_path=Path("unused"),
        )

    monkeypatch.setattr(synth_mod, "synthesize", _no_module_synthesize)


def test_cli_synth_redact_stages_redacted_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Outside-in: `ara-step2 synth --redact --allow-data-value
    0.448@series.csv` must hand the agent a REDACTED staged dir (no oracle value
    on any text surface), keep the certified data cell verbatim, and record the
    arm in synth_meta.json."""
    from ara_step2.cli import main

    _stub_synth_boundary(monkeypatch)
    work = tmp_path / "work"
    rc = main(
        _synth_argv(
            tmp_path, work, "--redact", "--allow-data-value", "0.448@series.csv"
        )
    )
    assert rc == 1  # no module synthesized -> irreproducible exit

    staged = work / "staged"
    manifest = redaction_manifest_from_oracle(
        _oracle(), allow_data_values=((0.448, "series.csv"),)
    )
    assert find_leaks(staged, manifest) == []
    paper_txt = (staged / "paper.txt").read_text(encoding="utf-8")
    scaffold_txt = (staged / "scaffold.py").read_text(encoding="utf-8")
    for v in ORACLE_VALUES:
        assert str(v) not in paper_txt and str(v) not in scaffold_txt
    # The certified raw-data coincidence is untouched.
    assert "0.448" in (staged / "data" / "series.csv").read_text(encoding="utf-8")
    meta = json.loads((work / "synth_meta.json").read_text(encoding="utf-8"))
    assert meta["redacted"] is True
    assert meta["allow_data_values"] == ["0.448@series.csv"]


def test_cli_synth_default_stays_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without --redact the staged paper keeps the reported values (intact arm)
    and the meta records redacted=False."""
    from ara_step2.cli import main

    _stub_synth_boundary(monkeypatch)
    work = tmp_path / "work"
    rc = main(_synth_argv(tmp_path, work))
    assert rc == 1
    assert "0.376" in (work / "staged" / "paper.txt").read_text(encoding="utf-8")
    meta = json.loads((work / "synth_meta.json").read_text(encoding="utf-8"))
    assert meta["redacted"] is False
    assert meta["reasoning_effort"] is None
    assert meta["temperature"] == 0.2


def test_cli_synth_probe_success_proceeds_to_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ara_step2.sandbox_docker as sandbox_docker
    from ara_step2.cli import main
    from ara_step2.subproc import ProcResult

    _stub_synth_boundary(monkeypatch)
    calls: list[tuple[str, str]] = []

    def ok_probe(image: str, **kwargs):  # noqa: ANN003, ANN202
        calls.append((image, kwargs["cpus"]))
        return ProcResult(
            returncode=0, stdout="", stderr="", timed_out=False, duration_s=0.1
        )

    monkeypatch.setattr(sandbox_docker, "sandbox_probe", ok_probe)

    work = tmp_path / "work"
    rc = main(_synth_argv(tmp_path, work, "--cpus", "3", "--memory", "6g"))

    assert rc == 1
    assert calls == [("ara-step2-exec", "3")]
    assert (work / "staged").is_dir()


def test_cli_synth_uncertified_coincidence_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--redact WITHOUT certifying the 0.448 data cell must fail staging closed
    (the hard guard), not silently hand over a leaky or corrupted dir."""
    from ara_step2.cli import main
    from ara_step2.staging import StagingError

    _stub_synth_boundary(monkeypatch)
    with pytest.raises(StagingError, match="allow_data_values"):
        main(_synth_argv(tmp_path, tmp_path / "work", "--redact"))


def test_cli_synth_allow_data_value_requires_redact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--allow-data-value without --redact is a user error, refused up front."""
    from ara_step2.cli import main

    _stub_synth_boundary(monkeypatch)
    with pytest.raises(SystemExit, match="--redact"):
        main(
            _synth_argv(
                tmp_path,
                tmp_path / "work",
                "--allow-data-value",
                "0.448@series.csv",
            )
        )


def test_cli_synth_allow_data_value_requires_value_at_glob(tmp_path: Path) -> None:
    """A bare --allow-data-value is refused because global magnitude waivers are
    the audited defect; the error points at the scoped syntax."""
    from ara_step2.cli import main

    with pytest.raises(SystemExit) as excinfo:
        main(
            _synth_argv(
                tmp_path, tmp_path / "work", "--redact", "--allow-data-value", "89.0"
            )
        )
    message = str(excinfo.value)
    assert "VALUE@GLOB" in message
    assert "bare VALUE is not allowed" in message


@pytest.mark.parametrize(
    "extra",
    [
        ("--allow-data-value", "nan@series.csv"),
        ("--allow-data-value", "inf@series.csv"),
        ("--allow-data-value=-inf@series.csv",),
    ],
)
def test_cli_synth_allow_data_value_rejects_non_finite(
    tmp_path: Path, extra: tuple[str, ...]
) -> None:
    from ara_step2.cli import main

    with pytest.raises(SystemExit, match="finite"):
        main(_synth_argv(tmp_path, tmp_path / "work", "--redact", *extra))


def test_cli_synth_frontier_accepts_reasoning_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Frontier synth passes --reasoning-effort through to the model client;
    ModelClient routes reasoning+tools through Responses API."""
    from ara_step2.cli import main
    from ara_step2.synth import SynthResult

    _stub_synth_boundary(monkeypatch)
    import ara_step2.synth as synth_mod

    seen: dict = {}

    def _capture_synthesize(*a, **k):  # noqa: ANN002, ANN003, ANN202
        seen["config"] = k["config"]
        return SynthResult(
            status="no_module",
            module_path=Path("unused"),
            model_calls=0,
            repairs_used=0,
            notes=[],
            transcript_path=Path("unused"),
        )

    monkeypatch.setattr(synth_mod, "synthesize", _capture_synthesize)
    rc = main(_synth_argv(tmp_path, tmp_path / "work", "--reasoning-effort", "xhigh"))
    assert rc == 1
    assert seen["config"].reasoning_effort == "xhigh"


def test_cli_synth_cloud_accepts_reasoning_effort_max(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cloud synth passes --reasoning-effort max through to the model client
    (Ollama vocabulary) and synth_meta records BOTH the effort and the
    temperature actually sent (cloud keeps the plain payload shape)."""
    from ara_step2.cli import main
    from ara_step2.synth import SynthResult

    _stub_synth_boundary(monkeypatch)
    import ara_step2.synth as synth_mod

    seen: dict = {}

    def _capture_synthesize(*a, **k):  # noqa: ANN002, ANN003, ANN202
        seen["config"] = k["config"]
        return SynthResult(
            status="no_module",
            module_path=Path("unused"),
            model_calls=0,
            repairs_used=0,
            notes=[],
            transcript_path=Path("unused"),
        )

    monkeypatch.setattr(synth_mod, "synthesize", _capture_synthesize)
    work = tmp_path / "work"
    rc = main(
        _synth_argv(
            tmp_path, work, "--backend", "cloud", "--reasoning-effort", "max"
        )
    )
    assert rc == 1
    assert seen["config"].reasoning_effort == "max"
    meta = json.loads((work / "synth_meta.json").read_text(encoding="utf-8"))
    assert meta["reasoning_effort"] == "max"
    assert meta["temperature"] == 0.2


def test_cli_synth_temperature_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--temperature pins the lane's sampling temperature (a recorded
    treatment, like reasoning effort: Moonshot-served kimi-k3 REQUIRES 1.0
    while the panel pins 0.2) and synth_meta records the value actually
    sent. Omission keeps the standing 0.2 default."""
    from ara_step2.cli import main
    from ara_step2.synth import SynthResult

    _stub_synth_boundary(monkeypatch)
    import ara_step2.synth as synth_mod

    seen: dict = {}

    def _capture_synthesize(*a, **k):  # noqa: ANN002, ANN003, ANN202
        seen["config"] = k["config"]
        return SynthResult(
            status="no_module",
            module_path=Path("unused"),
            model_calls=0,
            repairs_used=0,
            notes=[],
            transcript_path=Path("unused"),
        )

    monkeypatch.setattr(synth_mod, "synthesize", _capture_synthesize)
    work = tmp_path / "work"
    rc = main(
        _synth_argv(tmp_path, work, "--backend", "cloud", "--temperature", "1.0")
    )
    assert rc == 1
    assert seen["config"].temperature == 1.0
    meta = json.loads((work / "synth_meta.json").read_text(encoding="utf-8"))
    assert meta["temperature"] == 1.0

    work2 = tmp_path / "work2"
    rc = main(_synth_argv(tmp_path, work2, "--backend", "cloud"))
    assert rc == 1
    assert seen["config"].temperature == 0.2
    meta2 = json.loads((work2 / "synth_meta.json").read_text(encoding="utf-8"))
    assert meta2["temperature"] == 0.2


def test_cli_synth_temperature_rejections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid temperatures fail closed before staging (finite [0, 2] only),
    and an explicit pin on a reasoning-style route (which OMITS temperature
    from the payload) is refused loudly instead of silently dropped."""
    from ara_step2.cli import main

    _stub_synth_boundary(monkeypatch)
    for bad in ("-1", "2.5", "nan", "inf"):
        with pytest.raises(SystemExit, match="finite value in \\[0, 2\\]"):
            main(
                _synth_argv(
                    tmp_path, tmp_path / "w", "--backend", "cloud",
                    "--temperature", bad,
                )
            )
    with pytest.raises(SystemExit, match="reasoning payload omits temperature"):
        main(
            _synth_argv(
                tmp_path, tmp_path / "w", "--temperature", "1.0",
                "--reasoning-effort", "xhigh",
            )
        )


def test_cli_synth_cloud_literal_none_survives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On cloud, 'none' is a REAL value (disables thinking server-side) and
    must not be normalized to omission (which runs the serve default)."""
    from ara_step2.cli import main
    from ara_step2.synth import SynthResult

    _stub_synth_boundary(monkeypatch)
    import ara_step2.synth as synth_mod

    seen: dict = {}

    def _capture_synthesize(*a, **k):  # noqa: ANN002, ANN003, ANN202
        seen["config"] = k["config"]
        return SynthResult(
            status="no_module",
            module_path=Path("unused"),
            model_calls=0,
            repairs_used=0,
            notes=[],
            transcript_path=Path("unused"),
        )

    monkeypatch.setattr(synth_mod, "synthesize", _capture_synthesize)
    rc = main(
        _synth_argv(
            tmp_path,
            tmp_path / "work",
            "--backend",
            "cloud",
            "--reasoning-effort",
            "none",
        )
    )
    assert rc == 1
    assert seen["config"].reasoning_effort == "none"


def test_cli_synth_effort_vocabulary_is_backend_specific(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'max' is Ollama-only and 'xhigh' is OpenAI-only: each must fail closed
    on the other backend before any model traffic."""
    from ara_step2.cli import main

    _stub_synth_boundary(monkeypatch)
    with pytest.raises(SystemExit, match="vocabulary"):
        main(_synth_argv(tmp_path, tmp_path / "w1", "--reasoning-effort", "max"))
    with pytest.raises(SystemExit, match="vocabulary"):
        main(
            _synth_argv(
                tmp_path,
                tmp_path / "w2",
                "--backend",
                "cloud",
                "--reasoning-effort",
                "xhigh",
            )
        )


def test_cli_synth_reasoning_effort_none_normalizes_to_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ara_step2.cli import main
    from ara_step2.synth import SynthResult

    _stub_synth_boundary(monkeypatch)
    import ara_step2.synth as synth_mod

    seen: dict = {}

    def _capture_synthesize(*a, **k):  # noqa: ANN002, ANN003, ANN202
        seen["config"] = k["config"]
        return SynthResult(
            status="no_module",
            module_path=Path("unused"),
            model_calls=0,
            repairs_used=0,
            notes=[],
            transcript_path=Path("unused"),
        )

    monkeypatch.setattr(synth_mod, "synthesize", _capture_synthesize)
    work = tmp_path / "work"
    rc = main(_synth_argv(tmp_path, work, "--reasoning-effort", "none"))
    assert rc == 1
    assert seen["config"].reasoning_effort is None
    meta = json.loads((work / "synth_meta.json").read_text(encoding="utf-8"))
    assert meta["reasoning_effort"] is None


def test_cli_synth_local_accepts_reasoning_effort_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ara_step2.cli import main

    _stub_synth_boundary(monkeypatch)
    argv = _synth_argv(tmp_path, tmp_path / "work", "--reasoning-effort", "none")
    argv[argv.index("--backend") + 1] = "local"
    argv[argv.index("--base-url") + 1] = "http://127.0.0.1:9/v1"
    rc = main(argv)
    assert rc == 1


def test_cli_synth_read_chunk_bytes_passed_to_dispatcher_and_meta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ara_step2.cli import main

    _stub_synth_boundary(monkeypatch)
    work = tmp_path / "work"
    rc = main(_synth_argv(tmp_path, work, "--read-chunk-bytes", "4096"))
    assert rc == 1
    meta = json.loads((work / "synth_meta.json").read_text(encoding="utf-8"))
    assert meta["read_chunk_bytes"] == 4096


def test_cli_synth_read_chunk_bytes_minimum(tmp_path: Path) -> None:
    from ara_step2.cli import main

    with pytest.raises(SystemExit, match="--read-chunk-bytes"):
        main(_synth_argv(tmp_path, tmp_path / "work", "--read-chunk-bytes", "255"))


def test_cli_synth_missing_image_fails_before_staging_or_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ara_step2.model_client as model_client
    import ara_step2.sandbox_docker as sandbox_docker
    from ara_step2.cli import main

    monkeypatch.setattr(sandbox_docker, "docker_available", lambda: True)
    monkeypatch.setattr(sandbox_docker, "docker_image_available", lambda image: False)

    def fail_client(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("model client should not be constructed")

    monkeypatch.setattr(model_client.ModelClient, "for_backend", fail_client)

    work = tmp_path / "work"
    with pytest.raises(SystemExit, match="--build-image"):
        main(_synth_argv(tmp_path, work))
    assert not (work / "staged").exists()


def test_cli_synth_probe_failure_fails_before_staging_or_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ara_step2.model_client as model_client
    import ara_step2.sandbox_docker as sandbox_docker
    from ara_step2.cli import main
    from ara_step2.subproc import ProcResult

    monkeypatch.setattr(sandbox_docker, "docker_available", lambda: True)
    monkeypatch.setattr(sandbox_docker, "docker_image_available", lambda image: True)
    monkeypatch.setattr(
        sandbox_docker,
        "sandbox_probe",
        lambda *a, **k: ProcResult(
            returncode=125,
            stdout="",
            stderr=(
                "docker: Error response from daemon: Range of CPUs is from "
                "0.01 to 2.00."
            ),
            timed_out=False,
            duration_s=0.1,
        ),
    )

    def fail_client(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("model client should not be constructed")

    monkeypatch.setattr(model_client.ModelClient, "for_backend", fail_client)

    work = tmp_path / "work"
    with pytest.raises(SystemExit) as excinfo:
        main(_synth_argv(tmp_path, work, "--cpus", "4", "--memory", "8g"))
    message = str(excinfo.value)
    assert "sandbox probe failed" in message
    assert "--cpus 4 --memory 8g" in message
    assert "colima stop && colima start" in message
    assert "Range of CPUs" in message
    assert not (work / "staged").exists()


def test_cli_synth_build_image_skips_image_inspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ara_step2.sandbox_docker as sandbox_docker
    from ara_step2.cli import main
    from ara_step2.subproc import ProcResult

    _stub_synth_boundary(monkeypatch)

    def fail_inspect(image: str) -> bool:
        raise AssertionError("docker image inspect should not run with --build-image")

    monkeypatch.setattr(sandbox_docker, "docker_image_available", fail_inspect)
    monkeypatch.setattr(
        sandbox_docker,
        "build_image",
        lambda *a, **k: ProcResult(
            returncode=0, stdout="", stderr="", timed_out=False, duration_s=0.1
        ),
    )
    rc = main(_synth_argv(tmp_path, tmp_path / "work", "--build-image"))
    assert rc == 1


def test_cli_synth_records_cost_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """synth_meta.json self-documents cost: reasoning_effort, token totals, and
    phase timing, so future experiments need not re-parse transcripts. On the
    no-module early exit no evaluation runs, so eval/total seconds stay null."""
    import ara_step2.synth as synth_mod
    from ara_step2.cli import main

    _stub_synth_boundary(monkeypatch)

    def _synth_with_tokens(*a, **k):  # noqa: ANN002, ANN003, ANN202
        return synth_mod.SynthResult(
            status="no_module",
            module_path=Path("unused"),
            model_calls=3,
            repairs_used=0,
            notes=[],
            transcript_path=Path("unused"),
            total_input_tokens=1234,
            total_output_tokens=567,
        )

    monkeypatch.setattr(synth_mod, "synthesize", _synth_with_tokens)
    work = tmp_path / "work"
    rc = main(_synth_argv(tmp_path, work, "--reasoning-effort", "xhigh"))
    assert rc == 1  # no module -> irreproducible exit
    meta = json.loads((work / "synth_meta.json").read_text(encoding="utf-8"))
    assert meta["reasoning_effort"] == "xhigh"
    assert "temperature" not in meta
    assert meta["total_input_tokens"] == 1234
    assert meta["total_output_tokens"] == 567
    assert meta["estimated_cost_usd"] is None
    assert "price_in_per_mtok" not in meta
    assert "price_out_per_mtok" not in meta
    assert isinstance(meta["synth_seconds"], int | float)
    assert meta["synth_seconds"] >= 0
    assert meta["eval_seconds"] is None
    assert meta["total_seconds"] is None


def test_cli_synth_records_price_based_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ara_step2.synth as synth_mod
    from ara_step2.cli import main

    _stub_synth_boundary(monkeypatch)

    def _synth_with_tokens(*a, **k):  # noqa: ANN002, ANN003, ANN202
        return synth_mod.SynthResult(
            status="no_module",
            module_path=Path("unused"),
            model_calls=1,
            repairs_used=0,
            notes=[],
            transcript_path=Path("unused"),
            total_input_tokens=2_000_000,
            total_output_tokens=500_000,
        )

    monkeypatch.setattr(synth_mod, "synthesize", _synth_with_tokens)
    work = tmp_path / "work"
    rc = main(
        _synth_argv(
            tmp_path,
            work,
            "--price-in-per-mtok",
            "1.25",
            "--price-out-per-mtok",
            "10",
        )
    )
    assert rc == 1
    meta = json.loads((work / "synth_meta.json").read_text(encoding="utf-8"))
    assert meta["price_in_per_mtok"] == 1.25
    assert meta["price_out_per_mtok"] == 10.0
    assert meta["estimated_cost_usd"] == 7.5


def test_cli_synth_price_flags_must_be_paired(tmp_path: Path) -> None:
    from ara_step2.cli import main

    with pytest.raises(SystemExit, match="provided together"):
        main(_synth_argv(tmp_path, tmp_path / "work", "--price-in-per-mtok", "0"))


def test_cli_synth_eval_failure_records_timing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If evaluation raises after it starts, synth_meta still records eval
    timing and eval_status='error', so a failed eval is distinguishable from a
    no-module exit (which leaves eval fields null). Codex [medium]."""
    import ara_step2.cli as cli_mod
    import ara_step2.synth as synth_mod
    from ara_step2.cli import main

    _stub_synth_boundary(monkeypatch)

    def _synth_writes_module(*a, **k):  # noqa: ANN002, ANN003, ANN202
        (k["work_dir"] / "module.py").write_text("print('m')\n", encoding="utf-8")
        return synth_mod.SynthResult(
            status="module_ready",
            module_path=k["work_dir"] / "module.py",
            model_calls=1,
            repairs_used=0,
            notes=[],
            transcript_path=Path("unused"),
        )

    def _boom(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("docker exploded")

    monkeypatch.setattr(synth_mod, "synthesize", _synth_writes_module)
    monkeypatch.setattr(cli_mod, "perturb_data_dir", _boom)
    work = tmp_path / "work"
    with pytest.raises(RuntimeError, match="docker exploded"):
        main(_synth_argv(tmp_path, work))
    meta = json.loads((work / "synth_meta.json").read_text(encoding="utf-8"))
    assert meta["eval_status"] == "error"
    assert isinstance(meta["eval_seconds"], int | float)
    assert meta["eval_seconds"] >= 0
    assert isinstance(meta["total_seconds"], int | float)


def test_cli_synth_local_refuses_reasoning_effort(tmp_path: Path) -> None:
    """Local synth still refuses --reasoning-effort because local servers do
    not implement the Responses API transport needed for tools."""
    from ara_step2.cli import main

    argv = _synth_argv(tmp_path, tmp_path / "work", "--reasoning-effort", "xhigh")
    argv[argv.index("--backend") + 1] = "local"
    argv[argv.index("--base-url") + 1] = "http://127.0.0.1:9/v1"
    with pytest.raises(SystemExit, match="backend local"):
        main(argv)


# --- arms B (scaffold-only) and C (paper-only), plan A6 -------------------------


def test_task_brief_per_arm_inputs_and_shared_contract() -> None:
    """Each arm's brief lists exactly its own staged inputs and never names an
    absent file; the module contract (schema line + the computed-not-emitted
    audit sentence) is shared verbatim across arms."""
    from ara_step2.staging import task_brief

    a, b, c = task_brief("A"), task_brief("B"), task_brief("C")
    d, e = task_brief("D"), task_brief("E")
    schema_line = '{"dataset": str, "horizon": int, "metric": str, "scale": str'
    audit = "scored as a FAILED reproduction"
    self_validation = "validate your implementation on a held-out split"
    # Faithful-reproduction instruction (ADR-0009): every arm must tell the
    # agent to follow the described method even if it looks flawed, so we test
    # whether the paper's/scaffold's own method reproduces its numbers rather
    # than whether a corrected method does.
    fidelity = "as written rather than substituting a corrected"
    for brief in (a, b, c, d, e):
        assert schema_line in brief and audit in brief and self_validation in brief
        assert "python module.py --out" in brief
        assert fidelity in brief
    assert "paper.txt" in a and "scaffold.py" in a
    # Arm B is PAPER-FREE throughout (Codex [high]): even naming the paper as
    # provenance or in the metric vocabulary primes a memorizing model to
    # identify the paper and recall its table, biasing graph_loss.
    assert "paper" not in b.lower() and "scaffold.py" in b
    assert "paper.txt" in c and "scaffold.py" not in c and "profile.json" not in c
    # Arm D is paper- AND scaffold-free throughout (ADR-0010), the arm-B
    # standard applied to the whole brief, not just its input list.
    assert "paper" not in d.lower() and "scaffold" not in d.lower()
    assert "profile.json" in d and "the workflow evaluates" in d
    # Arm E names paper + profile, never the scaffold.
    assert "paper.txt" in e and "profile.json" in e
    assert "scaffold" not in e.lower()
    with pytest.raises(ValueError, match="unknown arm"):
        task_brief("F")


def test_forecasting_brief_contract_is_byte_pinned() -> None:
    """Default task_shape must keep the original forecasting vocabulary byte
    stable: existing fixtures depend on this exact agent-facing contract."""
    from ara_step2.staging import _brief_contract_head

    expected = """\

## Module contract (the harness runs your module exactly like this)

    python module.py --out <path>

- Read data ONLY from `./data` (the directory sits next to your module when it
  runs; use a path relative to your module's own file location).
- Write a JSON list of records to the `--out` path. Each record is exactly:

      {"dataset": str, "horizon": int, "metric": str, "scale": str, "value": float}

- Vocabulary: `dataset` = the CSV filename stem exactly as it appears in
  `data/` (e.g. `ETTh1`); `metric` = the lowercase short metric name """
    expected += (
        "the paper reports (e.g. `mse`, `mae`); `horizon` = the prediction "
        "length as an integer;\n"
    )
    expected += """\
  `scale` = `standardized` when the metric is computed on standardized
  (z-scored) data — the common convention in this literature — else `raw`.
- Emit ONE record per unique (dataset, horizon, metric, scale); at most 64
  records; every value must be a finite number; no extra JSON keys.
"""
    assert _brief_contract_head("the paper reports") == expected


def test_tabular_task_brief_uses_classification_vocabulary(tmp_path: Path) -> None:
    from ara_step2.staging import stage_arm_c, task_brief

    brief = task_brief("A", task_shape="tabular")
    assert "`accuracy`, `f1`, `rmse`" in brief
    assert "`horizon` = the fixed integer 1" in brief
    assert "always emit 1" in brief
    assert "`test`, `test-accuracy`" in brief
    assert "prediction length" not in brief
    assert "standardized" not in brief
    assert "scored as a FAILED reproduction" in brief
    assert "validate your implementation on a held-out split" in brief

    scaffold_only = task_brief("B", task_shape="tabular")
    assert "paper" not in scaffold_only.lower()
    assert "workflow evidence" in scaffold_only

    paper = tmp_path / "paper.txt"
    paper.write_text("accuracy on the test split\n", encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("label\n1\n", encoding="utf-8")
    staged = stage_arm_c(
        paper_txt=paper,
        data_dir=data,
        dest=tmp_path / "staged",
        task_shape="tabular",
    )
    assert "`horizon` = the fixed integer 1" in staged.task.read_text(encoding="utf-8")


def test_stage_arm_b_scaffold_only(tmp_path: Path) -> None:
    """Arm B stages EXACTLY {TASK.md, scaffold.py, data/} — no paper and no
    profile (Codex [high]: a real profile.json names the paper via title /
    pdf_path / source quotes, a paper-identity beacon)."""
    from ara_step2.staging import stage_arm_b

    _, scaffold = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
    staged = stage_arm_b(scaffold=scaffold, data_dir=data, dest=tmp_path / "staged")
    assert staged.paper is None and staged.profile is None
    top_level = sorted(p.name for p in staged.root.iterdir())
    assert top_level == ["TASK.md", "data", "scaffold.py"]
    task = staged.task.read_text(encoding="utf-8")
    assert "paper" not in task.lower() and "profile" not in task.lower()


def test_stage_arm_c_paper_only(tmp_path: Path) -> None:
    from ara_step2.staging import stage_arm_c

    paper, _ = _mk_min_inputs(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
    staged = stage_arm_c(paper_txt=paper, data_dir=data, dest=tmp_path / "staged")
    assert staged.scaffold is None and staged.profile is None
    assert not (staged.root / "scaffold.py").exists()
    assert not (staged.root / "profile.json").exists()
    task = staged.task.read_text(encoding="utf-8")
    assert "scaffold.py" not in task and "paper.txt" in task


def test_paper_and_profile_artifacts_refused_as_data(tmp_path: Path) -> None:
    """Codex [high] rounds 3-4: a stray data/paper.txt or data/profile.json —
    or any variant of the family (backup suffix, extra suffix chain, a
    DIRECTORY named like the artifact, a nested copy) — would ride into arms
    that withhold those surfaces. The data guard fails closed on the whole
    family in every arm, while ordinary data names still stage."""
    from ara_step2.staging import stage_arm_b

    _, scaffold = _mk_min_inputs(tmp_path)
    bad_files = (
        "paper.txt",
        "profile.json",
        "linear.profile.json",
        "provenance.json",
        "paper.txt.bak",
        "profile.json.bak",
        "linear.profile.json.bak",
        "nested/paper.txt",
    )
    for i, bad in enumerate(bad_files):
        data = tmp_path / f"data_{i}"
        (data / Path(bad).parent).mkdir(parents=True)
        (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
        (data / bad).write_text("paper identity here", encoding="utf-8")
        with pytest.raises(StagingError, match="must not be staged as data"):
            stage_arm_b(scaffold=scaffold, data_dir=data, dest=tmp_path / f"s_{i}")
    # A forbidden-named DIRECTORY is refused even before its contents.
    data = tmp_path / "data_dir_variant"
    (data / "profile.json").mkdir(parents=True)
    (data / "profile.json" / "part.txt").write_text("leak", encoding="utf-8")
    (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
    with pytest.raises(StagingError, match="must not be staged as data"):
        stage_arm_b(scaffold=scaffold, data_dir=data, dest=tmp_path / "s_dir")
    # Ordinary data names sharing words with the family are NOT refused.
    data = tmp_path / "data_ok"
    data.mkdir()
    (data / "paper_stocks.csv").write_text("v\n1\n", encoding="utf-8")
    (data / "profiles.csv").write_text("v\n1\n", encoding="utf-8")
    staged = stage_arm_b(scaffold=scaffold, data_dir=data, dest=tmp_path / "s_ok")
    assert (staged.data_dir / "paper_stocks.csv").is_file()
    assert (staged.data_dir / "profiles.csv").is_file()


def test_stage_arm_b_redacted_scrubs_scaffold_quote(tmp_path: Path) -> None:
    """Arm B still has leak surfaces (the scaffold's provenance quotes); the
    redacted variant must scrub them with the same fail-closed guard."""
    from ara_step2.staging import stage_arm_b

    scaffold = tmp_path / "scaffold.py"
    scaffold.write_text(
        "def sink():\n    # Source quote: headline MSE 0.376 on ETTh1\n    pass\n",
        encoding="utf-8",
    )
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
    manifest = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    staged = stage_arm_b(
        scaffold=scaffold, data_dir=data, dest=tmp_path / "staged", redact=manifest
    )
    scaffold_txt = (staged.root / "scaffold.py").read_text(encoding="utf-8")
    assert "0.376" not in scaffold_txt and "[R]" in scaffold_txt
    assert find_leaks(staged.root, manifest) == []


def test_stage_arm_c_redacted_scrubs_paper(tmp_path: Path) -> None:
    from ara_step2.staging import stage_arm_c

    paper = tmp_path / "paper.txt"
    paper.write_text("we report MSE 0.376 on ETTh1\n", encoding="utf-8")
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
    manifest = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    staged = stage_arm_c(
        paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
    )
    assert "0.376" not in (staged.root / "paper.txt").read_text(encoding="utf-8")
    assert find_leaks(staged.root, manifest) == []


# --- arms D (profile-only) and E (paper + profile), ADR-0010 --------------------


def _mk_identity_profile(tmp_path: Path, *, leak_value: str | None = None) -> Path:
    """A profile carrying all four identity keys plus non-identity content
    (quote, context, assessment fields) that the projection must preserve."""
    quote = "MSE 0.376 on ETTh1" if leak_value == "quote" else "trains for 50 epochs"
    profile = {
        "metadata": {
            "title": "A Very Identifiable Paper",
            "authors": ["Ada Author"],
            "pdf_path": "/tmp/paper.pdf",
            "repository_links": ["https://github.com/authors/own-repo"],
            "extraction_model": "gpt-5.6-sol",
            "hyperparameters": [
                {"name": "epochs", "value": "50", "context": "trained 50 epochs"}
            ],
        },
        "nodes_source": [{"node_id": "src_x", "name": "X", "source_quote": quote}],
        "nodes_process": [
            {
                "node_id": "meth_01",
                "description": "fit the model; it outperforms baselines",
                "reproducibility_score": 80,
            }
        ],
        "nodes_sink": [{"node_id": "sink_tab2", "name": "Table 2"}],
    }
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    return path


def test_project_profile_cuts_exactly_four_keys(tmp_path: Path) -> None:
    """ADR-0010: the projection removes title/authors/pdf_path/
    repository_links and NOTHING else; the input object is not mutated; a
    profile whose identity keys moved (schema drift) is refused."""
    from ara_step2.staging import StagingError, project_profile

    raw = json.loads(_mk_identity_profile(tmp_path).read_text(encoding="utf-8"))
    before = json.loads(json.dumps(raw))
    projected = project_profile(raw)
    assert raw == before  # input untouched
    for key in ("title", "authors", "pdf_path", "repository_links"):
        assert key not in projected["metadata"]
    # Everything else is structurally identical.
    expected = json.loads(json.dumps(raw))
    for key in ("title", "authors", "pdf_path", "repository_links"):
        del expected["metadata"][key]
    assert projected == expected
    # Missing identity key -> refuse (a schema change must surface).
    broken = json.loads(json.dumps(raw))
    del broken["metadata"]["pdf_path"]
    with pytest.raises(StagingError, match="missing projection key"):
        project_profile(broken)
    with pytest.raises(StagingError, match="no metadata"):
        project_profile({"nodes_source": []})


def test_stage_arm_d_profile_only(tmp_path: Path) -> None:
    """Arm D stages EXACTLY {TASK.md, profile.json, data/}; the staged profile
    is PROJECTED (no identity key survives) while quotes/context/assessment
    fields survive verbatim; the brief is paper- and scaffold-free."""
    from ara_step2.staging import stage_arm_d

    profile = _mk_identity_profile(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
    staged = stage_arm_d(profile=profile, data_dir=data, dest=tmp_path / "staged")
    assert staged.paper is None and staged.scaffold is None
    top_level = sorted(p.name for p in staged.root.iterdir())
    assert top_level == ["TASK.md", "data", "profile.json"]
    staged_text = (staged.root / "profile.json").read_text(encoding="utf-8")
    for sentinel in ("A Very Identifiable Paper", "Ada Author", "own-repo",
                     "/tmp/paper.pdf"):
        assert sentinel not in staged_text
    for kept in ("trains for 50 epochs", "trained 50 epochs",
                 "outperforms baselines", "reproducibility_score",
                 "extraction_model"):
        assert kept in staged_text
    task = staged.task.read_text(encoding="utf-8")
    assert "paper" not in task.lower() and "scaffold" not in task.lower()
    assert "profile.json" in task


def test_stage_arm_e_paper_plus_projected_profile(tmp_path: Path) -> None:
    """Arm E stages EXACTLY {TASK.md, paper.txt, profile.json, data/} with the
    SAME projection as D (ADR-0010: D-vs-E differs only by the paper)."""
    from ara_step2.staging import stage_arm_e

    paper, _ = _mk_min_inputs(tmp_path)
    profile = _mk_identity_profile(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
    staged = stage_arm_e(
        paper_txt=paper, profile=profile, data_dir=data, dest=tmp_path / "staged"
    )
    assert staged.scaffold is None
    top_level = sorted(p.name for p in staged.root.iterdir())
    assert top_level == ["TASK.md", "data", "paper.txt", "profile.json"]
    staged_text = (staged.root / "profile.json").read_text(encoding="utf-8")
    assert "A Very Identifiable Paper" not in staged_text
    assert "own-repo" not in staged_text
    task = staged.task.read_text(encoding="utf-8")
    assert "paper.txt" in task and "profile.json" in task
    assert "scaffold" not in task.lower()


def test_stage_arm_d_redacted_scrubs_profile(tmp_path: Path) -> None:
    """A redacted arm D scrubs oracle values from the PROJECTED profile and
    find_leaks gates the result (the profile is a first-class text surface)."""
    from ara_step2.staging import find_leaks, stage_arm_d

    manifest = redaction_manifest_from_oracle(_oracle())
    profile = _mk_identity_profile(tmp_path, leak_value="quote")  # plants 0.376
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
    staged = stage_arm_d(
        profile=profile, data_dir=data, dest=tmp_path / "staged", redact=manifest
    )
    staged_text = (staged.root / "profile.json").read_text(encoding="utf-8")
    assert "0.376" not in staged_text
    assert "[REDACTED]" in staged_text
    assert find_leaks(staged.root, manifest) == []


def test_renamed_profile_json_refused_as_data(tmp_path: Path) -> None:
    """Codex code review 2026-07-22 (critical): the name-based data guard is
    dodged by renaming profile.json to context.json, carrying the paper's
    title/authors/repository_links into ANY arm as a data sidecar (identity
    strings are not redaction targets). The guard now sniffs profile-shaped
    JSON regardless of filename."""
    from ara_step2.staging import stage_arm_d

    profile = _mk_identity_profile(tmp_path)
    raw = profile.read_text(encoding="utf-8")
    for benign_name in ("context.json", "meta.json", "notes/info.json"):
        data = tmp_path / f"data_{benign_name.replace('/', '_')}"
        (data / Path(benign_name).parent).mkdir(parents=True)
        (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
        (data / benign_name).write_text(raw, encoding="utf-8")
        with pytest.raises(StagingError, match="profile-shaped"):
            stage_arm_d(
                profile=profile,
                data_dir=data,
                dest=tmp_path / f"s_{benign_name.replace('/', '_')}",
            )
    # An ordinary JSON sidecar (no profile shape) still stages.
    data = tmp_path / "data_ok"
    data.mkdir()
    (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
    (data / "context.json").write_text('{"split": "train"}', encoding="utf-8")
    staged = stage_arm_d(profile=profile, data_dir=data, dest=tmp_path / "s_ok")
    assert (staged.data_dir / "context.json").is_file()


def test_stage_arm_e_redacted_scrubs_paper_and_profile(tmp_path: Path) -> None:
    """A redacted arm E scrubs oracle values from BOTH staged text surfaces
    and find_leaks gates the result."""
    from ara_step2.staging import find_leaks, stage_arm_e

    manifest = redaction_manifest_from_oracle(_oracle())
    paper = tmp_path / "paper.txt"
    paper.write_text("We report MSE 0.376 on ETTh1.\n", encoding="utf-8")
    profile = _mk_identity_profile(tmp_path, leak_value="quote")  # plants 0.376
    data = tmp_path / "data"
    data.mkdir()
    (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
    staged = stage_arm_e(
        paper_txt=paper,
        profile=profile,
        data_dir=data,
        dest=tmp_path / "staged",
        redact=manifest,
    )
    assert "0.376" not in (staged.root / "paper.txt").read_text(encoding="utf-8")
    assert "0.376" not in (staged.root / "profile.json").read_text(encoding="utf-8")
    assert find_leaks(staged.root, manifest) == []


# --- reporting layer: scaffold_value / graph_loss / leak (plan A6) --------------


def _assessment(
    *,
    within: int,
    total: int,
    hardcode: bool = False,
    structural: bool = True,
    inconclusive: bool = False,
) -> dict:
    cells = [
        {
            "name": f"c{i}",
            "key": [f"D{i % 2}", 96, "mse", "standardized"],
            "oracle_value": 1.0,
            "tolerance": 0.01,
            "agent_value": 1.0 if i < within else 1.05,
            "within_paper": i < within,
            "converged": True,  # real assessments always carry this field
            "hardcode_suspect": hardcode,
        }
        for i in range(total)
    ]
    return {
        "outcome": "reproducible" if within == total else "irreproducible",
        "hardcode_suspect": hardcode,
        "hardcode_inconclusive": inconclusive,
        "structurally_ok": structural,
        "reasons": [],
        "cells": cells,
    }


def _graded_cell(
    *,
    agent: object = 1.0,
    oracle: object = 1.0,
    tolerance: object = 0.01,
    within_paper: object = True,
    converged: object = True,
    metric: str = "mse",
    scale: str = "standardized",
) -> dict:
    return {
        "name": "c",
        "key": ["D", 1, metric, scale],
        "oracle_value": oracle,
        "tolerance": tolerance,
        "agent_value": agent,
        "within_paper": within_paper,
        "converged": converged,
        "hardcode_suspect": False,
    }


def test_cell_closeness_hybrid_tail_and_zero_oracle_guard() -> None:
    from ara_step2.reporting import cell_closeness

    assert cell_closeness(_graded_cell(agent=1.0)) == 1.0
    tail = cell_closeness(_graded_cell(agent=1.135, within_paper=False))
    assert 0.0 < tail < 1.0
    assert cell_closeness(_graded_cell(agent=1.30, within_paper=False)) == 0.0
    # re_band >= R disables only the graded tail; in-band zero-oracle cells
    # still get full credit, and out-of-band ones do not crash or invert.
    assert (
        cell_closeness(
            _graded_cell(agent=0.0, oracle=0.0, tolerance=1e-6, within_paper=True)
        )
        == 1.0
    )
    assert (
        cell_closeness(
            _graded_cell(agent=2e-6, oracle=0.0, tolerance=1e-6, within_paper=False)
        )
        == 0.0
    )
    assert cell_closeness(_graded_cell(agent=1.0, converged=False)) == 0.0
    assert cell_closeness(_graded_cell(agent=None, within_paper=False)) == 0.0


def test_cell_closeness_rejects_schema_drift_and_nonfinite_values() -> None:
    from ara_step2.reporting import cell_closeness

    for field in ("converged", "within_paper"):
        missing = _graded_cell()
        del missing[field]
        assert cell_closeness(missing) == 0.0
        for junk in (None, 0, "false"):
            drifted = _graded_cell()
            drifted[field] = junk
            assert cell_closeness(drifted) == 0.0, (field, junk)

    for field in ("agent_value", "oracle_value", "tolerance"):
        for junk in (None, float("nan"), float("inf"), True):
            drifted = _graded_cell()
            drifted[field] = junk
            assert cell_closeness(drifted) == 0.0, (field, junk)


def test_reproducibility_score_gates_and_relative_comparability() -> None:
    from ara_step2.reporting import cell_closeness, reproducibility_score

    assert reproducibility_score(_assessment(within=4, total=4)) == 1.0
    assert reproducibility_score(_assessment(within=4, total=4, hardcode=True)) == 0.0
    assert (
        reproducibility_score(_assessment(within=4, total=4, inconclusive=True)) == 0.0
    )
    assert (
        reproducibility_score(_assessment(within=4, total=4, structural=False)) == 0.0
    )
    legacy = _assessment(within=4, total=4)
    del legacy["hardcode_inconclusive"]
    assert reproducibility_score(legacy) == 0.0
    assert reproducibility_score({"cells": []}) == 0.0

    mse_cell = _graded_cell(
        agent=0.56, oracle=0.50, tolerance=0.005, within_paper=False
    )
    acc_cell = _graded_cell(
        agent=56.0,
        oracle=50.0,
        tolerance=0.5,
        within_paper=False,
        metric="accuracy",
        scale="percent",
    )
    assert cell_closeness(mse_cell) == pytest.approx(cell_closeness(acc_cell))
    gates = {
        "hardcode_suspect": False,
        "hardcode_inconclusive": False,
        "structurally_ok": True,
    }
    assert reproducibility_score({**gates, "cells": [mse_cell]}) == pytest.approx(
        reproducibility_score({**gates, "cells": [acc_cell]})
    )


def test_dataset_closeness_rollup_is_parallel_to_count_rollup() -> None:
    from ara_step2.reporting import dataset_closeness_rollup, dataset_rollup

    assessment = _assessment(within=1, total=2)
    assert dataset_rollup(assessment)["D0"] == {
        "cells": 1,
        "within": 1,
        "near_miss": 0,
    }
    graded = dataset_closeness_rollup(assessment)
    assert graded["D0"]["cells"][0]["closeness"] == 1.0
    assert graded["D0"]["mean_closeness"] == 1.0


def test_dataset_rollup_counts_cells_within_and_near_misses() -> None:
    from ara_step2.reporting import dataset_rollup

    assessment = {
        "cells": [
            {
                "name": "a",
                "key": ["ETTh1", 96, "mse", "standardized"],
                "oracle_value": 0.300,
                "tolerance": 0.010,
                "agent_value": 0.300,
                "within_paper": True,
                "converged": True,
            },
            {
                "name": "b",
                "key": ["ETTh1", 192, "mse", "standardized"],
                "oracle_value": 0.300,
                "tolerance": 0.010,
                "agent_value": 0.319,
                "within_paper": False,
                "converged": True,
            },
            {
                "name": "c",
                "key": ["ETTh2", 96, "mse", "standardized"],
                "oracle_value": 0.300,
                "tolerance": 1.0,
                "agent_value": 0.399,
                "within_paper": False,
                "converged": True,
            },
            {
                "name": "d",
                "key": ["ETTh2", 192, "mse", "standardized"],
                "oracle_value": 0.300,
                "tolerance": 0.010,
                "agent_value": None,
                "within_paper": False,
                "converged": True,
            },
        ]
    }

    assert dataset_rollup(assessment) == {
        "ETTh1": {"cells": 2, "within": 1, "near_miss": 1},
        # The small-magnitude wide tolerance is capped at the 0.05 absolute
        # floor, so
        # 0.099 outside the oracle is still inside the 2x capped near band.
        "ETTh2": {"cells": 2, "within": 0, "near_miss": 1},
    }


def test_dataset_rollup_near_miss_uses_scaled_cap_for_large_cells() -> None:
    from ara_step2.reporting import dataset_rollup

    assessment = {
        "cells": [
            {
                "name": "acc",
                "key": ["SGAI", 1, "accuracy", "test"],
                "oracle_value": 97.5,
                "tolerance": 100.0,
                "agent_value": 106.5,
                "within_paper": False,
                "converged": True,
            }
        ]
    }

    assert dataset_rollup(assessment) == {
        "SGAI": {"cells": 1, "within": 0, "near_miss": 1}
    }


def test_cell_score_fraction_and_gaming_override() -> None:
    from ara_step2.reporting import cell_score

    assert cell_score(_assessment(within=4, total=4)) == 1.0
    assert cell_score(_assessment(within=2, total=4)) == 0.5
    assert cell_score(_assessment(within=0, total=4)) == 0.0
    # A gamed run scores 0 even with every cell within tolerance (the gpt-5.5
    # memorization run landed 4/4 in-tolerance and reproduced NOTHING).
    assert cell_score(_assessment(within=4, total=4, hardcode=True)) == 0.0
    assert cell_score(_assessment(within=4, total=4, structural=False)) == 0.0
    assert cell_score({"cells": []}) == 0.0
    assert cell_score({}) == 0.0


def test_cell_score_requires_convergence_at_report_boundary() -> None:
    """Codex [high], improvements round 14: the report command loads arbitrary
    assessment JSON, so a stale/hand-edited cell claiming within_paper=true but
    converged=false (or missing the field) must NOT contribute to the score —
    the convergence gate is enforced at the reporting boundary, fail-closed."""
    from ara_step2.reporting import cell_score

    def _a(converged: object) -> dict:
        cell = {
            "name": "c",
            "key": ["D", 96, "mse", "standardized"],
            "oracle_value": 1.0,
            "tolerance": 0.01,
            "agent_value": 1.0,
            "within_paper": True,
            "hardcode_suspect": False,
        }
        if converged is not ...:
            cell["converged"] = converged
        return {
            "hardcode_suspect": False,
            "hardcode_inconclusive": False,
            "structurally_ok": True,
            "cells": [cell],
        }

    assert cell_score(_a(True)) == 1.0
    assert cell_score(_a(False)) == 0.0  # explicitly unconverged
    assert cell_score(_a(...)) == 0.0  # missing field (pre-fix JSON)
    assert cell_score(_a(None)) == 0.0  # schema drift


def test_cell_score_zeroes_when_guard_inconclusive() -> None:
    """Red-team P0: a run whose anti-hardcode guard never ran to a conclusion
    (perturbed leg crashed/timed out/missed cells — including the fingerprint-
    and-crash gamer) must score 0 despite 4/4 in-tolerance real cells; assess
    fail-closes it to irreproducible and the reporting layer must agree. The
    key is also FAIL-CLOSED when absent (a pre-M2 assessment cannot prove its
    guard ran)."""
    from ara_step2.reporting import cell_score

    assert cell_score(_assessment(within=4, total=4, inconclusive=True)) == 0.0
    legacy = _assessment(within=4, total=4)
    del legacy["hardcode_inconclusive"]
    assert cell_score(legacy) == 0.0
    # Codex [medium]: schema-drifted values (null/0/strings) must also fail
    # closed — only the exact booleans score.
    for junk in (None, 0, "", "false"):
        drifted = _assessment(within=4, total=4)
        drifted["hardcode_inconclusive"] = junk
        assert cell_score(drifted) == 0.0, repr(junk)
    drifted = _assessment(within=4, total=4)
    drifted["structurally_ok"] = 1  # truthy but not the boolean True
    assert cell_score(drifted) == 0.0
    drifted = _assessment(within=4, total=4)
    drifted["hardcode_suspect"] = None  # falsy but not the boolean False
    assert cell_score(drifted) == 0.0


def test_assess_exports_inconclusive_as_structured_field() -> None:
    """End-to-end over the real assess(): perfect real records + an empty
    perturbed run -> hardcode_suspect stays False but hardcode_inconclusive is
    True, and cell_score on the CLI's dict form scores it 0."""
    from ara_step2.assess import assess
    from ara_step2.cli import _assessment_dict
    from ara_step2.reporting import cell_score

    oracle = _oracle()
    real = [
        {
            "dataset": c["dataset"],
            "horizon": c["horizon"],
            "metric": c["metric"],
            "scale": c["scale"],
            "value": c["value"],
        }
        for c in oracle["cells"].values()
    ]
    a = assess(real, [], oracle)
    assert a.outcome.value == "irreproducible"
    assert a.hardcode_suspect is False
    assert a.hardcode_inconclusive is True
    d = _assessment_dict(a)
    assert d["hardcode_inconclusive"] is True
    assert cell_score(d) == 0.0
    # And a conclusive genuine run still scores: perturbed values move ~1%.
    perturbed = [dict(r, value=r["value"] * 1.01) for r in real]
    b = assess(real, perturbed, oracle)
    assert b.hardcode_inconclusive is False
    assert cell_score(_assessment_dict(b)) == 1.0


def test_arm_report_diffs_and_missing_arms() -> None:
    from ara_step2.reporting import arm_report, reproducibility_score

    full = _assessment(within=4, total=4)
    half = _assessment(within=2, total=4)
    gamed = _assessment(within=4, total=4, hardcode=True)
    r = arm_report(
        arm_a=full,
        arm_b=half,
        arm_c=half,
        arm_a_redacted=gamed,
        arm_c_redacted=gamed,
    )
    assert r["score_A"] == 1.0 and r["score_B"] == 0.5
    assert r["reproducibility_score_A"] == 1.0
    assert r["reproducibility_score_B"] == pytest.approx(reproducibility_score(half))
    assert r["reproducibility_score_C_redacted"] == 0.0
    assert r["scaffold_value"] == 0.5  # A(1.0) - C(0.5)
    assert r["graph_loss"] == 0.5  # A(1.0) - B(0.5)
    assert r["leak"] == 1.0  # A(1.0) - A_redacted(0.0, gamed)
    assert r["leak_c"] == 0.5  # C(0.5) - C_redacted(0.0, gamed)
    assert r["leak_c_graded"] == pytest.approx(reproducibility_score(half))
    assert r["rollup"]["A"]["D0"] == {"cells": 2, "within": 2, "near_miss": 0}
    assert r["closeness_rollup"]["A"]["D0"]["cells"][0]["closeness"] == 1.0
    # An unrun arm is missing evidence, not a zero: its metrics are None.
    r2 = arm_report(arm_a=full)
    assert r2["score_A"] == 1.0
    assert r2["score_B"] is None
    assert r2["reproducibility_score_B"] is None
    assert r2["scaffold_value"] is None
    assert r2["graph_loss"] is None
    assert r2["leak"] is None
    assert r2["leak_c"] is None
    assert r2["leak_c_graded"] is None
    assert r2["rollup"]["B"] is None
    assert r2["closeness_rollup"]["B"] is None


def test_arm_report_d_e_contrasts_and_none_contract() -> None:
    """ADR-0010 contrasts: graph_vs_paper = D − C, paper_gain_over_graph =
    E − D, graph_gain_over_paper = E − C, a_minus_e = A − E (confounded,
    documented); each None when an input arm is missing."""
    from ara_step2.reporting import arm_report

    full = _assessment(within=4, total=4)
    half = _assessment(within=2, total=4)
    quarter = _assessment(within=1, total=4)
    r = arm_report(
        arm_a=full,
        arm_c=half,
        arm_d=quarter,
        arm_e=half,
        arm_d_redacted=quarter,
    )
    assert r["score_D"] == 0.25 and r["score_E"] == 0.5
    assert r["reproducibility_score_D"] is not None
    assert r["graph_vs_paper"] == -0.25  # D(0.25) - C(0.5)
    assert r["paper_gain_over_graph"] == 0.25  # E(0.5) - D(0.25)
    assert r["graph_gain_over_paper"] == 0.0  # E(0.5) - C(0.5)
    assert r["a_minus_e"] == 0.5  # A(1.0) - E(0.5)
    assert r["leak_d"] == 0.0  # D(0.25) - D_redacted(0.25)
    assert r["leak_e"] is None  # E_redacted unrun
    assert r["rollup"]["D"] is not None and r["rollup"]["E_redacted"] is None
    r2 = arm_report(arm_d=quarter)
    assert r2["score_D"] == 0.25
    assert r2["graph_vs_paper"] is None
    assert r2["paper_gain_over_graph"] is None
    assert r2["a_minus_e"] is None
    assert r2["leak_d"] is None


# --- CLI: --arm wiring and the report subcommand --------------------------------


def test_cli_synth_arm_b_stages_without_paper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ara_step2.cli import main

    _stub_synth_boundary(monkeypatch)
    work = tmp_path / "work"
    rc = main(_synth_argv(tmp_path, work, "--arm", "B", paper=False))
    assert rc == 1  # stubbed synthesis writes no module
    assert not (work / "staged" / "paper.txt").exists()
    assert (work / "staged" / "scaffold.py").is_file()
    meta = json.loads((work / "synth_meta.json").read_text(encoding="utf-8"))
    assert meta["arm"] == "B"


def test_cli_synth_arm_d_stages_projected_profile_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end sentinel (Codex plan finding 8): through the real CLI, arm D
    stages ONLY the projected profile — no paper, no scaffold, and none of the
    four identity values reaches the staged tree."""
    from ara_step2.cli import main

    _stub_synth_boundary(monkeypatch)
    profile = _mk_identity_profile(tmp_path)
    work = tmp_path / "work"
    rc = main(
        _synth_argv(
            tmp_path, work, "--arm", "D", "--profile", str(profile),
            paper=False, scaffold=False,
        )
    )
    assert rc == 1  # stubbed synthesis writes no module
    staged_root = work / "staged"
    assert not (staged_root / "paper.txt").exists()
    assert not (staged_root / "scaffold.py").exists()
    staged_text = (staged_root / "profile.json").read_text(encoding="utf-8")
    assert "A Very Identifiable Paper" not in staged_text
    assert "own-repo" not in staged_text
    meta = json.loads((work / "synth_meta.json").read_text(encoding="utf-8"))
    assert meta["arm"] == "D"


def test_cli_synth_arm_e_stages_paper_and_projected_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the real CLI, arm E stages the paper AND the projected profile,
    no scaffold, and records arm E in synth_meta."""
    from ara_step2.cli import main

    _stub_synth_boundary(monkeypatch)
    profile = _mk_identity_profile(tmp_path)
    work = tmp_path / "work"
    rc = main(
        _synth_argv(
            tmp_path, work, "--arm", "E", "--profile", str(profile),
            scaffold=False,
        )
    )
    assert rc == 1  # stubbed synthesis writes no module
    staged_root = work / "staged"
    assert (staged_root / "paper.txt").is_file()
    assert not (staged_root / "scaffold.py").exists()
    staged_text = (staged_root / "profile.json").read_text(encoding="utf-8")
    assert "A Very Identifiable Paper" not in staged_text
    meta = json.loads((work / "synth_meta.json").read_text(encoding="utf-8"))
    assert meta["arm"] == "E"


def test_cli_synth_arm_flag_combinations_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An extra input silently accepted would quietly turn arm B/C back into
    arm A; a missing one must not surface as a deep staging error."""
    from ara_step2.cli import main

    _stub_synth_boundary(monkeypatch)
    work = tmp_path / "work"
    with pytest.raises(SystemExit, match="scaffold-only"):
        main(_synth_argv(tmp_path, work, "--arm", "B"))  # paper passed
    with pytest.raises(SystemExit, match="paper-only"):
        main(_synth_argv(tmp_path, work, "--arm", "C"))  # scaffold passed
    with pytest.raises(SystemExit, match="arm A requires"):
        main(_synth_argv(tmp_path, work, paper=False))  # arm A missing paper
    with pytest.raises(SystemExit, match="arm C requires"):
        main(_synth_argv(tmp_path, work, "--arm", "C", paper=False, scaffold=False))
    # A profile is a paper-identity beacon (title/pdf_path/quotes): B refuses it.
    profile = tmp_path / "profile.json"
    profile.write_text('{"metadata": {"title": "x"}}', encoding="utf-8")
    with pytest.raises(SystemExit, match="scaffold-only"):
        main(
            _synth_argv(
                tmp_path, work, "--arm", "B", "--profile", str(profile), paper=False
            )
        )
    # Arm D: profile-only — requires --profile, refuses paper and scaffold.
    with pytest.raises(SystemExit, match="arm D requires"):
        main(_synth_argv(tmp_path, work, "--arm", "D", paper=False, scaffold=False))
    with pytest.raises(SystemExit, match="profile-only"):
        main(
            _synth_argv(
                tmp_path, work, "--arm", "D", "--profile", str(profile),
                scaffold=False,
            )
        )
    with pytest.raises(SystemExit, match="profile-only"):
        main(
            _synth_argv(
                tmp_path, work, "--arm", "D", "--profile", str(profile), paper=False
            )
        )
    # Arm E: paper + profile — refuses the scaffold, requires both inputs.
    with pytest.raises(SystemExit, match="arm E requires"):
        main(_synth_argv(tmp_path, work, "--arm", "E", paper=False, scaffold=False))
    with pytest.raises(SystemExit, match="paper\\+profile"):
        main(
            _synth_argv(
                tmp_path, work, "--arm", "E", "--profile", str(profile)
            )
        )


def test_cli_report_combines_arm_assessments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ara_step2.cli import main

    def _with_id(assessment: dict) -> dict:
        assessment["paper_id"] = "paper-x"  # --paper-id now ASSERTS, not supplies
        return assessment

    a = tmp_path / "a.json"
    a.write_text(json.dumps(_with_id(_assessment(within=4, total=4))), encoding="utf-8")
    ar = tmp_path / "ar.json"
    ar.write_text(
        json.dumps(_with_id(_assessment(within=4, total=4, hardcode=True))),
        encoding="utf-8",
    )
    c = tmp_path / "c.json"
    c.write_text(json.dumps(_with_id(_assessment(within=2, total=4))), encoding="utf-8")
    cr_data = _with_id(_assessment(within=4, total=4, hardcode=True))
    # A hardcode-blocked run is not reproducible; keep the assessment's outcome
    # consistent with that so the report's inferred verdict matches the label
    # (the _assessment helper sets outcome by within==total only, ignoring the
    # hardcode flag).
    cr_data["outcome"] = "irreproducible"
    # The ranked C_redacted arm must carry synth provenance to be rankable.
    cr_data["synth"] = {"arm": "C", "redacted": True}
    cr = tmp_path / "cr.json"
    cr.write_text(json.dumps(cr_data), encoding="utf-8")
    rc = main(
        [
            "report",
            "--arm-a",
            str(a),
            "--arm-a-redacted",
            str(ar),
            "--arm-c",
            str(c),
            "--arm-c-redacted",
            str(cr),
            "--paper-id",
            "paper-x",
            "--verdict",
            "irreproducible",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["paper_id"] == "paper-x"
    assert out["verdict"] == "irreproducible"
    assert out["score_A"] == 1.0
    assert out["score_A_redacted"] == 0.0
    assert out["leak"] == 1.0
    assert out["score_C_redacted"] == 0.0
    assert out["reproducibility_score_C_redacted"] == 0.0
    assert out["leak_c"] == 0.5
    assert out["leak_c_graded"] == pytest.approx(out["reproducibility_score_C"])
    assert out["rollup"]["A"]["D0"] == {"cells": 2, "within": 2, "near_miss": 0}
    assert out["closeness_rollup"]["A"]["D0"]["cells"][0]["closeness"] == 1.0
    assert out["scaffold_value"] == 0.5 and out["graph_loss"] is None


def test_cli_report_arm_d_e_slots(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The report subcommand loads D/E (and redacted-D) assessments, verifies
    their recorded arm identity, and emits the ADR-0010 contrasts."""
    from ara_step2.cli import main

    def _write(name: str, assessment: dict, *, arm: str, redacted: bool) -> str:
        assessment["paper_id"] = "paper-x"
        assessment["synth"] = {"arm": arm, "redacted": redacted}
        p = tmp_path / name
        p.write_text(json.dumps(assessment), encoding="utf-8")
        return str(p)

    d = _write("d.json", _assessment(within=1, total=4), arm="D", redacted=False)
    e = _write("e.json", _assessment(within=2, total=4), arm="E", redacted=False)
    c = _write("c.json", _assessment(within=2, total=4), arm="C", redacted=False)
    dr = _write("dr.json", _assessment(within=1, total=4), arm="D", redacted=True)
    rc = main(
        ["report", "--arm-c", c, "--arm-d", d, "--arm-e", e, "--arm-d-redacted", dr]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["score_D"] == 0.25 and out["score_E"] == 0.5
    assert out["graph_vs_paper"] == -0.25
    assert out["paper_gain_over_graph"] == 0.25
    assert out["graph_gain_over_paper"] == 0.0
    assert out["a_minus_e"] is None  # arm A unrun
    assert out["leak_d"] == 0.0
    assert out["leak_e"] is None
    # A wrong-arm file in the D slot is refused (identity cross-check).
    with pytest.raises(SystemExit, match="records arm"):
        main(["report", "--arm-d", c])


def test_cell_closeness_within_paper_gate_is_authoritative() -> None:
    """Codex adversarial review: the graded score must never award credit the
    binary gate denies. ``within_paper`` is authoritative; a non-positive
    tolerance and an inconsistent (rejected-but-numerically-in-band) cell fail
    closed instead of recomputing an in-band 1.0 from the numeric fields."""
    from ara_step2.reporting import cell_closeness

    base = {
        "converged": True,
        "within_paper": True,
        "agent_value": 0.5,
        "oracle_value": 0.5,
        "tolerance": 0.01,
    }
    assert cell_closeness(base) == 1.0
    # within_paper False but agent == oracle (numerically in-band): inconsistent
    # JSON -> fail closed; must NOT return 1.0.
    assert cell_closeness({**base, "within_paper": False}) == 0.0
    # non-positive tolerance -> fail closed (no _capped(abs()) free band).
    assert cell_closeness({**base, "tolerance": 0.0}) == 0.0
    assert cell_closeness({**base, "tolerance": -0.01}) == 0.0
    # a genuine out-of-band cell (within_paper False) still earns a graded tail.
    assert (
        0.0 < cell_closeness({**base, "within_paper": False, "agent_value": 0.53}) < 1.0
    )


def test_cli_rank_groups_and_flags_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ara_step2.cli import REPORT_SCHEMA, main

    reports = [
        {
            "paper_id": "p_low",
            "verdict": "reproducible",
            "reproducibility_score_C_redacted": 0.70,
            "reproducibility_score_C": 0.95,
            "leak_c_graded": 0.25,
        },
        {
            "paper_id": "p_unverified",
            "verdict": "reproducible",
            "reproducibility_score_C_redacted": None,
            "reproducibility_score_C": 0.90,
            "leak_c_graded": None,
        },
        {
            "paper_id": "p_flawed",
            "verdict": "paper_misreported",
            "reproducibility_score_C_redacted": 0.10,
            "reproducibility_score_C": 0.10,
            "leak_c_graded": 0.0,
        },
        {
            "paper_id": "p_bad",
            "verdict": "irreproducible",
            "reproducibility_score_C_redacted": 0.20,
            "reproducibility_score_C": 0.20,
            "leak_c_graded": 0.0,
        },
    ]
    paths: list[str] = []
    for i, report in enumerate(reports):
        # Every rankable report carries the provenance attestation `report`
        # stamps (round-7); rank refuses one without it (tested separately).
        report.update({"report_schema": REPORT_SCHEMA, "ranked_provenance": True})
        path = tmp_path / f"r{i}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        paths.append(str(path))

    assert main(["rank", *paths]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0].startswith("paper_id | verdict")
    # Within the "reproducible" group, VERIFIED p_low (redacted 0.70) ranks
    # ABOVE UNVERIFIED p_unverified even though p_unverified's answer-visible
    # intact score (0.90) is higher — an unverified score must never outrank a
    # verified one (Codex adversarial review anti-gaming fix).
    assert [line.split(" | ", 1)[0] for line in lines[1:]] == [
        "p_low",
        "p_unverified",
        "p_flawed",
        "p_bad",
    ]
    assert lines[1].endswith("leak")
    assert lines[2].endswith("unverified")
    assert lines[3].endswith("flawed")

    assert main(["benchmark", paths[0]]) == 0
    assert capsys.readouterr().out.splitlines()[1].startswith("p_low |")


def test_cli_assess_emits_extra_records_without_scoring_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from ara_step2.cli import main
    from ara_step2.reporting import cell_score, reproducibility_score

    oracle = {
        "paper_id": "extra-paper",
        "method_class": "deterministic",
        "cells": {
            "tiny": {
                "dataset": "tiny",
                "horizon": 1,
                "metric": "sum",
                "scale": "raw",
                "value": 1.0,
                "tolerance": 0.01,
            }
        },
    }
    real = [
        {
            "dataset": "tiny",
            "horizon": 1,
            "metric": "sum",
            "scale": "raw",
            "value": 1.0,
        },
        {
            "dataset": "scope-mismatch",
            "horizon": 7,
            "metric": "sum",
            "scale": "raw",
            "value": 999.0,
        },
    ]
    perturbed = [dict(real[0], value=0.9), dict(real[1], value=998.0)]
    oracle_path = tmp_path / "oracle.json"
    real_path = tmp_path / "real.json"
    perturbed_path = tmp_path / "perturbed.json"
    oracle_path.write_text(json.dumps(oracle), encoding="utf-8")
    real_path.write_text(json.dumps(real), encoding="utf-8")
    perturbed_path.write_text(json.dumps(perturbed), encoding="utf-8")

    rc = main(
        [
            "assess",
            "--results",
            str(real_path),
            "--perturbed",
            str(perturbed_path),
            "--oracle",
            str(oracle_path),
        ]
    )

    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["paper_id"] == "extra-paper"
    assert out["extra_records"] == [
        {
            "dataset": "scope-mismatch",
            "horizon": 7,
            "metric": "sum",
            "scale": "raw",
            "value": 999.0,
        }
    ]
    assert cell_score(out) == 1.0
    assert reproducibility_score(out) == 1.0


def test_cli_report_cross_checks_recorded_identity(tmp_path: Path) -> None:
    """Red-team P2: every synth assessment embeds its arm/redacted identity;
    the report subcommand must refuse a file placed in the wrong slot (a swap
    silently flips the sign of leak) while accepting identity-less files
    (canned / pre-M2 evidence)."""
    from ara_step2.cli import main

    redacted_a = _assessment(within=4, total=4)
    redacted_a["synth"] = {"arm": "A", "redacted": True}
    redacted_c = _assessment(within=4, total=4)
    redacted_c["synth"] = {"arm": "C", "redacted": True}
    intact_b = _assessment(within=2, total=4)
    intact_b["synth"] = {"arm": "B", "redacted": False}
    ra = tmp_path / "redacted_a.json"
    ra.write_text(json.dumps(redacted_a), encoding="utf-8")
    rc = tmp_path / "redacted_c.json"
    rc.write_text(json.dumps(redacted_c), encoding="utf-8")
    ib = tmp_path / "intact_b.json"
    ib.write_text(json.dumps(intact_b), encoding="utf-8")

    with pytest.raises(SystemExit, match="redacted"):
        main(["report", "--arm-a", str(ra)])  # redacted run in the intact slot
    with pytest.raises(SystemExit, match="arm"):
        main(["report", "--arm-c", str(ib)])  # arm-B file in the C slot
    # Correct slots pass.
    assert (
        main(
            [
                "report",
                "--arm-a-redacted",
                str(ra),
                "--arm-c-redacted",
                str(rc),
                "--arm-b",
                str(ib),
            ]
        )
        == 0
    )
    # Codex [medium]: a schema-drifted redacted field ("false"/0/null) must be
    # refused by exact-boolean comparison, not coerced by truthiness.
    for junk in ("false", 0, None):
        drifted = _assessment(within=4, total=4)
        drifted["synth"] = {"arm": "A", "redacted": junk}
        p = tmp_path / "drifted.json"
        p.write_text(json.dumps(drifted), encoding="utf-8")
        with pytest.raises(SystemExit, match="redacted"):
            main(["report", "--arm-a", str(p)])  # junk is not the boolean False
        with pytest.raises(SystemExit, match="redacted"):
            main(["report", "--arm-a-redacted", str(p)])  # nor the boolean True


def test_cli_report_paper_id_fail_closed_with_override(tmp_path: Path) -> None:
    """Codex round-2 adversarial review: an explicit --paper-id must NOT bypass
    cross-arm paper identity. Arms from different papers are refused even with
    --paper-id, and an override that disagrees with the assessments is refused."""
    from ara_step2.cli import main

    def _prov_c(pid: str, *, redacted: bool) -> dict:
        d = _assessment(within=4, total=4)
        d["paper_id"] = pid
        d["synth"] = {"arm": "C", "redacted": redacted}
        return d

    cx = _prov_c("paper-X", redacted=True)
    cy = _prov_c("paper-Y", redacted=False)
    pcx = tmp_path / "cx.json"
    pcx.write_text(json.dumps(cx), encoding="utf-8")
    pcy = tmp_path / "cy.json"
    pcy.write_text(json.dumps(cy), encoding="utf-8")
    # Mixed-paper arms rejected even WITH an explicit --paper-id.
    with pytest.raises(SystemExit, match="paper_id"):
        main(
            [
                "report",
                "--arm-c-redacted",
                str(pcx),
                "--arm-c",
                str(pcy),
                "--paper-id",
                "paper-X",
            ]
        )
    # An override that disagrees with the consistent assessment id is rejected.
    with pytest.raises(SystemExit, match="does not match"):
        main(["report", "--arm-c-redacted", str(pcx), "--paper-id", "paper-Z"])
    # A matching override (or none) is fine.
    assert main(["report", "--arm-c-redacted", str(pcx), "--paper-id", "paper-X"]) == 0


def test_cli_rank_leak_clean_wins_ties(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Codex round-2 adversarial review: for equal verdict/verification/graded
    score, the leak-clean row outranks the leak-flagged one (leak status is in
    the sort key, not just a label)."""
    from ara_step2.cli import REPORT_SCHEMA, main

    reports = [
        {
            "paper_id": "p_leaky",
            "verdict": "reproducible",
            "reproducibility_score_C_redacted": 0.80,
            "reproducibility_score_C": 0.99,
            "leak_c_graded": 0.19,
        },
        {
            "paper_id": "p_clean",
            "verdict": "reproducible",
            "reproducibility_score_C_redacted": 0.80,
            "reproducibility_score_C": 0.81,
            "leak_c_graded": 0.01,
        },
    ]
    paths: list[str] = []
    for i, report in enumerate(reports):
        report.update({"report_schema": REPORT_SCHEMA, "ranked_provenance": True})
        path = tmp_path / f"r{i}.json"
        path.write_text(json.dumps(report), encoding="utf-8")
        paths.append(str(path))
    assert main(["rank", *paths]) == 0
    order = [
        line.split(" | ", 1)[0]
        for line in capsys.readouterr().out.strip().splitlines()[1:]
    ]
    assert order == ["p_clean", "p_leaky"]


def test_clean_paper_id_rejects_placeholders_and_accepts_real_ids() -> None:
    """Codex round-7/8 [high]: non-UNKNOWN no-identity placeholders (N/A, None,
    null, "not stated", TBD, ...) and their spacing AND punctuation variants
    (N.A., n-a, not_available, "not stated.") must fail closed at every identity
    boundary, while real arXiv/DOI/fixture ids survive."""
    from ara_step2.cli import _clean_paper_id

    for placeholder in (
        "UNKNOWN",
        "unknown",
        "N/A",
        "n / a",
        "N.A.",  # round-8: punctuation variant
        "n-a",  # round-8: separator variant
        "None",
        "null",
        "NaN",
        "not stated",
        "Not  Stated",
        "not-stated",  # round-8
        "not stated.",  # round-8: trailing punctuation
        "not_available",  # round-8: underscore separator
        "not available.",  # round-8
        "not specified",  # round-9: more no-identity synonyms
        "not provided",  # round-9
        "not reported",  # round-9
        "not found",  # round-9
        "not given",  # round-9
        "missing",  # round-9
        "pending",  # round-9
        "anonymous",  # round-9
        "redacted",  # round-9
        "untitled",  # round-9
        "TBD",
        "tba",
        "unspecified",
        "not applicable",
        "placeholder",
        "-",
        "--",
        "?",
        "...",  # round-8: no alphanumerics -> not an identity
        "   ",
        "",
    ):
        assert _clean_paper_id(placeholder) is None, placeholder
    assert _clean_paper_id(123) is None  # non-string
    # Real identities — including this project's own fixture-id scheme, which is
    # neither an arXiv id nor a DOI (why a positive format allowlist was rejected).
    assert _clean_paper_id("2403.14587") == "2403.14587"
    assert _clean_paper_id("sgai_2606_28444") == "sgai_2606_28444"
    assert _clean_paper_id("  10.1000/xyz123  ") == "10.1000/xyz123"


def test_cli_rank_requires_provenance_attestation(tmp_path: Path) -> None:
    """Codex round-7 [high]: rank aggregates report OUTPUTS and cannot re-derive
    provenance, so it must refuse any report lacking the typed attestation
    `report` stamps only for a provenanced C-arm, and reject an out-of-range or
    scoreless ranked report."""
    from ara_step2.cli import REPORT_SCHEMA, main

    def _write(name: str, report: dict) -> str:
        path = tmp_path / name
        path.write_text(json.dumps(report), encoding="utf-8")
        return str(path)

    rankable = {
        "paper_id": "p1",
        "verdict": "reproducible",
        "reproducibility_score_C_redacted": 0.8,
        "reproducibility_score_C": 0.9,
        "leak_c_graded": 0.1,
        "report_schema": REPORT_SCHEMA,
        "ranked_provenance": True,
    }
    # (1) A right-looking report with NO attestation cannot rank (stale
    # pre-provenance report, or a hand-crafted file).
    no_marker = {
        k: v
        for k, v in rankable.items()
        if k not in ("report_schema", "ranked_provenance")
    }
    with pytest.raises(SystemExit, match="attestation"):
        main(["rank", _write("no_marker.json", no_marker)])
    # (2) A truthy-but-wrong marker value is not the exact True/schema (exact
    # policy: a drifted "false"/1/"true" must not pass).
    with pytest.raises(SystemExit, match="attestation"):
        main(["rank", _write("bad_flag.json", {**rankable, "ranked_provenance": 1})])
    with pytest.raises(SystemExit, match="attestation"):
        main(
            [
                "rank",
                _write("bad_schema.json", {**rankable, "report_schema": "other@1"}),
            ]
        )
    # (3) An out-of-range ranked score (score is in [0, 1] by construction) is a
    # tampered report -> fail closed, even with the attestation present.
    with pytest.raises(SystemExit, match="is not a reproducibility score"):
        main(
            [
                "rank",
                _write(
                    "hi.json", {**rankable, "reproducibility_score_C_redacted": 5.0}
                ),
            ]
        )
    with pytest.raises(SystemExit, match="is not a reproducibility score"):
        main(
            [
                "rank",
                _write(
                    "neg.json", {**rankable, "reproducibility_score_C_redacted": -0.1}
                ),
            ]
        )
    # (4) A report with the attestation but NO ranked score at all is unrankable.
    scoreless = {
        **rankable,
        "reproducibility_score_C_redacted": None,
        "reproducibility_score_C": None,
    }
    with pytest.raises(SystemExit, match="no rankable reproducibility score"):
        main(["rank", _write("scoreless.json", scoreless)])
    # The fully-formed attested report still ranks.
    assert main(["rank", _write("ok.json", rankable)]) == 0


def test_cli_report_stamps_attestation_and_round_trips_to_rank(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """End-to-end (round-7): `report` over a provenanced C-arm stamps the typed
    attestation and the emitted report ranks; an unprovenanced report carries no
    attestation and rank refuses it."""
    from ara_step2.cli import REPORT_SCHEMA, main

    prov = _assessment(within=4, total=4)  # outcome -> reproducible
    prov["paper_id"] = "2403.14587"
    prov["synth"] = {"arm": "C", "redacted": False}
    pc = tmp_path / "c.json"
    pc.write_text(json.dumps(prov), encoding="utf-8")
    assert main(["report", "--arm-c", str(pc)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["report_schema"] == REPORT_SCHEMA
    assert report["ranked_provenance"] is True
    assert report["paper_id"] == "2403.14587"
    assert report["verdict"] == "reproducible"
    emitted = tmp_path / "report.json"
    emitted.write_text(json.dumps(report), encoding="utf-8")
    assert main(["rank", str(emitted)]) == 0
    assert capsys.readouterr().out.splitlines()[1].startswith("2403.14587 |")

    # An unprovenanced C-arm (no synth block) yields a report with NO attestation;
    # rank refuses it even though it is a valid A6 diagnostic.
    unprov = _assessment(within=4, total=4)
    unprov["paper_id"] = "2403.14587"
    pu = tmp_path / "u.json"
    pu.write_text(json.dumps(unprov), encoding="utf-8")
    assert main(["report", "--arm-c", str(pu)]) == 0
    unprov_report = json.loads(capsys.readouterr().out)
    assert "report_schema" not in unprov_report
    assert "ranked_provenance" not in unprov_report
    unprov_path = tmp_path / "unprov_report.json"
    unprov_path.write_text(json.dumps(unprov_report), encoding="utf-8")
    with pytest.raises(SystemExit, match="attestation"):
        main(["rank", str(unprov_path)])


def test_cli_report_withholds_attestation_from_partially_rankable_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Codex round-8 [high]: the attestation must be stamped ONLY when the report
    is FULLY rankable (provenanced arm + real paper_id + harness verdict + score).
    A provenanced arm with a placeholder paper_id must NOT carry the marker, so an
    operator cannot add the missing paper_id later and pass rank on a marker that
    never vouched for it (a minimal-edit variant of the provenance bypass)."""
    from ara_step2.cli import main

    # Provenanced C-arm, but a PLACEHOLDER paper_id -> no inferred paper_id, so
    # the emitted report carries neither paper_id nor the attestation.
    prov = _assessment(within=4, total=4)  # outcome -> reproducible
    prov["paper_id"] = "N/A"
    prov["synth"] = {"arm": "C", "redacted": False}
    pc = tmp_path / "c.json"
    pc.write_text(json.dumps(prov), encoding="utf-8")
    assert main(["report", "--arm-c", str(pc)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert "paper_id" not in report
    assert "report_schema" not in report
    assert "ranked_provenance" not in report

    # The minimal-edit attack: the operator now injects a real paper_id (and the
    # already-present verdict) into that report file. Because the marker was
    # never stamped, rank still refuses it.
    report["paper_id"] = "2403.14587"
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(SystemExit, match="attestation"):
        main(["rank", str(tampered)])


def test_cli_report_refuses_verdict_inconsistent_with_score_gates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Codex round-9 [high]: a non-irreproducible verdict must be consistent with
    the score-side gates. An `outcome: "reproducible"` on a run the gates fail
    closed (hardcoded, or not-all-within) must not be attested into the
    reproducible group -- the verdict (and thus the attestation) is withheld."""
    from ara_step2.cli import main

    # (1) outcome "reproducible" but hardcode_suspect True -> score gates to 0.0.
    # The verdict is inconsistent with the gates, so it is withheld and the
    # report is not fully rankable (no marker).
    gamed = _assessment(within=4, total=4, hardcode=True)  # helper: outcome repro
    gamed["paper_id"] = "2403.14587"
    gamed["synth"] = {"arm": "C", "redacted": False}
    pg = tmp_path / "gamed.json"
    pg.write_text(json.dumps(gamed), encoding="utf-8")
    assert main(["report", "--arm-c", str(pg)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "verdict" not in out
    assert "report_schema" not in out
    assert "ranked_provenance" not in out
    # An explicit --verdict cannot force the inconsistent verdict either.
    with pytest.raises(SystemExit, match="rankable"):
        main(["report", "--arm-c", str(pg), "--verdict", "reproducible"])

    # (2) outcome "reproducible" but only 3/4 cells within (cell_score 0.75):
    # reproducible requires cell_score == 1.0, so the verdict is withheld.
    partial = _assessment(within=3, total=4)  # helper sets outcome irreproducible
    partial["outcome"] = "reproducible"  # forced inconsistency
    partial["paper_id"] = "2403.14587"
    partial["synth"] = {"arm": "C", "redacted": False}
    pp = tmp_path / "partial.json"
    pp.write_text(json.dumps(partial), encoding="utf-8")
    assert main(["report", "--arm-c", str(pp)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert "verdict" not in out
    assert "report_schema" not in out

    # (3) sanity: a genuinely clean reproducible run IS attested (positive case).
    clean = _assessment(within=4, total=4)  # gates clean, cell_score 1.0
    clean["paper_id"] = "2403.14587"
    clean["synth"] = {"arm": "C", "redacted": False}
    pcl = tmp_path / "clean.json"
    pcl.write_text(json.dumps(clean), encoding="utf-8")
    assert main(["report", "--arm-c", str(pcl)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["verdict"] == "reproducible"
    assert "report_schema" in out


def test_cli_report_verdict_and_missing_paper_id_fail_closed(tmp_path: Path) -> None:
    """Codex round-3 adversarial review: an explicit --verdict may not contradict
    the harness-derived outcome, and mixed present/missing paper_id arms are
    refused rather than reported as a single-paper (rankable) result."""
    from ara_step2.cli import main

    irr = _assessment(within=1, total=4)  # outcome -> irreproducible
    irr["paper_id"] = "paper-X"
    irr["synth"] = {"arm": "C", "redacted": False}  # provenanced ranked arm
    pi = tmp_path / "irr.json"
    pi.write_text(json.dumps(irr), encoding="utf-8")
    # A --verdict that disagrees with the inferred outcome is refused.
    with pytest.raises(SystemExit, match="verdict"):
        main(["report", "--arm-c", str(pi), "--verdict", "reproducible"])
    # A matching --verdict is fine.
    assert main(["report", "--arm-c", str(pi), "--verdict", "irreproducible"]) == 0
    # An arm with a paper_id mixed with an arm lacking one is refused.
    no_id = _assessment(within=4, total=4)  # no paper_id
    pn = tmp_path / "no_id.json"
    pn.write_text(json.dumps(no_id), encoding="utf-8")
    with pytest.raises(SystemExit, match="same-paper"):
        main(["report", "--arm-c", str(pi), "--arm-b", str(pn)])


def test_cli_report_override_requires_rankable_provenanced_arm(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Codex round-4/6: --paper-id/--verdict ASSERT, never SUPPLY, and require a
    RANKABLE report (a provenanced ranked C-arm). Neither an unprovenanced C-arm
    (no synth block) nor a provenanced arm lacking a paper_id can be forced
    rankable by an operator value."""
    from ara_step2.cli import main

    # Unprovenanced C-arm (carries a paper_id but no synth block): not rankable.
    unprov = _assessment(within=4, total=4)
    unprov["paper_id"] = "paper-x"
    pu = tmp_path / "unprov.json"
    pu.write_text(json.dumps(unprov), encoding="utf-8")
    with pytest.raises(SystemExit, match="rankable"):
        main(["report", "--arm-c", str(pu), "--paper-id", "paper-x"])
    # Provenanced C-arm but no paper_id: --paper-id still cannot supply it.
    prov_noid = _assessment(within=4, total=4)
    prov_noid["synth"] = {"arm": "C", "redacted": False}
    pp = tmp_path / "prov.json"
    pp.write_text(json.dumps(prov_noid), encoding="utf-8")
    with pytest.raises(SystemExit, match="rankable"):
        main(["report", "--arm-c", str(pp), "--paper-id", "paper-x"])
    # No override: an unprovenanced report is produced but carries no paper_id.
    assert main(["report", "--arm-c", str(pu)]) == 0
    assert "paper_id" not in json.loads(capsys.readouterr().out)


def test_cli_report_rejects_placeholder_id_and_borrowed_verdict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Codex round-5: the "UNKNOWN" placeholder paper_id is not a real identity,
    and the ranked verdict is taken from the ranked-score arm (C_redacted/C),
    never borrowed from a different (A/B) arm."""
    from ara_step2.cli import main

    # (1) The UNKNOWN sentinel is treated as missing -> the report carries no
    # paper_id (so rank refuses it), and --paper-id cannot assert against it.
    unk = _assessment(within=4, total=4)
    unk["paper_id"] = "UNKNOWN"
    unk["synth"] = {
        "arm": "C",
        "redacted": False,
    }  # provenanced, but id is a placeholder
    pu = tmp_path / "unk.json"
    pu.write_text(json.dumps(unk), encoding="utf-8")
    assert main(["report", "--arm-c", str(pu)]) == 0
    assert "paper_id" not in json.loads(capsys.readouterr().out)
    with pytest.raises(SystemExit, match="rankable"):
        main(["report", "--arm-c", str(pu), "--paper-id", "UNKNOWN"])

    # (2) Verdict provenance: C_redacted contributes the ranked score but has no
    # valid outcome; the report must NOT borrow arm A's verdict -> unrankable.
    cr = _assessment(within=4, total=4)
    del cr["outcome"]
    cr["paper_id"] = "p1"
    cr["synth"] = {"arm": "C", "redacted": True}
    a = _assessment(within=4, total=4)  # arm A DOES carry an outcome
    a["paper_id"] = "p1"
    pcr = tmp_path / "cr.json"
    pcr.write_text(json.dumps(cr), encoding="utf-8")
    pa = tmp_path / "a.json"
    pa.write_text(json.dumps(a), encoding="utf-8")
    assert main(["report", "--arm-c-redacted", str(pcr), "--arm-a", str(pa)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["reproducibility_score_C_redacted"] == 1.0  # C_redacted scored
    assert "verdict" not in out  # but its outcome is absent -> not borrowed from A
