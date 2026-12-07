"""M4 hardening tests: the three P2 redaction edges deferred at M2 slice 1.

1. Binary spreadsheets staged as data (unscannable result-table carriers)
   are refused outright.
2. An integral reported value glued to a SIGN delimiter (``MSE-5``) redacts;
   the underscore-glued integer (``acc_5``) stays a documented identifier
   residual (the decimal spelling is the handled form).
3. A text-NAMED sidecar with non-UTF-8 bytes (Latin-1, stray NULs) is a
   readable-result surface: scanned and redacted with its encoding preserved,
   never silently opaque.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ara_step2.staging import (
    RedactionManifest,
    StagingError,
    find_leaks,
    redact_text,
    stage_arm_b,
    stage_arm_c,
)


def _mk_paper_and_data(base: Path) -> tuple[Path, Path]:
    base.mkdir(parents=True, exist_ok=True)
    paper = base / "paper.txt"
    paper.write_text("methods only\n", encoding="utf-8")
    data = base / "data"
    data.mkdir()
    (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
    return paper, data


# --- edge 1: spreadsheets refused as data -------------------------------------


def test_spreadsheet_as_data_fails_closed(tmp_path: Path) -> None:
    paper, data = _mk_paper_and_data(tmp_path)
    (data / "measurements.xlsx").write_bytes(b"PK\x03\x04binaryblob")
    with pytest.raises(StagingError, match="spreadsheet"):
        stage_arm_c(paper_txt=paper, data_dir=data, dest=tmp_path / "staged")


def test_spreadsheet_variants_refused(tmp_path: Path) -> None:
    scaffold = tmp_path / "scaffold.py"
    scaffold.write_text("pass\n", encoding="utf-8")
    for suffix in (".xls", ".ods", ".xlsm", ".xlsb"):
        data = tmp_path / f"data{suffix.strip('.')}"
        data.mkdir()
        (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
        (data / f"table{suffix}").write_bytes(b"\x00\x01binary")
        with pytest.raises(StagingError, match="spreadsheet"):
            stage_arm_b(scaffold=scaffold, data_dir=data, dest=tmp_path / f"s{suffix}")


# --- edge 2: sign-glued integral values redact --------------------------------


def test_sign_glued_integer_value_redacts() -> None:
    m = RedactionManifest(values=(5.0,), spans=(), placeholder="[R]")
    out, n = redact_text("row MSE-5 and ACC+5 end", m)
    assert "5" not in out and n == 2
    # The identifier semantics are unchanged: h5 / M4-style names survive,
    # and so does the underscore-glued integer (documented residual).
    out2, n2 = redact_text("ETTh5 keeps, acc_5 keeps, value 5 goes", m)
    assert out2 == "ETTh5 keeps, acc_5 keeps, value [R] goes"
    assert n2 == 1
    # A signed token that is an identifier TAIL on the right stays.
    out3, _ = redact_text("range -5x is a name", m)
    assert "-5x" in out3


# --- edge 3: non-UTF-8 text-named sidecars are scanned + redacted --------------


def test_latin1_sidecar_is_scanned_and_redacted(tmp_path: Path) -> None:
    paper, data = _mk_paper_and_data(tmp_path)
    latin = data / "notes.txt"
    latin.write_bytes("résumé: MSE 0.376\n".encode("latin-1"))  # invalid UTF-8
    manifest = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    staged = stage_arm_c(
        paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
    )
    raw = (staged.data_dir / "notes.txt").read_bytes()
    text = raw.decode("latin-1")
    assert "0.376" not in text and "[R]" in text
    # Encoding preserved: the Latin-1 accent bytes survive untouched.
    assert "résumé".encode("latin-1") in raw
    assert find_leaks(staged.root, manifest) == []


def test_nul_bytes_sidecar_is_scanned(tmp_path: Path) -> None:
    """A stray-NUL sidecar (extraction artifact) decodes as valid UTF-8 and
    must be scanned; a planted value fails the redacted staging closed only
    if the scrubber misses it — here it is scrubbed."""
    paper, data = _mk_paper_and_data(tmp_path)
    (data / "extract.txt").write_bytes(b"header\x00 MSE 0.376\x00\n")
    manifest = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    staged = stage_arm_c(
        paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
    )
    text = (staged.data_dir / "extract.txt").read_bytes().decode("utf-8")
    assert "0.376" not in text and "[R]" in text
    assert find_leaks(staged.root, manifest) == []


def test_intact_arm_leaves_latin1_sidecar_verbatim(tmp_path: Path) -> None:
    """No redact manifest -> byte-identical copy, whatever the encoding."""
    paper, data = _mk_paper_and_data(tmp_path)
    payload = "café 0.376\n".encode("latin-1")
    (data / "notes.txt").write_bytes(payload)
    staged = stage_arm_c(paper_txt=paper, data_dir=data, dest=tmp_path / "staged")
    assert (staged.data_dir / "notes.txt").read_bytes() == payload


# --- Codex round-1 hardening: suffix families + UTF-16 --------------------------


def test_spreadsheet_double_extension_and_case_refused(tmp_path: Path) -> None:
    paper, _ = _mk_paper_and_data(tmp_path)
    for bad in ("results2.xlsx.bak", "TABLE.XLSX", "t.XlSm.old"):
        data = tmp_path / f"d_{bad.lower().replace('.', '_')}"
        data.mkdir()
        (data / "x.csv").write_text("v\n1\n", encoding="utf-8")
        (data / bad).write_bytes(b"PK\x03\x04")
        with pytest.raises(StagingError, match="spreadsheet"):
            stage_arm_c(paper_txt=paper, data_dir=data, dest=tmp_path / f"s{bad}")


def test_backup_and_jsonl_text_sidecars_still_scanned(tmp_path: Path) -> None:
    """notes.txt.bak / log.jsonl in Latin-1 must be text-classified by their
    dot segments and scrubbed, not sniffed into opacity."""
    manifest = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    for name in ("notes.txt.bak", "log.jsonl"):
        paper, data = _mk_paper_and_data(tmp_path / name.replace(".", "_"))
        (data / name).write_bytes("résumé MSE 0.376\n".encode("latin-1"))
        staged = stage_arm_c(
            paper_txt=paper,
            data_dir=data,
            dest=tmp_path / f"st_{name.replace('.', '_')}",
            redact=manifest,
        )
        text = (staged.data_dir / name).read_bytes().decode("latin-1")
        assert "0.376" not in text and "[R]" in text


def test_bom_utf16_sidecar_is_redacted_in_place(tmp_path: Path) -> None:
    """A BOM'd UTF-16 sidecar has an unambiguous primary decode: redacted in
    place with the encoding preserved."""
    manifest = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    cases = {
        "bom_le_marked.txt": b"\xff\xfe" + "MSE 0.376 end\n".encode("utf-16-le"),
        "bom_be.txt": b"\xfe\xff" + "MSE 0.376 end\n".encode("utf-16-be"),
    }
    for name, payload in cases.items():
        paper, data = _mk_paper_and_data(tmp_path / name.replace(".", "_"))
        (data / name).write_bytes(payload)
        staged = stage_arm_c(
            paper_txt=paper,
            data_dir=data,
            dest=tmp_path / f"st_{name.replace('.', '_')}",
            redact=manifest,
        )
        enc = "utf-16-be" if name == "bom_be.txt" else "utf-16-le"
        text = (staged.data_dir / name).read_bytes().decode(enc)
        assert "0.376" not in text and "[R]" in text, name


def test_bomless_utf16_value_fails_closed(tmp_path: Path) -> None:
    """Codex rounds 2-3: BOM-less UTF-16 (pure-ASCII or CJK-heavy — any NUL
    interleave) hides values from every per-byte decode; the NUL-stripped
    backstop view finds them, and since no coherent rewrite exists, the
    staging fails CLOSED rather than passing as scanned."""
    manifest = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    cjk = "结果表明模型误差较小" * 40 + " MSE 0.376 " + "统计显著性检验通过" * 40
    cases = {
        "ascii_utf16.txt": "MSE 0.376 end\n".encode("utf-16-le"),
        "cjk_utf16.txt": cjk.encode("utf-16-le"),
        "interleaved.txt": b"ok text 0\x00.\x003\x007\x006 tail",
    }
    for name, payload in cases.items():
        paper, data = _mk_paper_and_data(tmp_path / name.replace(".", "_"))
        (data / name).write_bytes(payload)
        with pytest.raises(StagingError, match="leak"):
            stage_arm_c(
                paper_txt=paper,
                data_dir=data,
                dest=tmp_path / f"st_{name.replace('.', '_')}",
                redact=manifest,
            )


def test_same_lane_stray_nuls_keep_primary_utf8_view(tmp_path: Path) -> None:
    """Codex round 3's exact construction: a few SAME-LANE stray NULs in
    otherwise-valid UTF-8 must not steer the scan into a bogus UTF-16 view —
    the value is visible in the primary UTF-8 decode and gets redacted there."""
    manifest = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    paper, data = _mk_paper_and_data(tmp_path)
    (data / "notes.txt").write_bytes(b"a\x00b\x00c\x00d\x00e\x00 MSE 0.376\nX")
    staged = stage_arm_c(
        paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
    )
    raw = (staged.data_dir / "notes.txt").read_bytes()
    assert b"0.376" not in raw and b"[R]" in raw
    assert find_leaks(staged.root, manifest) == []


def test_extensionless_sidecar_with_hidden_value_fails_closed(
    tmp_path: Path,
) -> None:
    """Codex round 4: a no-extension sidecar (data/DESCRIPTION, data/metrics)
    whose bytes are Latin-1 or NUL-interleaved sniffs as binary — but the
    agent's replacement-decoding read_file still shows the ASCII value. The
    opaque-file stripped-view check must fail such staging closed."""
    manifest = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    cases = {
        "DESCRIPTION": "résumé MSE 0.376\n".encode("latin-1") + b"\xff\xff",
        "metrics_note": b"blob 0\x00.\x003\x007\x006 tail\xfe\xff",
    }
    for name, payload in cases.items():
        paper, data = _mk_paper_and_data(tmp_path / name.lower())
        (data / name).write_bytes(payload)
        with pytest.raises(StagingError, match="leak"):
            stage_arm_c(
                paper_txt=paper,
                data_dir=data,
                dest=tmp_path / f"st_{name.lower()}",
                redact=manifest,
            )


def test_opaque_scan_is_streamed_and_catches_boundary_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex round 5: the opaque leak check must stay bounded on large blobs
    (streaming, not read_bytes) and still catch a NUL-interleaved value that
    straddles a chunk boundary via the overlap carry."""
    import ara_step2.staging as staging

    monkeypatch.setattr(staging, "_OPAQUE_SCAN_CHUNK", 1024)
    monkeypatch.setattr(staging, "_OPAQUE_SCAN_OVERLAP", 64)
    manifest = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    # Value placed to straddle the first 1024-byte chunk boundary.
    payload = b"\xfe\xff" + b"\x81" * 1020 + b"0\x00.\x003\x007\x006" + b"\x82" * 500
    paper, data = _mk_paper_and_data(tmp_path)
    (data / "blob.bin").write_bytes(payload)
    with pytest.raises(StagingError, match="leak"):
        stage_arm_c(
            paper_txt=paper,
            data_dir=data,
            dest=tmp_path / "staged",
            redact=manifest,
        )
    # A large value-free opaque blob streams through and stages fine.
    data2 = tmp_path / "clean" / "data"
    paper2, data2 = _mk_paper_and_data(tmp_path / "clean")
    (data2 / "big.bin").write_bytes(b"\xfe\xff" + b"\x83\x00" * 20000)
    staged = stage_arm_c(
        paper_txt=paper2,
        data_dir=data2,
        dest=tmp_path / "staged_clean",
        redact=manifest,
    )
    assert (staged.data_dir / "big.bin").is_file()


def test_compressed_text_named_blob_stays_verbatim(tmp_path: Path) -> None:
    """Codex round 6: notes.txt.gz is gz BYTES — text-mode redaction would
    corrupt the container. Archive terminal suffixes classify opaque (verbatim
    copy; stripped-view ASCII check still applies), and a genuinely compressed
    value is the documented binary residual."""
    import gzip

    manifest = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    paper, data = _mk_paper_and_data(tmp_path)
    payload = gzip.compress(b"MSE 0.376 inside\n")
    assert b"0.376" not in payload  # compressed away: not ASCII-visible
    (data / "notes.txt.gz").write_bytes(payload)
    staged = stage_arm_c(
        paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
    )
    # Byte-identical: the container was never rewritten.
    assert (staged.data_dir / "notes.txt.gz").read_bytes() == payload
    # And an archive whose RAW bytes leak ASCII values still fails closed.
    data2 = tmp_path / "leaky" / "data"
    paper2, data2 = _mk_paper_and_data(tmp_path / "leaky")
    (data2 / "meta.json.zip").write_bytes(b"PK\x03\x04 raw 0.376 visible")
    with pytest.raises(StagingError, match="leak"):
        stage_arm_c(
            paper_txt=paper2,
            data_dir=data2,
            dest=tmp_path / "staged_leaky",
            redact=manifest,
        )


def test_value_free_nul_garbage_stages(tmp_path: Path) -> None:
    """NUL-dense bytes WITHOUT any reported value are harmless — staging
    proceeds (contamination cares about leaks, not weird encodings)."""
    paper, data = _mk_paper_and_data(tmp_path)
    (data / "junk.txt").write_bytes(b"\x00a\x00\x00b\x00\x00c" * 100)
    manifest = RedactionManifest(values=(0.376,), spans=(), placeholder="[R]")
    staged = stage_arm_c(
        paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
    )
    assert find_leaks(staged.root, manifest) == []


# --- live redacted-arm finding: pypdf digit-glued table cells -------------------


def test_digit_glued_multidot_blob_fails_redacted_staging(tmp_path: Path) -> None:
    paper, data = _mk_paper_and_data(tmp_path)
    paper.write_text("Table 2: 0.434±0.0240.373±0.001\n", encoding="utf-8")
    manifest = RedactionManifest(values=(0.373,), spans=(), placeholder="[R]")
    with pytest.raises(StagingError) as excinfo:
        stage_arm_c(
            paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
        )
    msg = str(excinfo.value)
    assert "paper.txt" in msg
    assert "0.0240.373" in msg
    assert "fix the text extraction" in msg


def test_digit_glued_multidot_blob_passes_without_target_fragment(
    tmp_path: Path,
) -> None:
    paper, data = _mk_paper_and_data(tmp_path)
    paper.write_text("Table 2: 0.434±0.0240.373±0.001\n", encoding="utf-8")
    manifest = RedactionManifest(values=(0.999,), spans=(), placeholder="[R]")
    staged = stage_arm_c(
        paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
    )
    assert find_leaks(staged.root, manifest) == []


def test_find_leaks_reports_existing_multidot_blob(tmp_path: Path) -> None:
    root = tmp_path / "staged"
    root.mkdir()
    (root / "paper.txt").write_text(
        "already staged 0.434±0.0240.373±0.001\n", encoding="utf-8"
    )
    manifest = RedactionManifest(values=(0.373,), spans=(), placeholder="[R]")
    leaks = find_leaks(root, manifest)
    # The enumerator may report several SPELLINGS of the target inside one
    # blob ('0.373' and '.373'), and since round 6 the scan view maps ANY
    # non-ASCII char between digits (incl. the '±' in this row) to '.', so
    # the reported blob may be the LARGER joined run. Substance over label:
    # the glued run and the canonical fragment must both be named.
    assert leaks
    assert any("0.0240.373" in hit and "'0.373'" in hit for path, hit in leaks), leaks


def test_exponent_glued_blob_fails_redacted_staging_and_find_leaks(
    tmp_path: Path,
) -> None:
    paper, data = _mk_paper_and_data(tmp_path)
    paper.write_text("bad extraction: 1e-30.373 remains readable\n", encoding="utf-8")
    manifest = RedactionManifest(values=(0.373,), spans=(), placeholder="[R]")
    with pytest.raises(StagingError) as excinfo:
        stage_arm_c(
            paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
        )
    msg = str(excinfo.value)
    assert "paper.txt" in msg
    assert "1e-30.373" in msg
    assert "fix the text extraction" in msg

    root = tmp_path / "pre_staged"
    root.mkdir()
    (root / "paper.txt").write_text("already staged 1e-30.373\n", encoding="utf-8")
    leaks = find_leaks(root, manifest)
    assert (
        "paper.txt",
        "multi-dot numeric blob '1e-30.373' contains target fragment '0.373'",
    ) in leaks
    assert leaks and all("'1e-30.373'" in hit for _, hit in leaks)


def test_exponent_fragment_inside_glued_blob_fails_redacted_staging(
    tmp_path: Path,
) -> None:
    paper, data = _mk_paper_and_data(tmp_path)
    paper.write_text("bad extraction: 2.50.373e-1 is glued\n", encoding="utf-8")
    manifest = RedactionManifest(values=(0.0373,), spans=(), placeholder="[R]")
    with pytest.raises(StagingError) as excinfo:
        stage_arm_c(
            paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
        )
    msg = str(excinfo.value)
    assert "paper.txt" in msg
    assert "2.50.373e-1" in msg


def test_unicode_decimal_digits_target_fail_closed_but_intact_keeps_verbatim(
    tmp_path: Path,
) -> None:
    paper, data = _mk_paper_and_data(tmp_path)
    payload = "Arabic-Indic target: ٠.٣٧٣\n"
    paper.write_text(payload, encoding="utf-8")
    manifest = RedactionManifest(values=(0.373,), spans=(), placeholder="[R]")
    with pytest.raises(StagingError) as excinfo:
        stage_arm_c(
            paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
        )
    msg = str(excinfo.value)
    assert "paper.txt" in msg
    assert "digit normalization" in msg

    staged = stage_arm_c(paper_txt=paper, data_dir=data, dest=tmp_path / "intact")
    assert staged.paper is not None
    assert staged.paper.read_text(encoding="utf-8") == payload


def test_scientific_x10_notation_fails_closed(tmp_path: Path) -> None:
    """Codex [high], round 10: 'mantissa × 10^exp' is real PDF typography an
    LLM reads as the value (the committed FreqLite text has '1.2 × 10−6'),
    but the per-token scanner sees separate non-target tokens. Detection-only
    + fail-closed across ×/x, caret, Unicode minus, and superscript
    exponents."""
    from ara_step2.staging import _scan_text

    m = RedactionManifest(values=(0.373,), spans=(), placeholder="[R]")
    # Round-10 forms + round-11 variants: braces, comma mantissa, superscript.
    for spelled in (
        "3.73×10−1",
        "3.73 x 10^-1",
        "3.73×10⁻¹",
        "3.73·10-1",
        "3.73×10^{-1}",  # LaTeX braces
        "3,73×10−1",  # European comma mantissa
    ):
        assert _scan_text(spelled, m) != [], spelled
    # Bare implied-mantissa (1×10^exp): scientific minus is caught, but an
    # ASCII-hyphen RANGE ('pages 10-6') is NOT (Codex round 11).
    m6 = RedactionManifest(values=(1e-6,), spans=(), placeholder="[R]")
    for spelled in ("10−6", "10⁻⁶", "10^-6", "10^{-6}"):
        assert _scan_text(spelled, m6) != [], spelled
    assert _scan_text("see pages 10-6 for details", m6) == []
    # End-to-end: fails redacted staging closed.
    paper, data = _mk_paper_and_data(tmp_path)
    paper.write_text("the reported MSE is 3.73×10−1 overall\n", encoding="utf-8")
    with pytest.raises(StagingError):
        stage_arm_c(paper_txt=paper, data_dir=data, dest=tmp_path / "s", redact=m)
    # A ×10 value that is NOT a target stages fine (no over-fail).
    paper.write_text("unrelated 9.9×10−9 constant\n", encoding="utf-8")
    staged = stage_arm_c(paper_txt=paper, data_dir=data, dest=tmp_path / "ok", redact=m)
    assert staged.paper is not None and find_leaks(staged.root, m) == []


def test_plus_minus_notation_does_not_phantom_fail(tmp_path: Path) -> None:
    """Round-8 self-review: the ubiquitous 'value±std' results notation must
    NOT fail closed — '±' (U+00B1) is arithmetic, not a decimal separator, so
    the scan view leaves it alone (an over-broad 'any non-ASCII between
    digits -> .' rule turned '0.376±0.001' into the phantom multi-dot blob
    '0.376.0.001' and broke redaction on essentially every real ML paper).
    A genuine separator on the same surface is still caught."""
    paper, data = _mk_paper_and_data(tmp_path)
    manifest = RedactionManifest(values=(0.5,), spans=(), placeholder="[R]")
    # value±std with no target collision stages fine, ± preserved verbatim.
    paper.write_text("ETTh1 96 0.376±0.001 0.395±0.001 end\n", encoding="utf-8")
    staged = stage_arm_c(
        paper_txt=paper, data_dir=data, dest=tmp_path / "ok", redact=manifest
    )
    assert staged.paper is not None
    assert "±" in staged.paper.read_text(encoding="utf-8")
    assert find_leaks(staged.root, manifest) == []
    # A target written as value±std IS caught (the value token, not the ±).
    m373 = RedactionManifest(values=(0.373,), spans=(), placeholder="[R]")
    paper.write_text("ETTh1 96 0.373±0.001 end\n", encoding="utf-8")
    staged2 = stage_arm_c(
        paper_txt=paper, data_dir=data, dest=tmp_path / "caught", redact=m373
    )
    text = staged2.paper.read_text(encoding="utf-8")
    assert "0.373" not in text and "[R]" in text and "±0.001" in text


def test_unicode_decimal_separators_fail_closed(tmp_path: Path) -> None:
    """Codex [high], rounds 6-7 + round-8 self-review: fullwidth '．', Arabic
    '٫', and the European comma are decimal separators mapped to '.', so
    '０．３７３'/'٠٫٣٧٣'/'0,373' all read as the target; but the mapping is a
    focused ALLOWLIST (not 'any non-ASCII'), so '±'/'×'/'−' are preserved."""
    paper, data = _mk_paper_and_data(tmp_path)
    manifest = RedactionManifest(values=(0.373,), spans=(), placeholder="[R]")
    spellings = (
        "fullwidth ０．３７３ here",
        "arabic ٠٫٣٧٣ here",
        # Codex [high], round 7: the EUROPEAN DECIMAL COMMA — far more
        # common than any exotic separator — and the mixed-digit variant.
        "european MSE 0,373 here",
        "mixed ٠,٣٧٣ here",
    )
    for i, spelled in enumerate(spellings):
        paper.write_text(spelled + "\n", encoding="utf-8")
        with pytest.raises(StagingError, match="digit normalization"):
            stage_arm_c(
                paper_txt=paper,
                data_dir=data,
                dest=tmp_path / f"staged_{i}",
                redact=manifest,
            )

    # Thousands-comma prose without a matching target magnitude stays fine.
    paper.write_text("we sampled 1,000 items over 2,017 runs\n", encoding="utf-8")
    staged = stage_arm_c(
        paper_txt=paper, data_dir=data, dest=tmp_path / "staged_ok", redact=manifest
    )
    assert staged.paper is not None
    assert find_leaks(staged.root, manifest) == []


def test_tsv_matrix_normalizes_decimal_comma(tmp_path: Path) -> None:
    """Codex [high], round 8: a '.tsv' is TAB-delimited, so its comma is a
    decimal separator — a European-decimal reported value in a TSV data file
    must be detected (only comma-delimited '.csv' opts out of comma mapping).
    Two distinct targets in one data file trip the results-table-as-data
    guard fail-closed."""
    from ara_step2.staging import find_data_coincidences

    paper, data = _mk_paper_and_data(tmp_path)
    (data / "results.tsv").write_text("a\tb\n0,373\t0,410\n", encoding="utf-8")
    manifest = RedactionManifest(values=(0.373, 0.41), spans=(), placeholder="[R]")
    staged = tmp_path / "staged"
    staged.mkdir()
    (staged / "data").mkdir()
    (staged / "data" / "results.tsv").write_text(
        "a\tb\n0,373\t0,410\n", encoding="utf-8"
    )
    hits = find_data_coincidences(staged, manifest)
    assert len(hits) >= 2, hits  # both decimal-comma targets seen in the TSV
    # A comma-delimited CSV of the same content does NOT (comma = delimiter).
    (staged / "data" / "results.tsv").unlink()
    (staged / "data" / "results.csv").write_text("a,b\n0.5,0.6\n", encoding="utf-8")
    assert find_data_coincidences(staged, manifest) == []


def test_european_decimal_csv_cells_caught_per_cell(tmp_path: Path) -> None:
    """Codex [high], rounds 9 + 12: matrix data is scanned PER PARSED CELL
    with comma-as-decimal on, so a European-decimal cell is caught whether
    the file is semicolon-delimited OR a quoted comma export
    ('"0,373","0,410"') — the whole-file toggle missed the quoted case
    because the comma is BOTH delimiter and decimal. Structural delimiter
    commas are consumed by the parser, so adjacent columns never phantom-join."""
    from ara_step2.staging import find_data_coincidences

    staged = tmp_path / "staged"
    (staged / "data").mkdir(parents=True)
    manifest = RedactionManifest(values=(0.373, 0.41), spans=(), placeholder="[R]")
    for content in (
        "a;b\n0,373;0,410\n0,5;0,6\n",  # semicolon-delimited European
        '"a","b"\n"0,373","0,410"\n',  # quoted comma export (round 12)
    ):
        (staged / "data" / "results.csv").write_text(content, encoding="utf-8")
        assert len(find_data_coincidences(staged, manifest)) >= 2, content
    # A genuine comma-delimited numeric CSV: delimiter commas do NOT
    # phantom-join, and the plain-decimal targets are still caught as tokens.
    (staged / "data" / "results.csv").write_text(
        "x,y\n0.373,0.410\n0.5,0.6\n", encoding="utf-8"
    )
    assert len(find_data_coincidences(staged, manifest)) >= 2
    # ...but an unrelated comma-CSV with no target magnitudes is clean.
    (staged / "data" / "results.csv").write_text(
        "x,y\n1.5,2.6\n3.7,4.8\n", encoding="utf-8"
    )
    assert find_data_coincidences(staged, manifest) == []


def test_single_column_decimal_comma_csv_caught(tmp_path: Path) -> None:
    """Codex [high], round 15: a SINGLE-COLUMN European CSV escapes both passes
    — csv.Sniffer fails on a headered one (fallback split the lone '0,373') and
    sniffs a headerless one AS comma (splitting into '0'/'373'). Both are now
    caught: sniff-failure scans lines-as-cells, and a lone decimal-comma line
    is scanned regardless of how it was sniffed."""
    from ara_step2.staging import find_data_coincidences

    staged = tmp_path / "staged"
    (staged / "data").mkdir(parents=True)
    manifest = RedactionManifest(values=(0.373, 0.41), spans=(), placeholder="[R]")
    for content in ("mse\n0,373\n0,410\n", "0,373\n0,410\n"):  # header / headerless
        (staged / "data" / "r.csv").write_text(content, encoding="utf-8")
        assert len(find_data_coincidences(staged, manifest)) >= 2, content


def test_literal_span_matched_against_raw_not_normalized(tmp_path: Path) -> None:
    """Codex [medium], round 8: a literal span like '0,0' must be checked
    against the RAW staged text, not the normalized view (which would turn it
    into '0.0' and miss the exact bytes the agent sees). Spans are the exact-
    match escape hatch (e.g. a zero-valued cell)."""
    from ara_step2.staging import _scan_text

    manifest = RedactionManifest(values=(), spans=("0,0",), placeholder="[R]")
    # Raw-text span match: normalization would have turned '0,0' into '0.0'.
    assert "0,0" in _scan_text("cell 0,0 here", manifest)
    assert "0,0" not in _scan_text("cell 0.0 here", manifest)  # not the same span
    # A span in a PATH NAME cannot be rewritten, so it must fail closed — this
    # is the scan path the normalized-view bug would have silently passed.
    paper, data = _mk_paper_and_data(tmp_path)
    (data / "note_0,0.csv").write_text("v\n1\n", encoding="utf-8")
    with pytest.raises(StagingError):
        stage_arm_c(
            paper_txt=paper, data_dir=data, dest=tmp_path / "s", redact=manifest
        )


def test_ascii_target_with_unrelated_unicode_digit_stages_redacted(
    tmp_path: Path,
) -> None:
    """Codex [medium], round 5: the normalized scan must run on the REDACTED
    text, not the original — an ordinary ASCII target that redacts fine plus
    an unrelated Unicode digit on the same surface must not fail closed."""
    paper, data = _mk_paper_and_data(tmp_path)
    paper.write_text("MSE 0.373 reported; see section ２\n", encoding="utf-8")
    manifest = RedactionManifest(values=(0.373,), spans=(), placeholder="[R]")
    staged = stage_arm_c(
        paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
    )
    assert staged.paper is not None
    text = staged.paper.read_text(encoding="utf-8")
    assert "0.373" not in text and "[R]" in text and "２" in text
    assert find_leaks(staged.root, manifest) == []


def test_unicode_decimal_digits_without_target_pass_unchanged(tmp_path: Path) -> None:
    paper, data = _mk_paper_and_data(tmp_path)
    payload = "Arabic-Indic non-target: ٠.١٢٣\n"
    paper.write_text(payload, encoding="utf-8")
    manifest = RedactionManifest(values=(0.373,), spans=(), placeholder="[R]")
    staged = stage_arm_c(
        paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
    )
    assert staged.paper is not None
    assert staged.paper.read_text(encoding="utf-8") == payload
    assert find_leaks(staged.root, manifest) == []


def test_too_long_glued_numeric_run_fails_closed_without_target(
    tmp_path: Path,
) -> None:
    paper, data = _mk_paper_and_data(tmp_path)
    long_run = "1." * 101
    paper.write_text(f"bad extraction: {long_run}\n", encoding="utf-8")
    manifest = RedactionManifest(values=(0.373,), spans=(), placeholder="[R]")
    with pytest.raises(StagingError) as excinfo:
        stage_arm_c(
            paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
        )
    msg = str(excinfo.value)
    assert "paper.txt" in msg
    assert "too long to scan safely" in msg


def test_glued_grammar_matches_core_tokenizer_exactly(tmp_path: Path) -> None:
    """Codex [high], round 3: any hand-mirrored subset of the token grammar
    leaves a spelling reachable — the dotless double-exponent '1e31e3'
    (hiding 1e3 = 1000.0), the trailing-dot exponent '373.e+3' (= 373000.0),
    and bare-integer targets in glued runs. Fragments are now validated with
    _NUMERIC_TOKEN_RE itself, and 'glued' means: has a digit, is not ONE
    valid token."""
    from ara_step2.staging import _scan_text

    cases = [
        ("glued 1e31e3", 1000.0),
        ("glued 0.024373.e+3", 373000.0),
        ("range 2016-373x", 373.0),  # bare-integer target inside a glued run
        # Codex [high], round 4: a label glued DIRECTLY to a leading-dot run
        # must not let the lookbehind skip to a valid-token sub-run.
        ("MSE.0240.373", 0.373),
    ]
    for text, target in cases:
        manifest = RedactionManifest(values=(target,), spans=(), placeholder="[R]")
        assert _scan_text(text, manifest) != [], (text, target)

    # And end-to-end: redacted staging fails closed on the double-exponent.
    paper, data = _mk_paper_and_data(tmp_path)
    paper.write_text("bad extraction: 1e31e3\n", encoding="utf-8")
    manifest = RedactionManifest(values=(1000.0,), spans=(), placeholder="[R]")
    with pytest.raises(StagingError, match="1e31e3"):
        stage_arm_c(
            paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
        )


def test_leading_dot_glued_fragment_fails_closed(tmp_path: Path) -> None:
    """Codex [high], improvements round 2: '0.024.373' hides target 0.373 as
    the leading-dot spelling '.373' — a spelling the core tokenizer accepts,
    so the glue enumerator must reach it too (incl. the exponent form)."""
    from ara_step2.staging import _scan_text

    manifest = RedactionManifest(values=(0.373,), spans=(), placeholder="[R]")
    assert _scan_text("Table 0.024.373", manifest) != []

    paper, data = _mk_paper_and_data(tmp_path)
    for glued in ("row: 0.024.373 end", "row: 0.024.373e+0 end"):
        paper.write_text(glued + "\n", encoding="utf-8")
        with pytest.raises(StagingError, match="0\\.024\\.373"):
            stage_arm_c(
                paper_txt=paper,
                data_dir=data,
                dest=tmp_path / f"staged_{len(glued)}",
                redact=manifest,
            )


def test_three_dot_blob_containing_target_fails_redacted_staging(
    tmp_path: Path,
) -> None:
    paper, data = _mk_paper_and_data(tmp_path)
    paper.write_text("bad extraction: 0.10.3730.5\n", encoding="utf-8")
    manifest = RedactionManifest(values=(0.373,), spans=(), placeholder="[R]")
    with pytest.raises(StagingError, match="0\\.10\\.3730\\.5"):
        stage_arm_c(
            paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
        )


def test_redaction_boundaries_unchanged_for_single_dot_and_sign_cases(
    tmp_path: Path,
) -> None:
    paper, data = _mk_paper_and_data(tmp_path)
    paper.write_text(
        "keep 10.3764 and 0.376e-2; redact 3.76e-1 plus MSE-0.306\n",
        encoding="utf-8",
    )
    manifest = RedactionManifest(values=(0.376, 0.306), spans=(), placeholder="[R]")
    staged = stage_arm_c(
        paper_txt=paper, data_dir=data, dest=tmp_path / "staged", redact=manifest
    )
    text = staged.paper.read_text(encoding="utf-8") if staged.paper else ""
    assert "10.3764" in text
    assert "0.376e-2" in text
    assert "3.76e-1" not in text
    assert "MSE-0.306" not in text
    assert find_leaks(staged.root, manifest) == []


def test_intact_staging_does_not_scan_multidot_blobs(tmp_path: Path) -> None:
    paper, data = _mk_paper_and_data(tmp_path)
    paper.write_text("intact control keeps 0.0240.373 readable\n", encoding="utf-8")
    staged = stage_arm_c(paper_txt=paper, data_dir=data, dest=tmp_path / "staged")
    assert staged.paper is not None
    assert staged.paper.read_text(encoding="utf-8") == (
        "intact control keeps 0.0240.373 readable\n"
    )
