"""Launch-gate tests for scripts/extract_v2.py resume semantics:
a valid existing output SKIPs, an invalid one
REFUSES (fails, no silent re-extract, no silent bless), and --force
re-extracts after moving the old dir to .bak.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "extract_v2.py"


def _load_extract_v2() -> ModuleType:
    spec = importlib.util.spec_from_file_location("extract_v2", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["extract_v2"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def ev2(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module = _load_extract_v2()
    key_file = tmp_path / "openai_key2"
    key_file.write_text("sk-test-not-a-real-key\n", encoding="utf-8")
    monkeypatch.setattr(module, "KEY_FILE", key_file)
    # Relative out path + redirected REPO exercises the real REPO-anchored
    # resolution (Codex 2026-07-22: absolute paths would mask a regression to
    # cwd-relative resolution, which could miss an existing output and start
    # a quota-spending extraction from an outside working directory).
    monkeypatch.setattr(module, "REPO", tmp_path)
    monkeypatch.setattr(
        module, "FIXTURES", {"linear": {"pdf": "unused.pdf", "out": "test_linear_v2"}}
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    return module


def _valid_output(module: ModuleType, out_dir: Path, model: str) -> None:
    out_dir.mkdir(parents=True)
    profile = out_dir / "profile.json"
    profile.write_text('{"metadata": {}}\n', encoding="utf-8")
    manifest = {
        "fixture": "linear",
        "model": model,
        "profile_sha256": hashlib.sha256(profile.read_bytes()).hexdigest(),
    }
    (out_dir / "extraction_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )


def _run_main(
    module: ModuleType, monkeypatch: pytest.MonkeyPatch, *argv: str
) -> tuple[int, list[str]]:
    calls: list[str] = []

    def fake_extract_one(
        name: str, spec: dict[str, str], model: str, api_key: str
    ) -> bool:
        calls.append(name)
        return True

    monkeypatch.setattr(module, "_extract_one", fake_extract_one)
    monkeypatch.setattr(sys, "argv", ["extract_v2.py", *argv])
    return module.main(), calls


def test_valid_existing_output_skips(
    ev2: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = ev2.REPO / ev2.FIXTURES["linear"]["out"]
    _valid_output(ev2, out_dir, ev2.DEFAULT_MODEL)
    rc, calls = _run_main(ev2, monkeypatch)
    assert rc == 0
    assert calls == [], "valid output must be skipped, not re-extracted"
    assert out_dir.is_dir() and not (out_dir.parent / (out_dir.name + ".bak")).exists()


@pytest.mark.parametrize(
    "corruption", ["missing_manifest", "hash_mismatch", "model_mismatch"]
)
def test_invalid_existing_output_refuses(
    ev2: ModuleType, monkeypatch: pytest.MonkeyPatch, corruption: str
) -> None:
    out_dir = ev2.REPO / ev2.FIXTURES["linear"]["out"]
    _valid_output(ev2, out_dir, ev2.DEFAULT_MODEL)
    manifest_path = out_dir / "extraction_manifest.json"
    if corruption == "missing_manifest":
        manifest_path.unlink()
    elif corruption == "hash_mismatch":
        (out_dir / "profile.json").write_text('{"metadata": {"edited": 1}}\n')
    else:
        manifest = json.loads(manifest_path.read_text())
        manifest["model"] = "gpt-4.1-mini"
        manifest_path.write_text(json.dumps(manifest))
    rc, calls = _run_main(ev2, monkeypatch)
    assert rc == 1, f"{corruption}: an invalid dir must fail, not pass"
    assert calls == [], f"{corruption}: must refuse to re-extract without --force"
    assert out_dir.is_dir(), f"{corruption}: the existing dir must be left in place"


def test_force_moves_aside_and_re_extracts(
    ev2: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = ev2.REPO / ev2.FIXTURES["linear"]["out"]
    _valid_output(ev2, out_dir, ev2.DEFAULT_MODEL)
    marker = (out_dir / "profile.json").read_text()
    rc, calls = _run_main(ev2, monkeypatch, "--force")
    assert rc == 0
    assert calls == ["linear"]
    bak = out_dir.parent / (out_dir.name + ".bak")
    assert bak.is_dir() and (bak / "profile.json").read_text() == marker


def test_missing_output_extracts_fresh(
    ev2: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    rc, calls = _run_main(ev2, monkeypatch)
    assert rc == 0
    assert calls == ["linear"]


def test_skip_and_refuse_work_without_a_key_file(
    ev2: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume paths must not require credentials: only an actual extraction
    reads the key (a valid output on a key-less machine must SKIP, and an
    invalid one must reach the refusal, not a FileNotFoundError)."""
    monkeypatch.setattr(ev2, "KEY_FILE", ev2.REPO / "no_such_key_file")
    out_dir = ev2.REPO / ev2.FIXTURES["linear"]["out"]
    _valid_output(ev2, out_dir, ev2.DEFAULT_MODEL)
    rc, calls = _run_main(ev2, monkeypatch)
    assert (rc, calls) == (0, [])
    (out_dir / "extraction_manifest.json").unlink()
    rc, calls = _run_main(ev2, monkeypatch)
    assert (rc, calls) == (1, [])


def test_other_model_without_force_is_refused(
    ev2: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit) as exc:
        _run_main(ev2, monkeypatch, "--model", "gpt-5.2")
    assert exc.value.code == 2
