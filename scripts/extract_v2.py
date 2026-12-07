#!/usr/bin/env python3
"""Extraction v2: regenerate fixture profiles with a frontier model.

Re-extracts fixture profiles with a stronger model while recording the
extraction model as a treatment (`metadata.extraction_model`).

Uses ONLY the frozen Step-1 public API (make_real_pdf_analyst wraps the
upstream analyst in-process, so prompts/schema/query-order are upstream's,
byte-identical). Never edits the frozen tree.

Each fixture extracts into a temporary sibling directory and is atomically
promoted (os.rename) only after the profile validates, so a killed or failed
run leaves no half-written output dir; an existing valid output is refused
without --force. A provenance
manifest (extraction_manifest.json) pins the PDF SHA-256, the raw and
projected profile SHA-256, the model, the omitted temperature, and the
upstream module SHA-256, so the campaign can verify every staged D/E profile
against it before accepting results.

    uv run python scripts/extract_v2.py [--model MODEL_NAME] [--only kore]

The API key is read from a local key file (never printed).
Temperature is omitted (None): reasoning models reject the parameter, and
upstream's own GPT path omits it for them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ara_step1_graph2code.pdf_wrapper import (  # noqa: E402
    generate_from_pdf,
    make_real_pdf_analyst,
)
from ara_step2.staging import project_profile  # noqa: E402

DEFAULT_MODEL = "gpt-5.6-sol"
KEY_FILE = Path.home() / "openai_key2"
UPSTREAM_MODULE = (
    REPO / "upstream_ara" / "src" / "ara_pipeline" / "online_llm_pipelines.py"
)

FIXTURES: dict[str, dict[str, str]] = {
    "linear": {
        "pdf": "fixtures/step2_pdfs/arxiv_2403.14587.pdf",
        "out": "out/test_linear_2403_v2",
    },
    "dlinear": {
        "pdf": "fixtures/step2_pdfs/arxiv_2205.13504.pdf",
        "out": "out/test_dlinear_2205_v2",
    },
    "freqlite": {
        "pdf": "fixtures/step2_pdfs/arxiv_2606.01339.pdf",
        "out": "out/test_freqlite_2606_v2",
    },
    "sgai": {
        "pdf": "fixtures/step2_pdfs/arxiv_2606.28444.pdf",
        "out": "out/test_sgai_2606_v2",
    },
    "kore": {
        # kore never appeared on arXiv's public PDF endpoint under this id;
        # its original source PDF survives in the run tree.
        "pdf": "out/step2_runs/kore_2606_23575/kore_2606_23575.pdf",
        "out": "out/test_kore_2606_v2",
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_one(name: str, spec: dict[str, str], model: str, api_key: str) -> bool:
    pdf = REPO / spec["pdf"]
    out_dir = REPO / spec["out"]
    if not pdf.is_file():
        print(f"[{name}] FAIL: missing PDF {pdf}")
        return False
    tmp_dir = out_dir.parent / (out_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    print(f"[{name}] extracting {pdf.name} with {model} ...", flush=True)
    analyst = make_real_pdf_analyst(
        provider="gpt", api_key=api_key, model=model, temperature=None
    )
    try:
        generate_from_pdf(pdf, analyst=analyst, out_dir=tmp_dir, verbose=True)
        profile = json.loads((tmp_dir / "profile.json").read_text(encoding="utf-8"))
        recorded = profile["metadata"].get("extraction_model")
        if recorded != model:
            raise RuntimeError(
                f"profile records extraction_model={recorded!r}, expected {model!r}"
            )
        # The projection must succeed NOW: a v2 profile whose identity keys
        # moved would fail arm-D staging later, so fail the extraction here.
        project_profile(profile)
        manifest = {
            "fixture": name,
            "model": model,
            "temperature": None,
            "pdf": spec["pdf"],
            "pdf_sha256": _sha256(pdf),
            "profile_sha256": _sha256(tmp_dir / "profile.json"),
            # Must match the bytes stage_arm_d/e actually write: the staging
            # serializer is json.dumps(..., indent=2) plus a trailing newline
            # (staging._write_projected_profile). Keep in lockstep.
            "projected_profile_sha256": hashlib.sha256(
                (
                    json.dumps(project_profile(profile), indent=2, sort_keys=False)
                    + "\n"
                ).encode()
            ).hexdigest(),
            "upstream_module_sha256": _sha256(UPSTREAM_MODULE),
        }
        (tmp_dir / "extraction_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    except Exception as exc:  # one paper must not sink the batch
        print(f"[{name}] FAIL: {type(exc).__name__}: {exc}")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return False
    tmp_dir.rename(out_dir)
    print(f"[{name}] OK -> {out_dir}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--only", choices=sorted(FIXTURES), default=None)
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-extract over an existing output dir (moves it to .bak first)",
    )
    args = parser.parse_args()

    if args.model != DEFAULT_MODEL and not args.force:
        # The v2 namespace is pinned to the settled model (ADR-0010); an
        # accidental other-model run would silently mix treatments.
        parser.error(
            f"--model {args.model!r} would write the {DEFAULT_MODEL} v2 "
            "namespace; pass --force if this is a deliberate override"
        )

    # Read lazily so SKIP/REFUSE resume paths work on a machine without the
    # key (Codex 2026-07-22): only an actual extraction needs credentials.
    api_key: str | None = None

    targets = {args.only: FIXTURES[args.only]} if args.only else FIXTURES
    failures: list[str] = []
    for name, spec in targets.items():
        out_dir = REPO / spec["out"]
        if out_dir.exists():
            if not args.force:
                # Skip only a VALID existing output: manifest present, model
                # matches, and the recorded profile hash still matches disk
                # (Codex 2026-07-22: a bare existence check would bless a
                # torn or hand-edited dir).
                manifest_path = out_dir / "extraction_manifest.json"
                profile_path = out_dir / "profile.json"
                ok = False
                if manifest_path.is_file() and profile_path.is_file():
                    recorded = json.loads(manifest_path.read_text())
                    ok = recorded.get("model") == args.model and recorded.get(
                        "profile_sha256"
                    ) == _sha256(profile_path)
                if ok:
                    print(f"[{name}] SKIP: valid {out_dir} (model {args.model})")
                    continue
                print(
                    f"[{name}] FAIL: {out_dir} exists but does not validate "
                    "(missing/mismatched manifest); --force to re-extract"
                )
                failures.append(name)
                continue
            bak = out_dir.parent / (out_dir.name + ".bak")
            if bak.exists():
                shutil.rmtree(bak)
            out_dir.rename(bak)
            print(f"[{name}] existing output moved to {bak}")
        if api_key is None:
            api_key = (
                KEY_FILE.read_text(encoding="utf-8").strip().splitlines()[0].strip()
            )
        if not _extract_one(name, spec, args.model, api_key):
            failures.append(name)

    if failures:
        print(f"FAILED fixtures: {', '.join(failures)}")
        return 1
    print("all extractions complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
