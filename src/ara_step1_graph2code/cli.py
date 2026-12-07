"""Command-line envelope for deterministic graph-to-code generation."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, TextIO

from . import (
    Anomaly,
    AttributionClient,
    ExecutionReport,
    FillClient,
    Provenance,
    generate,
    validate_execution,
)
from .pdf_wrapper import (
    generate_from_pdf,
    make_real_attribution_client,
    make_real_fill_client,
    make_real_pdf_analyst,
)

MODULE_SUFFIX = ".py"
REPORT_FILENAME = "anomaly_report.json"
PROVENANCE_FILENAME = "provenance.json"
SUMMARY_FILENAME = "corpus_summary.json"
EXECUTION_REPORT_FILENAME = "execution_report.json"


class CLIError(Exception):
    """An expected CLI failure that should be shown without a traceback."""


def main(argv: list[str] | None = None) -> int:
    """Run the graph2code CLI."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            return _generate_command(args, stderr=sys.stderr)
        if args.command == "batch":
            return _batch_command(args, stderr=sys.stderr)
        if args.command == "from-pdf":
            return _from_pdf_command(args, stderr=sys.stderr)
        if args.command == "validate-execution":
            return _validate_execution_command(args, stderr=sys.stderr)
    except CLIError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    parser.error("unknown command")
    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ara-step1-graph2code",
        description="Generate deterministic ARA graph-to-code scaffold artifacts.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate_parser = subparsers.add_parser(
        "generate",
        help="generate artifacts for one profile",
    )
    generate_parser.add_argument("profile", type=Path)
    generate_parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="directory where artifacts are written",
    )
    generate_parser.add_argument(
        "--report-only",
        action="store_true",
        help="write only anomaly_report.json and skip module/provenance output",
    )
    generate_parser.add_argument(
        "--fill",
        action="store_true",
        help="accepted for L1 fill; current CLI stays offline scaffold-only",
    )
    generate_parser.add_argument(
        "--attribute",
        action="store_true",
        help="accepted for anomaly attribution; current CLI stays flag-only",
    )

    batch_parser = subparsers.add_parser(
        "batch",
        help="generate per-profile artifacts for every JSON profile in a folder",
    )
    batch_parser.add_argument("profile_dir", type=Path)
    batch_parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help=(
            "directory where per-profile artifacts and corpus_summary.json are written"
        ),
    )
    batch_parser.add_argument(
        "--fill",
        action="store_true",
        help="accepted for L1 fill; current CLI stays offline scaffold-only",
    )
    batch_parser.add_argument(
        "--attribute",
        action="store_true",
        help="accepted for anomaly attribution; current CLI stays flag-only",
    )

    from_pdf_parser = subparsers.add_parser(
        "from-pdf",
        help="generate artifacts from a PDF through a gated analyst edge",
    )
    from_pdf_parser.add_argument("pdf", type=Path)
    from_pdf_parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="directory where profile and generated artifacts are written",
    )
    from_pdf_parser.add_argument(
        "--provider",
        choices=("gemini", "gpt"),
        default="gemini",
        help="real provider to use after --confirm-real-client",
    )
    from_pdf_parser.add_argument("--api-key", default=None)
    from_pdf_parser.add_argument("--model", default=None)
    from_pdf_parser.add_argument("--temperature", type=float, default=0.0)
    from_pdf_parser.add_argument(
        "--fill",
        action="store_true",
        help="use a real provider fill client after --confirm-real-client",
    )
    from_pdf_parser.add_argument(
        "--attribute",
        action="store_true",
        help="use a real provider attribution client after --confirm-real-client",
    )
    from_pdf_parser.add_argument(
        "--confirm-real-client",
        action="store_true",
        help="permit real SDK import, network/API use, and PDF upload",
    )

    validate_parser = subparsers.add_parser(
        "validate-execution",
        help="run a generated module with dry_run=False and write diagnostics",
    )
    validate_parser.add_argument("module", type=Path)
    validate_parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="directory where execution_report.json is written",
    )
    return parser


def _generate_command(args: argparse.Namespace, *, stderr: TextIO) -> int:
    profile_path = _existing_file(args.profile)
    output_dir = args.out_dir
    profile = _load_profile(profile_path)
    result = generate(
        profile,
        llm=_cli_fill_client(args.fill),
        attribution_client=_cli_attribution_client(args.attribute),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / REPORT_FILENAME
    _write_json(report_path, _anomalies_to_json(result.anomaly_report))

    if result.ir is None:
        _print_diagnostics(profile_path, result.anomaly_report, stderr=stderr)
        return 1

    if args.report_only:
        return 0

    if result.module_text is None:
        _write_provenance(output_dir / PROVENANCE_FILENAME, result.provenance)
        _print_diagnostics(profile_path, result.anomaly_report, stderr=stderr)
        return 1

    module_path = output_dir / f"{_artifact_stem(profile_path)}{MODULE_SUFFIX}"
    module_path.write_text(result.module_text, encoding="utf-8")
    _write_provenance(output_dir / PROVENANCE_FILENAME, result.provenance)
    return 0


def _batch_command(args: argparse.Namespace, *, stderr: TextIO) -> int:
    profile_dir = args.profile_dir
    if not profile_dir.is_dir():
        raise CLIError(f"profile directory does not exist: {profile_dir}")

    profile_paths = sorted(profile_dir.glob("*.json"), key=lambda path: path.name)
    if not profile_paths:
        raise CLIError(f"profile directory contains no JSON profiles: {profile_dir}")

    output_root = args.out_dir
    output_root.mkdir(parents=True, exist_ok=True)
    profile_summaries: list[dict[str, Any]] = []
    failed_count = 0
    generated_count = 0
    anomaly_kind_counts: Counter[str] = Counter()

    unique_stems = _unique_artifact_stems(profile_paths)
    for profile_path, unique_stem in zip(profile_paths, unique_stems, strict=True):
        profile_output_dir = output_root / unique_stem
        profile_output_dir.mkdir(parents=True, exist_ok=True)
        summary = _batch_one_profile(
            profile_path,
            profile_output_dir,
            artifact_stem=unique_stem,
            fill_enabled=args.fill,
            attribute_enabled=args.attribute,
            stderr=stderr,
        )
        profile_summaries.append(summary)
        anomaly_kind_counts.update(summary["anomaly_kind_counts"])
        if summary["status"] == "generated":
            generated_count += 1
        else:
            failed_count += 1

    corpus_summary = {
        "schema_version": 1,
        "profile_count": len(profile_paths),
        "generated_count": generated_count,
        "failed_count": failed_count,
        "anomaly_kind_counts": dict(sorted(anomaly_kind_counts.items())),
        "profiles": profile_summaries,
    }
    _write_json(output_root / SUMMARY_FILENAME, corpus_summary)
    return 1 if failed_count else 0


def _batch_one_profile(
    profile_path: Path,
    output_dir: Path,
    *,
    artifact_stem: str,
    fill_enabled: bool,
    attribute_enabled: bool,
    stderr: TextIO,
) -> dict[str, Any]:
    profile = _load_profile(profile_path)
    result = generate(
        profile,
        llm=_cli_fill_client(fill_enabled),
        attribution_client=_cli_attribution_client(attribute_enabled),
    )
    _write_json(output_dir / REPORT_FILENAME, _anomalies_to_json(result.anomaly_report))

    status = "generated"
    module_path: str | None = f"{artifact_stem}{MODULE_SUFFIX}"
    provenance_path: str | None = PROVENANCE_FILENAME

    if result.ir is None or result.module_text is None:
        status = "failed"
        module_path = None
        provenance_path = None
        _print_diagnostics(profile_path, result.anomaly_report, stderr=stderr)
    else:
        assert module_path is not None
        output_dir.joinpath(module_path).write_text(
            result.module_text,
            encoding="utf-8",
        )
        _write_provenance(output_dir / PROVENANCE_FILENAME, result.provenance)

    return {
        "profile_name": profile_path.name,
        "paper_id": _paper_id(profile),
        "status": status,
        "output_dir": output_dir.name,
        "module_path": module_path,
        "anomaly_report_path": REPORT_FILENAME,
        "provenance_path": provenance_path,
        "node_count": _node_count(profile),
        "anomaly_count": len(result.anomaly_report),
        "anomaly_kind_counts": _anomaly_kind_counts(result.anomaly_report),
    }


def _from_pdf_command(args: argparse.Namespace, *, stderr: TextIO) -> int:
    if not args.confirm_real_client:
        raise CLIError(
            "from-pdf requires --confirm-real-client to import provider SDKs, "
            "hit the network/API, and upload a PDF"
        )

    analyst = make_real_pdf_analyst(
        provider=args.provider,
        api_key=args.api_key,
        model=args.model,
        temperature=args.temperature,
    )
    result = generate_from_pdf(
        args.pdf,
        analyst=analyst,
        out_dir=args.out_dir,
        verbose=True,
        llm=_real_cli_fill_client(args),
        attribution_client=_real_cli_attribution_client(args),
    )
    if result.codegen_result.ir is None or result.codegen_result.module_text is None:
        _print_diagnostics(
            args.pdf,
            result.codegen_result.anomaly_report,
            stderr=stderr,
        )
        return 1
    return 0


def _validate_execution_command(args: argparse.Namespace, *, stderr: TextIO) -> int:
    module_path = _existing_file(args.module)
    report = validate_execution(module_path.read_text(encoding="utf-8"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.out_dir / EXECUTION_REPORT_FILENAME, asdict(report))
    if report.passed:
        return 0

    _print_execution_diagnostic(module_path, report, stderr=stderr)
    return 1


def _existing_file(path: Path) -> Path:
    if not path.is_file():
        raise CLIError(f"profile file does not exist: {path}")
    return path


def _load_profile(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CLIError(f"{path}: invalid JSON at line {exc.lineno}: {exc.msg}") from exc
    if not isinstance(loaded, dict):
        raise CLIError(f"{path}: profile JSON must be an object")
    return loaded


def _cli_fill_client(_fill_enabled: bool) -> FillClient | None:
    return None


def _cli_attribution_client(_attribute_enabled: bool) -> AttributionClient | None:
    return None


def _real_cli_fill_client(args: argparse.Namespace) -> FillClient | None:
    if not args.fill:
        return None
    return make_real_fill_client(
        provider=args.provider,
        api_key=args.api_key,
        model=args.model,
        temperature=args.temperature,
    )


def _real_cli_attribution_client(args: argparse.Namespace) -> AttributionClient | None:
    if not args.attribute:
        return None
    return make_real_attribution_client(
        provider=args.provider,
        api_key=args.api_key,
        model=args.model,
        temperature=args.temperature,
    )


def _write_provenance(path: Path, provenance: list[Provenance]) -> None:
    _write_json(path, [asdict(item) for item in provenance])


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        f"{json.dumps(value, indent=2, sort_keys=True)}\n",
        encoding="utf-8",
    )


def _anomalies_to_json(anomalies: list[Anomaly]) -> list[dict[str, Any]]:
    return [asdict(anomaly) for anomaly in anomalies]


def _print_diagnostics(
    profile_path: Path,
    anomalies: list[Anomaly],
    *,
    stderr: TextIO,
) -> None:
    if not anomalies:
        print(f"{profile_path}: generation failed", file=stderr)
        return
    for anomaly in anomalies:
        print(
            (f"{profile_path}: {anomaly.kind}: {anomaly.path}: {anomaly.message}"),
            file=stderr,
        )


def _print_execution_diagnostic(
    module_path: Path,
    report: ExecutionReport,
    *,
    stderr: TextIO,
) -> None:
    details = report.message or "execution validation failed"
    if report.exception_type:
        details = f"{report.exception_type}: {details}"
    print(f"{module_path}: {report.stage}: {details}", file=stderr)


def _artifact_stem(profile_path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9_]+", "_", profile_path.stem).strip("_")
    if not stem:
        return "profile"
    if stem[0].isdigit():
        return f"_{stem}"
    return stem


def _unique_artifact_stems(profile_paths: list[Path]) -> list[str]:
    next_suffix: dict[str, int] = {}
    used: set[str] = set()
    stems: list[str] = []
    for profile_path in profile_paths:
        base = _artifact_stem(profile_path)
        suffix = next_suffix.get(base, 1)
        candidate = base if suffix == 1 else f"{base}_{suffix}"
        while candidate in used:
            suffix += 1
            candidate = f"{base}_{suffix}"
        next_suffix[base] = suffix + 1
        used.add(candidate)
        stems.append(candidate)
    return stems


def _paper_id(profile: dict[str, Any]) -> str | None:
    paper_id = profile.get("paper_id")
    return paper_id if isinstance(paper_id, str) else None


def _node_count(profile: dict[str, Any]) -> int:
    return sum(
        len(nodes)
        for key in ("nodes_source", "nodes_process", "nodes_sink")
        if isinstance((nodes := profile.get(key)), list)
    )


def _anomaly_kind_counts(anomalies: list[Anomaly]) -> dict[str, int]:
    return dict(sorted(Counter(anomaly.kind for anomaly in anomalies).items()))


if __name__ == "__main__":
    raise SystemExit(main())
