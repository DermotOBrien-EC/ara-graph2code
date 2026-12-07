"""Graph-to-code walking skeleton for ARA Step 1.

The public API intentionally stays small while the v1 scaffold grows:
``generate`` validates a PaperProfile-like dict, loads the canonical ARA graph
builder by file path, and emits a deterministic dry-run module.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import keyword
import re
import sys
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Protocol, cast

__version__ = "1.0.0"

Profile = dict[str, Any]
BuildGraph = Callable[[Profile], object]

_REFERENCE_RELPATH = Path("src") / "ara_pipeline" / "repro_scoring.py"
_PROJECT_REFERENCE_RELPATH = Path("upstream_ara") / _REFERENCE_RELPATH
_REFERENCE_MODULE_NAME = "_ara_step1_graph2code_repro_scoring"
_PROVIDER_SDK_MODULES = (
    "google.genai",
    "google.generativeai",
    "openai",
)
_ANOMALY_KIND_ORDER = (
    "dangling_process_input",
    "unresolved_sink_input",
    "dropped_sink_input",
    "orphan_node",
    "unconsumed_source",
    "unproduced_sink",
    "dead_end_outcome",
    "cycle",
    "empty_inputs",
    "empty_outcomes",
    "normalization_mismatch",
    "duplicate_node_id",
    "duplicate_identifier",
    "duplicate_producer",
    "stage_crossing_collision",
)
_ANOMALY_KIND_RANK = {kind: index for index, kind in enumerate(_ANOMALY_KIND_ORDER)}
_FILL_CACHE: dict[str, str] = {}
_ATTRIBUTION_CACHE: dict[str, str] = {}


@dataclass(frozen=True, slots=True)
class Anomaly:
    """A structured generation diagnostic."""

    id: str
    kind: str
    path: str
    message: str
    node_ids: list[str]
    label: str | None = None
    evidence: list[str] | None = None
    attribution: str | None = None


@dataclass(frozen=True, slots=True)
class Provenance:
    """Where a generated node body came from."""

    node_id: str
    origin: str
    relied_on: list[str]
    source_quote: str


@dataclass(frozen=True, slots=True)
class FillRequest:
    """Stable request passed to an injected L1 fill client."""

    paper_id: str | None
    node_id: str
    kind: str
    name: str
    input_labels: tuple[str, ...]
    output_labels: tuple[str, ...]
    source_quote: str
    tools_mentioned: object
    parameters_mentioned: object
    relied_on: tuple[str, ...]


class FillClient(Protocol):
    """Protocol for the optional evidence-gated node-fill layer."""

    def fill_node(self, request: FillRequest) -> str:
        """Return a deterministic body marker for a gated node."""
        ...


@dataclass(frozen=True, slots=True)
class AttributionRequest:
    """Stable request passed to an injected anomaly attribution client."""

    paper_id: str | None
    anomaly_id: str
    kind: str
    path: str
    message: str
    node_ids: tuple[str, ...]
    label: str | None
    evidence: tuple[str, ...]


class AttributionClient(Protocol):
    """Protocol for the optional anomaly attribution layer."""

    def classify_anomaly(self, request: AttributionRequest) -> str:
        """Return ``paper`` or ``pipeline`` for one anomaly."""
        ...


@dataclass(frozen=True, slots=True)
class IRLabel:
    """A profile label in raw, graph-matching, and Python-identifier forms."""

    raw: str
    canonical: str
    identifier: str
    declaration_index: int


@dataclass(frozen=True, slots=True)
class IRNode:
    """One source, process, experiment, or sink in generated-code order."""

    node_id: str
    kind: str
    name: str
    func_name: str
    inputs: list[IRLabel]
    outputs: list[IRLabel]
    body_origin: str
    source_quote: str
    declaration_index: int
    anomaly_ids: list[str]
    body_text: str | None = None
    fill_relied_on: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class IREdge:
    """Label-level dataflow from a producer node to a consumer node."""

    producer_node_id: str | None
    label: IRLabel
    consumer_node_id: str


@dataclass(frozen=True, slots=True)
class IR:
    """Intermediate representation for deterministic scaffold rendering."""

    nodes: list[IRNode]
    execution_edges: list[IREdge]
    declared_label_edges: list[IREdge]
    order: list[str]
    graph_node_count: int

    @property
    def node_ids(self) -> list[str]:
        """Backwards-compatible node id list from the richer IR."""

        return [node.node_id for node in self.nodes]


@dataclass(frozen=True, slots=True)
class CodegenResult:
    """The stable top-level result envelope."""

    ir: IR | None
    module_text: str | None
    anomaly_report: list[Anomaly]
    provenance: list[Provenance]


@dataclass(frozen=True, slots=True)
class ExecutionReport:
    """Structured Step-2 execution validation result."""

    passed: bool
    stage: str
    exception_type: str | None = None
    message: str | None = None
    result_repr: str | None = None
    schema_version: int = 1


def load_build_graph(upstream_root: str | Path | None = None) -> BuildGraph:
    """Load the canonical ``repro_scoring.build_graph`` without importing ARA.

    ``upstream_root`` may point either to the ``upstream_ara`` checkout itself or
    to this project root containing ``upstream_ara``.
    """

    reference_path = _resolve_reference_path(upstream_root)
    spec = importlib.util.spec_from_file_location(
        _REFERENCE_MODULE_NAME,
        reference_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load import spec for {reference_path}")

    module = importlib.util.module_from_spec(spec)
    previous_module = sys.modules.get(_REFERENCE_MODULE_NAME)
    sys.modules[_REFERENCE_MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous_module is None:
            sys.modules.pop(_REFERENCE_MODULE_NAME, None)
        else:
            sys.modules[_REFERENCE_MODULE_NAME] = previous_module

    build_graph = getattr(module, "build_graph", None)
    if not callable(build_graph):
        raise ImportError(f"{reference_path} does not expose callable build_graph")
    return cast(BuildGraph, build_graph)


def generate(
    profile: Profile,
    *,
    upstream_root: str | Path | None = None,
    llm: object | None = None,
    attribution_client: object | None = None,
) -> CodegenResult:
    """Generate a deterministic stub module from a profile dict."""

    anomalies = _preflight(profile)
    if anomalies:
        return CodegenResult(
            ir=None,
            module_text=None,
            anomaly_report=anomalies,
            provenance=[],
        )

    graph = load_build_graph(upstream_root)(profile)
    ir = build_ir(profile, graph)
    if llm is not None:
        ir = _apply_fills(profile, ir, cast(FillClient, llm))
    provenance = [
        Provenance(
            node_id=node.node_id,
            origin=node.body_origin,
            relied_on=_provenance_relied_on_fields(node),
            source_quote=node.source_quote,
        )
        for node in ir.nodes
    ]
    anomaly_report = _detect_anomalies_from_ir(profile, ir)
    if attribution_client is not None:
        anomaly_report = _apply_attributions(
            profile,
            anomaly_report,
            cast(AttributionClient, attribution_client),
        )
    is_non_executable = any(
        anomaly.kind == "duplicate_producer" for anomaly in anomaly_report
    )
    return CodegenResult(
        ir=ir,
        module_text=None if is_non_executable else render_module(ir),
        anomaly_report=anomaly_report,
        provenance=provenance,
    )


def detect_anomalies(profile: Profile, graph: object) -> list[Anomaly]:
    """Return deterministic graph anomaly diagnostics for a profile and graph."""

    anomalies = _preflight(profile)
    if anomalies:
        return anomalies
    ir = build_ir(profile, graph)
    return _detect_anomalies_from_ir(profile, ir)


def build_ir(profile: Profile, graph: object) -> IR:
    """Build the deterministic label-level IR from a preflighted profile."""

    label_ids = _LabelIdentifierAllocator()
    func_ids = _UniqueIdentifierAllocator()
    records = _ordered_node_records(profile)
    graph_edges = _graph_edge_set(graph)

    declared_inputs: dict[str, list[IRLabel]] = {}
    outputs: dict[str, list[IRLabel]] = {}
    outcome_producers: dict[str, list[tuple[str, IRLabel]]] = {}
    source_ids = {
        record.node_id
        for record in records
        if record.kind == "source" and record.node_id is not None
    }
    sink_ids = {
        record.node_id
        for record in records
        if record.kind == "sink" and record.node_id is not None
    }

    for record in records:
        if record.node_id is None:
            continue
        if record.kind == "source":
            outputs[record.node_id] = [
                _make_label(
                    record.node_id,
                    canonical=record.node_id,
                    declaration_index=0,
                    allocator=label_ids,
                )
            ]
            declared_inputs[record.node_id] = []
            continue
        if record.kind in {"method", "experiment"}:
            input_labels = [
                _make_label(
                    raw,
                    canonical=_norm_label(raw),
                    declaration_index=index,
                    allocator=label_ids,
                )
                for index, raw in enumerate(_str_list(record.node.get("input_ids")))
            ]
            output_labels = [
                _make_label(
                    raw,
                    canonical=_norm_label(raw),
                    declaration_index=index,
                    allocator=label_ids,
                )
                for index, raw in enumerate(_str_list(record.node.get("outcomes")))
            ]
            declared_inputs[record.node_id] = input_labels
            outputs[record.node_id] = output_labels
            for label in output_labels:
                outcome_producers.setdefault(label.canonical, []).append(
                    (record.node_id, label)
                )
            continue

        declared_inputs[record.node_id] = [
            _make_label(
                raw,
                canonical=_norm_label(raw),
                declaration_index=index,
                allocator=label_ids,
            )
            for index, raw in enumerate(_str_list(record.node.get("input_ids")))
        ]
        outputs[record.node_id] = [
            _make_label(
                record.node_id,
                canonical=record.node_id,
                declaration_index=0,
                allocator=label_ids,
            )
        ]

    execution_edges = _build_execution_edges(
        records=records,
        graph_edges=graph_edges,
        declared_inputs=declared_inputs,
        outputs=outputs,
        outcome_producers=outcome_producers,
        source_ids=source_ids,
        sink_ids=sink_ids,
    )
    declared_label_edges = _build_declared_label_edges(
        records=records,
        declared_inputs=declared_inputs,
        outputs=outputs,
        outcome_producers=outcome_producers,
        source_ids=source_ids,
        sink_ids=sink_ids,
    )

    execution_inputs: dict[str, list[IRLabel]] = {}
    for edge in execution_edges:
        execution_inputs.setdefault(edge.consumer_node_id, []).append(edge.label)

    nodes = [
        IRNode(
            node_id=record.node_id,
            kind=record.kind,
            name=_node_name(record.node, record.node_id),
            func_name=func_ids.allocate(record.node_id),
            inputs=execution_inputs.get(record.node_id, []),
            outputs=outputs.get(record.node_id, []),
            body_origin="stub",
            source_quote=str(record.node.get("source_quote", "")),
            declaration_index=record.declaration_index,
            anomaly_ids=[f"stub:{record.node_id}"],
        )
        for record in records
        if record.node_id is not None
    ]
    return IR(
        nodes=nodes,
        execution_edges=execution_edges,
        declared_label_edges=declared_label_edges,
        order=_stable_topological_order(nodes, execution_edges),
        graph_node_count=_graph_node_count(graph),
    )


def render_module(ir: IR) -> str:
    """Render a deterministic, readable Python stub module from the IR."""

    lines = [
        '"""Generated ARA graph-to-code scaffold."""',
        "",
        "",
        "class Artifact:",
        "    def __init__(self, label, producer, inputs=None):",
        "        self.label = label",
        "        self.producer = producer",
        "        self.inputs = dict(inputs or {})",
        "",
        "    def __repr__(self):",
        "        return (",
        '            "Artifact("',
        '            f"label={self.label!r}, producer={self.producer!r}, "',
        '            f"inputs={self.inputs!r})"',
        "        )",
        "",
        "",
        "class DryRunResult(dict):",
        "    def __iter__(self):",
        "        return self['executed_node_ids'].__iter__()",
        "",
        "    def keys(self):",
        "        return self['node_outputs'].keys()",
        "",
        "    def values(self):",
        "        return self['node_outputs'].values()",
        "",
        "    def items(self):",
        "        return self['node_outputs'].items()",
        "",
        "",
    ]
    for node in ir.nodes:
        lines.extend(_render_function(node))
        lines.append("")
        lines.append("")

    lines.extend(
        [
            "def run(*, dry_run=True):",
            "    if not dry_run:",
            "        raise NotImplementedError(",
            "            'generated scaffold only supports dry_run=True'",
            "        )",
        ]
    )
    cycle_anomaly = _cycle_anomaly(ir)
    if cycle_anomaly is not None:
        lines.extend(
            [
                "    raise RuntimeError(",
                f"        'workflow graph cycle prevents dry-run: {cycle_anomaly.id}'",
                "    )",
                "",
            ]
        )
        return "\n".join(lines)

    by_id = {node.node_id: node for node in ir.nodes}
    lines.extend(
        [
            "    _ara_artifacts_by_label = {}",
            "    _ara_artifacts_by_canonical = {}",
            "    _ara_node_inputs = {}",
            "    _ara_node_outputs = {}",
            "    _ara_sink_outputs = {}",
        ]
    )
    for node_id in ir.order:
        node = by_id[node_id]
        lines.extend(_render_run_node(node))
    lines.extend(
        [
            "    _ara_result = DryRunResult({",
            "        'executed_node_ids': [",
        ]
    )
    for node_id in ir.order:
        lines.append(f"            {node_id!r},")
    lines.extend(
        [
            "        ],",
            "        'node_inputs': _ara_node_inputs,",
            "        'node_outputs': _ara_node_outputs,",
            "        'sink_outputs': _ara_sink_outputs,",
            "        'artifacts_by_label': _ara_artifacts_by_label,",
            "    })",
            "    _ara_result.update(_ara_node_outputs)",
            "    return _ara_result",
            "",
        ]
    )
    return "\n".join(lines)


def dry_run(module_text: str) -> dict[str, Any]:
    """Execute generated module text in memory and call ``run(dry_run=True)``."""

    namespace: dict[str, Any] = {
        "__builtins__": _execution_builtins(),
        "__name__": "_ara_step1_graph2code_generated",
    }
    exec(  # noqa: S102 - required to dry-run generated in-memory module text.
        compile(module_text, "<ara_step1_graph2code.generated>", "exec"),
        namespace,
    )
    run_func = namespace.get("run")
    if not callable(run_func):
        raise ValueError("generated module does not expose callable run")
    runner = cast(Callable[..., object], run_func)
    return cast(dict[str, Any], runner(dry_run=True))


def validate_execution(module_text: str) -> ExecutionReport:
    """Execute module text in-process and report ``run(dry_run=False)`` diagnostics.

    This is a validation harness, not an isolation boundary. It intentionally
    keeps the same constrained namespace as the existing generated-module
    dry-run helper.
    """

    try:
        code = compile(module_text, "<ara_step1_graph2code.execution>", "exec")
    except Exception as exc:
        return _execution_failure("compile", exc)

    namespace: dict[str, Any] = {
        "__builtins__": _execution_builtins(),
        "__name__": "_ara_step1_graph2code_execution",
    }
    try:
        exec(code, namespace)  # noqa: S102 - required for in-process validation.
    except Exception as exc:
        return _execution_failure("import", exc)

    run_func = namespace.get("run")
    if not callable(run_func):
        return ExecutionReport(
            passed=False,
            stage="missing_run",
            exception_type="MissingRunError",
            message="module does not expose callable run",
        )

    try:
        result = cast(Callable[..., object], run_func)(dry_run=False)
    except Exception as exc:
        return _execution_failure("run", exc)

    return ExecutionReport(
        passed=True,
        stage="run",
        result_repr=repr(result),
    )


def _execution_failure(stage: str, exc: Exception) -> ExecutionReport:
    return ExecutionReport(
        passed=False,
        stage=stage,
        exception_type=type(exc).__name__,
        message=str(exc),
    )


def _execution_builtins() -> dict[str, object]:
    return {
        "__build_class__": __build_class__,
        "AssertionError": AssertionError,
        "bool": bool,
        "dict": dict,
        "Exception": Exception,
        "NotImplementedError": NotImplementedError,
        "object": object,
        "repr": repr,
        "RuntimeError": RuntimeError,
        "str": str,
        "TypeError": TypeError,
        "ValueError": ValueError,
    }


@dataclass(frozen=True, slots=True)
class _NodeRecord:
    kind: str
    node_id: str | None
    declaration_index: int
    node: Profile


class _UniqueIdentifierAllocator:
    def __init__(self) -> None:
        self._used: dict[str, int] = {}

    def allocate(self, raw: str) -> str:
        base = _slug_identifier(raw)
        count = self._used.get(base, 0) + 1
        self._used[base] = count
        if count == 1:
            return base
        return f"{base}_{count}"


class _LabelIdentifierAllocator:
    def __init__(self) -> None:
        self._unique = _UniqueIdentifierAllocator()
        self._by_raw: dict[str, str] = {}

    def identifier_for(self, raw: str) -> str:
        identifier = self._by_raw.get(raw)
        if identifier is None:
            identifier = self._unique.allocate(raw)
            self._by_raw[raw] = identifier
        return identifier


def _resolve_reference_path(upstream_root: str | Path | None) -> Path:
    if upstream_root is not None:
        root = Path(upstream_root).expanduser().resolve(strict=False)
        candidates = (
            root / _REFERENCE_RELPATH,
            root / _PROJECT_REFERENCE_RELPATH,
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(
            f"Could not find upstream_ara/src/ara_pipeline/repro_scoring.py from {root}"
        )

    for parent in Path(__file__).resolve().parents:
        candidate = parent / _PROJECT_REFERENCE_RELPATH
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        "Could not locate upstream_ara/src/ara_pipeline/repro_scoring.py"
    )


def _preflight(profile: object) -> list[Anomaly]:
    anomalies: list[Anomaly] = []
    if not isinstance(profile, dict):
        return [
            _preflight_anomaly(
                "profile_type",
                "$",
                "profile must be a dict",
            )
        ]

    for key in ("nodes_source", "nodes_process", "nodes_sink"):
        if not isinstance(profile.get(key), list):
            anomalies.append(
                _preflight_anomaly(
                    "top_level_list",
                    key,
                    f"{key} must be a list",
                )
            )
    if anomalies:
        return anomalies

    for section in ("nodes_source", "nodes_process", "nodes_sink"):
        nodes = cast(list[object], profile[section])
        for index, node_obj in enumerate(nodes):
            node_path = f"{section}[{index}]"
            if not isinstance(node_obj, dict):
                anomalies.append(
                    _preflight_anomaly(
                        "node_type",
                        node_path,
                        "node must be a dict",
                    )
                )
                continue

            node = cast(dict[str, object], node_obj)
            node_ids = _node_ids(node)
            if not isinstance(node.get("node_id"), str) or not node.get("node_id"):
                anomalies.append(
                    _preflight_anomaly(
                        "node_id",
                        f"{node_path}.node_id",
                        "node_id must be a non-empty string",
                        node_ids=node_ids,
                    )
                )

            if section == "nodes_process":
                for field in ("input_ids", "outcomes"):
                    if not _is_str_list(node.get(field)):
                        anomalies.append(
                            _preflight_anomaly(
                                "string_list",
                                f"{node_path}.{field}",
                                f"{field} must be a list of strings",
                                node_ids=node_ids,
                            )
                        )
            elif (
                section == "nodes_sink"
                and "input_ids" in node
                and not _is_str_list(node.get("input_ids"))
            ):
                anomalies.append(
                    _preflight_anomaly(
                        "string_list",
                        f"{node_path}.input_ids",
                        "input_ids must be a list of strings",
                        node_ids=node_ids,
                    )
                )
    return anomalies


def _preflight_anomaly(
    suffix: str,
    path: str,
    message: str,
    *,
    node_ids: list[str] | None = None,
) -> Anomaly:
    return Anomaly(
        id=f"preflight:{path}",
        kind=f"preflight.{suffix}",
        path=path,
        message=message,
        node_ids=node_ids or [],
        evidence=[],
    )


def _is_str_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _node_ids(node: dict[str, object]) -> list[str]:
    node_id = node.get("node_id")
    return [node_id] if isinstance(node_id, str) and node_id else []


def _iter_profile_nodes(profile: Profile) -> Iterator[tuple[str, Profile]]:
    for section in ("nodes_source", "nodes_process", "nodes_sink"):
        for node in profile[section]:
            yield section, cast(Profile, node)


def _relied_on_fields(section: str) -> list[str]:
    if section == "source":
        return ["node_id", "name", "source_quote"]
    if section in {"method", "experiment"}:
        return [
            "node_id",
            "process_type",
            "name",
            "input_ids",
            "outcomes",
            "source_quote",
        ]
    return ["node_id", "name", "input_ids", "source_quote"]


def _provenance_relied_on_fields(node: IRNode) -> list[str]:
    if node.body_origin == "llm":
        return list(node.fill_relied_on)
    return _relied_on_fields(node.kind)


def _apply_fills(profile: Profile, ir: IR, llm: FillClient) -> IR:
    records_by_id: dict[str, _NodeRecord] = {}
    for record in _ordered_node_records(profile):
        if record.node_id is not None:
            records_by_id.setdefault(record.node_id, record)

    filled_nodes: list[IRNode] = []
    for node in ir.nodes:
        profile_record = records_by_id.get(node.node_id)
        request = _fill_request(
            profile, node, profile_record.node if profile_record else {}
        )
        if request is None:
            filled_nodes.append(node)
            continue
        filled_nodes.append(
            replace(
                node,
                body_origin="llm",
                anomaly_ids=[f"llm:{node.node_id}"],
                body_text=_cached_fill_body(llm, request),
                fill_relied_on=request.relied_on,
            )
        )
    return replace(ir, nodes=filled_nodes)


def _fill_request(
    profile: Profile,
    node: IRNode,
    profile_node: Profile,
) -> FillRequest | None:
    relied_on = _fill_gate_fields(profile_node)
    if not relied_on:
        return None
    paper_id = profile.get("paper_id")
    return FillRequest(
        paper_id=paper_id if isinstance(paper_id, str) else None,
        node_id=node.node_id,
        kind=node.kind,
        name=node.name,
        input_labels=tuple(label.raw for label in node.inputs),
        output_labels=tuple(label.raw for label in node.outputs),
        source_quote=node.source_quote,
        tools_mentioned=profile_node.get("tools_mentioned"),
        parameters_mentioned=profile_node.get("parameters_mentioned"),
        relied_on=tuple(relied_on),
    )


def _fill_gate_fields(profile_node: Profile) -> list[str]:
    fields: list[str] = []
    if _has_fill_evidence(profile_node.get("tools_mentioned")):
        fields.append("tools_mentioned")
    if _has_fill_evidence(profile_node.get("parameters_mentioned")):
        fields.append("parameters_mentioned")
    return fields


def _has_fill_evidence(value: object) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, dict | list | tuple | set):
        return bool(value)
    return bool(value)


def _cached_fill_body(llm: FillClient, request: FillRequest) -> str:
    key = _fill_cache_key(request)
    cached = _FILL_CACHE.get(key)
    if cached is not None:
        return cached

    body = llm.fill_node(request)
    if not isinstance(body, str):
        raise TypeError("fill client must return a string body")
    _FILL_CACHE[key] = body
    return body


def _fill_cache_key(request: FillRequest) -> str:
    payload = {
        "schema_version": 1,
        "request": asdict(request),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _apply_attributions(
    profile: Profile,
    anomalies: list[Anomaly],
    client: AttributionClient,
) -> list[Anomaly]:
    return [
        replace(
            anomaly,
            attribution=_cached_attribution(
                client,
                _attribution_request(profile, anomaly),
            ),
        )
        for anomaly in anomalies
    ]


def _attribution_request(profile: Profile, anomaly: Anomaly) -> AttributionRequest:
    paper_id = profile.get("paper_id")
    return AttributionRequest(
        paper_id=paper_id if isinstance(paper_id, str) else None,
        anomaly_id=anomaly.id,
        kind=anomaly.kind,
        path=anomaly.path,
        message=anomaly.message,
        node_ids=tuple(anomaly.node_ids),
        label=anomaly.label,
        evidence=tuple(anomaly.evidence or []),
    )


def _cached_attribution(
    client: AttributionClient,
    request: AttributionRequest,
) -> str:
    key = _attribution_cache_key(request)
    cached = _ATTRIBUTION_CACHE.get(key)
    if cached is not None:
        return cached

    attribution = client.classify_anomaly(request)
    if attribution not in {"paper", "pipeline"}:
        raise ValueError("attribution client must return 'paper' or 'pipeline'")
    _ATTRIBUTION_CACHE[key] = attribution
    return attribution


def _attribution_cache_key(request: AttributionRequest) -> str:
    payload = {
        "schema_version": 1,
        "request": asdict(request),
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _graph_node_count(graph: object) -> int:
    nodes = getattr(graph, "nodes", None)
    if nodes is None:
        return 0
    return len(nodes)


def _ordered_node_records(profile: Profile) -> list[_NodeRecord]:
    records: list[_NodeRecord] = []
    for index, node in enumerate(profile["nodes_source"]):
        node_dict = cast(Profile, node)
        records.append(
            _NodeRecord(
                kind="source",
                node_id=_optional_node_id(node_dict),
                declaration_index=index,
                node=node_dict,
            )
        )
    for index, node in enumerate(profile["nodes_process"]):
        node_dict = cast(Profile, node)
        process_type = str(node_dict.get("process_type", "method"))
        kind = "experiment" if process_type == "experiment" else "method"
        records.append(
            _NodeRecord(
                kind=kind,
                node_id=_optional_node_id(node_dict),
                declaration_index=index,
                node=node_dict,
            )
        )
    for index, node in enumerate(profile["nodes_sink"]):
        node_dict = cast(Profile, node)
        records.append(
            _NodeRecord(
                kind="sink",
                node_id=_optional_node_id(node_dict),
                declaration_index=index,
                node=node_dict,
            )
        )
    return sorted(
        records,
        key=lambda record: (_stage_rank(record.kind), record.declaration_index),
    )


def _stage_rank(kind: str) -> int:
    return {
        "source": 0,
        "method": 1,
        "experiment": 2,
        "sink": 3,
    }.get(kind, 99)


def _optional_node_id(node: Profile) -> str | None:
    node_id = node.get("node_id")
    if isinstance(node_id, str) and node_id:
        return node_id
    return None


def _str_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _make_label(
    raw: str,
    *,
    canonical: str,
    declaration_index: int,
    allocator: _LabelIdentifierAllocator,
) -> IRLabel:
    return IRLabel(
        raw=raw,
        canonical=canonical,
        identifier=allocator.identifier_for(raw),
        declaration_index=declaration_index,
    )


def _norm_label(label: str) -> str:
    return re.sub(r"\s+", "", label).lower()


def _slug_identifier(raw: str) -> str:
    slug = re.sub(r"\W+", "_", raw.strip().lower()).strip("_")
    if not slug:
        slug = "artifact"
    if slug[0].isdigit():
        slug = f"_{slug}"
    if keyword.iskeyword(slug):
        slug = f"{slug}_"
    return slug


def _graph_edge_set(graph: object) -> set[tuple[str, str]]:
    edges_attr = getattr(graph, "edges", ())
    edge_iter = edges_attr() if callable(edges_attr) else edges_attr
    return {(str(producer), str(consumer)) for producer, consumer in edge_iter}


def _build_execution_edges(
    *,
    records: list[_NodeRecord],
    graph_edges: set[tuple[str, str]],
    declared_inputs: dict[str, list[IRLabel]],
    outputs: dict[str, list[IRLabel]],
    outcome_producers: dict[str, list[tuple[str, IRLabel]]],
    source_ids: set[str],
    sink_ids: set[str],
) -> list[IREdge]:
    edges: list[IREdge] = []
    seen: set[tuple[str | None, str, str]] = set()
    for record in records:
        if record.node_id is None or record.kind not in {"method", "experiment"}:
            continue

        for input_label in declared_inputs.get(record.node_id, []):
            if (
                input_label.canonical in source_ids
                and (input_label.canonical, record.node_id) in graph_edges
            ):
                _append_edge_once(
                    edges,
                    seen,
                    IREdge(input_label.canonical, input_label, record.node_id),
                )
            for producer_id, _output_label in outcome_producers.get(
                input_label.canonical, []
            ):
                if (producer_id, record.node_id) in graph_edges:
                    _append_edge_once(
                        edges,
                        seen,
                        IREdge(producer_id, input_label, record.node_id),
                    )

        for output_label in outputs.get(record.node_id, []):
            if (
                output_label.canonical in sink_ids
                and (record.node_id, output_label.canonical) in graph_edges
            ):
                _append_edge_once(
                    edges,
                    seen,
                    IREdge(record.node_id, output_label, output_label.canonical),
                )
    return edges


def _build_declared_label_edges(
    *,
    records: list[_NodeRecord],
    declared_inputs: dict[str, list[IRLabel]],
    outputs: dict[str, list[IRLabel]],
    outcome_producers: dict[str, list[tuple[str, IRLabel]]],
    source_ids: set[str],
    sink_ids: set[str],
) -> list[IREdge]:
    edges: list[IREdge] = []
    seen: set[tuple[str | None, str, str]] = set()
    for record in records:
        if record.node_id is None:
            continue
        if record.kind in {"method", "experiment"}:
            for input_label in declared_inputs.get(record.node_id, []):
                _append_declared_reference_edges(
                    edges,
                    seen,
                    input_label,
                    record.node_id,
                    outcome_producers,
                    source_ids,
                )
            for output_label in outputs.get(record.node_id, []):
                if output_label.canonical in sink_ids:
                    _append_edge_once(
                        edges,
                        seen,
                        IREdge(record.node_id, output_label, output_label.canonical),
                    )
        elif record.kind == "sink":
            for input_label in declared_inputs.get(record.node_id, []):
                _append_declared_reference_edges(
                    edges,
                    seen,
                    input_label,
                    record.node_id,
                    outcome_producers,
                    source_ids,
                )
    return edges


def _append_declared_reference_edges(
    edges: list[IREdge],
    seen: set[tuple[str | None, str, str]],
    input_label: IRLabel,
    consumer_node_id: str,
    outcome_producers: dict[str, list[tuple[str, IRLabel]]],
    source_ids: set[str],
) -> None:
    matched = False
    if input_label.canonical in source_ids:
        matched = True
        _append_edge_once(
            edges,
            seen,
            IREdge(input_label.canonical, input_label, consumer_node_id),
        )
    for producer_id, _output_label in outcome_producers.get(input_label.canonical, []):
        matched = True
        _append_edge_once(
            edges,
            seen,
            IREdge(producer_id, input_label, consumer_node_id),
        )
    if not matched:
        _append_edge_once(
            edges,
            seen,
            IREdge(None, input_label, consumer_node_id),
        )


def _append_edge_once(
    edges: list[IREdge],
    seen: set[tuple[str | None, str, str]],
    edge: IREdge,
) -> None:
    key = (edge.producer_node_id, edge.label.raw, edge.consumer_node_id)
    if key not in seen:
        seen.add(key)
        edges.append(edge)


def _stable_topological_order(
    nodes: list[IRNode],
    edges: list[IREdge],
) -> list[str]:
    rank = {node.node_id: index for index, node in enumerate(nodes)}
    outgoing: dict[str, set[str]] = {node.node_id: set() for node in nodes}
    indegree: dict[str, int] = {node.node_id: 0 for node in nodes}
    for edge in edges:
        if edge.producer_node_id is None:
            continue
        if edge.producer_node_id == edge.consumer_node_id:
            continue
        if (
            edge.producer_node_id not in outgoing
            or edge.consumer_node_id not in indegree
        ):
            continue
        if edge.consumer_node_id not in outgoing[edge.producer_node_id]:
            outgoing[edge.producer_node_id].add(edge.consumer_node_id)
            indegree[edge.consumer_node_id] += 1

    ready = sorted(
        [node_id for node_id, count in indegree.items() if count == 0],
        key=rank.__getitem__,
    )
    ordered: list[str] = []
    while ready:
        node_id = ready.pop(0)
        ordered.append(node_id)
        for consumer in sorted(outgoing[node_id], key=rank.__getitem__):
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                ready.append(consumer)
                ready.sort(key=rank.__getitem__)

    ordered_set = set(ordered)
    ordered.extend(node.node_id for node in nodes if node.node_id not in ordered_set)
    return ordered


def _detect_anomalies_from_ir(profile: Profile, ir: IR) -> list[Anomaly]:
    records = [record for record in _ordered_node_records(profile) if record.node_id]
    anomalies: list[Anomaly] = []
    anomalies.extend(_declared_reference_anomalies(ir))
    anomalies.extend(_node_structure_anomalies(ir))
    anomalies.extend(_dead_end_outcome_anomalies(ir))
    anomalies.extend(_empty_field_anomalies(records))
    anomalies.extend(_normalization_mismatch_anomalies(records))
    anomalies.extend(_duplicate_node_id_anomalies(records))
    anomalies.extend(_duplicate_identifier_anomalies(records))
    anomalies.extend(_stage_crossing_node_collision_anomalies(records))
    anomalies.extend(_runtime_anomalies(ir))
    return _sort_anomalies(anomalies, ir)


def _declared_reference_anomalies(ir: IR) -> list[Anomaly]:
    execution_keys = {
        (edge.producer_node_id, edge.label.raw, edge.consumer_node_id)
        for edge in ir.execution_edges
    }
    nodes_by_id = _first_nodes_by_id(ir)
    source_ids = {node.node_id for node in ir.nodes if node.kind == "source"}
    sink_ids = {node.node_id for node in ir.nodes if node.kind == "sink"}
    sink_canonicals = {_norm_label(node_id) for node_id in sink_ids}
    anomalies: list[Anomaly] = []

    for edge in ir.declared_label_edges:
        consumer = nodes_by_id.get(edge.consumer_node_id)
        if consumer is None:
            continue
        if consumer.kind in {"method", "experiment"}:
            if edge.label.canonical in sink_canonicals:
                anomalies.append(
                    _make_anomaly(
                        "stage_crossing_collision",
                        [consumer.node_id],
                        edge.label.raw,
                        "process input references a sink id",
                        _evidence_for_nodes([consumer]),
                    )
                )
            elif edge.producer_node_id is None:
                anomalies.append(
                    _make_anomaly(
                        "dangling_process_input",
                        [consumer.node_id],
                        edge.label.raw,
                        "process input has no source or process outcome producer",
                        _evidence_for_nodes([consumer]),
                    )
                )
            continue

        if consumer.kind != "sink":
            continue
        execution_key = (
            edge.producer_node_id,
            edge.label.raw,
            edge.consumer_node_id,
        )
        if execution_key in execution_keys:
            continue
        if edge.producer_node_id is None:
            kind = "unresolved_sink_input"
            message = "sink input references an unproduced label"
        elif edge.producer_node_id in source_ids:
            kind = "stage_crossing_collision"
            message = "sink input references a source id directly"
        else:
            kind = "dropped_sink_input"
            message = "sink input is declared but not wired by the canonical builder"
        anomalies.append(
            _make_anomaly(
                kind,
                [consumer.node_id],
                edge.label.raw,
                message,
                _evidence_for_nodes([consumer]),
            )
        )
    return anomalies


def _node_structure_anomalies(ir: IR) -> list[Anomaly]:
    incoming: dict[str, int] = {node.node_id: 0 for node in ir.nodes}
    outgoing: dict[str, int] = {node.node_id: 0 for node in ir.nodes}
    for edge in ir.execution_edges:
        if edge.producer_node_id is not None and edge.producer_node_id in outgoing:
            outgoing[edge.producer_node_id] += 1
        if edge.consumer_node_id in incoming:
            incoming[edge.consumer_node_id] += 1

    anomalies: list[Anomaly] = []
    for node in ir.nodes:
        if node.kind == "source" and outgoing[node.node_id] == 0:
            anomalies.append(
                _make_anomaly(
                    "unconsumed_source",
                    [node.node_id],
                    node.node_id,
                    "source is not consumed by any executable edge",
                    _evidence_for_nodes([node]),
                )
            )
        elif node.kind == "sink" and incoming[node.node_id] == 0:
            anomalies.append(
                _make_anomaly(
                    "unproduced_sink",
                    [node.node_id],
                    node.node_id,
                    "sink is not produced by any executable edge",
                    _evidence_for_nodes([node]),
                )
            )
        elif (
            node.kind in {"method", "experiment"}
            and incoming[node.node_id] == 0
            and outgoing[node.node_id] == 0
        ):
            anomalies.append(
                _make_anomaly(
                    "orphan_node",
                    [node.node_id],
                    None,
                    "process node has no executable incoming or outgoing edges",
                    _evidence_for_nodes([node]),
                )
            )
    return anomalies


def _dead_end_outcome_anomalies(ir: IR) -> list[Anomaly]:
    consumed_by_declared_reference = {
        edge.label.canonical
        for edge in ir.declared_label_edges
        if edge.producer_node_id is not None
    }
    sink_ids = {node.node_id for node in ir.nodes if node.kind == "sink"}
    anomalies: list[Anomaly] = []
    for node in ir.nodes:
        if node.kind not in {"method", "experiment"}:
            continue
        for label in node.outputs:
            if (
                label.canonical in sink_ids
                or label.canonical in consumed_by_declared_reference
            ):
                continue
            anomalies.append(
                _make_anomaly(
                    "dead_end_outcome",
                    [node.node_id],
                    label.raw,
                    "process outcome is not consumed by another process or sink",
                    _evidence_for_nodes([node]),
                )
            )
    return anomalies


def _empty_field_anomalies(records: list[_NodeRecord]) -> list[Anomaly]:
    anomalies: list[Anomaly] = []
    for record in records:
        if record.node_id is None or record.kind not in {"method", "experiment"}:
            continue
        evidence = _evidence_for_records([record])
        if not _str_list(record.node.get("input_ids")):
            anomalies.append(
                _make_anomaly(
                    "empty_inputs",
                    [record.node_id],
                    "input_ids",
                    "process declares no input_ids",
                    evidence,
                )
            )
        if not _str_list(record.node.get("outcomes")):
            anomalies.append(
                _make_anomaly(
                    "empty_outcomes",
                    [record.node_id],
                    "outcomes",
                    "process declares no outcomes",
                    evidence,
                )
            )
    return anomalies


def _normalization_mismatch_anomalies(records: list[_NodeRecord]) -> list[Anomaly]:
    anomalies: list[Anomaly] = []
    for record in records:
        if record.node_id is None or record.kind not in {"source", "sink"}:
            continue
        if record.node_id == _norm_label(record.node_id):
            continue
        anomalies.append(
            _make_anomaly(
                "normalization_mismatch",
                [record.node_id],
                record.node_id,
                "source or sink id changes under canonical label normalization",
                _evidence_for_records([record]),
            )
        )
    return anomalies


def _duplicate_node_id_anomalies(records: list[_NodeRecord]) -> list[Anomaly]:
    by_id: dict[str, list[_NodeRecord]] = {}
    for record in records:
        if record.node_id is not None:
            by_id.setdefault(record.node_id, []).append(record)

    anomalies: list[Anomaly] = []
    for node_id, duplicate_records in by_id.items():
        if len(duplicate_records) < 2:
            continue
        duplicate_node_ids = _unique_in_order(
            [record.node_id or "" for record in duplicate_records]
        )
        anomalies.append(
            _make_anomaly(
                "duplicate_node_id",
                duplicate_node_ids,
                node_id,
                "node_id is declared more than once",
                _evidence_for_records(duplicate_records),
            )
        )
    return anomalies


def _duplicate_identifier_anomalies(records: list[_NodeRecord]) -> list[Anomaly]:
    by_identifier: dict[str, list[tuple[str, _NodeRecord]]] = {}
    for record in records:
        if record.node_id is None:
            continue
        by_identifier.setdefault(_slug_identifier(record.node_id), []).append(
            (record.node_id, record)
        )
        if record.kind in {"method", "experiment"}:
            values = _str_list(record.node.get("input_ids")) + _str_list(
                record.node.get("outcomes")
            )
        elif record.kind == "sink":
            values = _str_list(record.node.get("input_ids"))
        else:
            values = []
        for value in values:
            by_identifier.setdefault(_slug_identifier(value), []).append(
                (value, record)
            )

    anomalies: list[Anomaly] = []
    for identifier, occurrences in by_identifier.items():
        raw_values = _unique_in_order([raw for raw, _record in occurrences])
        if len(raw_values) < 2:
            continue
        records_for_identifier = [record for _raw, record in occurrences]
        anomalies.append(
            _make_anomaly(
                "duplicate_identifier",
                _unique_in_order(
                    [record.node_id or "" for record in records_for_identifier]
                ),
                identifier,
                "multiple raw labels collapse to the same Python identifier",
                _evidence_for_records(records_for_identifier),
            )
        )
    return anomalies


def _stage_crossing_node_collision_anomalies(
    records: list[_NodeRecord],
) -> list[Anomaly]:
    by_id: dict[str, list[_NodeRecord]] = {}
    for record in records:
        if record.node_id is not None:
            by_id.setdefault(record.node_id, []).append(record)

    anomalies: list[Anomaly] = []
    for node_id, collision_records in by_id.items():
        if len({record.kind for record in collision_records}) < 2:
            continue
        anomalies.append(
            _make_anomaly(
                "stage_crossing_collision",
                [node_id],
                node_id,
                "same node_id is declared in multiple workflow stages",
                _evidence_for_records(collision_records),
            )
        )
    return anomalies


def _sort_anomalies(anomalies: list[Anomaly], ir: IR) -> list[Anomaly]:
    node_rank: dict[str, int] = {}
    for index, node in enumerate(ir.nodes):
        node_rank.setdefault(node.node_id, index)

    ordered = sorted(
        enumerate(anomalies),
        key=lambda item: (
            _ANOMALY_KIND_RANK.get(item[1].kind, len(_ANOMALY_KIND_ORDER)),
            min(
                (node_rank.get(node_id, 10**9) for node_id in item[1].node_ids),
                default=10**9,
            ),
            item[0],
        ),
    )
    return [anomaly for _index, anomaly in ordered]


def _make_anomaly(
    kind: str,
    node_ids: list[str],
    label: str | None,
    message: str,
    evidence: list[str],
) -> Anomaly:
    id_label = _slug_identifier(label or "graph")
    id_nodes = ":".join(node_ids) if node_ids else "graph"
    return Anomaly(
        id=f"{kind}:{id_nodes}:{id_label}",
        kind=kind,
        path="$",
        message=message,
        node_ids=node_ids,
        label=label,
        evidence=evidence,
    )


def _first_nodes_by_id(ir: IR) -> dict[str, IRNode]:
    nodes_by_id: dict[str, IRNode] = {}
    for node in ir.nodes:
        nodes_by_id.setdefault(node.node_id, node)
    return nodes_by_id


def _evidence_for_nodes(nodes: list[IRNode]) -> list[str]:
    return [node.source_quote for node in nodes if node.source_quote]


def _evidence_for_records(records: list[_NodeRecord]) -> list[str]:
    evidence: list[str] = []
    for record in records:
        quote = record.node.get("source_quote")
        if isinstance(quote, str) and quote:
            evidence.append(quote)
    return evidence


def _runtime_anomalies(ir: IR) -> list[Anomaly]:
    anomalies: list[Anomaly] = []
    cycle = _cycle_anomaly(ir)
    if cycle is not None:
        anomalies.append(cycle)
    anomalies.extend(_duplicate_producer_anomalies(ir))
    return anomalies


def _cycle_anomaly(ir: IR) -> Anomaly | None:
    cycle_node_ids = _cycle_node_ids(ir.nodes, ir.execution_edges)
    if not cycle_node_ids:
        return None
    evidence = [
        node.source_quote
        for node in ir.nodes
        if node.node_id in cycle_node_ids and node.source_quote
    ]
    return Anomaly(
        id="cycle:graph",
        kind="cycle",
        path="$",
        message=(
            "workflow graph contains a cycle; generated dry-run raises this anomaly id"
        ),
        node_ids=cycle_node_ids,
        evidence=evidence,
    )


def _cycle_node_ids(nodes: list[IRNode], edges: list[IREdge]) -> list[str]:
    rank = {node.node_id: index for index, node in enumerate(nodes)}
    outgoing: dict[str, set[str]] = {node.node_id: set() for node in nodes}
    indegree: dict[str, int] = {node.node_id: 0 for node in nodes}
    for edge in edges:
        if edge.producer_node_id is None:
            continue
        if (
            edge.producer_node_id not in outgoing
            or edge.consumer_node_id not in indegree
        ):
            continue
        if edge.consumer_node_id not in outgoing[edge.producer_node_id]:
            outgoing[edge.producer_node_id].add(edge.consumer_node_id)
            indegree[edge.consumer_node_id] += 1

    ready = sorted(
        [node_id for node_id, count in indegree.items() if count == 0],
        key=rank.__getitem__,
    )
    while ready:
        node_id = ready.pop(0)
        for consumer in sorted(outgoing[node_id], key=rank.__getitem__):
            indegree[consumer] -= 1
            if indegree[consumer] == 0:
                ready.append(consumer)
                ready.sort(key=rank.__getitem__)

    return [node.node_id for node in nodes if indegree[node.node_id] > 0]


def _duplicate_producer_anomalies(ir: IR) -> list[Anomaly]:
    by_label: dict[str, list[tuple[IRNode, IRLabel]]] = {}
    for node in ir.nodes:
        if node.kind not in {"source", "method", "experiment"}:
            continue
        for label in node.outputs:
            by_label.setdefault(label.canonical, []).append((node, label))

    anomalies: list[Anomaly] = []
    for canonical, producers in by_label.items():
        node_ids = _unique_in_order([node.node_id for node, _label in producers])
        if len(producers) < 2:
            continue
        evidence = [
            node.source_quote
            for node, _label in producers
            if node.source_quote and node.node_id in node_ids
        ]
        anomalies.append(
            Anomaly(
                id=f"duplicate_producer:{canonical}",
                kind="duplicate_producer",
                path="$",
                message=(
                    f"label {producers[0][1].raw!r} has multiple producers; "
                    "generated module is non-executable"
                ),
                node_ids=node_ids,
                label=producers[0][1].raw,
                evidence=evidence,
            )
        )
    return anomalies


def _unique_in_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        unique.append(value)
    return unique


def _node_name(node: Profile, fallback: str) -> str:
    name = node.get("name")
    if isinstance(name, str) and name.strip():
        return " ".join(name.split())
    return fallback


def _render_function(node: IRNode) -> list[str]:
    params = _render_parameters(node.inputs)
    signature = f"def {node.func_name}({params}) -> dict[str, Artifact]:"
    lines = [
        signature,
        f"    # Node: {node.node_id} ({node.kind}) - {node.name}",
        f"    # Provenance: origin={node.body_origin}",
    ]
    lines.extend(_source_quote_comments(node.source_quote))
    if node.body_origin == "llm":
        lines.extend(_render_filled_body_comments(node.body_text))
    else:
        lines.append(f"    # TODO[{node.anomaly_ids[0]}]: implement {node.name}.")
    lines.extend(_render_input_snapshot(node.inputs))
    lines.append("    return {")
    for label in node.outputs:
        lines.append(
            f"        {label.raw!r}: Artifact({label.raw!r}, "
            f"{node.node_id!r}, _ara_inputs),"
        )
    lines.append("    }")
    return lines


def _render_filled_body_comments(body_text: str | None) -> list[str]:
    lines = ["    # LLM fill:"]
    body_lines = (body_text or "<empty>").splitlines()
    for body_line in body_lines:
        lines.append(f"    # {body_line}")
    return lines


def _render_input_snapshot(labels: list[IRLabel]) -> list[str]:
    unique_labels = _unique_labels(labels)
    if not unique_labels:
        return ["    _ara_inputs = {}"]

    lines = ["    _ara_inputs = {"]
    for label in unique_labels:
        lines.append(f"        {label.raw!r}: {label.identifier},")
    lines.append("    }")
    return lines


def _render_run_node(node: IRNode) -> list[str]:
    input_name = f"_ara_inputs_{node.func_name}"
    output_name = f"_ara_outputs_{node.func_name}"
    lines: list[str] = [f"    {input_name} = {{"]
    for label in _unique_labels(node.inputs):
        lines.append(
            f"        {label.raw!r}: _ara_artifacts_by_canonical[{label.canonical!r}],"
        )
    lines.append("    }")
    lines.append(f"    _ara_node_inputs[{node.node_id!r}] = {input_name}")

    unique_inputs = _unique_labels(node.inputs)
    if unique_inputs:
        lines.append(f"    {output_name} = {node.func_name}(")
        for label in unique_inputs:
            lines.append(f"        {label.identifier}={input_name}[{label.raw!r}],")
        lines.append("    )")
    else:
        lines.append(f"    {output_name} = {node.func_name}()")

    lines.append(f"    _ara_node_outputs[{node.node_id!r}] = {output_name}")
    for label in node.outputs:
        lines.append(
            f"    _ara_artifacts_by_label[{label.raw!r}] = {output_name}[{label.raw!r}]"
        )
        lines.append(
            f"    _ara_artifacts_by_canonical[{label.canonical!r}] = "
            f"{output_name}[{label.raw!r}]"
        )
    if node.kind == "sink":
        lines.append(f"    _ara_sink_outputs[{node.node_id!r}] = {output_name}")
    return lines


def _unique_labels(labels: list[IRLabel]) -> list[IRLabel]:
    unique: list[IRLabel] = []
    seen: set[str] = set()
    for label in labels:
        if label.raw in seen:
            continue
        seen.add(label.raw)
        unique.append(label)
    return unique


def _render_parameters(labels: list[IRLabel]) -> str:
    params: list[str] = []
    seen: set[str] = set()
    for label in labels:
        if label.identifier in seen:
            continue
        seen.add(label.identifier)
        params.append(f"{label.identifier}: Artifact | None = None")
    return ", ".join(params)


def _render_call_arguments(ir: IR, node: IRNode) -> str:
    edges_by_consumer = _execution_edges_by_consumer(ir)
    args: list[str] = []
    seen: set[str] = set()
    for edge in edges_by_consumer.get(node.node_id, []):
        if edge.producer_node_id is None or edge.label.identifier in seen:
            continue
        producer = _node_by_id(ir, edge.producer_node_id)
        producer_label = _producer_output_label(producer, edge.label)
        artifact_var = _artifact_var(producer, producer_label)
        args.append(f"{edge.label.identifier}={artifact_var}")
        seen.add(edge.label.identifier)
    return ", ".join(args)


def _execution_edges_by_consumer(ir: IR) -> dict[str, list[IREdge]]:
    by_consumer: dict[str, list[IREdge]] = {}
    for edge in ir.execution_edges:
        by_consumer.setdefault(edge.consumer_node_id, []).append(edge)
    return by_consumer


def _node_by_id(ir: IR, node_id: str) -> IRNode:
    for node in ir.nodes:
        if node.node_id == node_id:
            return node
    raise KeyError(node_id)


def _producer_output_label(producer: IRNode, input_label: IRLabel) -> IRLabel:
    for label in producer.outputs:
        if label.canonical == input_label.canonical:
            return label
    return input_label


def _node_output_var(node: IRNode) -> str:
    return f"{node.func_name}_outputs"


def _artifact_var(node: IRNode, label: IRLabel) -> str:
    return f"{node.func_name}_{label.identifier}_artifact"


def _source_quote_comments(source_quote: str) -> list[str]:
    quote = " ".join(source_quote.split()) if source_quote else "<none provided>"
    return [f"    # Source quote: {quote}"]


__all__ = [
    "Anomaly",
    "AttributionClient",
    "AttributionRequest",
    "CodegenResult",
    "ExecutionReport",
    "FillClient",
    "FillRequest",
    "IR",
    "IREdge",
    "IRLabel",
    "IRNode",
    "Provenance",
    "__version__",
    "build_ir",
    "detect_anomalies",
    "dry_run",
    "generate",
    "load_build_graph",
    "render_module",
    "validate_execution",
]
