"""PDF-edge wrapper for graph2code.

This module is intentionally SDK-free at import time. Real provider analysts
are loaded only through ``make_real_pdf_analyst`` after an explicit CLI gate.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from types import ModuleType
from typing import Protocol, cast

from . import (
    AttributionClient,
    AttributionRequest,
    CodegenResult,
    FillClient,
    FillRequest,
    Profile,
    generate,
)

PROFILE_FILENAME = "profile.json"
MODULE_SUFFIX = ".py"
REPORT_FILENAME = "anomaly_report.json"
PROVENANCE_FILENAME = "provenance.json"
_ONLINE_LLM_RELPATH = (
    Path("upstream_ara") / "src" / "ara_pipeline" / "online_llm_pipelines.py"
)
_ONLINE_LLM_MODULE_NAME = "_ara_step1_graph2code_online_llm_pipelines"
_GEMINI_DEFAULT_MODEL = "gemini-2.5-flash"
_GPT_DEFAULT_MODEL = "gpt-4.1-mini"
_FILL_SYSTEM_INSTRUCTION = (
    "You fill one ARA graph node from quoted paper evidence. "
    "Return a concise implementation note only; do not invent missing evidence."
)
_ATTRIBUTION_SYSTEM_INSTRUCTION = (
    "Classify one ARA graph anomaly. Return exactly one word: paper or pipeline."
)


class PdfAnalyst(Protocol):
    """Minimal analyst surface used by the PDF wrapper."""

    def analyze(self, pdf_path: str | Path, verbose: bool = True) -> object:
        """Return a PaperProfile-like object for ``pdf_path``."""
        ...


class ProfileValidator(Protocol):
    """Callable schema-validation seam used exactly once at the PDF edge."""

    def __call__(self, profile: object) -> object:
        """Return a PaperProfile-like object suitable for deterministic generate."""
        ...


class _TextClient(Protocol):
    def complete(
        self,
        *,
        system_instruction: str,
        prompt: str,
        max_output_tokens: int,
    ) -> str:
        """Return one text completion from a provider client."""
        ...


@dataclass(frozen=True, slots=True)
class PdfCodegenResult:
    """PDF-edge result: validated profile plus normal graph2code envelope."""

    pdf_path: str
    profile: object
    codegen_result: CodegenResult


def generate_from_pdf(
    pdf_path: str | Path,
    *,
    analyst: PdfAnalyst,
    profile_validator: ProfileValidator | None = None,
    out_dir: str | Path | None = None,
    verbose: bool = True,
    llm: FillClient | None = None,
    attribution_client: AttributionClient | None = None,
) -> PdfCodegenResult:
    """Run ``analyst`` on a PDF, validate at the edge once, then generate."""

    pdf_path = Path(pdf_path)
    raw_profile = analyst.analyze(pdf_path, verbose=verbose)
    validator = profile_validator or _default_profile_validator
    profile = validator(raw_profile)
    codegen_result = generate(
        cast(Profile, profile),
        llm=llm,
        attribution_client=attribution_client,
    )
    result = PdfCodegenResult(
        pdf_path=str(pdf_path),
        profile=profile,
        codegen_result=codegen_result,
    )
    if out_dir is not None:
        write_pdf_artifacts(result, out_dir, output_stem=_artifact_stem(pdf_path))
    return result


def write_pdf_artifacts(
    result: PdfCodegenResult,
    out_dir: str | Path,
    *,
    output_stem: str,
) -> None:
    """Write profile + graph2code artifacts for a PDF-edge result."""

    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / PROFILE_FILENAME, result.profile)
    _write_json(
        output_dir / REPORT_FILENAME,
        [asdict(anomaly) for anomaly in result.codegen_result.anomaly_report],
    )

    if result.codegen_result.module_text is None:
        return

    output_dir.joinpath(f"{output_stem}{MODULE_SUFFIX}").write_text(
        result.codegen_result.module_text,
        encoding="utf-8",
    )
    _write_json(
        output_dir / PROVENANCE_FILENAME,
        [asdict(item) for item in result.codegen_result.provenance],
    )


def make_real_pdf_analyst(
    *,
    provider: str,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float | None = 0.0,
    upstream_root: str | Path | None = None,
) -> PdfAnalyst:
    """Create a real upstream analyst, lazily importing provider SDK code."""

    module = _load_online_llm_module(upstream_root)
    if provider == "gemini":
        analyst_type = _module_callable(module, "GeminiPaperAnalyst")
        kwargs: dict[str, object] = {
            "api_key": api_key,
            "temperature": 0.0 if temperature is None else temperature,
        }
        if model is not None:
            kwargs["model"] = model
        return cast(PdfAnalyst, analyst_type(**kwargs))
    if provider == "gpt":
        analyst_type = _module_callable(module, "GPTPaperAnalyst")
        kwargs = {
            "api_key": api_key,
            "temperature": temperature,
        }
        if model is not None:
            kwargs["model"] = model
        return cast(PdfAnalyst, analyst_type(**kwargs))
    raise ValueError("provider must be 'gemini' or 'gpt'")


def make_real_fill_client(
    *,
    provider: str,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float | None = 0.0,
) -> FillClient:
    """Create a real fill client, lazily importing provider SDKs."""

    return _RealFillClient(
        _make_text_client(
            provider=provider,
            api_key=api_key,
            model=model,
            temperature=temperature,
        )
    )


def make_real_attribution_client(
    *,
    provider: str,
    api_key: str | None = None,
    model: str | None = None,
    temperature: float | None = 0.0,
) -> AttributionClient:
    """Create a real anomaly attribution client, lazily importing provider SDKs."""

    return _RealAttributionClient(
        _make_text_client(
            provider=provider,
            api_key=api_key,
            model=model,
            temperature=temperature,
        )
    )


class _RealFillClient:
    def __init__(self, text_client: _TextClient) -> None:
        self._text_client = text_client

    def fill_node(self, request: FillRequest) -> str:
        return self._text_client.complete(
            system_instruction=_FILL_SYSTEM_INSTRUCTION,
            prompt=_fill_prompt(request),
            max_output_tokens=2048,
        ).strip()


class _RealAttributionClient:
    def __init__(self, text_client: _TextClient) -> None:
        self._text_client = text_client

    def classify_anomaly(self, request: AttributionRequest) -> str:
        text = self._text_client.complete(
            system_instruction=_ATTRIBUTION_SYSTEM_INSTRUCTION,
            prompt=_attribution_prompt(request),
            max_output_tokens=16,
        )
        normalized = text.strip().lower().strip(" .`'\"")
        if normalized in {"paper", "pipeline"}:
            return normalized
        if "pipeline" in normalized and "paper" not in normalized:
            return "pipeline"
        if "paper" in normalized and "pipeline" not in normalized:
            return "paper"
        raise ValueError("attribution provider must return 'paper' or 'pipeline'")


class _GeminiTextClient:
    def __init__(
        self,
        *,
        api_key: str | None,
        model: str | None,
        temperature: float | None,
    ) -> None:
        from google import genai
        from google.genai import types

        key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        if not key:
            raise RuntimeError(
                "Set GEMINI_API_KEY (or GOOGLE_API_KEY) or pass --api-key."
            )
        self._client = genai.Client(api_key=key)
        self._types = types
        self._model = model or _GEMINI_DEFAULT_MODEL
        self._temperature = 0.0 if temperature is None else float(temperature)

    def complete(
        self,
        *,
        system_instruction: str,
        prompt: str,
        max_output_tokens: int,
    ) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=self._types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=self._temperature,
                max_output_tokens=max_output_tokens,
            ),
        )
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Gemini returned no text")
        return text


class _OpenAITextClient:
    def __init__(
        self,
        *,
        api_key: str | None,
        model: str | None,
        temperature: float | None,
    ) -> None:
        from openai import OpenAI

        key = (
            api_key or os.environ.get("GPT_API_KEY") or os.environ.get("OPENAI_API_KEY")
        )
        if not key:
            raise RuntimeError("Set GPT_API_KEY (or OPENAI_API_KEY) or pass --api-key.")
        self._client = OpenAI(api_key=key, max_retries=10, timeout=600.0)
        self._model = model or _GPT_DEFAULT_MODEL
        self._temperature = None if temperature is None else float(temperature)

    def complete(
        self,
        *,
        system_instruction: str,
        prompt: str,
        max_output_tokens: int,
    ) -> str:
        kwargs: dict[str, object] = {
            "model": self._model,
            "instructions": system_instruction,
            "input": prompt,
            "max_output_tokens": max_output_tokens,
        }
        if self._temperature is not None:
            kwargs["temperature"] = self._temperature
        response = self._client.responses.create(**kwargs)
        text = _openai_response_text(response)
        if not text.strip():
            raise RuntimeError("OpenAI returned no text")
        return text


def _make_text_client(
    *,
    provider: str,
    api_key: str | None,
    model: str | None,
    temperature: float | None,
) -> _TextClient:
    if provider == "gemini":
        return _GeminiTextClient(
            api_key=api_key,
            model=model,
            temperature=temperature,
        )
    if provider == "gpt":
        return _OpenAITextClient(
            api_key=api_key,
            model=model,
            temperature=temperature,
        )
    raise ValueError("provider must be 'gemini' or 'gpt'")


def _fill_prompt(request: FillRequest) -> str:
    payload = {
        "paper_id": request.paper_id,
        "node_id": request.node_id,
        "kind": request.kind,
        "name": request.name,
        "inputs": request.input_labels,
        "outputs": request.output_labels,
        "source_quote": request.source_quote,
        "tools_mentioned": request.tools_mentioned,
        "parameters_mentioned": request.parameters_mentioned,
        "relied_on": request.relied_on,
    }
    return (
        "Fill this graph node using only the supplied evidence. "
        "Mention concrete tools or parameters only when they appear in relied_on.\n"
        f"{json.dumps(payload, indent=2, sort_keys=True, default=str)}"
    )


def _attribution_prompt(request: AttributionRequest) -> str:
    payload = {
        "paper_id": request.paper_id,
        "anomaly_id": request.anomaly_id,
        "kind": request.kind,
        "path": request.path,
        "message": request.message,
        "node_ids": request.node_ids,
        "label": request.label,
        "evidence": request.evidence,
    }
    return (
        "Classify the anomaly as paper when quoted/source evidence indicates the "
        "paper itself caused the issue, otherwise pipeline when it appears to be "
        "an extraction or graph-construction artifact. Return paper or pipeline.\n"
        f"{json.dumps(payload, indent=2, sort_keys=True, default=str)}"
    )


def _openai_response_text(response: object) -> str:
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str):
        return output_text

    chunks: list[str] = []
    for output in getattr(response, "output", []) or []:
        for content in getattr(output, "content", []) or []:
            text = getattr(content, "text", None)
            if isinstance(text, str):
                chunks.append(text)
    return "\n".join(chunks)


def _default_profile_validator(profile: object) -> object:
    if hasattr(profile, "model_dump"):
        dumped = profile.model_dump(mode="json")
        return dumped
    return profile


def _load_online_llm_module(upstream_root: str | Path | None) -> ModuleType:
    module_path = _resolve_online_llm_path(upstream_root)
    spec = importlib.util.spec_from_file_location(_ONLINE_LLM_MODULE_NAME, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load import spec for {module_path}")

    module = importlib.util.module_from_spec(spec)
    previous_module = sys.modules.get(_ONLINE_LLM_MODULE_NAME)
    sys.modules[_ONLINE_LLM_MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
    finally:
        if previous_module is None:
            sys.modules.pop(_ONLINE_LLM_MODULE_NAME, None)
        else:
            sys.modules[_ONLINE_LLM_MODULE_NAME] = previous_module
    return module


def _module_callable(module: ModuleType, name: str) -> Callable[..., object]:
    value = getattr(module, name, None)
    if not callable(value):
        raise ImportError(f"{module.__name__} does not expose callable {name}")
    return cast(Callable[..., object], value)


def _resolve_online_llm_path(upstream_root: str | Path | None) -> Path:
    if upstream_root is not None:
        root = Path(upstream_root).expanduser().resolve(strict=False)
        candidates = (
            root / "src" / "ara_pipeline" / "online_llm_pipelines.py",
            root / _ONLINE_LLM_RELPATH,
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"Could not find online_llm_pipelines.py from {root}")

    for parent in Path(__file__).resolve().parents:
        candidate = parent / _ONLINE_LLM_RELPATH
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Could not locate upstream online_llm_pipelines.py")


def _write_json(path: Path, value: object) -> None:
    path.write_text(
        f"{json.dumps(_jsonable(value), indent=2, sort_keys=True)}\n",
        encoding="utf-8",
    )


def _jsonable(value: object) -> object:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _artifact_stem(path: Path) -> str:
    stem = re.sub(r"[^A-Za-z0-9_]+", "_", path.stem).strip("_")
    if not stem:
        stem = "paper"
    if stem[0].isdigit():
        stem = f"_{stem}"
    return stem


__all__ = [
    "PdfAnalyst",
    "PdfCodegenResult",
    "generate_from_pdf",
    "make_real_attribution_client",
    "make_real_fill_client",
    "make_real_pdf_analyst",
    "write_pdf_artifacts",
]
