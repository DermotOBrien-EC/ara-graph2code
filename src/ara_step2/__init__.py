"""ARA Step-2: ``graphcode2results`` — execute synthesized/canned reproduction
code and assess whether it reproduces a paper's reported metrics.

This is a NEW sibling package to the frozen ``ara_step1_graph2code`` (git tag
``v1.0.0``). It imports frozen v1 read-only and never edits it, and it imports
nothing from ``experiments/`` or ``runner/`` (ADR 0004, plan A11).

M0: the offline ``execute -> compare -> assess`` harness driven against a
committed canned module. M1 adds the LIVE path: model-driven synthesis
(``synth``/``model_client``) in a confined tool loop, staged inputs
(``staging``), and Docker-sandboxed execution (``sandbox_docker``).
"""

from __future__ import annotations

from .assess import Assessment, Outcome, assess
from .compare import Comparison, ValidatedRecords, compare_records, validate_records
from .execute import (
    ExecuteResult,
    execute_canned,
    execute_sandboxed,
    perturb_data_dir,
    perturbation_changed_data,
    stage_execution_dir,
)
from .extract_oracle import ExtractionResult, extract_oracle
from .method_class import MethodClassDetection, detect_method_class, read_paper_text
from .model_client import ChatResult, ModelClient, ToolCall, extract_tool_calls
from .reporting import (
    arm_report,
    cell_closeness,
    cell_score,
    dataset_closeness_rollup,
    dataset_rollup,
    reproducibility_score,
)
from .staging import (
    StagedInputs,
    StagingError,
    project_profile,
    stage_arm_a,
    stage_arm_b,
    stage_arm_c,
    stage_arm_d,
    stage_arm_e,
    task_brief,
)
from .subproc import ProcResult, run_timed
from .synth import RunFeedback, SynthConfig, SynthResult, ToolDispatcher, synthesize

__all__ = [
    "Assessment",
    "ChatResult",
    "Comparison",
    "ExecuteResult",
    "ExtractionResult",
    "MethodClassDetection",
    "ModelClient",
    "Outcome",
    "ProcResult",
    "RunFeedback",
    "StagedInputs",
    "StagingError",
    "SynthConfig",
    "SynthResult",
    "ToolCall",
    "ToolDispatcher",
    "ValidatedRecords",
    "arm_report",
    "cell_closeness",
    "assess",
    "cell_score",
    "dataset_closeness_rollup",
    "dataset_rollup",
    "compare_records",
    "detect_method_class",
    "execute_canned",
    "execute_sandboxed",
    "extract_oracle",
    "extract_tool_calls",
    "perturb_data_dir",
    "perturbation_changed_data",
    "project_profile",
    "read_paper_text",
    "reproducibility_score",
    "run_timed",
    "stage_arm_a",
    "stage_arm_b",
    "stage_arm_c",
    "stage_arm_d",
    "stage_arm_e",
    "stage_execution_dir",
    "synthesize",
    "task_brief",
    "validate_records",
]
