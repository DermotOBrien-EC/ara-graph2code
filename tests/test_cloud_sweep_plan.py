"""Launch-gate tests for scripts/cloud_sweep.py planning.

The campaign runs arms C/D/E x intact/redacted under one --campaign namespace,
and `replicate` resumes by skipping any draw dir that already has an
assessment.json. So the load-bearing property is that no two lanes ever share
a work dir: a collision would make one lane silently skip (resume) another
lane's cells and publish its numbers as its own.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "cloud_sweep.py"

CAMPAIGN_MODELS = ["glm-5.2", "deepseek-v4-pro", "qwen3.5:397b", "kimi-k2.7-code"]
CAMPAIGN_ARMS = ["C", "D", "E"]
CAMPAIGN_FIXTURES = ["linear", "dlinear", "freqlite", "kore"]


def _load_cloud_sweep() -> ModuleType:
    spec = importlib.util.spec_from_file_location("cloud_sweep", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["cloud_sweep"] = module
    spec.loader.exec_module(module)
    return module


def _campaign_jobs(cs: ModuleType, campaign: str) -> list[tuple[str, Path, list[str]]]:
    """Every lane the v2 C/D/E campaign plans under one namespace: the four
    open models intact + redacted, plus the kimi-k3 lane at temperature 1.0
    (direct Moonshot) intact + redacted."""
    jobs: list[tuple[str, Path, list[str]]] = []
    for redact in (False, True):
        jobs += cs.build_jobs(
            CAMPAIGN_MODELS, CAMPAIGN_ARMS, CAMPAIGN_FIXTURES, 3,
            "https://ollama.com/v1", "OLLAMA_API_KEY", "2", "4g",
            redact=redact, campaign=campaign,
        )
        jobs += cs.build_jobs(
            ["kimi-k3"], CAMPAIGN_ARMS, CAMPAIGN_FIXTURES, 3,
            "https://api.moonshot.ai/v1", "MOONSHOT_API_KEY", "2", "4g",
            temperature=1.0, redact=redact, campaign=campaign,
        )
    return jobs


def _cmd_work_root(cmd: list[str]) -> str:
    """The path `replicate` actually consumes (Codex 2026-07-22: asserting on
    the returned bookkeeping path alone would miss a cmd/path divergence)."""
    return cmd[cmd.index("--work-root") + 1]


def test_cde_intact_redacted_work_dirs_never_collide() -> None:
    cs = _load_cloud_sweep()
    jobs = _campaign_jobs(cs, "v2_cde_test")
    assert len(jobs) == 2 * (len(CAMPAIGN_MODELS) + 1) * len(CAMPAIGN_ARMS) * len(
        CAMPAIGN_FIXTURES
    )
    works = []
    for _, work, cmd in jobs:
        effective = _cmd_work_root(cmd)
        assert effective == str(work), "cmd --work-root diverges from planned dir"
        works.append(effective)
    dupes = {w for w in works if works.count(w) > 1}
    assert not dupes, f"colliding work dirs: {sorted(dupes)}"


def test_same_model_treatment_lanes_never_share_a_work_dir() -> None:
    """Same model/arm/fixture/campaign at default vs pinned temperature vs
    pinned effort must land in three distinct resume dirs; without the cell
    suffixes a treatment lane would resume (skip) another treatment's draws."""
    cs = _load_cloud_sweep()
    common = (["glm-5.2"], ["C"], ["linear"], 3, "https://ollama.com/v1",
              "OLLAMA_API_KEY", "2", "4g")
    default = cs.build_jobs(*common, campaign="v2_cde_test")
    temp = cs.build_jobs(*common, temperature=1.0, campaign="v2_cde_test")
    effort = cs.build_jobs(*common, effort="max", campaign="v2_cde_test")
    roots = {_cmd_work_root(jobs[0][2]) for jobs in (default, temp, effort)}
    assert len(roots) == 3, f"treatment lanes collide: {sorted(roots)}"


def test_campaign_namespace_never_touches_closed_matrix_root() -> None:
    cs = _load_cloud_sweep()
    jobs = _campaign_jobs(cs, "v2_cde_test")
    closed_root = cs.SWEEP_ROOT.resolve()
    campaign_root = (cs.SWEEP_ROOT.parent / "v2_cde_test").resolve()
    for _, work, _ in jobs:
        resolved = work.resolve()
        assert resolved.is_relative_to(campaign_root)
        assert not resolved.is_relative_to(closed_root)


def test_arm_flags_stage_the_right_surfaces() -> None:
    cs = _load_cloud_sweep()
    jobs = _campaign_jobs(cs, "v2_cde_test")
    for label, work, cmd in jobs:
        arm = label.split("/")[2].removeprefix("arm")
        fixture = label.split("/")[0]
        v2_profile = cs.FIXTURES[fixture]["profile_v2"]
        if arm == "C":
            assert "--paper-txt" in cmd
            assert "--profile" not in cmd
        elif arm == "D":
            assert "--profile" in cmd
            assert cmd[cmd.index("--profile") + 1] == v2_profile
            assert "--paper-txt" not in cmd
        elif arm == "E":
            assert "--paper-txt" in cmd
            assert cmd[cmd.index("--profile") + 1] == v2_profile
        assert "--scaffold" not in cmd, f"scaffold staged in scaffold-free arm {arm}"
        redacted_dir = "__redacted" in work.name
        assert ("--redact" in cmd) == redacted_dir
        assert ("/redacted" in label) == redacted_dir


def _dry_run(*extra: str) -> subprocess.CompletedProcess[str]:
    cmd = [
        sys.executable, str(SCRIPT),
        "--models", "glm-5.2", "--fixtures", "linear", "--dry-run", *extra,
    ]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)


def test_cli_refuses_de_and_redact_without_campaign() -> None:
    for extra in (["--arms", "D"], ["--arms", "E"], ["--arms", "C", "--redact"]):
        r = _dry_run(*extra)
        assert r.returncode != 0, f"{extra} ran without --campaign"
        assert "--campaign is required" in r.stderr


def test_cli_refuses_campaign_named_like_closed_root() -> None:
    r = _dry_run("--arms", "D", "--campaign", "cloud_sweep")
    assert r.returncode != 0
    assert "closed-matrix root" in r.stderr


def test_cli_dry_run_intact_and_redacted_plans_are_disjoint() -> None:
    def planned_dirs(*extra: str) -> set[str]:
        r = _dry_run("--arms", "C,D,E", "--campaign", "v2_cde_test", *extra)
        assert r.returncode == 0, r.stderr
        return {
            line.split(" -> ")[1].strip()
            for line in r.stdout.splitlines()
            if " -> " in line
        }

    intact = planned_dirs()
    redacted = planned_dirs("--redact")
    assert intact and redacted
    assert not intact & redacted, f"colliding lanes: {sorted(intact & redacted)}"
