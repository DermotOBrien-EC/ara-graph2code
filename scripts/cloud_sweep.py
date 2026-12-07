#!/usr/bin/env python3
"""Parallel open-model sweep over Ollama Cloud (or any OpenAI-compatible
`cloud` endpoint): run a panel of models x arms x fixtures through
`ara-step2 replicate`, several batches at once.

Why parallel is safe here: the model side is a remote service that handles
concurrent requests (the local single-slot bottleneck is gone), so the only
thing to cap is the LOCAL Docker exec step. Each running batch does at most one
exec at a time, so total concurrent execs <= --concurrency. With trimmed exec
resources (--exec-cpus 2 --exec-memory 4g) and a colima VM of ~10 CPU / 24 GB,
--concurrency 4 keeps execs within budget (4 x 2 = 8 CPU, 4 x 4 = 16 GB).

Resumable: `replicate` skips draws that already have an assessment.json.

Usage:
  OLLAMA key is read from --key-file (default ~/ollama_key) into OLLAMA_API_KEY.
  python scripts/cloud_sweep.py --models glm-5.2,deepseek-v4-pro \\
      --arms A,B,C --fixtures linear --k 3 --concurrency 4
  python scripts/cloud_sweep.py ... --dry-run     # print the plan only
  python scripts/cloud_sweep.py --report-only ...  # just aggregate existing dirs
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ARA = str(REPO / ".venv" / "bin" / "ara-step2")
# The default root holds the CLOSED A/B/C matrix (2026-07-17/20). `replicate`
# resumes by skipping any draw dir that already has an assessment.json, so a
# new campaign MUST run under its own --campaign namespace or its draws would
# silently reuse the closed matrix's cells (Codex plan review 2026-07-22).
SWEEP_ROOT = REPO / "out" / "step2_runs" / "cloud_sweep"

# Fixture registry. `arms` lists which arms are runnable (A/B need a committed
# Step-1 scaffold). `runs` is --runs (stochastic fixtures need >1). `data` is
# the staged code-free data dir. FreqLite is a FRESH paper (novel method, 2026
# post-cutoff) on the ETT data -- the clean capability test: arm C only (no
# committed scaffold), and the model cannot have memorized its method/numbers.
FIXTURES = {
    "linear": {
        "dir": "fixtures/step2/linear_2403_14587",
        "paper": "fixtures/step2/linear_2403_14587/paper.txt",
        "scaffold": "out/test_linear_2403/linear_2403_14587.py",
        "profile": "out/test_linear_2403/profile.json",
        # v2 = gpt-5.6-sol re-extraction (ADR-0010); arms D/E consume it.
        "profile_v2": "out/test_linear_2403_v2/profile.json",
        "data": "out/step2_runs/data/linear_2403_14587",
        "image": "ara-step2-exec",
        "runs": 1,
        "arms": "ABCDE",
    },
    "dlinear": {
        "dir": "fixtures/step2/dlinear_2205_13504",
        "paper": "fixtures/step2/dlinear_2205_13504/paper.txt",
        "scaffold": "out/test_dlinear_2205/dlinear_2205_13504.py",
        "profile": "out/test_dlinear_2205/profile.json",
        "profile_v2": "out/test_dlinear_2205_v2/profile.json",
        "data": "out/step2_runs/data/linear_2403_14587",
        "image": "ara-step2-exec-dlinear",
        "runs": 2,
        "arms": "ABCDE",
    },
    "freqlite": {
        "dir": "fixtures/step2/freqlite_2606_01339",
        "paper": "fixtures/step2/freqlite_2606_01339/paper.txt",
        # Step-1 scaffold generated 2026-07-07 via graph2code from-pdf (frozen
        # v1 + upstream_ara @ 29b477c). A FRESH method, so arm B tests whether
        # the graph representation alone preserves enough to reproduce.
        "scaffold": "out/test_freqlite_2606/freqlite_2606_01339.py",
        "profile": "out/test_freqlite_2606/profile.json",
        "profile_v2": "out/test_freqlite_2606_v2/profile.json",
        "data": "out/step2_runs/data/freqlite_2606_01339",
        "image": "ara-step2-exec-dlinear",
        "runs": 2,
        "arms": "ABCDE",
    },
    "kore": {
        "dir": "fixtures/step2/kore_2606_23575",
        "paper": "fixtures/step2/kore_2606_23575/paper.txt",
        # Step-1 scaffold generated 2026-07-10 via graph2code from-pdf. A FRESH
        # deterministic method (closed-form spline resolution selection); the
        # sklearn/numpy image, no torch. runs=1 per the deterministic (linear)
        # precedent.
        "scaffold": "out/test_kore_2606/kore_2606_23575.py",
        "profile": "out/test_kore_2606/profile.json",
        "profile_v2": "out/test_kore_2606_v2/profile.json",
        "data": "out/step2_runs/data/kore_2606_23575",
        "image": "ara-step2-exec-kore",
        "runs": 1,
        "arms": "ABCDE",
        # Harness-budget calibration (2026-07-15, not a task hint): KORE stages
        # 31 MB across 12 CSVs (ETT: 12 MB in 2), so at --read-chunk-bytes 8192
        # the 80-call ETT budget manufactures no_module failures (3/8 glm armC
        # draws, 2026-07-11). 200 ~ the same headroom ratio at 2.6x the data.
        "max_calls": 200,
    },
}


def _sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", name)


def _profile_for(arm: str, fx: dict) -> str:
    """Arms D/E consume the v2 (frontier-extracted) profile when the registry
    pins one; arm A keeps the v1 profile its closed matrix ran on."""
    if arm in ("D", "E"):
        profile = fx.get("profile_v2")
        if not profile:
            raise ValueError(f"arm {arm} needs a profile_v2 registry entry")
        return profile
    return fx["profile"]


def _arm_flags(arm: str, fx: dict) -> list[str]:
    if arm == "A":
        return ["--arm", "A", "--paper-txt", fx["paper"],
                "--scaffold", fx["scaffold"], "--profile", fx["profile"]]
    if arm == "B":
        return ["--arm", "B", "--scaffold", fx["scaffold"]]
    if arm == "C":
        return ["--arm", "C", "--paper-txt", fx["paper"]]
    if arm == "D":
        return ["--arm", "D", "--profile", _profile_for(arm, fx)]
    if arm == "E":
        return ["--arm", "E", "--paper-txt", fx["paper"],
                "--profile", _profile_for(arm, fx)]
    raise ValueError(f"bad arm {arm!r}")


def build_jobs(models, arms, fixtures, k, base_url, key_env, exec_cpus, exec_mem,
               effort=None, max_tokens=40000, temperature=None, redact=False,
               campaign=None):
    root = SWEEP_ROOT if campaign is None else SWEEP_ROOT.parent / campaign
    jobs = []
    for fname in fixtures:
        fx = FIXTURES[fname]
        for model in models:
            for arm in arms:
                if arm not in fx["arms"]:
                    continue
                cell = f"{_sanitize(model)}__arm{arm}"
                label = f"{fname}/{model}/arm{arm}"
                if redact:
                    # The redaction dimension is part of the cell identity:
                    # without the suffix a redacted invocation would resume
                    # (skip) the intact cells and vice versa.
                    cell += "__redacted"
                    label += "/redacted"
                if effort:
                    cell += f"__eff-{effort}"
                    label += f"/eff-{effort}"
                if temperature is not None:
                    cell += f"__temp-{temperature}"
                    label += f"/temp-{temperature}"
                work = root / fname / cell
                synth = [
                    "--fixture", fx["dir"], "--data", fx["data"],
                    *_arm_flags(arm, fx),
                    "--backend", "cloud", "--base-url", base_url,
                    "--api-key-env", key_env, "--model", model,
                    "--image", fx["image"], "--runs", str(fx["runs"]),
                    "--read-chunk-bytes", "8192",
                    "--max-tokens", str(max_tokens),
                    "--max-calls", str(fx.get("max_calls", 80)),
                    "--call-timeout", "1800",
                    "--cpus", str(exec_cpus), "--memory", exec_mem,
                ]
                if redact:
                    synth += ["--redact"]
                if effort:
                    synth += ["--reasoning-effort", effort]
                if temperature is not None:
                    synth += ["--temperature", str(temperature)]
                cmd = [ARA, "replicate", "--k", str(k),
                       "--work-root", str(work), "--", *synth]
                jobs.append((label, work, cmd))
    return jobs


def run_pool(jobs, concurrency, env):
    SWEEP_ROOT.mkdir(parents=True, exist_ok=True)
    running: list[tuple[str, Path, subprocess.Popen]] = []
    results: dict[str, int] = {}
    idx = 0
    while idx < len(jobs) or running:
        while idx < len(jobs) and len(running) < concurrency:
            label, work, cmd = jobs[idx]
            work.mkdir(parents=True, exist_ok=True)
            logf = open(work / "batch.log", "a")  # noqa: SIM115
            print(f"[{time.strftime('%H:%M:%S')}] START  {label}  ({idx + 1}/{len(jobs)})",
                  flush=True)
            p = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
            running.append((label, work, p))
            idx += 1
        time.sleep(3)
        still = []
        for label, work, p in running:
            rc = p.poll()
            if rc is None:
                still.append((label, work, p))
            else:
                print(f"[{time.strftime('%H:%M:%S')}] DONE   {label}  rc={rc}", flush=True)
                results[label] = rc
        running = still
    return results


def report(models, arms, fixtures, effort=None, temperature=None, redact=False,
           campaign=None):
    root = SWEEP_ROOT if campaign is None else SWEEP_ROOT.parent / campaign
    print("\n=== SWEEP RESULTS (reproduced-within-band, all cells) ===")
    header = f"{'fixture/model/arm':<44} {'K':>2}  frozen   5%    10%    15%   classes"
    print(header)
    for fname in fixtures:
        fx = FIXTURES[fname]
        for model in models:
            for arm in arms:
                if arm not in fx["arms"]:
                    continue
                cell = f"{_sanitize(model)}__arm{arm}"
                if redact:
                    cell += "__redacted"
                if effort:
                    cell += f"__eff-{effort}"
                if temperature is not None:
                    cell += f"__temp-{temperature}"
                work = root / fname / cell
                sp = work / "replicates_summary.json"
                if not sp.exists():
                    continue
                s = json.loads(sp.read_text())
                agg = s["aggregate"]
                cur = agg.get("tolerance_curve", {})

                def band(lbl):
                    v = cur.get(lbl, {})
                    return f"{v.get('reproduced_within', 0)}/{v.get('of', 0)}"
                classes = ",".join(f"{c}:{n}" for c, n in agg["failure_classes"].items())
                row = f"{fname}/{model}/arm{arm}"
                if effort:
                    row += f"/eff-{effort}"
                if temperature is not None:
                    row += f"/temp-{temperature}"
                print(row[:44].ljust(44)
                      + f" {s['k']:>2}  {band('frozen'):>5} {band('0.05'):>5} "
                      + f"{band('0.10'):>5} {band('0.15'):>5}   {classes}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="comma-separated model ids")
    ap.add_argument("--arms", default="C",
                    help="comma-separated arms (A,B,C,D,E; D/E need --campaign)")
    ap.add_argument("--fixtures", default="linear", help="comma-separated fixtures")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--base-url", default="https://ollama.com/v1")
    ap.add_argument("--key-file", default=str(Path.home() / "ollama_key"))
    ap.add_argument("--key-env", default="OLLAMA_API_KEY")
    ap.add_argument("--exec-cpus", default="2")
    ap.add_argument("--exec-memory", default="4g")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=40000,
                    help="synth completion budget per call; raise for high/max "
                         "reasoning lanes (reasoning tokens count against it - "
                         "40000 truncated a glm-5.2 eff-max turn on 2026-07-16)")
    ap.add_argument("--reasoning-effort", default=None,
                    choices=["none", "low", "medium", "high", "max"],
                    help="pass through to synth (the Ollama Cloud "
                         "chat-completions vocabulary; 'none' disables "
                         "thinking, omission runs the serve default); "
                         "suffixes work dirs with __eff-<level>")
    ap.add_argument("--temperature", type=float, default=None,
                    help="pass through to synth as a pinned recorded "
                         "treatment (omission keeps synth's 0.2 default); "
                         "suffixes work dirs with __temp-<t> so temperature "
                         "lanes never collide with the 0.2 panel cells")
    ap.add_argument("--redact", action="store_true",
                    help="run the REDACTED lane: passes --redact to synth and "
                         "suffixes work dirs with __redacted so redacted and "
                         "intact cells never share a resume dir")
    ap.add_argument("--campaign", default=None,
                    help="campaign namespace: work dirs go under "
                         "out/step2_runs/<campaign>/ instead of the default "
                         "root, which holds the CLOSED A/B/C matrix; REQUIRED "
                         "when running arms D/E or --redact so a new campaign "
                         "can never resume into (silently skip) closed cells")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    arms = [a.strip().upper() for a in args.arms.split(",") if a.strip()]
    fixtures = [f.strip() for f in args.fixtures.split(",") if f.strip()]
    for f in fixtures:
        if f not in FIXTURES:
            sys.exit(f"unknown fixture {f!r}; known: {sorted(FIXTURES)}")
    for a in arms:
        if a not in ("A", "B", "C", "D", "E"):
            sys.exit(f"unknown arm {a!r}")
    if args.campaign is not None:
        # One plain path component, and never the closed-matrix root itself:
        # "--campaign cloud_sweep" (or a ../ form resolving there) would let a
        # new C lane silently resume closed intact-C cells (Codex 2026-07-22).
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.campaign):
            sys.exit(f"--campaign must be one plain name, got {args.campaign!r}")
        if args.campaign == SWEEP_ROOT.name:
            sys.exit(f"--campaign {SWEEP_ROOT.name!r} is the closed-matrix root")
        resolved = (SWEEP_ROOT.parent / args.campaign).resolve()
        if resolved.parent != SWEEP_ROOT.parent.resolve():
            sys.exit(f"--campaign escapes {SWEEP_ROOT.parent}: {resolved}")
    if (args.redact or any(a in ("D", "E") for a in arms)) and not args.campaign:
        sys.exit("--campaign is required for arms D/E and --redact lanes: the "
                 "default root holds the closed A/B/C matrix and replicate "
                 "resumes by skipping dirs with an assessment.json")

    if args.report_only:
        report(models, arms, fixtures, args.reasoning_effort, args.temperature,
               args.redact, args.campaign)
        return 0

    jobs = build_jobs(models, arms, fixtures, args.k, args.base_url,
                      args.key_env, args.exec_cpus, args.exec_memory,
                      args.reasoning_effort, args.max_tokens, args.temperature,
                      args.redact, args.campaign)
    print(f"planned {len(jobs)} batches x K={args.k} = {len(jobs) * args.k} draws, "
          f"concurrency={args.concurrency}")
    for label, work, cmd in jobs:
        print(f"  {label:<40} -> {work.relative_to(REPO)}")
    if args.dry_run:
        return 0

    key = Path(args.key_file).read_text().strip()
    if not key:
        sys.exit(f"empty key file {args.key_file}")
    env = {**os.environ, args.key_env: key}
    t0 = time.time()
    results = run_pool(jobs, args.concurrency, env)
    # `replicate` exits 0 after writing its report regardless of draw
    # outcomes (proven: 73/73 past batches rc=0; synth's 0/1 outcome-code
    # contract does NOT apply to replicate), so ANY nonzero batch exit is a
    # driver crash (Codex 2026-07-22, recheck 2).
    fails = [lbl for lbl, rc in results.items() if rc != 0]
    print(f"\nsweep done in {(time.time() - t0) / 60:.1f} min; "
          f"{len(results)} batches, {len(fails)} unexpected failures")
    if fails:
        print("  unexpected-exit batches:", ", ".join(fails))
    report(models, arms, fixtures, args.reasoning_effort, args.temperature,
           args.redact, args.campaign)
    # rc 2 so a launch wrapper can distinguish driver failure from success
    # and refuse to spend the next stage on top of it.
    return 2 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
