#!/usr/bin/env python3
"""Detect crashes and >10% regressions, collect suspect llama.cpp commits, emit FAIL_ALERT and issue template."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

CLOSING_LINE = "I work rotating 12-hour night shifts, so replies or re-tests can take 24 to 48 hours."

SUSPECT_PATHSPECS = [
    "ggml/src/ggml-cuda",
    "ggml/src/ggml-hip",
    "ggml/src/ggml-vulkan",
    "ggml/src/ggml.c",
    "ggml/src/ggml-backend.cpp",
    "ggml/src/ggml-backend-reg.cpp",
    "ggml/src/ggml-quants.c",
    "ggml/src/ggml-cpu/quants.c",
    "ggml/src/ggml-opt.cpp",
    "ggml/src/ggml-impl.h",
    "ggml/include",
    "src/llama-graph.cpp",
    "src/models",
    "tools/llama-bench",
]


def load_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def find_last_green(history: list[dict[str, Any]]) -> dict[str, Any] | None:
    for row in reversed(history):
        if row.get("status") == "green" and not row.get("dirty"):
            return row
    return None


def detect_regressions(
    current_row: dict[str, Any],
    prev_row: dict[str, Any] | None,
    threshold_pct: float = 10.0,
    ppl_drift_warn_pct: float = 0.5,
    ttft_warn_pct: float = 25.0,
    ttft_warn_abs_ms: float = 30.0,
    kld_warn: float = 0.01,
) -> list[dict[str, Any]]:
    """Compare current_row against prev_row for op failures, crashes, >threshold_pct throughput drops, TTFT warnings, and KLD/PPL drift."""
    regressions: list[dict[str, Any]] = []
    prev_map: dict[tuple[str, str], dict[str, Any]] = {}
    if prev_row is not None:
        for entry in prev_row.get("lanes", []):
            prev_map[(entry["lane"], entry["model_id"])] = entry

    prev_pp = (prev_row.get("benchmark_config") or {}).get("bench_pp", 512) if prev_row is not None else None
    curr_pp = (current_row.get("benchmark_config") or {}).get("bench_pp", 512)
    skip_pp_cmp = prev_row is not None and prev_pp != curr_pp

    prev_ops_map = (prev_row.get("backend_ops") or {}) if prev_row is not None else {}
    for lane_name, ops in (current_row.get("backend_ops") or {}).items():
        ost = ops.get("status")
        if ost == "error":
            regressions.append(
                {
                    "lane": lane_name,
                    "model_id": "backend-ops",
                    "metric": "test-backend-ops",
                    "prev_value": "pass",
                    "curr_value": f"{ops.get('passed', 0)}/{ops.get('total', 0)} ({ost})",
                    "delta_pct": None,
                    "kind": "op_fail",
                }
            )
        elif ost == "fail":
            prev_ops = prev_ops_map.get(lane_name)
            curr_failed = ops.get("failed_ops") or []
            if prev_ops is not None:
                prev_failed = prev_ops.get("failed_ops") or []
                is_new_reg = (
                    prev_ops.get("status") == "pass"
                    or bool(set(curr_failed) - set(prev_failed))
                    or len(curr_failed) > len(prev_failed)
                )
                if is_new_reg:
                    regressions.append(
                        {
                            "lane": lane_name,
                            "model_id": "backend-ops",
                            "metric": "test-backend-ops",
                            "prev_value": prev_ops.get("status", "pass"),
                            "curr_value": f"{ops.get('passed', 0)}/{ops.get('total', 0)} ({ost})",
                            "delta_pct": None,
                            "kind": "op_fail",
                        }
                    )

    cuda_ppl_map: dict[str, float] = {}
    for entry in current_row.get("lanes", []):
        if entry.get("lane") == "bravo-cuda":
            pv = (entry.get("drift_vs_cuda") or {}).get("ppl_value")
            if pv is not None and pv > 0:
                cuda_ppl_map[entry["model_id"]] = float(pv)

    for curr in current_row.get("lanes", []):
        lane = curr["lane"]
        model_id = curr["model_id"]
        status = curr.get("status")
        if status == "crash":
            regressions.append(
                {
                    "lane": lane,
                    "model_id": model_id,
                    "metric": "status",
                    "prev_value": prev_map.get((lane, model_id), {}).get("status", "unknown"),
                    "curr_value": "crash",
                    "delta_pct": None,
                    "kind": "crash",
                }
            )
            continue
        if status == "build_fail":
            regressions.append(
                {
                    "lane": lane,
                    "model_id": model_id,
                    "metric": "status",
                    "prev_value": prev_map.get((lane, model_id), {}).get("status", "unknown"),
                    "curr_value": "build_fail",
                    "delta_pct": None,
                    "kind": "build_fail",
                }
            )
            continue
        if status != "pass":
            continue

        prev = prev_map.get((lane, model_id))
        if prev and prev.get("status") == "pass":
            # Higher-is-better throughput metrics (skip pp_tok_s if bench_pp changed across runs).
            for metric in ("pp_tok_s", "tg_tok_s"):
                if metric == "pp_tok_s" and skip_pp_cmp:
                    continue
                pv = prev.get(metric)
                cv = curr.get(metric)
                if pv is not None and cv is not None and pv > 0:
                    delta_pct = round(((cv - pv) / pv) * 100.0, 2)
                    if delta_pct < -threshold_pct:
                        regressions.append(
                            {
                                "lane": lane,
                                "model_id": model_id,
                                "metric": metric,
                                "prev_value": pv,
                                "curr_value": cv,
                                "delta_pct": delta_pct,
                                "kind": "perf_regression",
                            }
                        )
                    elif delta_pct > threshold_pct:
                        regressions.append(
                            {
                                "lane": lane,
                                "model_id": model_id,
                                "metric": metric,
                                "prev_value": pv,
                                "curr_value": cv,
                                "delta_pct": delta_pct,
                                "kind": "perf_improvement",
                            }
                        )
            # Lower-is-better latency metric (warning-only; requires both >ttft_warn_pct and >ttft_warn_abs_ms).
            pv_t = prev.get("ttft_ms")
            cv_t = curr.get("ttft_ms")
            if pv_t is not None and cv_t is not None and pv_t > 0:
                abs_delta = round(cv_t - pv_t, 2)
                delta_pct = round(((cv_t - pv_t) / pv_t) * 100.0, 2)
                if delta_pct > ttft_warn_pct and abs_delta > ttft_warn_abs_ms:
                    regressions.append(
                        {
                            "lane": lane,
                            "model_id": model_id,
                            "metric": "ttft_ms",
                            "prev_value": pv_t,
                            "curr_value": cv_t,
                            "delta_pct": delta_pct,
                            "kind": "ttft_warn",
                        }
                    )

        # Output drift vs Bravo CUDA golden baseline (skip CUDA itself).
        if lane != "bravo-cuda":
            drift = curr.get("drift_vs_cuda") or {}
            mean_kld = drift.get("mean_kld")
            if mean_kld is not None and float(mean_kld) > kld_warn:
                regressions.append(
                    {
                        "lane": lane,
                        "model_id": model_id,
                        "metric": "mean_kld",
                        "prev_value": 0.0,
                        "curr_value": float(mean_kld),
                        "delta_pct": None,
                        "kind": "drift",
                    }
                )
            ppl_delta = drift.get("ppl_delta")
            ref_ppl = cuda_ppl_map.get(model_id) or drift.get("ppl_value")
            if ppl_delta is not None and ref_ppl is not None and ref_ppl > 0:
                rel_pct = round((float(ppl_delta) / float(ref_ppl)) * 100.0, 3)
                if rel_pct > ppl_drift_warn_pct:
                    regressions.append(
                        {
                            "lane": lane,
                            "model_id": model_id,
                            "metric": "ppl_delta",
                            "prev_value": 0.0,
                            "curr_value": ppl_delta,
                            "delta_pct": rel_pct,
                            "kind": "drift",
                        }
                    )

    return regressions


def collect_suspect_commits(llama_repo: str | Path, last_green_sha: str, first_red_sha: str) -> list[dict[str, str]]:
    """Collect candidate suspect commits touching ggml-cuda/hip, ggml-vulkan, or core ggml."""
    repo_path = Path(llama_repo)
    if not last_green_sha or not first_red_sha or not (repo_path / ".git").exists():
        return []
    if last_green_sha == first_red_sha:
        return []

    cmd = [
        "git",
        "-C",
        str(repo_path),
        "log",
        "--oneline",
        f"{last_green_sha}..{first_red_sha}",
        "--",
        *SUSPECT_PATHSPECS,
    ]
    res = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if res.returncode != 0:
        return []

    commits: list[dict[str, str]] = []
    seen: set[str] = set()
    for line in res.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(" ", 1)
        sha = parts[0]
        subject = parts[1] if len(parts) > 1 else ""
        if sha not in seen:
            seen.add(sha)
            commits.append({"sha": sha, "subject": subject})
    return commits


def render_fail_alert(
    row: dict[str, Any],
    last_green_sha: str,
    regressions: list[dict[str, Any]],
    suspect_commits: list[dict[str, str]],
    issue_path: str | None,
) -> str:
    short_sha = row["llama_cpp_short_sha"]
    lines = [
        "======================================================================",
        f"FAIL_ALERT: RDNA 4 vs CUDA diff turned RED at {short_sha}",
        f"  Run ID        : {row['run_id']}",
        f"  Last Green SHA: {last_green_sha or 'none (first baseline)'}",
        f"  First Red SHA : {row['llama_cpp_sha']}",
        "  Findings:",
    ]
    for reg in regressions:
        delta = f" ({reg['delta_pct']:+.2f}%)" if reg["delta_pct"] is not None else ""
        lines.append(
            f"    - [{reg['kind'].upper()}] {reg['lane']} / {reg['model_id']} :: "
            f"{reg['metric']}: {reg['prev_value']} -> {reg['curr_value']}{delta}"
        )

    lines.append("  Candidate suspect commits (ggml-cuda/hip, ggml-vulkan, core ggml):")
    if suspect_commits:
        for c in suspect_commits[:20]:
            lines.append(f"    * {c['sha']} {c['subject']}")
    else:
        lines.append("    (none found in range or llama.cpp git tree unavailable)")

    if issue_path:
        lines.append(f"  Issue template: {issue_path}")
        lines.append(
            f"  Manual submit : gh issue create --repo ggml-org/llama.cpp "
            f"--title \"[Bug]: regression on RX 9070 XT (gfx1201) at {short_sha}\" "
            f"--body-file \"{issue_path}\""
        )
    lines.append("======================================================================")
    return "\n".join(lines)


def render_issue_template(
    row: dict[str, Any],
    last_green_sha: str,
    regressions: list[dict[str, Any]],
    suspect_commits: list[dict[str, str]],
    pages_base_url: str,
    models_cfg: dict[str, Any] | None = None,
) -> str:
    env = row["environment"]
    alpha = env["alpha"]
    bravo = env["bravo"]
    dpm = alpha["amdgpu_dpm"]
    short_sha = row["llama_cpp_short_sha"]
    first_red = row["llama_cpp_sha"]
    diff_url = f"{pages_base_url.rstrip('/')}/#run-{short_sha}"
    bcfg = row.get("benchmark_config") or {}
    bench_pp = int(bcfg.get("bench_pp", 512))
    bench_tg = int(bcfg.get("bench_tg", 128))
    bench_reps = int(bcfg.get("bench_reps", 5))

    reg_lines = []
    for reg in regressions:
        delta = f" ({reg['delta_pct']:+.2f}%)" if reg["delta_pct"] is not None else ""
        reg_lines.append(
            f"- **{reg['kind']}** `{reg['lane']}` / `{reg['model_id']}` — "
            f"`{reg['metric']}`: `{reg['prev_value']}` -> `{reg['curr_value']}`{delta}"
        )

    # Pick first non-backend-ops affected model (or fallback to first model in row).
    affected_model_id = next(
        (r["model_id"] for r in regressions if r.get("model_id") and r["model_id"] != "backend-ops"),
        next(iter(row.get("models", {}).keys()), ""),
    )
    model_info = dict(row.get("models", {}).get(affected_model_id, {}))
    if models_cfg and affected_model_id:
        for m in models_cfg.get("models", []):
            if m.get("id") == affected_model_id:
                model_info.setdefault("hf_repo", m.get("hf_repo"))
                model_info.setdefault("download_url", m.get("download_url"))
                break
    model_file = model_info.get("filename", "<model.gguf>")
    model_sha = model_info.get("sha256", "<sha256>")
    hf_repo = model_info.get("hf_repo")
    download_url = model_info.get("download_url")
    model_src_line = ""
    if hf_repo or download_url:
        parts = []
        if hf_repo:
            parts.append(f"HF repo: `{hf_repo}`")
        if download_url:
            parts.append(f"[Download]({download_url})")
        model_src_line = " · ".join(parts) + "\n"

    commit_lines = (
        "\n".join(f"- `{c['sha']}` {c['subject']}" for c in suspect_commits)
        if suspect_commits
        else "- _No filtered commits found in `LAST_GREEN_SHA..FIRST_RED_SHA` (check full range or toolchain change)._"
    )

    affected_lane = regressions[0]["lane"] if regressions else "alpha-rocm"
    if affected_lane == "alpha-rocm":
        cmake_cmd = (
            "HIPCXX=\"$(hipconfig -l)/clang\" HIP_PATH=\"$(hipconfig -R)\" "
            "cmake -B build-rocm -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON "
            "-DLLAMA_BUILD_TESTS=ON -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201\n"
            "cmake --build build-rocm --config Release --target llama-bench llama-cli llama-perplexity test-backend-ops -j"
        )
        repro_cmd = (
            f"HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-bench "
            f"-m {model_file} -p {bench_pp} -n {bench_tg} -ngl 99 -fa 1 -r {bench_reps} -o json"
        )
    elif affected_lane == "alpha-vulkan":
        cmake_cmd = (
            "cmake -B build-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON "
            "-DLLAMA_BUILD_TESTS=ON -DGGML_VULKAN=ON\n"
            "cmake --build build-vulkan --config Release --target llama-bench llama-cli llama-perplexity test-backend-ops -j"
        )
        repro_cmd = (
            f"GGML_VK_VISIBLE_DEVICES=0 ./build-vulkan/bin/llama-bench "
            f"-m {model_file} -p {bench_pp} -n {bench_tg} -ngl 99 -fa 1 -r {bench_reps} -o json"
        )
    else:
        cmake_cmd = (
            "cmake -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON "
            "-DLLAMA_BUILD_TESTS=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86\n"
            "cmake --build build-cuda --config Release --target llama-bench llama-cli llama-perplexity test-backend-ops -j"
        )
        repro_cmd = (
            f"./build-cuda/bin/llama-bench "
            f"-m {model_file} -p {bench_pp} -n {bench_tg} -ngl 99 -fa 1 -r {bench_reps} -o json"
        )

    extra_sections: list[str] = []
    op_fails = [r for r in regressions if r.get("kind") == "op_fail"]
    if op_fails:
        bops = row.get("backend_ops") or {}
        ops_lines = ["### Failing `test-backend-ops` Cases", ""]
        for r in op_fails:
            ol = r["lane"]
            oinfo = bops.get(ol) or {}
            ofilter = oinfo.get("ops_filter") or "MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT,ROPE,RMS_NORM,GET_ROWS,SOFT_MAX"
            b_name = "ROCm0" if ol == "alpha-rocm" else ("Vulkan0" if ol == "alpha-vulkan" else "CUDA0")
            b_env = "HIP_VISIBLE_DEVICES=0 " if ol == "alpha-rocm" else ("GGML_VK_VISIBLE_DEVICES=0 " if ol == "alpha-vulkan" else "")
            b_dir = "build-rocm" if ol == "alpha-rocm" else ("build-vulkan" if ol == "alpha-vulkan" else "build-cuda")
            ops_lines.append(f"**{ol}** (`{oinfo.get('passed', 0)}/{oinfo.get('total', 0)}` passed, exit `{oinfo.get('exit_code', 1)}`):")
            ops_lines.append("```bash")
            ops_lines.append(f"{b_env}./{b_dir}/bin/test-backend-ops test -b {b_name} -o '{ofilter}'")
            ops_lines.append("```")
            for fop in (oinfo.get("failed_ops") or [])[:20]:
                ops_lines.append(f"- `{fop}`")
            ops_lines.append("")
        extra_sections.append("\n".join(ops_lines).rstrip())

    log_blocks: list[str] = []
    for ln in row.get("lanes", []):
        if ln.get("status") in ("crash", "build_fail") and (ln.get("stderr_tail") or "").strip():
            tail_txt = ln["stderr_tail"].strip()
            log_blocks.append(
                f"<details><summary>Stderr / Build Log Tail ({ln['lane']} / {ln['model_id']})</summary>\n\n"
                f"```text\n{tail_txt}\n```\n\n</details>"
            )
    if log_blocks:
        extra_sections.append("### Failure Logs\n\n" + "\n\n".join(log_blocks))

    extra_md = ("\n\n" + "\n\n".join(extra_sections)) if extra_sections else ""

    return f"""### Summary

Daily automated differential benchmark (`RDNA 4 vs CUDA`) detected a regression/crash at `{short_sha}`.

- **Last green SHA:** `{last_green_sha or "N/A"}`
- **First red SHA:** `{first_red}`
- **Diff report row:** {diff_url}

### Observed Regressions / Failures

{chr(10).join(reg_lines)}

### Candidate Suspect Commits (`ggml-cuda/hip`, `ggml-vulkan`, core `ggml`, `src/models`)

{commit_lines}

### Environment

| Component | Alpha (RX 9070 XT 16GB / gfx1201) | Bravo (RTX 3080 12GB Baseline) |
| --- | --- | --- |
| Kernel | `{alpha['kernel']}` | `{bravo['kernel']}` |
| linux-firmware | `{alpha['linux_firmware']}` | `{bravo['linux_firmware']}` |
| ROCm / CUDA | `{alpha['rocm_version']}` | `{bravo['cuda_version']}` (driver `{bravo['nvidia_driver']}`) |
| Mesa | `{alpha['mesa_version']}` | N/A |
| Clock state | `level={dpm['performance_level']}`, `sclk={dpm['sclk_active_mhz']}` / ceil `{dpm['sclk_ceiling_mhz']}` MHz (`pinned={dpm['pinned']}`) | `locked={bravo['clocks']['locked']}`, `lock_mhz={bravo['clocks']['lock_mhz']}`, `power_limit={bravo['clocks']['power_limit_w']}W` |

### Build & Exact Repro Command

Model: `{model_file}` (SHA-256: `{model_sha}`)
{model_src_line}
```bash
{cmake_cmd}
{repro_cmd}
```
{extra_md}

{CLOSING_LINE}
"""


def analyze_row(
    row: dict[str, Any],
    history: list[dict[str, Any]],
    llama_repo: str | Path | None = None,
    reports_dir: str | Path | None = None,
    threshold_pct: float = 10.0,
    ppl_drift_warn_pct: float = 0.5,
    ttft_warn_pct: float = 25.0,
    ttft_warn_abs_ms: float = 30.0,
    kld_warn: float = 0.01,
    models_cfg: dict[str, Any] | None = None,
    pages_base_url: str = "https://nathanw0821.github.io/rdna4-cuda-diff",
) -> tuple[dict[str, Any], str]:
    """Mutate a copy of row with regressions/suspect_commits/issue_template_path and return (row, alert_text)."""
    updated = json.loads(json.dumps(row))
    last_green = find_last_green(history)
    prev_row = last_green if last_green is not None else (history[-1] if history else None)
    last_green_sha = last_green["llama_cpp_sha"] if last_green else ""

    regressions = detect_regressions(
        updated,
        prev_row,
        threshold_pct=threshold_pct,
        ppl_drift_warn_pct=ppl_drift_warn_pct,
        ttft_warn_pct=ttft_warn_pct,
        ttft_warn_abs_ms=ttft_warn_abs_ms,
        kld_warn=kld_warn,
    )
    updated["regressions"] = regressions

    warnings = list(updated.get("warnings") or [])
    if prev_row is not None:
        prev_pp = (prev_row.get("benchmark_config") or {}).get("bench_pp", 512)
        curr_pp = (updated.get("benchmark_config") or {}).get("bench_pp", 512)
        if prev_pp != curr_pp:
            note = f"Skipped pp_tok_s baseline comparison: bench_pp changed {prev_pp} -> {curr_pp}"
            if note not in warnings:
                warnings.append(note)
    prev_ops_map = (prev_row.get("backend_ops") or {}) if prev_row is not None else {}
    op_fail_lanes = {r["lane"] for r in regressions if r.get("kind") == "op_fail"}
    for lane_name, ops in (updated.get("backend_ops") or {}).items():
        if ops.get("status") == "fail" and lane_name not in op_fail_lanes:
            curr_failed = ops.get("failed_ops") or []
            first_op = curr_failed[0] if curr_failed else "see CSV"
            prev_status = prev_ops_map.get(lane_name, {}).get("status")
            tag = "unchanged" if prev_status == "fail" else "known"
            note = (
                f"backend_ops_baseline_fail: {lane_name} {ops.get('passed', 0)}/{ops.get('total', 0)} "
                f"({len(curr_failed)} {tag} failure(s): {first_op})"
            )
            if note not in warnings:
                warnings.append(note)
    for r in regressions:
        if r.get("kind") == "ttft_warn":
            note = (
                f"ttft_warn: {r['lane']}/{r['model_id']} ttft_ms "
                f"{r['prev_value']} -> {r['curr_value']} ms ({r['delta_pct']:+.2f}%)"
            )
            if note not in warnings:
                warnings.append(note)
    updated["warnings"] = warnings

    # Hard red conditions: op_fail, crash, build_fail, or >threshold_pct steady-state throughput regression.
    hard_red = any(r["kind"] in ("op_fail", "crash", "build_fail", "perf_regression") for r in regressions)

    if updated.get("dirty"):
        updated["status"] = "dirty"
    elif hard_red:
        updated["status"] = "red"
    else:
        updated["status"] = "green"

    alert_text = ""
    if updated["status"] == "red":
        suspects = (
            collect_suspect_commits(llama_repo, last_green_sha, updated["llama_cpp_sha"])
            if llama_repo and last_green_sha
            else []
        )
        updated["suspect_commits"] = suspects

        issue_path_str: str | None = None
        if reports_dir is not None:
            rdir = Path(reports_dir)
            rdir.mkdir(parents=True, exist_ok=True)
            issue_file = rdir / f"issue_{updated['llama_cpp_short_sha']}.md"
            issue_file.write_text(
                render_issue_template(
                    updated, last_green_sha, regressions, suspects, pages_base_url, models_cfg=models_cfg
                ),
                encoding="utf-8",
            )
            issue_path_str = str(issue_file)
        updated["issue_template_path"] = issue_path_str
        alert_text = render_fail_alert(updated, last_green_sha, regressions, suspects, issue_path_str)
    else:
        has_improvement = any(r["kind"] == "perf_improvement" for r in regressions)
        if updated["status"] == "green" and has_improvement and llama_repo and last_green_sha:
            updated["suspect_commits"] = collect_suspect_commits(
                llama_repo, last_green_sha, updated["llama_cpp_sha"]
            )
        else:
            updated["suspect_commits"] = []
        updated["issue_template_path"] = None

    return updated, alert_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze benchmark row for regressions and generate alerts.")
    parser.add_argument("--row", required=True, help="Path to newly assembled row JSON (updated in-place)")
    parser.add_argument("--history", required=True, help="Path to existing results/history.jsonl")
    parser.add_argument("--llama-repo", default="", help="Path to local ggml-org/llama.cpp git checkout")
    parser.add_argument("--models-config", default="", help="Optional path to config/models.json for HF URLs")
    parser.add_argument("--reports-dir", default="reports", help="Directory for generated issue templates")
    parser.add_argument("--threshold-pct", type=float, default=10.0)
    parser.add_argument("--ppl-drift-warn-pct", type=float, default=0.5, help="Warn on relative PPL delta > N%% vs CUDA")
    parser.add_argument("--kld-warn", type=float, default=0.01, help="Warn on mean KL divergence > N vs CUDA")
    parser.add_argument("--ttft-warn-pct", type=float, default=25.0, help="Warn on TTFT increase > N%% (with --ttft-warn-abs-ms)")
    parser.add_argument("--ttft-warn-abs-ms", type=float, default=30.0, help="Warn on TTFT increase > N ms (with --ttft-warn-pct)")
    parser.add_argument("--ppl-drift-warn", type=float, default=None, help="Deprecated alias (ignored when --ppl-drift-warn-pct is used)")
    parser.add_argument("--pages-base-url", default="https://nathanw0821.github.io/rdna4-cuda-diff")
    args = parser.parse_args(argv)

    row_path = Path(args.row)
    row = json.loads(row_path.read_text(encoding="utf-8"))
    history = load_history(Path(args.history))
    models_cfg = None
    if args.models_config and Path(args.models_config).exists():
        models_cfg = json.loads(Path(args.models_config).read_text(encoding="utf-8"))

    updated, alert_text = analyze_row(
        row,
        history,
        llama_repo=args.llama_repo or None,
        reports_dir=args.reports_dir,
        threshold_pct=args.threshold_pct,
        ppl_drift_warn_pct=args.ppl_drift_warn_pct,
        ttft_warn_pct=args.ttft_warn_pct,
        ttft_warn_abs_ms=args.ttft_warn_abs_ms,
        kld_warn=args.kld_warn,
        models_cfg=models_cfg,
        pages_base_url=args.pages_base_url,
    )
    row_path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")

    if alert_text:
        print(alert_text)
    else:
        gains = [r for r in updated["regressions"] if r.get("kind") == "perf_improvement"]
        if gains:
            print(f"PERF_IMPROVEMENT: {len(gains)} >+{args.threshold_pct:.1f}% speedup(s) at {updated['llama_cpp_short_sha']}")
            for g in gains:
                print(
                    f"  - {g['lane']} / {g['model_id']} :: {g['metric']}: "
                    f"{g['prev_value']} -> {g['curr_value']} ({g['delta_pct']:+.2f}%)"
                )
            for c in updated.get("suspect_commits", [])[:5]:
                print(f"  * {c['sha']} {c['subject']}")
        print(f"ANALYSIS OK: status={updated['status']} ({len(updated['regressions'])} warnings/drift/gain notes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
