#!/usr/bin/env python3
"""Parse llama-bench JSON, llama-cli/completion TTFT & outputs, perplexity, drift, and assemble history rows."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from pathlib import Path
from typing import Any


def parse_llama_bench_json(raw_text: str) -> dict[str, Any]:
    """Extract PP and TG tok/s and stddev from `llama-bench -o json` output."""
    text = raw_text.strip()
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end < start:
        return {"pp_tok_s": None, "pp_stddev": None, "tg_tok_s": None, "tg_stddev": None}

    entries = json.loads(text[start : end + 1])
    pp_tok_s = pp_stddev = tg_tok_s = tg_stddev = None
    for row in entries:
        n_prompt = int(row.get("n_prompt", 0) or 0)
        n_gen = int(row.get("n_gen", 0) or 0)
        avg_ts = row.get("avg_ts")
        stddev_ts = row.get("stddev_ts")
        if n_prompt > 0 and n_gen == 0 and avg_ts is not None:
            pp_tok_s = round(float(avg_ts), 2)
            pp_stddev = round(float(stddev_ts), 2) if stddev_ts is not None else None
        elif n_prompt == 0 and n_gen > 0 and avg_ts is not None:
            tg_tok_s = round(float(avg_ts), 2)
            tg_stddev = round(float(stddev_ts), 2) if stddev_ts is not None else None

    return {
        "pp_tok_s": pp_tok_s,
        "pp_stddev": pp_stddev,
        "tg_tok_s": tg_tok_s,
        "tg_stddev": tg_stddev,
    }


def parse_completion_output(stderr_text: str, stdout_text: str = "") -> dict[str, Any]:
    """Parse TTFT (prompt eval time) and stderr tail from llama-cli / llama-completion."""
    ttft_ms = None
    # Matches both old and new llama.cpp timing formats.
    patterns = [
        re.compile(r"prompt eval time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms", re.IGNORECASE),
        re.compile(r"time to first token\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*ms", re.IGNORECASE),
    ]
    for pat in patterns:
        matches = pat.findall(stderr_text)
        if matches:
            ttft_ms = round(float(matches[-1]), 2)
            break

    lines = [ln for ln in stderr_text.splitlines() if ln.strip()]
    tail = "\n".join(lines[-30:]) if lines else ""
    return {
        "ttft_ms": ttft_ms,
        "stderr_tail": tail,
        "output_chars": len(stdout_text),
    }


def parse_perplexity_output(text: str) -> dict[str, Any]:
    """Extract perplexity and optional KL-divergence statistics from `llama-perplexity` output."""
    ppl_value = ppl_error = None
    mean_kld = mean_kld_error = max_kld = p99_kld = same_top_p_pct = None

    match = re.search(
        r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(?:\+/-\s*([0-9]+(?:\.[0-9]+)?))?",
        text,
        re.IGNORECASE,
    )
    if match:
        ppl_value = round(float(match.group(1)), 4)
        ppl_error = round(float(match.group(2)), 4) if match.group(2) else None
    else:
        m_q = re.search(
            r"Mean\s+PPL\(Q\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*(?:±|\+/-)\s*([0-9]+(?:\.[0-9]+)?)",
            text,
            re.IGNORECASE,
        )
        if m_q:
            ppl_value = round(float(m_q.group(1)), 4)
            ppl_error = round(float(m_q.group(2)), 4)

    m_kld = re.search(
        r"Mean\s+KLD\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*(?:±|\+/-)\s*([0-9]+(?:\.[0-9]+)?)",
        text,
        re.IGNORECASE,
    )
    if m_kld:
        mean_kld = round(float(m_kld.group(1)), 6)
        mean_kld_error = round(float(m_kld.group(2)), 6)

    m_max = re.search(r"Maximum\s+KLD\s*:\s*([0-9]+(?:\.[0-9]+)?)", text, re.IGNORECASE)
    if m_max:
        max_kld = round(float(m_max.group(1)), 6)

    m_p99 = re.search(r"99\.0%\s+KLD\s*:\s*([0-9]+(?:\.[0-9]+)?)", text, re.IGNORECASE)
    if m_p99:
        p99_kld = round(float(m_p99.group(1)), 6)

    m_top = re.search(
        r"Same\s+top\s+p\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*(?:±|\+/-)\s*[0-9]+(?:\.[0-9]+)?\s*%",
        text,
        re.IGNORECASE,
    )
    if m_top:
        same_top_p_pct = round(float(m_top.group(1)), 3)

    return {
        "ppl_value": ppl_value,
        "ppl_error": ppl_error,
        "mean_kld": mean_kld,
        "mean_kld_error": mean_kld_error,
        "max_kld": max_kld,
        "p99_kld": p99_kld,
        "same_top_p_pct": same_top_p_pct,
    }


def parse_backend_ops_csv(raw_text: str, ops_filter: str = "", exit_code: int = 0) -> dict[str, Any]:
    """Parse `test-backend-ops test --output csv` stdout/stderr (ignoring driver preamble lines)."""
    header_prefix = "test_time,build_commit,backend_name,op_name"
    lines = raw_text.splitlines()
    start_idx = None
    for idx, line in enumerate(lines):
        if line.strip().startswith(header_prefix):
            start_idx = idx
            break

    if start_idx is None:
        return {
            "status": "error",
            "ops_filter": ops_filter,
            "passed": 0,
            "total": 0,
            "failed_ops": ["no CSV output produced by test-backend-ops"],
            "exit_code": int(exit_code),
        }

    csv_lines = [lines[start_idx]]
    for line in lines[start_idx + 1 :]:
        s = line.strip()
        if not s:
            continue
        # Stop if a trailing non-CSV summary line appears (CSV rows always have >=10 commas).
        if s.count(",") < 10:
            continue
        csv_lines.append(line)

    reader = csv.DictReader(io.StringIO("\n".join(csv_lines)))
    total = 0
    passed = 0
    failed_ops: list[str] = []
    for row in reader:
        sup = str(row.get("supported", "")).strip().lower()
        if sup not in ("1", "true"):
            continue
        total += 1
        ok = str(row.get("passed", "")).strip().lower() in ("1", "true")
        if ok:
            passed += 1
        elif len(failed_ops) < 20:
            op_name = (row.get("op_name") or "").strip()
            op_params = (row.get("op_params") or "").strip()
            err_msg = (row.get("error_message") or "").strip()
            sig = f"{op_name}({op_params})"
            if err_msg:
                sig = f"{sig} — {err_msg}"
            failed_ops.append(sig)

    if total == 0:
        status = "error" if exit_code != 0 else "pass"
    elif failed_ops or passed < total or exit_code != 0:
        status = "fail"
    else:
        status = "pass"

    return {
        "status": status,
        "ops_filter": ops_filter,
        "passed": passed,
        "total": total,
        "failed_ops": failed_ops,
        "exit_code": int(exit_code),
    }


def compute_drift(
    baseline_text: str,
    candidate_text: str,
    baseline_ppl: float | None = None,
    candidate_ppl: float | None = None,
    ppl_error: float | None = None,
    mean_kld: float | None = None,
    mean_kld_error: float | None = None,
    max_kld: float | None = None,
    p99_kld: float | None = None,
    same_top_p_pct: float | None = None,
) -> dict[str, Any]:
    """Compute word-level greedy drift, perplexity delta, and optional KL-divergence vs Bravo CUDA baseline."""
    base_tokens = baseline_text.split()
    cand_tokens = candidate_text.split()
    max_len = max(len(base_tokens), len(cand_tokens))
    min_len = min(len(base_tokens), len(cand_tokens))

    positional_mismatches = sum(1 for i in range(min_len) if base_tokens[i] != cand_tokens[i])
    length_mismatches = max_len - min_len
    total_mismatches = positional_mismatches + length_mismatches

    first_div: int | None = None
    for i in range(min_len):
        if base_tokens[i] != cand_tokens[i]:
            first_div = i + 1
            break
    if first_div is None and length_mismatches > 0:
        first_div = min_len + 1

    ppl_delta = None
    if baseline_ppl is not None and candidate_ppl is not None:
        ppl_delta = round(abs(candidate_ppl - baseline_ppl), 4)

    out: dict[str, Any] = {
        "token_mismatch_count": total_mismatches,
        "total_tokens_compared": max_len,
        "first_divergence_token": first_div,
        "exact_match": total_mismatches == 0,
        "ppl_value": round(candidate_ppl, 4) if candidate_ppl is not None else None,
        "ppl_delta": ppl_delta,
    }
    if ppl_error is not None:
        out["ppl_error"] = round(ppl_error, 4)
    if mean_kld is not None:
        out["mean_kld"] = round(mean_kld, 6)
    if mean_kld_error is not None:
        out["mean_kld_error"] = round(mean_kld_error, 6)
    if max_kld is not None:
        out["max_kld"] = round(max_kld, 6)
    if p99_kld is not None:
        out["p99_kld"] = round(p99_kld, 6)
    if same_top_p_pct is not None:
        out["same_top_p_pct"] = round(same_top_p_pct, 3)
    return out


def _read_text(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parse llama.cpp benchmark outputs.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bench = sub.add_parser("bench", help="Parse llama-bench JSON output")
    p_bench.add_argument("input_file")

    p_comp = sub.add_parser("completion", help="Parse llama-cli/completion timing & stderr")
    p_comp.add_argument("stderr_file")
    p_comp.add_argument("--stdout-file", default="")

    p_ppl = sub.add_parser("perplexity", help="Parse llama-perplexity output")
    p_ppl.add_argument("input_file")

    p_ops = sub.add_parser("backend-ops", help="Parse test-backend-ops CSV output")
    p_ops.add_argument("input_file")
    p_ops.add_argument("--ops-filter", default="")
    p_ops.add_argument("--exit-code", type=int, default=0)

    p_drift = sub.add_parser("drift", help="Compute output, PPL, and KLD drift vs CUDA baseline")
    p_drift.add_argument("--baseline-text", required=True)
    p_drift.add_argument("--candidate-text", required=True)
    p_drift.add_argument("--baseline-ppl", type=float, default=None)
    p_drift.add_argument("--candidate-ppl", type=float, default=None)
    p_drift.add_argument("--ppl-error", type=float, default=None)
    p_drift.add_argument("--mean-kld", type=float, default=None)
    p_drift.add_argument("--mean-kld-error", type=float, default=None)
    p_drift.add_argument("--max-kld", type=float, default=None)
    p_drift.add_argument("--p99-kld", type=float, default=None)
    p_drift.add_argument("--same-top-p-pct", type=float, default=None)

    p_asm = sub.add_parser("assemble-row", help="Assemble a complete history.jsonl row")
    p_asm.add_argument("--metadata", required=True)
    p_asm.add_argument("--models", required=True)
    p_asm.add_argument("--lanes", required=True)
    p_asm.add_argument("--benchmark-config", default="")
    p_asm.add_argument("--backend-ops", default="")
    p_asm.add_argument("--dirty", action="store_true")
    p_asm.add_argument("--dirty-reasons", default="[]")
    p_asm.add_argument("--warnings", default="[]")
    p_asm.add_argument("--output", required=True)

    args = parser.parse_args(argv)

    if args.cmd == "bench":
        result = parse_llama_bench_json(_read_text(args.input_file))
        print(json.dumps(result))
    elif args.cmd == "completion":
        stdout_txt = _read_text(args.stdout_file) if args.stdout_file else ""
        result = parse_completion_output(_read_text(args.stderr_file), stdout_txt)
        print(json.dumps(result))
    elif args.cmd == "perplexity":
        result = parse_perplexity_output(_read_text(args.input_file))
        print(json.dumps(result))
    elif args.cmd == "backend-ops":
        result = parse_backend_ops_csv(_read_text(args.input_file), args.ops_filter, args.exit_code)
        print(json.dumps(result))
    elif args.cmd == "drift":
        base_txt = _read_text(args.baseline_text)
        cand_txt = _read_text(args.candidate_text)
        result = compute_drift(
            base_txt,
            cand_txt,
            args.baseline_ppl,
            args.candidate_ppl,
            ppl_error=args.ppl_error,
            mean_kld=args.mean_kld,
            mean_kld_error=args.mean_kld_error,
            max_kld=args.max_kld,
            p99_kld=args.p99_kld,
            same_top_p_pct=args.same_top_p_pct,
        )
        print(json.dumps(result))
    elif args.cmd == "assemble-row":
        meta = json.loads(_read_text(args.metadata))
        models = json.loads(_read_text(args.models))
        lanes = json.loads(_read_text(args.lanes))
        dirty_reasons = json.loads(args.dirty_reasons)
        warnings = list(meta.get("warnings", [])) + json.loads(args.warnings)
        dirty = bool(args.dirty or dirty_reasons)

        backend_ops = json.loads(_read_text(args.backend_ops)) if args.backend_ops else None
        has_op_failure = bool(
            backend_ops and any(v.get("status") in ("fail", "error") for v in backend_ops.values())
        )
        has_failure = any(ln.get("status") in ("crash", "build_fail") for ln in lanes) or has_op_failure
        status = "dirty" if dirty else ("red" if has_failure else "green")

        row: dict[str, Any] = {
            "schema_version": "1.0",
            "run_id": meta["run_id"],
            "timestamp_utc": meta["timestamp_utc"],
            "llama_cpp_sha": meta["llama_cpp_sha"],
            "llama_cpp_short_sha": meta["llama_cpp_short_sha"],
            "status": status,
            "dirty": dirty,
            "dirty_reasons": sorted(set(dirty_reasons)),
            "warnings": warnings,
            "environment": meta["environment"],
            "models": models,
            "lanes": lanes,
            "regressions": [],
            "suspect_commits": [],
            "issue_template_path": None,
        }
        if args.benchmark_config:
            row["benchmark_config"] = json.loads(_read_text(args.benchmark_config))
        if backend_ops is not None:
            row["backend_ops"] = backend_ops
        Path(args.output).write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
