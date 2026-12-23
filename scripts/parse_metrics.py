#!/usr/bin/env python3
"""Parse llama-bench JSON, llama-cli/completion TTFT & outputs, perplexity, drift, and assemble history rows."""

from __future__ import annotations

import argparse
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
    """Extract final perplexity estimate from `llama-perplexity` output."""
    match = re.search(
        r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*(?:\+/-\s*([0-9]+(?:\.[0-9]+)?))?",
        text,
        re.IGNORECASE,
    )
    if not match:
        return {"ppl_value": None, "ppl_error": None}
    return {
        "ppl_value": round(float(match.group(1)), 4),
        "ppl_error": round(float(match.group(2)), 4) if match.group(2) else None,
    }


def compute_drift(
    baseline_text: str,
    candidate_text: str,
    baseline_ppl: float | None = None,
    candidate_ppl: float | None = None,
) -> dict[str, Any]:
    """Compute token mismatch count and perplexity delta vs Bravo CUDA baseline."""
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

    return {
        "token_mismatch_count": total_mismatches,
        "total_tokens_compared": max_len,
        "first_divergence_token": first_div,
        "exact_match": total_mismatches == 0,
        "ppl_value": round(candidate_ppl, 4) if candidate_ppl is not None else None,
        "ppl_delta": ppl_delta,
    }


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

    p_drift = sub.add_parser("drift", help="Compute output & PPL drift vs CUDA baseline")
    p_drift.add_argument("--baseline-text", required=True)
    p_drift.add_argument("--candidate-text", required=True)
    p_drift.add_argument("--baseline-ppl", type=float, default=None)
    p_drift.add_argument("--candidate-ppl", type=float, default=None)

    p_asm = sub.add_parser("assemble-row", help="Assemble a complete history.jsonl row")
    p_asm.add_argument("--metadata", required=True)
    p_asm.add_argument("--models", required=True)
    p_asm.add_argument("--lanes", required=True)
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
    elif args.cmd == "drift":
        base_txt = _read_text(args.baseline_text)
        cand_txt = _read_text(args.candidate_text)
        result = compute_drift(base_txt, cand_txt, args.baseline_ppl, args.candidate_ppl)
        print(json.dumps(result))
    elif args.cmd == "assemble-row":
        meta = json.loads(_read_text(args.metadata))
        models = json.loads(_read_text(args.models))
        lanes = json.loads(_read_text(args.lanes))
        dirty_reasons = json.loads(args.dirty_reasons)
        warnings = list(meta.get("warnings", [])) + json.loads(args.warnings)
        dirty = bool(args.dirty or dirty_reasons)

        has_failure = any(ln.get("status") in ("crash", "build_fail") for ln in lanes)
        status = "dirty" if dirty else ("red" if has_failure else "green")

        row = {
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
        Path(args.output).write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
