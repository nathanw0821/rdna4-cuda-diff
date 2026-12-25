#!/usr/bin/env bash
# Benchmark execution across bravo-cuda, alpha-vulkan, and alpha-rocm with peak VRAM + drift capture.

if [[ -n "${_RDNA4_BENCH_SH:-}" ]]; then
  return 0
fi
_RDNA4_BENCH_SH=1

run_single_lane_model() {
  local lane="$1"
  local model_id="$2"
  local model_file="$3"
  local run_tmp="$4"
  local lane_out_json="$5"
  local build_ok="$6"

  local status="pass" exit_code=0 stderr_tail=""
  local pp_tok_s="null" pp_stddev="null" tg_tok_s="null" tg_stddev="null"
  local ttft_ms="null" peak_vram_mb="null" thermal_throttled="false"
  local ppl_value="null"

  local out_dir="${run_tmp}/${lane}/${model_id}"
  mkdir -p "$out_dir"

  if [[ "$build_ok" != "1" ]]; then
    status="build_fail"
    exit_code=1
    stderr_tail="build failed or toolchain unavailable for ${lane}"
  else
    local bdir model_path env_prefix=""
    bdir="$(lane_bin_dir "$lane")"
    if [[ "$lane" == "bravo-cuda" ]]; then
      model_path="${BRAVO_MODEL_DIR}/${model_file}"
    else
      model_path="${ALPHA_MODEL_DIR}/${model_file}"
      if [[ "$lane" == "alpha-vulkan" ]]; then
        env_prefix="GGML_VK_VISIBLE_DEVICES=${GGML_VK_VISIBLE_DEVICES:-0}"
      else
        env_prefix="HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0} ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-0}"
      fi
    fi

    # 10s warmup pass so temps and clocks settle before timing.
    run_gpu_warmup "$lane" "${bdir}/llama-bench" "$model_path"

    # Start peak-VRAM + thermal-throttle background sampler.
    local vram_log="${out_dir}/vram_samples.txt"
    : >"$vram_log"
    local sampler_pid=""
    if [[ "$lane" == "bravo-cuda" ]]; then
      (
        while true; do
          bravo_ssh "nvidia-smi --query-gpu=memory.used,clocks_throttle_reasons.hw_thermal_slowdown,clocks_throttle_reasons.sw_thermal_slowdown --format=csv,noheader,nounits" >>"$vram_log" 2>/dev/null || true
          sleep 0.5
        done
      ) &
      sampler_pid=$!
    else
      local dev="/sys/class/drm/${ALPHA_DRM_CARD}/device"
      local hwmon_dir="" junc_in="" junc_crit=110000 mem_in="" mem_crit=108000
      for hwmon_dir in "$dev"/hwmon/hwmon*; do
        [[ -d "$hwmon_dir" ]] && break
        hwmon_dir=""
      done
      if [[ -n "$hwmon_dir" ]]; then
        local lbl
        for lbl in "$hwmon_dir"/temp*_label; do
          [[ -f "$lbl" ]] || continue
          local lname base
          lname="$(<"$lbl")"
          base="${lbl%_label}"
          if [[ "$lname" == "junction" && -f "${base}_input" ]]; then
            junc_in="${base}_input"
            [[ -f "${base}_crit" ]] && junc_crit="$(<"${base}_crit")"
          elif [[ "$lname" == "mem" && -f "${base}_input" ]]; then
            mem_in="${base}_input"
            [[ -f "${base}_crit" ]] && mem_crit="$(<"${base}_crit")"
          fi
        done
        if [[ -z "$junc_in" && -f "$hwmon_dir/temp1_input" ]]; then
          junc_in="$hwmon_dir/temp1_input"
          [[ -f "$hwmon_dir/temp1_crit" ]] && junc_crit="$(<"$hwmon_dir/temp1_crit")"
        fi
      fi
      (
        while true; do
          if [[ -f "$dev/mem_info_vram_used" ]]; then
            local used vram_mb tflag=0 jval=0 mval=0
            used="$(<"$dev/mem_info_vram_used")"
            vram_mb=$((used / 1024 / 1024))
            if [[ -n "$junc_in" && -f "$junc_in" ]]; then
              jval="$(<"$junc_in")"
              if [[ "$jval" =~ ^[0-9]+$ && "$junc_crit" =~ ^[0-9]+$ ]] && (( jval >= junc_crit - 5000 )); then
                tflag=1
              fi
            fi
            if [[ -n "$mem_in" && -f "$mem_in" ]]; then
              mval="$(<"$mem_in")"
              if [[ "$mval" =~ ^[0-9]+$ && "$mem_crit" =~ ^[0-9]+$ ]] && (( mval >= mem_crit - 3000 )); then
                tflag=1
              fi
            fi
            echo "${vram_mb},${tflag}" >>"$vram_log"
          fi
          sleep 0.25
        done
      ) &
      sampler_pid=$!
    fi

    # 1) llama-bench (PP & TG throughput)
    local bench_json="${out_dir}/bench.json" bench_err="${out_dir}/bench.err"
    local bench_rc=0
    if [[ "$lane" == "bravo-cuda" ]]; then
      bravo_ssh "'${bdir}/llama-bench' -m '${model_path}' -p ${BENCH_PP:-512} -n ${BENCH_TG:-128} -ngl ${BENCH_NGL:-99} -fa 1 -r ${BENCH_REPS:-5} -o json" >"$bench_json" 2>"$bench_err" || bench_rc=$?
    else
      env $env_prefix "${bdir}/llama-bench" -m "$model_path" -p "${BENCH_PP:-512}" -n "${BENCH_TG:-128}" -ngl "${BENCH_NGL:-99}" -fa 1 -r "${BENCH_REPS:-5}" -o json >"$bench_json" 2>"$bench_err" || bench_rc=$?
    fi

    if [[ "$bench_rc" -ne 0 ]]; then
      status="crash"
      exit_code="$bench_rc"
      stderr_tail="$(tail -n 30 "$bench_err" 2>/dev/null || true)"
    else
      local parsed_b
      parsed_b="$(python3 "${REPO_ROOT}/scripts/parse_metrics.py" bench "$bench_json")"
      pp_tok_s="$(printf '%s' "$parsed_b" | jq -r '.pp_tok_s // "null"')"
      pp_stddev="$(printf '%s' "$parsed_b" | jq -r '.pp_stddev // "null"')"
      tg_tok_s="$(printf '%s' "$parsed_b" | jq -r '.tg_tok_s // "null"')"
      tg_stddev="$(printf '%s' "$parsed_b" | jq -r '.tg_stddev // "null"')"

      # 2) Deterministic generation (TTFT + output text for CUDA drift comparison)
      local prompt_text
      prompt_text="$(jq -r '.prompts[0].text' "${REPO_ROOT}/config/prompts.json")"
      local comp_out="${out_dir}/completion.txt" comp_err="${out_dir}/completion.err" comp_rc=0
      # Unmeasured 1-token warm-up pass so fresh shader pipelines & page cache are warm before TTFT.
      if [[ "$lane" == "bravo-cuda" ]]; then
        bravo_ssh "if [ -x '${bdir}/llama-completion' ]; then timeout 120 '${bdir}/llama-completion' -m '${model_path}' -p $(printf '%q' "$prompt_text") -c 4096 --temp 0 --seed 42 --top-k 1 --top-p 1.0 --repeat-penalty 1.0 -n 1 -ngl ${BENCH_NGL:-99} -fa on -no-cnv --no-display-prompt --simple-io </dev/null >/dev/null 2>&1; else timeout 120 '${bdir}/llama-cli' -m '${model_path}' -p $(printf '%q' "$prompt_text") -c 4096 --temp 0 --seed 42 --top-k 1 --top-p 1.0 --repeat-penalty 1.0 -n 1 -ngl ${BENCH_NGL:-99} -fa on -no-cnv --no-display-prompt --simple-io </dev/null >/dev/null 2>&1; fi" || true
        bravo_ssh "if [ -x '${bdir}/llama-completion' ]; then timeout 300 '${bdir}/llama-completion' -m '${model_path}' -p $(printf '%q' "$prompt_text") -c 4096 --temp 0 --seed 42 --top-k 1 --top-p 1.0 --repeat-penalty 1.0 -n 128 -ngl ${BENCH_NGL:-99} -fa on -no-cnv --no-display-prompt --simple-io </dev/null; else timeout 300 '${bdir}/llama-cli' -m '${model_path}' -p $(printf '%q' "$prompt_text") -c 4096 --temp 0 --seed 42 --top-k 1 --top-p 1.0 --repeat-penalty 1.0 -n 128 -ngl ${BENCH_NGL:-99} -fa on -no-cnv --no-display-prompt --simple-io </dev/null; fi" >"$comp_out" 2>"$comp_err" || comp_rc=$?
      else
        if [[ -x "${bdir}/llama-completion" ]]; then
          env $env_prefix timeout 120 "${bdir}/llama-completion" -m "$model_path" -p "$prompt_text" -c 4096 --temp 0 --seed 42 --top-k 1 --top-p 1.0 --repeat-penalty 1.0 -n 1 -ngl "${BENCH_NGL:-99}" -fa on -no-cnv --no-display-prompt --simple-io </dev/null >/dev/null 2>&1 || true
          env $env_prefix timeout 300 "${bdir}/llama-completion" -m "$model_path" -p "$prompt_text" -c 4096 --temp 0 --seed 42 --top-k 1 --top-p 1.0 --repeat-penalty 1.0 -n 128 -ngl "${BENCH_NGL:-99}" -fa on -no-cnv --no-display-prompt --simple-io </dev/null >"$comp_out" 2>"$comp_err" || comp_rc=$?
        else
          env $env_prefix timeout 120 "${bdir}/llama-cli" -m "$model_path" -p "$prompt_text" -c 4096 --temp 0 --seed 42 --top-k 1 --top-p 1.0 --repeat-penalty 1.0 -n 1 -ngl "${BENCH_NGL:-99}" -fa on -no-cnv --no-display-prompt --simple-io </dev/null >/dev/null 2>&1 || true
          env $env_prefix timeout 300 "${bdir}/llama-cli" -m "$model_path" -p "$prompt_text" -c 4096 --temp 0 --seed 42 --top-k 1 --top-p 1.0 --repeat-penalty 1.0 -n 128 -ngl "${BENCH_NGL:-99}" -fa on -no-cnv --no-display-prompt --simple-io </dev/null >"$comp_out" 2>"$comp_err" || comp_rc=$?
        fi
      fi

      if [[ "$comp_rc" -ne 0 ]]; then
        status="crash"
        exit_code="$comp_rc"
        stderr_tail="$(tail -n 30 "$comp_err" 2>/dev/null || true)"
      else
        local parsed_c
        parsed_c="$(python3 "${REPO_ROOT}/scripts/parse_metrics.py" completion "$comp_err" --stdout-file "$comp_out")"
        ttft_ms="$(printf '%s' "$parsed_c" | jq -r '.ttft_ms // "null"')"
      fi

      # 3) Perplexity drift check on fixed corpus (Final estimate is printed on stderr)
      local ppl_out="${out_dir}/ppl.txt"
      local corpus_local="${REPO_ROOT}/config/ppl_corpus.txt"
      if [[ "$lane" == "bravo-cuda" ]]; then
        local corpus_remote="${BRAVO_WORK_DIR}/ppl_corpus.txt"
        scp -q "$corpus_local" "${BRAVO_HOST}:${corpus_remote}" || true
        if bravo_ssh "timeout 300 '${bdir}/llama-perplexity' -m '${model_path}' -f '${corpus_remote}' -c 512 --chunks 4 -ngl ${BENCH_NGL:-99} -fa on </dev/null" >"$ppl_out" 2>&1; then
          ppl_value="$(python3 "${REPO_ROOT}/scripts/parse_metrics.py" perplexity "$ppl_out" | jq -r '.ppl_value // "null"')"
        fi
      else
        if env $env_prefix timeout 300 "${bdir}/llama-perplexity" -m "$model_path" -f "$corpus_local" -c 512 --chunks 4 -ngl "${BENCH_NGL:-99}" -fa on </dev/null >"$ppl_out" 2>&1; then
          ppl_value="$(python3 "${REPO_ROOT}/scripts/parse_metrics.py" perplexity "$ppl_out" | jq -r '.ppl_value // "null"')"
        fi
      fi
    fi

    # Stop background VRAM sampler.
    if [[ -n "$sampler_pid" ]]; then
      kill "$sampler_pid" >/dev/null 2>&1 || true
      wait "$sampler_pid" >/dev/null 2>&1 || true
    fi

    if [[ -s "$vram_log" ]]; then
      if [[ "$lane" == "bravo-cuda" ]]; then
        read -r peak_vram_mb thermal_throttled < <(python3 - "$vram_log" <<'PY'
import sys
peak = 0.0
throttled = False
with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
    for line in f:
        parts = [p.strip() for p in line.split(",")]
        if not parts or not parts[0]:
            continue
        try:
            peak = max(peak, float(parts[0]))
        except ValueError:
            pass
        if len(parts) >= 3 and (parts[1].strip().lower() == "active" or parts[2].strip().lower() == "active"):
            throttled = True
print(f"{peak:.1f}" if peak > 0 else "null", "true" if throttled else "false")
PY
)
      else
        read -r peak_vram_mb thermal_throttled < <(python3 - "$vram_log" <<'PY'
import sys
peak = 0.0
throttled = False
with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        try:
            peak = max(peak, float(parts[0]))
        except ValueError:
            pass
        if len(parts) >= 2 and parts[1].lower() in ("1", "true", "active"):
            throttled = True
print(f"{peak:.1f}" if peak > 0 else "null", "true" if throttled else "false")
PY
)
      fi
    fi

    if [[ "$thermal_throttled" == "true" ]]; then
      log_warn "[${lane}] Thermal throttling detected during ${model_id}!"
      mark_dirty "thermal_throttle:${lane}"
    fi
  fi

  # Compute drift vs Bravo CUDA golden baseline if available.
  local drift_json='{"token_mismatch_count":null,"total_tokens_compared":null,"first_divergence_token":null,"exact_match":null,"ppl_value":null,"ppl_delta":null}'
  if [[ "$lane" == "bravo-cuda" ]]; then
    drift_json="$(python3 -c "import json; v=None if '$ppl_value' in ('null','') else float('$ppl_value'); print(json.dumps({'token_mismatch_count':0,'total_tokens_compared':0,'first_divergence_token':None,'exact_match':True,'ppl_value':v,'ppl_delta':0.0}))")"
  else
    local base_comp="${run_tmp}/bravo-cuda/${model_id}/completion.txt"
    local base_ppl_file="${run_tmp}/bravo-cuda/${model_id}/ppl.value"
    local cand_comp="${out_dir}/completion.txt"
    if [[ -f "$base_comp" && -f "$cand_comp" ]]; then
      local ppl_args=()
      if [[ -f "$base_ppl_file" ]]; then
        local bp
        bp="$(<"$base_ppl_file")"
        if [[ "$bp" != "null" && -n "$bp" ]]; then
          ppl_args+=("--baseline-ppl" "$bp")
        fi
      fi
      if [[ "$ppl_value" != "null" && -n "$ppl_value" ]]; then
        ppl_args+=("--candidate-ppl" "$ppl_value")
      fi
      drift_json="$(python3 "${REPO_ROOT}/scripts/parse_metrics.py" drift \
        --baseline-text "$base_comp" \
        --candidate-text "$cand_comp" \
        "${ppl_args[@]+"${ppl_args[@]}"}")"
    fi
  fi

  if [[ "$lane" == "bravo-cuda" ]]; then
    printf '%s' "$ppl_value" >"${out_dir}/ppl.value"
  fi

  python3 - "$lane_out_json" "$lane" "$model_id" "$status" "$exit_code" "$stderr_tail" \
    "$pp_tok_s" "$pp_stddev" "$tg_tok_s" "$tg_stddev" "$ttft_ms" "$peak_vram_mb" \
    "$thermal_throttled" "$drift_json" <<'PY'
import json, sys
(
    out_path, lane, model_id, status, exit_code, stderr_tail,
    pp, pp_sd, tg, tg_sd, ttft, vram, throttled, drift_raw
) = sys.argv[1:]

def num(s):
    return None if s in ("null", "", "None") else float(s)

obj = {
    "lane": lane,
    "model_id": model_id,
    "status": status,
    "exit_code": int(exit_code),
    "stderr_tail": stderr_tail,
    "pp_tok_s": num(pp),
    "pp_stddev": num(pp_sd),
    "tg_tok_s": num(tg),
    "tg_stddev": num(tg_sd),
    "ttft_ms": num(ttft),
    "peak_vram_mb": num(vram),
    "thermal_throttled": throttled == "true",
    "drift_vs_cuda": json.loads(drift_raw),
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(obj, f, indent=2)
    f.write("\n")
PY

  log_info "[${lane}/${model_id}] status=${status} pp=${pp_tok_s} tg=${tg_tok_s} ttft=${ttft_ms}ms vram=${peak_vram_mb}MiB"
}
