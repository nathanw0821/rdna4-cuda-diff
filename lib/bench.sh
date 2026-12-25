#!/usr/bin/env bash
# Benchmark execution across bravo-cuda, alpha-vulkan, and alpha-rocm with peak VRAM + drift capture.

if [[ -n "${_RDNA4_BENCH_SH:-}" ]]; then
  return 0
fi
_RDNA4_BENCH_SH=1

run_backend_ops_lane() {
  local lane="$1"
  local run_tmp="$2"
  local ops_out_json="$3"
  local build_ok="$4"
  local ops_filter="${BACKEND_OPS_FILTER:-MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT,ROPE,RMS_NORM,GET_ROWS,SOFT_MAX}"

  if [[ "${RUN_BACKEND_OPS:-1}" != "1" ]]; then
    python3 -c 'import json,sys; json.dump({"status":"skipped","ops_filter":sys.argv[1],"passed":0,"total":0,"failed_ops":[],"exit_code":0}, open(sys.argv[2],"w"), indent=2)' "$ops_filter" "$ops_out_json"
    log_info "[${lane}/backend-ops] skipped (disabled)"
    return 0
  fi

  if [[ "$build_ok" != "1" ]]; then
    python3 -c 'import json,sys; json.dump({"status":"error","ops_filter":sys.argv[1],"passed":0,"total":0,"failed_ops":["build_failed"],"exit_code":1}, open(sys.argv[2],"w"), indent=2)' "$ops_filter" "$ops_out_json"
    log_warn "[${lane}/backend-ops] error (lane build failed)"
    return 0
  fi

  local bdir backend_name env_prefix="" ops_csv="${run_tmp}/backend_ops_${lane}.csv" ops_err="${run_tmp}/backend_ops_${lane}.err" ops_rc=0
  local vk_idx="${GGML_VK_VISIBLE_DEVICES:-${ALPHA_VK_DEV_IDX:-0}}"
  local hip_idx="${HIP_VISIBLE_DEVICES:-${ALPHA_HIP_DEV_IDX:-0}}"
  local rocr_idx="${ROCR_VISIBLE_DEVICES:-${ALPHA_HIP_DEV_IDX:-0}}"
  bdir="$(lane_bin_dir "$lane")"

  case "$lane" in
    bravo-cuda)
      backend_name="CUDA0"
      if ! bravo_ssh "test -x '${bdir}/test-backend-ops'"; then
        python3 -c 'import json,sys; json.dump({"status":"skipped","ops_filter":sys.argv[1],"passed":0,"total":0,"failed_ops":[],"exit_code":0}, open(sys.argv[2],"w"), indent=2)' "$ops_filter" "$ops_out_json"
        log_warn "[${lane}/backend-ops] binary missing; skipped"
        return 0
      fi
      bravo_ssh "timeout 300 '${bdir}/test-backend-ops' test -b '${backend_name}' -o '${ops_filter}' -j 4 --output csv" >"$ops_csv" 2>"$ops_err" || ops_rc=$?
      ;;
    alpha-vulkan)
      backend_name="Vulkan0"
      env_prefix="GGML_VK_VISIBLE_DEVICES=${vk_idx}"
      if [[ ! -x "${bdir}/test-backend-ops" ]]; then
        python3 -c 'import json,sys; json.dump({"status":"skipped","ops_filter":sys.argv[1],"passed":0,"total":0,"failed_ops":[],"exit_code":0}, open(sys.argv[2],"w"), indent=2)' "$ops_filter" "$ops_out_json"
        log_warn "[${lane}/backend-ops] binary missing; skipped"
        return 0
      fi
      env $env_prefix timeout 300 "${bdir}/test-backend-ops" test -b "$backend_name" -o "$ops_filter" -j 4 --output csv >"$ops_csv" 2>"$ops_err" || ops_rc=$?
      ;;
    alpha-rocm)
      backend_name="ROCm0"
      env_prefix="HIP_VISIBLE_DEVICES=${hip_idx} ROCR_VISIBLE_DEVICES=${rocr_idx}"
      if [[ ! -x "${bdir}/test-backend-ops" ]]; then
        python3 -c 'import json,sys; json.dump({"status":"skipped","ops_filter":sys.argv[1],"passed":0,"total":0,"failed_ops":[],"exit_code":0}, open(sys.argv[2],"w"), indent=2)' "$ops_filter" "$ops_out_json"
        log_warn "[${lane}/backend-ops] binary missing; skipped"
        return 0
      fi
      env $env_prefix timeout 300 "${bdir}/test-backend-ops" test -b "$backend_name" -o "$ops_filter" -j 4 --output csv >"$ops_csv" 2>"$ops_err" || ops_rc=$?
      ;;
  esac

  python3 "${REPO_ROOT}/scripts/parse_metrics.py" backend-ops "$ops_csv" \
    --ops-filter "$ops_filter" --exit-code "$ops_rc" >"$ops_out_json"
  local o_st o_p o_t
  o_st="$(jq -r '.status' "$ops_out_json")"
  o_p="$(jq -r '.passed' "$ops_out_json")"
  o_t="$(jq -r '.total' "$ops_out_json")"
  log_info "[${lane}/backend-ops] status=${o_st} passed=${o_p}/${o_t} (exit=${ops_rc})"
}

run_single_lane_model() {
  local lane="$1"
  local model_id="$2"
  local model_file="$3"
  local run_tmp="$4"
  local lane_out_json="$5"
  local build_ok="$6"

  local status="pass" exit_code=0 stderr_tail=""
  local pp_tok_s="null" pp_stddev="null" tg_tok_s="null" tg_stddev="null"
  local ttft_ms="null" peak_vram_mb="null" thermal_throttled="false" power_capped="false"
  local ppl_value="null" ppl_error="null"
  local mean_kld="null" mean_kld_error="null" max_kld="null" p99_kld="null" same_top_p_pct="null"

  local out_dir="${run_tmp}/${lane}/${model_id}"
  mkdir -p "$out_dir"

  if [[ "$build_ok" != "1" ]]; then
    status="build_fail"
    exit_code=1
    if [[ "$lane" == "bravo-cuda" ]]; then
      local rlog="${BRAVO_WORK_DIR}/builds/${TARGET_SHORT_SHA}/${lane}.build.log"
      stderr_tail="$(bravo_ssh "if [ -f '${rlog}' ]; then tail -n 30 '${rlog}'; fi" 2>/dev/null || true)"
    else
      local llog="${ALPHA_WORK_DIR}/builds/${TARGET_SHORT_SHA}/${lane}.build.log"
      if [[ -f "$llog" ]]; then
        stderr_tail="$(tail -n 30 "$llog" 2>/dev/null || true)"
      fi
    fi
    if [[ -z "$stderr_tail" ]]; then
      stderr_tail="build failed or toolchain unavailable for ${lane}"
    fi
  else
    local bdir model_path env_prefix=""
    local vk_idx="${GGML_VK_VISIBLE_DEVICES:-${ALPHA_VK_DEV_IDX:-0}}"
    local hip_idx="${HIP_VISIBLE_DEVICES:-${ALPHA_HIP_DEV_IDX:-0}}"
    local rocr_idx="${ROCR_VISIBLE_DEVICES:-${ALPHA_HIP_DEV_IDX:-0}}"
    bdir="$(lane_bin_dir "$lane")"
    if [[ "$lane" == "bravo-cuda" ]]; then
      model_path="${BRAVO_MODEL_DIR}/${model_file}"
    else
      model_path="${ALPHA_MODEL_DIR}/${model_file}"
      if [[ "$lane" == "alpha-vulkan" ]]; then
        env_prefix="GGML_VK_VISIBLE_DEVICES=${vk_idx}"
      else
        env_prefix="HIP_VISIBLE_DEVICES=${hip_idx} ROCR_VISIBLE_DEVICES=${rocr_idx}"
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
          bravo_ssh "nvidia-smi --query-gpu=memory.used,clocks_throttle_reasons.hw_thermal_slowdown,clocks_throttle_reasons.sw_thermal_slowdown,clocks_throttle_reasons.sw_power_cap --format=csv,noheader,nounits" >>"$vram_log" 2>/dev/null || true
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
      bravo_ssh "'${bdir}/llama-bench' -m '${model_path}' -p ${BENCH_PP:-2048} -n ${BENCH_TG:-128} -ngl ${BENCH_NGL:-99} -fa 1 -r ${BENCH_REPS:-5} -o json" >"$bench_json" 2>"$bench_err" || bench_rc=$?
    else
      env $env_prefix "${bdir}/llama-bench" -m "$model_path" -p "${BENCH_PP:-2048}" -n "${BENCH_TG:-128}" -ngl "${BENCH_NGL:-99}" -fa 1 -r "${BENCH_REPS:-5}" -o json >"$bench_json" 2>"$bench_err" || bench_rc=$?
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

      # 3) Perplexity & KL-divergence check on WikiText-2 (fallback: config/ppl_corpus.txt)
      local ppl_out="${out_dir}/ppl.txt"
      local ppl_chunks="${PPL_CHUNKS:-8}"
      local corpus_local="${ALPHA_MODEL_DIR}/wiki.test.raw"
      local use_wikitext=1
      if [[ ! -f "$corpus_local" ]]; then
        corpus_local="${REPO_ROOT}/config/ppl_corpus.txt"
        use_wikitext=0
      fi
      if [[ "$lane" == "bravo-cuda" ]]; then
        local corpus_remote="${BRAVO_MODEL_DIR}/wiki.test.raw"
        if [[ "$use_wikitext" -eq 0 ]] || ! bravo_ssh "test -f '${corpus_remote}'" >/dev/null 2>&1; then
          corpus_remote="${BRAVO_WORK_DIR}/ppl_corpus.txt"
          scp -q "${REPO_ROOT}/config/ppl_corpus.txt" "${BRAVO_HOST}:${corpus_remote}" || true
        fi
        local remote_logits="${BRAVO_WORK_DIR}/base_logits_${model_id}.bin"
        local local_logits="${out_dir}/base_logits.bin"
        if bravo_ssh "timeout 300 '${bdir}/llama-perplexity' -m '${model_path}' -f '${corpus_remote}' -c 512 --chunks ${ppl_chunks} -ngl ${BENCH_NGL:-99} -fa on --save-all-logits '${remote_logits}' </dev/null" >"$ppl_out" 2>&1; then
          local parsed_p
          parsed_p="$(python3 "${REPO_ROOT}/scripts/parse_metrics.py" perplexity "$ppl_out")"
          ppl_value="$(printf '%s' "$parsed_p" | jq -r '.ppl_value // "null"')"
          ppl_error="$(printf '%s' "$parsed_p" | jq -r '.ppl_error // "null"')"
          scp -q "${BRAVO_HOST}:${remote_logits}" "$local_logits" 2>/dev/null || log_warn "[bravo-cuda/${model_id}] Failed to fetch base logits for KLD"
        else
          log_warn "[bravo-cuda/${model_id}] llama-perplexity --save-all-logits failed; falling back to plain PPL"
          if bravo_ssh "timeout 300 '${bdir}/llama-perplexity' -m '${model_path}' -f '${corpus_remote}' -c 512 --chunks ${ppl_chunks} -ngl ${BENCH_NGL:-99} -fa on </dev/null" >"$ppl_out" 2>&1; then
            local parsed_p
            parsed_p="$(python3 "${REPO_ROOT}/scripts/parse_metrics.py" perplexity "$ppl_out")"
            ppl_value="$(printf '%s' "$parsed_p" | jq -r '.ppl_value // "null"')"
            ppl_error="$(printf '%s' "$parsed_p" | jq -r '.ppl_error // "null"')"
          fi
        fi
        bravo_ssh "rm -f '${remote_logits}'" >/dev/null 2>&1 || true
      else
        local base_logits_local="${run_tmp}/bravo-cuda/${model_id}/base_logits.bin"
        if [[ -f "$base_logits_local" ]]; then
          if env $env_prefix timeout 300 "${bdir}/llama-perplexity" -m "$model_path" -c 512 --chunks "$ppl_chunks" -ngl "${BENCH_NGL:-99}" -fa on --kl-divergence --kl-divergence-base "$base_logits_local" </dev/null >"$ppl_out" 2>&1; then
            local parsed_p
            parsed_p="$(python3 "${REPO_ROOT}/scripts/parse_metrics.py" perplexity "$ppl_out")"
            ppl_value="$(printf '%s' "$parsed_p" | jq -r '.ppl_value // "null"')"
            ppl_error="$(printf '%s' "$parsed_p" | jq -r '.ppl_error // "null"')"
            mean_kld="$(printf '%s' "$parsed_p" | jq -r '.mean_kld // "null"')"
            mean_kld_error="$(printf '%s' "$parsed_p" | jq -r '.mean_kld_error // "null"')"
            max_kld="$(printf '%s' "$parsed_p" | jq -r '.max_kld // "null"')"
            p99_kld="$(printf '%s' "$parsed_p" | jq -r '.p99_kld // "null"')"
            same_top_p_pct="$(printf '%s' "$parsed_p" | jq -r '.same_top_p_pct // "null"')"
          fi
        elif env $env_prefix timeout 300 "${bdir}/llama-perplexity" -m "$model_path" -f "$corpus_local" -c 512 --chunks "$ppl_chunks" -ngl "${BENCH_NGL:-99}" -fa on </dev/null >"$ppl_out" 2>&1; then
          local parsed_p
          parsed_p="$(python3 "${REPO_ROOT}/scripts/parse_metrics.py" perplexity "$ppl_out")"
          ppl_value="$(printf '%s' "$parsed_p" | jq -r '.ppl_value // "null"')"
          ppl_error="$(printf '%s' "$parsed_p" | jq -r '.ppl_error // "null"')"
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
        read -r peak_vram_mb thermal_throttled power_capped < <(python3 - "$vram_log" <<'PY'
import sys
peak = 0.0
throttled = False
power_cap = False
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
        if len(parts) >= 4 and parts[3].strip().lower() == "active":
            power_cap = True
print(f"{peak:.1f}" if peak > 0 else "null", "true" if throttled else "false", "true" if power_cap else "false")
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
        power_capped="false"
      fi
    fi

    if [[ "$thermal_throttled" == "true" ]]; then
      log_warn "[${lane}] Thermal throttling detected during ${model_id}!"
      mark_dirty "thermal_throttle:${lane}"
    fi
  fi

  # Compute drift vs Bravo CUDA golden baseline if available.
  local drift_json='{"token_mismatch_count":null,"total_tokens_compared":null,"first_divergence_token":null,"exact_match":null,"ppl_value":null,"ppl_delta":null,"ppl_error":null,"mean_kld":null,"mean_kld_error":null,"max_kld":null,"p99_kld":null,"same_top_p_pct":null}'
  if [[ "$lane" == "bravo-cuda" ]]; then
    drift_json="$(python3 - "${out_dir}/completion.txt" "$ppl_value" "$ppl_error" <<'PY'
import json, sys
from pathlib import Path
comp_path, ppl_s, err_s = sys.argv[1:]
def opt_f(s):
    return None if s in ("null", "", "None") else float(s)
words = 0
p = Path(comp_path)
if p.exists():
    words = len(p.read_text(encoding="utf-8", errors="replace").split())
print(json.dumps({
    "token_mismatch_count": 0,
    "total_tokens_compared": words,
    "first_divergence_token": None,
    "exact_match": True,
    "ppl_value": opt_f(ppl_s),
    "ppl_delta": 0.0,
    "ppl_error": opt_f(err_s),
    "mean_kld": 0.0,
    "mean_kld_error": 0.0,
    "max_kld": 0.0,
    "p99_kld": 0.0,
    "same_top_p_pct": 100.0,
}))
PY
)"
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
      if [[ "$ppl_error" != "null" && -n "$ppl_error" ]]; then
        ppl_args+=("--ppl-error" "$ppl_error")
      fi
      if [[ "$mean_kld" != "null" && -n "$mean_kld" ]]; then
        ppl_args+=("--mean-kld" "$mean_kld")
      fi
      if [[ "$mean_kld_error" != "null" && -n "$mean_kld_error" ]]; then
        ppl_args+=("--mean-kld-error" "$mean_kld_error")
      fi
      if [[ "$max_kld" != "null" && -n "$max_kld" ]]; then
        ppl_args+=("--max-kld" "$max_kld")
      fi
      if [[ "$p99_kld" != "null" && -n "$p99_kld" ]]; then
        ppl_args+=("--p99-kld" "$p99_kld")
      fi
      if [[ "$same_top_p_pct" != "null" && -n "$same_top_p_pct" ]]; then
        ppl_args+=("--same-top-p-pct" "$same_top_p_pct")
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
    "$thermal_throttled" "$power_capped" "$drift_json" <<'PY'
import json, sys
(
    out_path, lane, model_id, status, exit_code, stderr_tail,
    pp, pp_sd, tg, tg_sd, ttft, vram, throttled, pwr_cap, drift_raw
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
    "power_capped": pwr_cap == "true",
    "drift_vs_cuda": json.loads(drift_raw),
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(obj, f, indent=2)
    f.write("\n")
PY

  log_info "[${lane}/${model_id}] status=${status} pp=${pp_tok_s} tg=${tg_tok_s} ttft=${ttft_ms}ms vram=${peak_vram_mb}MiB kld=${mean_kld}"
}
