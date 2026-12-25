#!/usr/bin/env bash
# Sustained-flat clock pinning (Alpha amdgpu DPM, Bravo variance probe + nvidia-smi -lgc) and 10s warmup.

if [[ -n "${_RDNA4_CLOCKS_SH:-}" ]]; then
  return 0
fi
_RDNA4_CLOCKS_SH=1

ALPHA_CLOCKS_PINNED=false
ALPHA_ORIG_DPM_LEVEL="auto"
BRAVO_CLOCKS_LOCKED=false
BRAVO_LOCK_MHZ_USED=""
BRAVO_VARIANCE_PCT="null"

restore_alpha_clocks() {
  local dev="/sys/class/drm/${ALPHA_DRM_CARD}/device"
  if [[ -n "$ALPHA_DRM_CARD" && -f "$dev/pp_power_profile_mode" ]]; then
    printf '0\n' | sudo -n tee "$dev/pp_power_profile_mode" >/dev/null 2>&1 || true
  fi
  if [[ -n "$ALPHA_DRM_CARD" && -f "$dev/power_dpm_force_performance_level" ]]; then
    log_info "Restoring Alpha ${ALPHA_DRM_CARD} amdgpu DPM to '${ALPHA_ORIG_DPM_LEVEL}'"
    printf '%s\n' "$ALPHA_ORIG_DPM_LEVEL" | sudo -n tee "$dev/power_dpm_force_performance_level" >/dev/null 2>&1 \
      || log_warn "Failed to restore Alpha amdgpu DPM level to ${ALPHA_ORIG_DPM_LEVEL}"
  fi
}

pin_alpha_clocks() {
  local no_pin="${1:-0}"
  local dev="/sys/class/drm/${ALPHA_DRM_CARD}/device"
  local sclk_step="${ALPHA_SCLK_STEP:-2}"
  local mclk_step="${ALPHA_MCLK_STEP:-5}"

  if [[ ! -f "$dev/power_dpm_force_performance_level" ]]; then
    log_warn "amdgpu DPM control missing at ${dev}; running unpinned"
    ALPHA_CLOCKS_PINNED=false
    mark_dirty "alpha_unpinned_clocks"
    return 0
  fi

  ALPHA_ORIG_DPM_LEVEL="$(<"$dev/power_dpm_force_performance_level")"
  if [[ "$no_pin" -eq 1 ]]; then
    log_warn "amdgpu is in '${ALPHA_ORIG_DPM_LEVEL}' rather than pinned (--no-pin set); auto-publish blocked"
    ALPHA_CLOCKS_PINNED=false
    mark_dirty "alpha_unpinned_clocks"
    return 0
  fi

  log_section "Pinning Alpha ${ALPHA_DRM_CARD} (RX 9070 XT) Sustained-Flat Clocks"
  # Register cleanup before mutating sysfs so traps always restore auto on any failure.
  register_cleanup "restore_alpha_clocks"

  if ! printf 'manual\n' | sudo -n tee "$dev/power_dpm_force_performance_level" >/dev/null; then
    log_warn "Could not set power_dpm_force_performance_level=manual (amdgpu remains ${ALPHA_ORIG_DPM_LEVEL})"
    ALPHA_CLOCKS_PINNED=false
    mark_dirty "alpha_unpinned_clocks"
    return 0
  fi

  if [[ -f "$dev/pp_dpm_sclk" ]]; then
    if ! printf '%s\n' "$sclk_step" | sudo -n tee "$dev/pp_dpm_sclk" >/dev/null; then
      log_warn "Failed to lock pp_dpm_sclk to step ${sclk_step}"
      mark_dirty "alpha_unpinned_clocks"
      return 0
    fi
  fi

  if [[ -f "$dev/pp_dpm_mclk" ]]; then
    if ! printf '%s\n' "$mclk_step" | sudo -n tee "$dev/pp_dpm_mclk" >/dev/null 2>&1; then
      log_warn "Could not lock pp_dpm_mclk to step ${mclk_step} (continuing with sclk pinned)"
    fi
  fi

  if [[ -f "$dev/pp_power_profile_mode" ]]; then
    if printf '5\n' | sudo -n tee "$dev/pp_power_profile_mode" >/dev/null 2>&1; then
      log_info "Selected Alpha amdgpu power profile: 5 (COMPUTE)"
    else
      log_warn "Could not select pp_power_profile_mode=5 (COMPUTE); continuing with current profile"
    fi
  fi

  local cur_lvl cur_sclk
  cur_lvl="$(<"$dev/power_dpm_force_performance_level")"
  cur_sclk="$(grep '\*' "$dev/pp_dpm_sclk" 2>/dev/null || echo 'unknown')"
  if [[ "$cur_lvl" == "manual" ]]; then
    ALPHA_CLOCKS_PINNED=true
    log_info "Alpha clocks pinned: level=${cur_lvl}, sclk=${cur_sclk}"
  else
    ALPHA_CLOCKS_PINNED=false
    log_warn "amdgpu is in '${cur_lvl}' rather than pinned"
    mark_dirty "alpha_unpinned_clocks"
  fi
}

restore_bravo_clocks() {
  log_info "Resetting Bravo RTX 3080 graphics clock lock (nvidia-smi -rgc)"
  bravo_ssh "sudo -n nvidia-smi -rgc" >/dev/null 2>&1 \
    || log_warn "Failed to reset Bravo GPU clock lock via nvidia-smi -rgc"
}

prepare_bravo_clocks() {
  local force_lock="${1:-0}"
  local bench_bin="${2:-}"
  local model_path="${3:-}"
  local var_thresh="${BRAVO_VARIANCE_THRESHOLD_PCT:-1.5}"
  local lock_mhz="${BRAVO_LOCK_CLOCK:-1755}"

  log_section "Bravo RTX 3080 Clock Variance Check"

  if [[ -n "$bench_bin" && -n "$model_path" ]]; then
    local probe_json
    if probe_json="$(bravo_ssh "'$bench_bin' -m '$model_path' -p 256 -n 64 -ngl 99 -fa 1 -r 3 -o json" 2>/dev/null)"; then
      BRAVO_VARIANCE_PCT="$(printf '%s\n' "$probe_json" | python3 -c '
import json, sys
txt = sys.stdin.read()
s, e = txt.find("["), txt.rfind("]")
if s == -1 or e == -1:
    print("null"); raise SystemExit(0)
rows = json.loads(txt[s:e+1])
best = 0.0
for r in rows:
    samples = r.get("samples_ts") or []
    if len(samples) >= 2:
        avg = sum(samples) / len(samples)
        if avg > 0:
            pct = ((max(samples) - min(samples)) / avg) * 100.0
            best = max(best, pct)
    elif r.get("avg_ts") and r.get("stddev_ts"):
        pct = (float(r["stddev_ts"]) / float(r["avg_ts"])) * 100.0
        best = max(best, pct)
print(f"{best:.2f}")
')"
      log_info "Bravo measured run-to-run variance: ${BRAVO_VARIANCE_PCT}% (threshold: ${var_thresh}%)"
    else
      log_warn "Bravo variance probe failed; locking clocks defensively if requested."
    fi
  fi

  local should_lock=0
  if [[ "$force_lock" -eq 1 ]]; then
    should_lock=1
  elif [[ "$BRAVO_VARIANCE_PCT" != "null" ]]; then
    should_lock="$(python3 -c "print(1 if float('$BRAVO_VARIANCE_PCT') > float('$var_thresh') else 0)")"
  fi

  if [[ "$should_lock" -eq 1 ]]; then
    log_info "Locking Bravo RTX 3080 clock to ${lock_mhz} MHz (nvidia-smi -lgc ${lock_mhz},${lock_mhz})"
    register_cleanup "restore_bravo_clocks"
    if bravo_ssh "sudo -n nvidia-smi -lgc ${lock_mhz},${lock_mhz}" >/dev/null 2>&1; then
      BRAVO_CLOCKS_LOCKED=true
      BRAVO_LOCK_MHZ_USED="$lock_mhz"
    else
      log_warn "Failed to lock Bravo GPU clocks via nvidia-smi -lgc"
      mark_dirty "bravo_clock_lock_failed"
    fi
  else
    log_info "Bravo variance within threshold (or no probe run); leaving boost clocks unlocked."
  fi
}

run_gpu_warmup() {
  local lane="$1"
  local bench_bin="$2"
  local model_path="$3"
  local secs="${WARMUP_SECONDS:-10}"
  local env_prefix=""

  local vk_idx="${GGML_VK_VISIBLE_DEVICES:-${ALPHA_VK_DEV_IDX:-0}}"
  local hip_idx="${HIP_VISIBLE_DEVICES:-${ALPHA_HIP_DEV_IDX:-0}}"
  local rocr_idx="${ROCR_VISIBLE_DEVICES:-${ALPHA_HIP_DEV_IDX:-0}}"

  case "$lane" in
    alpha-vulkan) env_prefix="GGML_VK_VISIBLE_DEVICES=${vk_idx}" ;;
    alpha-rocm)   env_prefix="HIP_VISIBLE_DEVICES=${hip_idx} ROCR_VISIBLE_DEVICES=${rocr_idx}" ;;
    bravo-cuda)   env_prefix="" ;;
  esac

  log_info "[${lane}] Running ${secs}s warmup pass on $(basename "$model_path")..."
  local start_ts now_ts
  start_ts="$(date +%s)"
  while true; do
    if [[ "$lane" == "bravo-cuda" ]]; then
      bravo_ssh "'$bench_bin' -m '$model_path' -p ${BENCH_PP:-2048} -n ${BENCH_TG:-128} -ngl 99 -fa 1 -r 1 >/dev/null 2>&1" || break
    else
      env $env_prefix "$bench_bin" -m "$model_path" -p "${BENCH_PP:-2048}" -n "${BENCH_TG:-128}" -ngl "${BENCH_NGL:-99}" -fa 1 -r 1 >/dev/null 2>&1 || break
    fi
    now_ts="$(date +%s)"
    if (( now_ts - start_ts >= secs )); then
      break
    fi
  done
}
