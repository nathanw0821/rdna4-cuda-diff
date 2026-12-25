#!/usr/bin/env bash
# Collect per-row system, driver, kernel, firmware, and GPU clock metadata as JSON.

if [[ -n "${_RDNA4_METADATA_SH:-}" ]]; then
  return 0
fi
_RDNA4_METADATA_SH=1

collect_metadata_json() {
  local out_file="$1"
  local full_sha="$2"
  local short_sha="$3"
  local run_id="$4"
  local ts_utc="$5"

  local a_kernel a_fw a_rocm a_mesa
  a_kernel="$(uname -r)"
  a_fw="$(pacman -Q linux-firmware 2>/dev/null | awk '{print $2}' || echo 'unknown')"
  a_rocm="$(pacman -Q rocm-hip-sdk 2>/dev/null | awk '{print $2}' || (hipcc --version 2>/dev/null | head -n1 || echo 'not-installed'))"
  a_mesa="$(pacman -Q mesa 2>/dev/null | awk '{print $2}' || echo 'unknown')"

  local dev="/sys/class/drm/${ALPHA_DRM_CARD}/device"
  local dpm_level="unknown" sclk_active="null" sclk_ceiling="null" mclk_active="null"
  if [[ -f "$dev/power_dpm_force_performance_level" ]]; then
    dpm_level="$(<"$dev/power_dpm_force_performance_level")"
  fi
  if [[ -f "$dev/pp_dpm_sclk" ]]; then
    sclk_active="$(awk '/\*/{gsub(/[^0-9]/,"",$2); print $2; exit}' "$dev/pp_dpm_sclk")"
    sclk_ceiling="$(awk '{gsub(/[^0-9]/,"",$2); v=$2} END{if(v!="") print v}' "$dev/pp_dpm_sclk")"
    # In manual pinned mode RDNA 4 may report deep-sleep idle (<500 MHz) between loads; report pinned step clock.
    if [[ "$dpm_level" == "manual" && "${ALPHA_CLOCKS_PINNED:-false}" == "true" ]]; then
      if [[ -z "$sclk_active" || ( "$sclk_active" =~ ^[0-9]+$ && "$sclk_active" -lt 500 ) ]]; then
        local pinned_mhz
        pinned_mhz="$(awk -v st="${ALPHA_SCLK_STEP:-2}:" '$1==st{gsub(/[^0-9]/,"",$2); print $2; exit}' "$dev/pp_dpm_sclk")"
        if [[ -n "$pinned_mhz" ]]; then
          sclk_active="$pinned_mhz"
        fi
      fi
    fi
    [[ -n "$sclk_active" ]] || sclk_active="null"
    [[ -n "$sclk_ceiling" ]] || sclk_ceiling="null"
  fi
  if [[ -f "$dev/pp_dpm_mclk" ]]; then
    mclk_active="$(awk '/\*/{gsub(/[^0-9]/,"",$2); print $2; exit}' "$dev/pp_dpm_mclk")"
    [[ -n "$mclk_active" ]] || mclk_active="null"
  fi

  local b_kernel b_fw b_cuda b_drv b_gpu b_plim
  b_kernel="$(bravo_ssh "uname -r" 2>/dev/null || echo 'unknown')"
  b_fw="$(bravo_ssh "pacman -Q linux-firmware 2>/dev/null | awk '{print \$2}'" 2>/dev/null || echo 'unknown')"
  b_cuda="$(bravo_ssh "pacman -Q cuda 2>/dev/null | awk '{print \$2}' || (/opt/cuda/bin/nvcc --version 2>/dev/null | awk '/release/{print \$6}' | tr -d ,)" 2>/dev/null || echo 'not-installed')"
  [[ -n "$b_cuda" ]] || b_cuda="not-installed"
  read -r b_drv b_plim b_gpu < <(bravo_ssh "nvidia-smi --query-gpu=driver_version,power.limit,name --format=csv,noheader,nounits" 2>/dev/null | awk -F',' '{gsub(/^ +| +$/,"",$1); gsub(/^ +| +$/,"",$2); gsub(/^ +| +$/,"",$3); print $1, $2, $3}' || echo "unknown null RTX-3080")
  [[ "$b_plim" =~ ^[0-9]+(\.[0-9]+)?$ ]] || b_plim="null"

  local meta_warnings=()
  if [[ "$dpm_level" == "auto" ]]; then
    local w="WARNING: Alpha ${ALPHA_DRM_CARD} amdgpu power_dpm_force_performance_level is 'auto' rather than pinned."
    log_warn "$w"
    meta_warnings+=("$w")
  fi

  local b_lock_mhz="null"
  if [[ -n "${BRAVO_LOCK_MHZ_USED:-}" ]]; then
    b_lock_mhz="$BRAVO_LOCK_MHZ_USED"
  fi
  local b_var="${BRAVO_VARIANCE_PCT:-null}"
  [[ "$b_var" =~ ^[0-9]+(\.[0-9]+)?$ ]] || b_var="null"

  local warns_json
  warns_json="$(json_array_from_args "${meta_warnings[@]+"${meta_warnings[@]}"}")"

  local vk_idx_val="${GGML_VK_VISIBLE_DEVICES:-${ALPHA_VK_DEV_IDX:-null}}"
  local hip_idx_val="${HIP_VISIBLE_DEVICES:-${ALPHA_HIP_DEV_IDX:-null}}"
  [[ "$vk_idx_val" =~ ^[0-9]+$ ]] || vk_idx_val="null"
  [[ "$hip_idx_val" =~ ^[0-9]+$ ]] || hip_idx_val="null"

  python3 - "$out_file" "$run_id" "$ts_utc" "$full_sha" "$short_sha" \
    "$a_kernel" "$a_fw" "$a_rocm" "$a_mesa" "$ALPHA_GPU_NAME" "$vk_idx_val" "$hip_idx_val" \
    "$ALPHA_DRM_CARD" "$ALPHA_PCI_SLOT" "$dpm_level" "$sclk_active" "$sclk_ceiling" "$mclk_active" "$ALPHA_CLOCKS_PINNED" \
    "$b_kernel" "$b_fw" "$b_cuda" "$b_drv" "$b_gpu" "$b_var" "$BRAVO_CLOCKS_LOCKED" "$b_lock_mhz" "$b_plim" \
    "$warns_json" <<'PY'
import json, sys
(
    out_file, run_id, ts_utc, full_sha, short_sha,
    a_kernel, a_fw, a_rocm, a_mesa, a_gpu, a_vk_idx, a_hip_idx,
    a_card, a_pci, dpm_level, sclk_act, sclk_ceil, mclk_act, a_pinned,
    b_kernel, b_fw, b_cuda, b_drv, b_gpu, b_var, b_locked, b_lock_mhz, b_plim,
    warns_json,
) = sys.argv[1:]

def opt_num(s):
    return None if s in ("null", "", "None") else float(s)

def opt_int(s):
    return None if s in ("null", "", "None") else int(s)

payload = {
    "run_id": run_id,
    "timestamp_utc": ts_utc,
    "llama_cpp_sha": full_sha,
    "llama_cpp_short_sha": short_sha,
    "warnings": json.loads(warns_json),
    "environment": {
        "alpha": {
            "kernel": a_kernel,
            "linux_firmware": a_fw,
            "rocm_version": a_rocm,
            "mesa_version": a_mesa,
            "gpu_name": a_gpu,
            "vulkan_device_index": opt_int(a_vk_idx),
            "hip_device_index": opt_int(a_hip_idx),
            "amdgpu_dpm": {
                "card": a_card,
                "pci_slot": a_pci,
                "performance_level": dpm_level,
                "sclk_active_mhz": opt_num(sclk_act),
                "sclk_ceiling_mhz": opt_num(sclk_ceil),
                "mclk_active_mhz": opt_num(mclk_act),
                "pinned": a_pinned == "true",
            },
        },
        "bravo": {
            "kernel": b_kernel,
            "linux_firmware": b_fw,
            "cuda_version": b_cuda,
            "nvidia_driver": b_drv,
            "gpu_name": b_gpu,
            "clocks": {
                "variance_pct": opt_num(b_var),
                "locked": b_locked == "true",
                "lock_mhz": opt_num(b_lock_mhz),
                "power_limit_w": opt_num(b_plim),
            },
        },
    },
}
with open(out_file, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
    f.write("\n")
PY
}
