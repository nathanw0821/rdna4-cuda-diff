#!/usr/bin/env bash
# Pre-flight discovery, strict clean-environment VRAM gate, and optional --quiesce.

if [[ -n "${_RDNA4_PREFLIGHT_SH:-}" ]]; then
  return 0
fi
_RDNA4_PREFLIGHT_SH=1

ALPHA_DRM_CARD=""
ALPHA_PCI_SLOT=""
ALPHA_VRAM_TOTAL_BYTES=0
ALPHA_GPU_NAME="AMD Radeon RX 9070 XT"
ALPHA_VK_DEV_IDX=""
ALPHA_HIP_DEV_IDX=""
declare -ag QUIESCED_ALPHA=()
declare -ag QUIESCED_BRAVO=()

detect_alpha_discrete_gpu() {
  local best_card="" best_slot="" best_vram=0
  local dev card vendor vram_total slot
  for dev in /sys/class/drm/card[0-9]*/device; do
    [[ -f "$dev/vendor" && -f "$dev/mem_info_vram_total" ]] || continue
    vendor="$(<"$dev/vendor")"
    [[ "$vendor" == "0x1002" ]] || continue
    vram_total="$(<"$dev/mem_info_vram_total")"
    if (( vram_total > best_vram )); then
      best_vram="$vram_total"
      card="$(basename "$(dirname "$dev")")"
      best_card="$card"
      slot=""
      if [[ -f "$dev/uevent" ]]; then
        slot="$(awk -F= '/^PCI_SLOT_NAME=/{print $2}' "$dev/uevent")"
      fi
      best_slot="$slot"
    fi
  done

  if [[ -z "$best_card" ]]; then
    log_err "Could not detect discrete AMD GPU (vendor 0x1002) under /sys/class/drm/card*/device"
    return 1
  fi

  ALPHA_DRM_CARD="$best_card"
  ALPHA_PCI_SLOT="$best_slot"
  ALPHA_VRAM_TOTAL_BYTES="$best_vram"
  if command -v vulkaninfo >/dev/null 2>&1; then
    local vname vk_idx
    vname="$(vulkaninfo --summary 2>/dev/null | awk -F= '/deviceName.*RX 9070/{gsub(/^[ \t]+|[ \t]+$/,"",$2); print $2; exit}' || true)"
    if [[ -n "$vname" ]]; then
      ALPHA_GPU_NAME="$vname"
    fi
    if [[ -n "${GGML_VK_VISIBLE_DEVICES:-}" ]]; then
      ALPHA_VK_DEV_IDX="$GGML_VK_VISIBLE_DEVICES"
    else
      vk_idx="$(vulkaninfo --summary 2>/dev/null | python3 -c '
import re, sys
gpu_name = sys.argv[1].lower()
text = sys.stdin.read()
blocks = re.split(r"(?=^GPU\d+\s*:)", text, flags=re.M)
fallback = None
match_idx = None
for blk in blocks:
    m = re.match(r"^GPU(\d+)\s*:", blk)
    if not m:
        continue
    idx = m.group(1)
    low = blk.lower()
    if any(k in low for k in (gpu_name, "gfx1201", "rx 9070")):
        match_idx = idx
        break
    if fallback is None and "physical_device_type_discrete_gpu" in low:
        fallback = idx
print(match_idx if match_idx is not None else (fallback if fallback is not None else "0"))
' "$ALPHA_GPU_NAME" 2>/dev/null || echo "0")"
      ALPHA_VK_DEV_IDX="${vk_idx:-0}"
    fi
  else
    ALPHA_VK_DEV_IDX="${GGML_VK_VISIBLE_DEVICES:-0}"
  fi

  if [[ -n "${HIP_VISIBLE_DEVICES:-}" ]]; then
    ALPHA_HIP_DEV_IDX="$HIP_VISIBLE_DEVICES"
  elif command -v rocminfo >/dev/null 2>&1; then
    local hip_idx
    hip_idx="$(rocminfo 2>/dev/null | python3 -c '
import re, sys
text = sys.stdin.read()
agents = re.split(r"\*{7,}\s*\nAgent\s+\d+", text)
gpu_idx = 0
found = None
for ag in agents:
    if not re.search(r"Device Type:\s*GPU\b", ag):
        continue
    name_m = re.search(r"^\s*Name:\s*(.+)$", ag, flags=re.M)
    mkt_m = re.search(r"^\s*Marketing Name:\s*(.+)$", ag, flags=re.M)
    name = name_m.group(1).strip().lower() if name_m else ""
    mkt = mkt_m.group(1).strip().lower() if mkt_m else ""
    if name == "gfx1201" or "rx 9070" in mkt or "radeon rx" in mkt:
        found = str(gpu_idx)
        break
    gpu_idx += 1
print(found if found is not None else "0")
' 2>/dev/null || echo "0")"
    ALPHA_HIP_DEV_IDX="${hip_idx:-0}"
  else
    ALPHA_HIP_DEV_IDX="0"
  fi

  log_info "Detected Alpha discrete GPU: ${ALPHA_DRM_CARD} (PCI ${ALPHA_PCI_SLOT}, $((ALPHA_VRAM_TOTAL_BYTES / 1024 / 1024)) MiB VRAM, Vulkan=${ALPHA_VK_DEV_IDX}, HIP/ROCm=${ALPHA_HIP_DEV_IDX})"
}

discover_environment() {
  log_section "Pre-Flight Discovery"
  # Verify Bravo SSH alias exists / connects.
  if [[ -f "$HOME/.ssh/config" ]]; then
    if grep -qE "^Host .*\\b${BRAVO_HOST}\\b" "$HOME/.ssh/config"; then
      log_info "SSH alias '${BRAVO_HOST}' found in ~/.ssh/config"
    else
      log_warn "SSH alias '${BRAVO_HOST}' not explicitly matched in ~/.ssh/config; attempting direct SSH"
    fi
  fi

  if bravo_ssh "true" >/dev/null 2>&1; then
    log_info "Bravo SSH connectivity OK (${BRAVO_HOST})"
    BRAVO_HOME="$(bravo_ssh 'printf %s "$HOME"')"
    BRAVO_WORK_DIR="${BRAVO_WORK_DIR/\$HOME/$BRAVO_HOME}"
    BRAVO_MODEL_DIR="${BRAVO_MODEL_DIR/\$HOME/$BRAVO_HOME}"
    log_info "Resolved Bravo paths: work=${BRAVO_WORK_DIR}, models=${BRAVO_MODEL_DIR}"
  else
    log_err "Cannot connect to Bravo over SSH (${BRAVO_HOST}). Check cable/alias/keys."
    return 1
  fi

  detect_alpha_discrete_gpu

  # Report any NFS/shared mount if present.
  local nfs_line
  nfs_line="$(mount | grep -E 'type (nfs|nfs4|cifs)' | head -n 1 || true)"
  if [[ -n "$nfs_line" ]]; then
    log_info "Shared mount detected: ${nfs_line}"
  else
    log_info "No NFS/CIFS mount detected; using direct 5GbE rsync to mirrored model dirs."
  fi

  # Quick discovery summary of local GGUFs under 9 GB.
  local alpha_local_cnt bravo_local_cnt
  alpha_local_cnt="$(find "$HOME/models" "$ALPHA_MODEL_DIR" -maxdepth 3 -name '*.gguf' -size -9G 2>/dev/null | wc -l || true)"
  bravo_local_cnt="$(bravo_ssh "find \$HOME/models -maxdepth 3 -name '*.gguf' -size -9G 2>/dev/null | wc -l" 2>/dev/null || echo 0)"
  log_info "Local <9 GB GGUF files found: Alpha=${alpha_local_cnt}, Bravo=${bravo_local_cnt} (use ./scripts/fetch_models.sh --discover-local for Ollama blobs too)"
}

restore_quiesced_services() {
  local svc
  if (( ${#QUIESCED_ALPHA[@]} > 0 )); then
    log_info "Restoring Alpha quiesced services: ${QUIESCED_ALPHA[*]}"
    for svc in "${QUIESCED_ALPHA[@]}"; do
      systemctl --user start "$svc" >/dev/null 2>&1 || log_warn "Failed to restart Alpha service ${svc}"
    done
  fi
  if (( ${#QUIESCED_BRAVO[@]} > 0 )); then
    log_info "Restoring Bravo quiesced services: ${QUIESCED_BRAVO[*]}"
    for svc in "${QUIESCED_BRAVO[@]}"; do
      bravo_ssh "systemctl --user start '$svc'" >/dev/null 2>&1 || log_warn "Failed to restart Bravo service ${svc}"
    done
  fi
}

quiesce_services() {
  log_section "Quiescing Background AI/Media Services"
  local svc
  register_cleanup "restore_quiesced_services"

  # shellcheck disable=SC2086
  for svc in ${ALPHA_QUIESCE_SERVICES:-ollama.service sovereign-pool.service vera-st.service}; do
    if systemctl --user is-active --quiet "$svc" 2>/dev/null; then
      log_info "Stopping Alpha service: ${svc}"
      if systemctl --user stop "$svc"; then
        QUIESCED_ALPHA+=("$svc")
      else
        log_warn "Could not stop Alpha service: ${svc}"
      fi
    fi
  done

  # shellcheck disable=SC2086
  for svc in ${BRAVO_QUIESCE_SERVICES:-ollama.service vera-comfy.service bravo-llama-rpc.service bravo-wallpaper.service evo.service}; do
    if bravo_ssh "systemctl --user is-active --quiet '$svc'" 2>/dev/null; then
      log_info "Stopping Bravo service: ${svc}"
      if bravo_ssh "systemctl --user stop '$svc'"; then
        QUIESCED_BRAVO+=("$svc")
      else
        log_warn "Could not stop Bravo service: ${svc}"
      fi
    fi
  done

  if (( ${#QUIESCED_ALPHA[@]} == 0 && ${#QUIESCED_BRAVO[@]} == 0 )); then
    log_info "No allowlisted background services were active."
  else
    # Brief settle window for GPU memory release.
    sleep 2
  fi
}

run_vram_gates() {
  local allow_dirty="${1:-0}"
  local dry_run="${2:-0}"
  local threshold="${VRAM_THRESHOLD_MB:-500}"
  local failed=0

  log_section "Clean-Environment VRAM Gate (threshold=${threshold} MiB non-essential)"

  local alpha_out alpha_rc=0
  alpha_out="$(python3 "${REPO_ROOT}/scripts/vram_gate.py" \
    --host alpha \
    --pci-slot "$ALPHA_PCI_SLOT" \
    --threshold-mb "$threshold" 2>&1)" || alpha_rc=$?
  printf '%s\n' "$alpha_out"
  if [[ "$alpha_rc" -eq 2 ]]; then
    failed=1
  elif [[ "$alpha_rc" -ne 0 ]]; then
    log_warn "Alpha VRAM gate exited unexpectedly (${alpha_rc})"
    failed=1
  fi

  local bravo_csv bravo_out bravo_rc=0
  if bravo_csv="$(bravo_ssh "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits" 2>/dev/null)"; then
    bravo_out="$(printf '%s\n' "$bravo_csv" | python3 "${REPO_ROOT}/scripts/vram_gate.py" \
      --host bravo \
      --input-file - \
      --threshold-mb "$threshold" 2>&1)" || bravo_rc=$?
    printf '%s\n' "$bravo_out"
    if [[ "$bravo_rc" -eq 2 ]]; then
      failed=1
    elif [[ "$bravo_rc" -ne 0 ]]; then
      log_warn "Bravo VRAM gate exited unexpectedly (${bravo_rc})"
      failed=1
    fi
  else
    log_err "Failed to query nvidia-smi on Bravo"
    failed=1
  fi

  if [[ "$failed" -eq 1 ]]; then
    if [[ "$dry_run" -eq 1 ]]; then
      log_warn "DRY RUN: VRAM gate would abort a real run; continuing dry-run inspection only."
      mark_dirty "dirty_vram"
      return 0
    elif [[ "$allow_dirty" -eq 1 ]]; then
      log_warn "--allow-dirty specified: proceeding despite dirty VRAM (auto-publish will be BLOCKED)."
      mark_dirty "dirty_vram"
      return 0
    else
      log_err "Hard abort: non-essential GPU VRAM exceeds ${threshold} MiB. Close heavy apps or pass --quiesce."
      return 2
    fi
  fi
  return 0
}
