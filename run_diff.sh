#!/usr/bin/env bash
# Single manual-first entrypoint for the RDNA 4 vs CUDA daily differential benchmark harness.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Load optional local config overrides (gitignored).
if [[ -f "${REPO_ROOT}/.env" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/.env"
fi
if [[ -f "${REPO_ROOT}/config/harness.env" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/config/harness.env"
fi

# Defaults (all overridable via env or config/harness.env)
BRAVO_HOST="${BRAVO_HOST:-bravo}"
LLAMA_REPO_URL="${LLAMA_REPO_URL:-https://github.com/ggml-org/llama.cpp.git}"
ALPHA_WORK_DIR="${ALPHA_WORK_DIR:-$HOME/.cache/rdna4-cuda-diff}"
BRAVO_WORK_DIR="${BRAVO_WORK_DIR:-\$HOME/.cache/rdna4-cuda-diff}"
ALPHA_MODEL_DIR="${ALPHA_MODEL_DIR:-$HOME/models/rdna4-cuda-diff}"
BRAVO_MODEL_DIR="${BRAVO_MODEL_DIR:-\$HOME/models/rdna4-cuda-diff}"
VRAM_THRESHOLD_MB="${VRAM_THRESHOLD_MB:-500}"
ALPHA_SCLK_STEP="${ALPHA_SCLK_STEP:-2}"
ALPHA_MCLK_STEP="${ALPHA_MCLK_STEP:-5}"
BRAVO_VARIANCE_THRESHOLD_PCT="${BRAVO_VARIANCE_THRESHOLD_PCT:-1.5}"
BRAVO_LOCK_CLOCK="${BRAVO_LOCK_CLOCK:-1755}"
WARMUP_SECONDS="${WARMUP_SECONDS:-10}"
BENCH_PP="${BENCH_PP:-2048}"
BENCH_TG="${BENCH_TG:-128}"
BENCH_REPS="${BENCH_REPS:-5}"
BENCH_NGL="${BENCH_NGL:-99}"
PPL_CHUNKS="${PPL_CHUNKS:-8}"
KLD_DRIFT_WARN="${KLD_DRIFT_WARN:-0.01}"
RUN_BACKEND_OPS="${RUN_BACKEND_OPS:-1}"
BACKEND_OPS_FILTER="${BACKEND_OPS_FILTER:-MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT,ROPE,RMS_NORM,GET_ROWS,SOFT_MAX}"
REGRESSION_THRESHOLD_PCT="${REGRESSION_THRESHOLD_PCT:-10.0}"
PPL_DRIFT_WARN_PCT="${PPL_DRIFT_WARN_PCT:-0.5}"
GITHUB_PAGES_BASE_URL="${GITHUB_PAGES_BASE_URL:-https://nathanw0821.github.io/rdna4-cuda-diff}"
USE_CCACHE="${USE_CCACHE:-1}"
KEEP_BUILD_SHAS="${KEEP_BUILD_SHAS:-3}"
AUTO_PUBLISH="${AUTO_PUBLISH:-0}"

# shellcheck source=lib/common.sh
source "${REPO_ROOT}/lib/common.sh"
# shellcheck source=lib/preflight.sh
source "${REPO_ROOT}/lib/preflight.sh"
# shellcheck source=lib/clocks.sh
source "${REPO_ROOT}/lib/clocks.sh"
# shellcheck source=lib/metadata.sh
source "${REPO_ROOT}/lib/metadata.sh"
# shellcheck source=lib/build.sh
source "${REPO_ROOT}/lib/build.sh"
# shellcheck source=lib/bench.sh
source "${REPO_ROOT}/lib/bench.sh"
# shellcheck source=lib/publish.sh
source "${REPO_ROOT}/lib/publish.sh"

# CLI flags
TARGET_REF="HEAD"
DO_QUIESCE=0
DO_PUBLISH="$AUTO_PUBLISH"
SKIP_BUILD=0
NO_PIN=0
LOCK_BRAVO_CLOCKS=0
ALLOW_DIRTY=0
DRY_RUN=0
FILTER_MODELS=""
FILTER_LANES="bravo-cuda,alpha-vulkan,alpha-rocm"

usage() {
  cat <<EOF
Usage: ./run_diff.sh [OPTIONS]

Daily differential benchmark harness comparing:
  - bravo-cuda   : RTX 3080 12GB CUDA golden baseline (SSH: ${BRAVO_HOST})
  - alpha-vulkan : RX 9070 XT 16GB (gfx1201) Vulkan/RADV
  - alpha-rocm   : RX 9070 XT 16GB (gfx1201) ROCm/HIP

Options:
  --sha REF              Target ggml-org/llama.cpp commit/tag (default: HEAD)
  --quiesce              Pause active allowlisted background services during run & restore on exit
  --publish              Commit & push clean results (results/history.jsonl, docs/index.html, README.md)
  --models LIST          Comma-separated model IDs from config/models.json
  --lanes LIST           Comma-separated lanes (default: bravo-cuda,alpha-vulkan,alpha-rocm)
  --skip-build           Reuse already-built binaries for --sha
  --skip-backend-ops     Skip test-backend-ops correctness checks for this run
  --no-pin               Do not pin Alpha amdgpu clocks (marks run dirty; blocks auto-publish)
  --lock-bravo-clocks    Force Bravo nvidia-smi -lgc lock even if variance <= threshold
  --allow-dirty          Warn instead of aborting on VRAM gate (marks run dirty; blocks auto-publish)
  --dry-run              Run discovery, VRAM gate, and metadata inspection only (no builds, no mutations)
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --sha)               TARGET_REF="$2"; shift 2 ;;
    --quiesce)           DO_QUIESCE=1; shift ;;
    --publish)           DO_PUBLISH=1; shift ;;
    --models)            FILTER_MODELS="$2"; shift 2 ;;
    --lanes)             FILTER_LANES="$2"; shift 2 ;;
    --skip-build)        SKIP_BUILD=1; shift ;;
    --skip-backend-ops)  RUN_BACKEND_OPS=0; shift ;;
    --no-pin)            NO_PIN=1; shift ;;
    --lock-bravo-clocks) LOCK_BRAVO_CLOCKS=1; shift ;;
    --allow-dirty)       ALLOW_DIRTY=1; shift ;;
    --dry-run)           DRY_RUN=1; shift ;;
    -h|--help)           usage; exit 0 ;;
    *) log_err "Unknown option: $1"; usage; exit 1 ;;
  esac
done

install_traps

# 1. Pre-flight discovery
discover_environment

# 2. Optional quiesce (never touches browsers, games, desktop, or SSH)
if [[ "$DO_QUIESCE" -eq 1 && "$DRY_RUN" -eq 0 ]]; then
  quiesce_services
fi

# 3. Strict clean-environment VRAM gate
run_vram_gates "$ALLOW_DIRTY" "$DRY_RUN"

if [[ "$DRY_RUN" -eq 1 ]]; then
  log_section "Dry-Run Metadata & Prerequisite Inspection"
  DRY_TMP="$(mktemp -d)"
  register_cleanup "rm -rf '$DRY_TMP'"
  TS_UTC="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  collect_metadata_json "${DRY_TMP}/meta.json" \
    "0000000000000000000000000000000000000000" "000000000" "dry-run-${TS_UTC}" "$TS_UTC"
  jq '.' "${DRY_TMP}/meta.json"
  echo ""
  "${REPO_ROOT}/scripts/check_prereqs.sh"
  log_info "Dry run finished cleanly with zero system or repo mutations."
  exit 0
fi

# 4. Verify model manifest exists
MANIFEST_PATH="${REPO_ROOT}/config/model_manifest.json"
if [[ ! -f "$MANIFEST_PATH" ]]; then
  log_err "Model manifest not found: ${MANIFEST_PATH}. Run ./scripts/fetch_models.sh first."
  exit 1
fi

# 5. Fetch & build exact llama.cpp SHA
RUN_TMP="$(mktemp -d)"
register_cleanup "rm -rf '$RUN_TMP'"

sync_llama_source "$TARGET_REF"

declare -A LANE_BUILD_OK=()
IFS=',' read -r -a RAW_LANES_ARR <<<"$FILTER_LANES"
# Always execute bravo-cuda first when present so baseline logits/completions exist for candidate lanes.
LANES_ARR=()
for lane in "${RAW_LANES_ARR[@]}"; do
  [[ "$lane" == "bravo-cuda" ]] && LANES_ARR+=("$lane")
done
for lane in "${RAW_LANES_ARR[@]}"; do
  [[ "$lane" != "bravo-cuda" ]] && LANES_ARR+=("$lane")
done
BRAVO_BUILD_PID=""
if [[ "$SKIP_BUILD" -eq 1 ]]; then
  for lane in "${LANES_ARR[@]}"; do
    if [[ "$lane" == "bravo-cuda" ]]; then
      bravo_ssh "test -x $(lane_bin_dir "$lane")/llama-bench" && LANE_BUILD_OK["$lane"]=1 || LANE_BUILD_OK["$lane"]=0
    else
      [[ -x "$(lane_bin_dir "$lane")/llama-bench" ]] && LANE_BUILD_OK["$lane"]=1 || LANE_BUILD_OK["$lane"]=0
    fi
  done
else
  # Build bravo-cuda remotely in parallel with local Alpha lanes.
  for lane in "${LANES_ARR[@]}"; do
    if [[ "$lane" == "bravo-cuda" ]]; then
      log_info "[bravo-cuda] Launching remote build in parallel with Alpha lanes..."
      build_bravo_cuda &
      BRAVO_BUILD_PID=$!
    fi
  done
  for lane in "${LANES_ARR[@]}"; do
    if [[ "$lane" != "bravo-cuda" ]]; then
      build_alpha_lane "$lane" && LANE_BUILD_OK["$lane"]=1 || LANE_BUILD_OK["$lane"]=0
    fi
  done
  if [[ -n "$BRAVO_BUILD_PID" ]]; then
    if wait "$BRAVO_BUILD_PID"; then
      LANE_BUILD_OK["bravo-cuda"]=1
    else
      LANE_BUILD_OK["bravo-cuda"]=0
      mark_dirty "build_failed:bravo-cuda"
    fi
  fi
  prune_old_builds
fi

# 6. Collect model list
mapfile -t MODEL_IDS < <(jq -r 'keys[]' "$MANIFEST_PATH")
if [[ -n "$FILTER_MODELS" ]]; then
  IFS=',' read -r -a MODEL_IDS <<<"$FILTER_MODELS"
fi

# 7. Sustained-flat clock pinning & Bravo variance check
pin_alpha_clocks "$NO_PIN"
FIRST_MODEL_FILE="$(jq -r --arg id "${MODEL_IDS[0]}" '.[$id].filename' "$MANIFEST_PATH")"
if [[ "${LANE_BUILD_OK[bravo-cuda]:-0}" -eq 1 ]]; then
  prepare_bravo_clocks "$LOCK_BRAVO_CLOCKS" "$(lane_bin_dir bravo-cuda)/llama-bench" "${BRAVO_MODEL_DIR}/${FIRST_MODEL_FILE}"
else
  prepare_bravo_clocks "$LOCK_BRAVO_CLOCKS" "" ""
fi

# 8. Capture exact metadata under active clock state
TS_UTC="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
RUN_ID="$(date -u '+%Y%m%dT%H%M%SZ')-${TARGET_SHORT_SHA}"
META_JSON="${RUN_TMP}/metadata.json"
collect_metadata_json "$META_JSON" "$TARGET_SHA" "$TARGET_SHORT_SHA" "$RUN_ID" "$TS_UTC"

# 9. Run backend-ops correctness gate & benchmark matrix (bravo-cuda first as golden baseline)
log_section "Running Backend Op Correctness Checks (${TARGET_SHORT_SHA})"
OPS_JSON="${RUN_TMP}/backend_ops.json"
echo '{}' >"$OPS_JSON"
for lane in "${LANES_ARR[@]}"; do
  lane_ops="${RUN_TMP}/backend_ops_${lane}.json"
  run_backend_ops_lane "$lane" "$RUN_TMP" "$lane_ops" "${LANE_BUILD_OK[$lane]:-0}"
  jq --arg lane "$lane" --slurpfile o "$lane_ops" '.[$lane] = $o[0]' "$OPS_JSON" >"${OPS_JSON}.next" && mv "${OPS_JSON}.next" "$OPS_JSON"
done

log_section "Running Benchmark Matrix (${TARGET_SHORT_SHA})"
LANE_FILES=()
for model_id in "${MODEL_IDS[@]}"; do
  model_file="$(jq -r --arg id "$model_id" '.[$id].filename // empty' "$MANIFEST_PATH")"
  if [[ -z "$model_file" ]]; then
    log_warn "Model ID '${model_id}' not in manifest; skipping."
    continue
  fi
  for lane in "${LANES_ARR[@]}"; do
    out_j="${RUN_TMP}/result_${lane}_${model_id}.json"
    run_single_lane_model "$lane" "$model_id" "$model_file" "$RUN_TMP" "$out_j" "${LANE_BUILD_OK[$lane]:-0}"
    LANE_FILES+=("$out_j")
  done
  rm -f "${RUN_TMP}/bravo-cuda/${model_id}/base_logits.bin"
done

LANES_JSON="${RUN_TMP}/lanes.json"
jq -s '.' "${LANE_FILES[@]}" >"$LANES_JSON"

PPL_CORPUS_NAME="ppl_corpus.txt"
if [[ -f "${ALPHA_MODEL_DIR}/wiki.test.raw" ]]; then
  PPL_CORPUS_NAME="wikitext-2"
fi
BENCH_CONFIG_JSON="${RUN_TMP}/benchmark_config.json"
python3 - "$BENCH_CONFIG_JSON" "$BENCH_PP" "$BENCH_TG" "$BENCH_REPS" "$PPL_CORPUS_NAME" "$PPL_CHUNKS" <<'PY'
import json, sys
out, pp, tg, reps, corpus, chunks = sys.argv[1:]
json.dump(
    {
        "bench_pp": int(pp),
        "bench_tg": int(tg),
        "bench_reps": int(reps),
        "ppl_corpus": corpus,
        "ppl_chunks": int(chunks),
        "fa_mode": 1,
    },
    open(out, "w", encoding="utf-8"),
    indent=2,
)
PY

# 10. Assemble, analyze regressions, validate schema, append history
ROW_JSON="${RUN_TMP}/row.json"
DIRTY_REASONS_JSON="$(json_array_from_args "${DIRTY_REASONS[@]+"${DIRTY_REASONS[@]}"}")"
WARNINGS_JSON="$(json_array_from_args "${RUN_WARNINGS[@]+"${RUN_WARNINGS[@]}"}")"

ASM_ARGS=(
  assemble-row
  --metadata "$META_JSON"
  --models "$MANIFEST_PATH"
  --lanes "$LANES_JSON"
  --benchmark-config "$BENCH_CONFIG_JSON"
  --backend-ops "$OPS_JSON"
  --dirty-reasons "$DIRTY_REASONS_JSON"
  --warnings "$WARNINGS_JSON"
  --output "$ROW_JSON"
)
if [[ "$DIRTY" -eq 1 ]]; then
  ASM_ARGS+=(--dirty)
fi
python3 "${REPO_ROOT}/scripts/parse_metrics.py" "${ASM_ARGS[@]}"

HISTORY_FILE="${REPO_ROOT}/results/history.jsonl"
python3 "${REPO_ROOT}/scripts/analyze_regression.py" \
  --row "$ROW_JSON" \
  --history "$HISTORY_FILE" \
  --llama-repo "$ALPHA_LLAMA_SRC" \
  --models-config "${REPO_ROOT}/config/models.json" \
  --reports-dir "${REPO_ROOT}/reports" \
  --threshold-pct "$REGRESSION_THRESHOLD_PCT" \
  --ppl-drift-warn-pct "$PPL_DRIFT_WARN_PCT" \
  --kld-warn "$KLD_DRIFT_WARN" \
  --pages-base-url "$GITHUB_PAGES_BASE_URL"

python3 "${REPO_ROOT}/scripts/validate_schema.py" "$ROW_JSON"

# Append compact single JSONL row.
jq -c '.' "$ROW_JSON" >>"$HISTORY_FILE"
log_info "Appended row ${RUN_ID} to ${HISTORY_FILE}"

# 11. Regenerate static GitHub Pages / Cloudflare Pages HTML & README summary table
python3 "${REPO_ROOT}/scripts/generate_report.py" \
  --history "$HISTORY_FILE" \
  --html-out "${REPO_ROOT}/docs/index.html" \
  --readme "${REPO_ROOT}/README.md"

# 12. Optional strictly isolated auto-publish (guarded against dirty runs)
RUN_STATUS="$(jq -r '.status' "$ROW_JSON")"
if [[ "$DO_PUBLISH" -eq 1 ]]; then
  publish_artifacts "$REPO_ROOT" "$TARGET_SHORT_SHA" "$RUN_STATUS" "$DIRTY" "$DRY_RUN" "${DIRTY_REASONS[*]:-}"
else
  log_info "Auto-publish disabled (use --publish or AUTO_PUBLISH=1 to commit & push clean runs)."
fi

log_info "Completed run ${RUN_ID} with status=${RUN_STATUS} (dirty=${DIRTY})."
