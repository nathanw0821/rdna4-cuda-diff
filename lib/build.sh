#!/usr/bin/env bash
# Fetch/sync exact ggml-org/llama.cpp SHA and build Alpha (ROCm, Vulkan) + Bravo (CUDA).

if [[ -n "${_RDNA4_BUILD_SH:-}" ]]; then
  return 0
fi
_RDNA4_BUILD_SH=1

TARGET_SHA=""
TARGET_SHORT_SHA=""
ALPHA_LLAMA_SRC=""
BRAVO_LLAMA_SRC=""

sync_llama_source() {
  local target_ref="${1:-HEAD}"
  ALPHA_LLAMA_SRC="${ALPHA_WORK_DIR}/llama.cpp"
  BRAVO_LLAMA_SRC="${BRAVO_WORK_DIR}/llama.cpp"

  mkdir -p "$ALPHA_WORK_DIR"
  log_section "Fetching upstream llama.cpp (${target_ref})"

  if [[ ! -d "${ALPHA_LLAMA_SRC}/.git" ]]; then
    git clone --filter=blob:none "$LLAMA_REPO_URL" "$ALPHA_LLAMA_SRC"
  else
    git -C "$ALPHA_LLAMA_SRC" fetch --prune origin
  fi

  if [[ "$target_ref" == "HEAD" ]]; then
    TARGET_SHA="$(git -C "$ALPHA_LLAMA_SRC" rev-parse origin/master 2>/dev/null || git -C "$ALPHA_LLAMA_SRC" rev-parse origin/HEAD)"
  else
    TARGET_SHA="$(git -C "$ALPHA_LLAMA_SRC" rev-parse "${target_ref}^{commit}")"
  fi
  TARGET_SHORT_SHA="${TARGET_SHA:0:9}"

  git -C "$ALPHA_LLAMA_SRC" checkout --detach "$TARGET_SHA"
  log_info "Alpha llama.cpp locked to ${TARGET_SHA} (${TARGET_SHORT_SHA})"

  # Sync exact SHA onto Bravo.
  bravo_ssh "mkdir -p ${BRAVO_WORK_DIR}"
  if ! bravo_ssh "test -d ${BRAVO_LLAMA_SRC}/.git"; then
    log_info "Cloning llama.cpp on Bravo..."
    bravo_ssh "git clone --filter=blob:none '${LLAMA_REPO_URL}' ${BRAVO_LLAMA_SRC}"
  else
    bravo_ssh "git -C ${BRAVO_LLAMA_SRC} fetch --prune origin"
  fi
  bravo_ssh "git -C ${BRAVO_LLAMA_SRC} checkout --detach '${TARGET_SHA}'"
  log_info "Bravo llama.cpp locked to ${TARGET_SHA}"
}

build_alpha_lane() {
  local lane="$1"
  local bdir="${ALPHA_WORK_DIR}/builds/${TARGET_SHORT_SHA}/${lane}"
  local logf="${ALPHA_WORK_DIR}/builds/${TARGET_SHORT_SHA}/${lane}.build.log"
  mkdir -p "$bdir"

  local cmake_args=("-S" "$ALPHA_LLAMA_SRC" "-B" "$bdir" "-G" "Ninja" "-DCMAKE_BUILD_TYPE=Release" "-DLLAMA_BUILD_TESTS=ON" "-DBUILD_SHARED_LIBS=ON")
  if [[ "${USE_CCACHE:-1}" -eq 1 ]] && command -v ccache >/dev/null 2>&1; then
    cmake_args+=("-DCMAKE_C_COMPILER_LAUNCHER=ccache" "-DCMAKE_CXX_COMPILER_LAUNCHER=ccache")
    if [[ "$lane" == "alpha-rocm" ]]; then
      cmake_args+=("-DCMAKE_HIP_COMPILER_LAUNCHER=ccache")
    fi
    log_info "[${lane}] ccache enabled"
  fi
  if [[ "$lane" == "alpha-rocm" ]]; then
    cmake_args+=("-DGGML_HIP=ON" "-DAMDGPU_TARGETS=gfx1201")
  elif [[ "$lane" == "alpha-vulkan" ]]; then
    cmake_args+=("-DGGML_VULKAN=ON")
  else
    log_err "Unknown Alpha lane: ${lane}"
    return 1
  fi

  log_info "[${lane}] Configuring & building ${TARGET_SHORT_SHA}..."
  if [[ "$lane" == "alpha-rocm" ]]; then
    local hip_cxx hip_path
    hip_cxx="$(hipconfig -l)/clang"
    hip_path="$(hipconfig -R)"
    if ! HIPCXX="$hip_cxx" HIP_PATH="$hip_path" cmake "${cmake_args[@]}" >"$logf" 2>&1; then
      log_err "[${lane}] cmake configure failed (see ${logf})"
      mark_dirty "build_failed:${lane}"
      return 1
    fi
  elif ! cmake "${cmake_args[@]}" >"$logf" 2>&1; then
    log_err "[${lane}] cmake configure failed (see ${logf})"
    mark_dirty "build_failed:${lane}"
    return 1
  fi
  if ! cmake --build "$bdir" --config Release --target llama-bench llama-cli llama-perplexity test-backend-ops -j"$(nproc)" >>"$logf" 2>&1; then
    log_err "[${lane}] build failed (see ${logf})"
    mark_dirty "build_failed:${lane}"
    return 1
  fi
  # Build optional llama-completion target if present in this llama.cpp revision.
  cmake --build "$bdir" --config Release --target llama-completion -j"$(nproc)" >>"$logf" 2>&1 || true
  log_info "[${lane}] Build complete: ${bdir}/bin"
  return 0
}

build_bravo_cuda() {
  local bdir="${BRAVO_WORK_DIR}/builds/${TARGET_SHORT_SHA}/bravo-cuda"
  local logf="${BRAVO_WORK_DIR}/builds/${TARGET_SHORT_SHA}/bravo-cuda.build.log"
  log_info "[bravo-cuda] Configuring & building ${TARGET_SHORT_SHA} on Bravo..."

  local ccache_flags=""
  if [[ "${USE_CCACHE:-1}" -eq 1 ]] && bravo_ssh "command -v ccache >/dev/null 2>&1"; then
    ccache_flags="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache"
    log_info "[bravo-cuda] ccache enabled on Bravo"
  fi

  if ! bravo_ssh "mkdir -p ${bdir} && \
    PATH=/opt/cuda/bin:\$PATH cmake -S ${BRAVO_LLAMA_SRC} -B ${bdir} -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=86 \
      -DLLAMA_BUILD_TESTS=ON \
      -DBUILD_SHARED_LIBS=ON \
      ${ccache_flags} >${logf} 2>&1 && \
    PATH=/opt/cuda/bin:\$PATH cmake --build ${bdir} --config Release --target llama-bench llama-cli llama-perplexity test-backend-ops -j\$(nproc) >>${logf} 2>&1"; then
    log_err "[bravo-cuda] Remote build failed (see ${BRAVO_HOST}:${logf})"
    mark_dirty "build_failed:bravo-cuda"
    return 1
  fi
  bravo_ssh "PATH=/opt/cuda/bin:\$PATH cmake --build ${bdir} --config Release --target llama-completion -j\$(nproc) >>${logf} 2>&1 || true"
  log_info "[bravo-cuda] Build complete on Bravo: ${bdir}/bin"
  return 0
}

lane_bin_dir() {
  local lane="$1"
  if [[ "$lane" == "bravo-cuda" ]]; then
    echo "${BRAVO_WORK_DIR}/builds/${TARGET_SHORT_SHA}/bravo-cuda/bin"
  else
    echo "${ALPHA_WORK_DIR}/builds/${TARGET_SHORT_SHA}/${lane}/bin"
  fi
}

prune_builds_dir() {
  local builds_dir="$1"
  local keep="${2:-3}"
  local cur_sha="${3:-}"
  local label="${4:-local}"

  python3 - "$builds_dir" "$keep" "$cur_sha" "$label" <<'PY'
import re, shutil, sys
from pathlib import Path

builds_dir = Path(sys.argv[1]).resolve()
keep = max(int(sys.argv[2]), 1)
cur_sha = sys.argv[3]
label = sys.argv[4]

if not builds_dir.is_dir():
    raise SystemExit(0)

sha_re = re.compile(r"^[0-9a-f]{7,12}$")
entries = [
    p for p in builds_dir.iterdir()
    if p.is_dir() and not p.is_symlink() and sha_re.match(p.name)
]
entries.sort(key=lambda p: p.stat().st_mtime, reverse=True)

kept = set()
if cur_sha and any(p.name == cur_sha for p in entries):
    kept.add(cur_sha)
for p in entries:
    if len(kept) >= keep:
        break
    kept.add(p.name)

for p in entries:
    if p.name not in kept and p.parent.resolve() == builds_dir:
        shutil.rmtree(p)
        print(f"[{label}] Pruned old build dir: {p.name}")
PY
}

prune_old_builds() {
  local keep="${KEEP_BUILD_SHAS:-3}"
  local out
  if out="$(prune_builds_dir "${ALPHA_WORK_DIR}/builds" "$keep" "${TARGET_SHORT_SHA:-}" "alpha" 2>&1)"; then
    if [[ -n "$out" ]]; then
      log_info "$out"
    fi
  else
    log_warn "Alpha build pruning failed: ${out}"
  fi

  local b_out
  if b_out="$(bravo_ssh "python3 - '${BRAVO_WORK_DIR}/builds' '${keep}' '${TARGET_SHORT_SHA:-}' 'bravo'" <<'PY'
import re, shutil, sys
from pathlib import Path

builds_dir = Path(sys.argv[1]).resolve()
keep = max(int(sys.argv[2]), 1)
cur_sha = sys.argv[3]
label = sys.argv[4]

if not builds_dir.is_dir():
    raise SystemExit(0)

sha_re = re.compile(r"^[0-9a-f]{7,12}$")
entries = [
    p for p in builds_dir.iterdir()
    if p.is_dir() and not p.is_symlink() and sha_re.match(p.name)
]
entries.sort(key=lambda p: p.stat().st_mtime, reverse=True)

kept = set()
if cur_sha and any(p.name == cur_sha for p in entries):
    kept.add(cur_sha)
for p in entries:
    if len(kept) >= keep:
        break
    kept.add(p.name)

for p in entries:
    if p.name not in kept and p.parent.resolve() == builds_dir:
        shutil.rmtree(p)
        print(f"[{label}] Pruned old build dir: {p.name}")
PY
)"; then
    if [[ -n "$b_out" ]]; then
      log_info "$b_out"
    fi
  else
    log_warn "Bravo build pruning failed"
  fi
  return 0
}
