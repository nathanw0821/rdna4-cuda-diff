#!/usr/bin/env bash
# Discover local <9GB GGUFs/Ollama blobs, download missing pinned models, record SHA-256 manifest, and rsync to Bravo.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../lib/common.sh
source "${REPO_ROOT}/lib/common.sh"

# Optional local overrides
if [[ -f "${REPO_ROOT}/config/harness.env" ]]; then
  # shellcheck source=/dev/null
  source "${REPO_ROOT}/config/harness.env"
fi

BRAVO_HOST="${BRAVO_HOST:-bravo}"
ALPHA_MODEL_DIR="${ALPHA_MODEL_DIR:-$HOME/models/rdna4-cuda-diff}"
BRAVO_MODEL_DIR="${BRAVO_MODEL_DIR:-\$HOME/models/rdna4-cuda-diff}"
MODELS_CFG="${REPO_ROOT}/config/models.json"
MANIFEST_OUT="${REPO_ROOT}/config/model_manifest.json"
DISCOVER_ONLY=0
SKIP_SYNC=0

for arg in "$@"; do
  case "$arg" in
    --discover-local) DISCOVER_ONLY=1 ;;
    --skip-sync)      SKIP_SYNC=1 ;;
    -h|--help)
      echo "Usage: $0 [--discover-local] [--skip-sync]"
      exit 0
      ;;
  esac
done

discover_local_ggufs() {
  log_section "Discovering Local GGUFs & GGUF-Magic Ollama Blobs (<9 GB)"
  python3 - "$HOME/models" "$HOME/Vera_M2/ollama/models/blobs" "$ALPHA_MODEL_DIR" <<'PY'
import os, sys
max_bytes = 9 * 1024 * 1024 * 1024
print("[Alpha]")
found = 0
for root in sys.argv[1:]:
    if not os.path.isdir(root):
        continue
    for dirpath, _dirs, files in os.walk(root):
        for fn in sorted(files):
            p = os.path.join(dirpath, fn)
            try:
                sz = os.path.getsize(p)
                if sz == 0 or sz > max_bytes:
                    continue
                is_gguf = fn.endswith(".gguf")
                if not is_gguf and fn.startswith("sha256-"):
                    with open(p, "rb") as f:
                        is_gguf = f.read(4) == b"GGUF"
                if is_gguf:
                    print(f"  {sz / (1024**3):.2f} GiB  {p}")
                    found += 1
            except OSError:
                pass
if not found:
    print("  (none under 9 GiB)")
PY

  if bravo_ssh "true" >/dev/null 2>&1; then
    bravo_ssh "python3 -" <<'PY'
import os
max_bytes = 9 * 1024 * 1024 * 1024
home = os.path.expanduser("~")
roots = [os.path.join(home, "models"), os.path.join(home, "Vera_M2/ollama/models/blobs")]
print("[Bravo]")
found = 0
for root in roots:
    if not os.path.isdir(root):
        continue
    for dirpath, _dirs, files in os.walk(root):
        for fn in sorted(files):
            p = os.path.join(dirpath, fn)
            try:
                sz = os.path.getsize(p)
                if sz == 0 or sz > max_bytes:
                    continue
                is_gguf = fn.endswith(".gguf")
                if not is_gguf and fn.startswith("sha256-"):
                    with open(p, "rb") as f:
                        is_gguf = f.read(4) == b"GGUF"
                if is_gguf:
                    print(f"  {sz / (1024**3):.2f} GiB  {p}")
                    found += 1
            except OSError:
                pass
if not found:
    print("  (none under 9 GiB)")
PY
  fi
}

discover_local_ggufs
if [[ "$DISCOVER_ONLY" -eq 1 ]]; then
  exit 0
fi

mkdir -p "$ALPHA_MODEL_DIR"
if [[ "$SKIP_SYNC" -eq 0 ]]; then
  BRAVO_HOME="$(bravo_ssh 'printf %s "$HOME"')"
  BRAVO_MODEL_DIR="${BRAVO_MODEL_DIR/\$HOME/$BRAVO_HOME}"
  log_info "Resolved Bravo model dir: ${BRAVO_MODEL_DIR}"
fi
log_section "Fetching Pinned Models into ${ALPHA_MODEL_DIR}"

count="$(jq '.models | length' "$MODELS_CFG")"
manifest_tmp="$(mktemp)"
trap 'rm -f "$manifest_tmp"' EXIT
echo '{}' >"$manifest_tmp"

for (( i=0; i<count; i++ )); do
  id="$(jq -r ".models[$i].id" "$MODELS_CFG")"
  fn="$(jq -r ".models[$i].filename" "$MODELS_CFG")"
  url="$(jq -r ".models[$i].download_url" "$MODELS_CFG")"
  hf_repo="$(jq -r ".models[$i].hf_repo // empty" "$MODELS_CFG")"
  role="$(jq -r ".models[$i].role" "$MODELS_CFG")"
  quant="$(jq -r ".models[$i].quant" "$MODELS_CFG")"
  override_env="$(jq -r ".models[$i].local_override_env // empty" "$MODELS_CFG")"

  dest="${ALPHA_MODEL_DIR}/${fn}"
  if [[ -n "$override_env" && -n "${!override_env:-}" && -f "${!override_env}" ]]; then
    log_info "[${id}] Using local override ${!override_env}"
    ln -sf "${!override_env}" "$dest"
  elif [[ ! -f "$dest" ]]; then
    log_info "[${id}] Downloading ${fn}..."
    curl -fL --continue-at - --output "$dest" "$url"
  else
    log_info "[${id}] Already present: ${dest}"
  fi

  sha="$(sha256sum "$dest" | awk '{print $1}')"
  log_info "[${id}] SHA-256: ${sha}"

  if [[ "$SKIP_SYNC" -eq 0 ]]; then
    bravo_ssh "mkdir -p ${BRAVO_MODEL_DIR}"
    rsync -aL --partial --info=progress2 "$dest" "${BRAVO_HOST}:${BRAVO_MODEL_DIR}/${fn}"
    remote_sha="$(bravo_ssh "sha256sum ${BRAVO_MODEL_DIR}/${fn} | awk '{print \$1}'")"
    if [[ "$remote_sha" != "$sha" ]]; then
      log_err "[${id}] SHA-256 mismatch on Bravo! local=${sha} remote=${remote_sha}"
      exit 1
    fi
    log_info "[${id}] Synced & SHA-256 verified on Bravo."
  fi

  jq --arg id "$id" --arg fn "$fn" --arg sha "$sha" --arg role "$role" --arg quant "$quant" \
    --arg hf_repo "$hf_repo" --arg download_url "$url" \
    '.[$id] = {
      filename: $fn,
      sha256: $sha,
      role: $role,
      quant: $quant,
      hf_repo: (if $hf_repo != "" then $hf_repo else null end),
      download_url: (if $download_url != "" then $download_url else null end)
    }' \
    "$manifest_tmp" >"${manifest_tmp}.next" && mv "${manifest_tmp}.next" "$manifest_tmp"
done

mv "$manifest_tmp" "$MANIFEST_OUT"
log_info "Wrote verified manifest: ${MANIFEST_OUT}"

fetch_wikitext2() {
  local wt_url="https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
  local wt_dest="${ALPHA_MODEL_DIR}/wiki.test.raw"
  log_section "Fetching Official WikiText-2 Test Corpus"

  if [[ ! -f "$wt_dest" ]]; then
    local wt_tmp
    wt_tmp="$(mktemp -d)"
    log_info "Downloading wikitext-2-raw-v1.zip..."
    if ! curl -fL --output "${wt_tmp}/wikitext-2-raw-v1.zip" "$wt_url"; then
      rm -rf "$wt_tmp"
      log_err "Failed to download WikiText-2 from ${wt_url}"
      exit 1
    fi
    if command -v unzip >/dev/null 2>&1; then
      unzip -oq "${wt_tmp}/wikitext-2-raw-v1.zip" "wikitext-2-raw/wiki.test.raw" -d "$wt_tmp"
    else
      python3 - "${wt_tmp}/wikitext-2-raw-v1.zip" "$wt_tmp" <<'PY'
import sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as zf:
    zf.extract("wikitext-2-raw/wiki.test.raw", sys.argv[2])
PY
    fi
    cp "${wt_tmp}/wikitext-2-raw/wiki.test.raw" "$wt_dest"
    rm -rf "$wt_tmp"
  else
    log_info "Already present: ${wt_dest}"
  fi

  local wt_sha
  wt_sha="$(sha256sum "$wt_dest" | awk '{print $1}')"
  log_info "[wikitext-2] SHA-256: ${wt_sha}"

  if [[ "$SKIP_SYNC" -eq 0 ]]; then
    bravo_ssh "mkdir -p ${BRAVO_MODEL_DIR}"
    rsync -aL --partial --info=progress2 "$wt_dest" "${BRAVO_HOST}:${BRAVO_MODEL_DIR}/wiki.test.raw"
    local remote_wt_sha
    remote_wt_sha="$(bravo_ssh "sha256sum ${BRAVO_MODEL_DIR}/wiki.test.raw | awk '{print \$1}'")"
    if [[ "$remote_wt_sha" != "$wt_sha" ]]; then
      log_err "[wikitext-2] SHA-256 mismatch on Bravo! local=${wt_sha} remote=${remote_wt_sha}"
      exit 1
    fi
    log_info "[wikitext-2] Synced & SHA-256 verified on Bravo."
  fi
}

fetch_wikitext2
