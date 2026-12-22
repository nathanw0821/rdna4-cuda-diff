#!/usr/bin/env bash
# Check Alpha and Bravo toolchains, sysfs permissions, and print exact CachyOS/Arch install hints.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../lib/common.sh
source "${REPO_ROOT}/lib/common.sh"
BRAVO_HOST="${BRAVO_HOST:-bravo}"

alpha_missing=()
bravo_missing=()

echo "=== Alpha (local) prerequisites ==="
for cmd in git cmake ninja g++ python3 jq vulkaninfo glslc hipcc; do
  if command -v "$cmd" >/dev/null 2>&1; then
    printf '  [OK]      %s (%s)\n' "$cmd" "$(command -v "$cmd")"
  else
    printf '  [MISSING] %s\n' "$cmd"
    case "$cmd" in
      cmake) alpha_missing+=("cmake") ;;
      ninja) alpha_missing+=("ninja") ;;
      glslc) alpha_missing+=("shaderc") ;;
      hipcc) alpha_missing+=("rocm-hip-sdk") ;;
      vulkaninfo) alpha_missing+=("vulkan-tools") ;;
      jq) alpha_missing+=("jq") ;;
    esac
  fi
done
if ! pacman -Q vulkan-headers >/dev/null 2>&1; then
  printf '  [MISSING] vulkan-headers\n'
  alpha_missing+=("vulkan-headers")
else
  printf '  [OK]      vulkan-headers\n'
fi
if command -v shellcheck >/dev/null 2>&1; then
  printf '  [OK]      shellcheck (optional linter)\n'
else
  printf '  [OPT]     shellcheck (optional linter not installed)\n'
fi
if command -v ccache >/dev/null 2>&1; then
  printf '  [OK]      ccache (%s)\n' "$(command -v ccache)"
else
  printf '  [OPT]     ccache (optional — speeds up daily rebuilds)\n'
fi
if sudo -n true 2>/dev/null; then
  printf '  [OK]      sudo -n (for amdgpu DPM clock pin/restore)\n'
else
  printf '  [WARN]    sudo requires password (clock pinning may fall back to unpinned)\n'
fi

echo ""
echo "=== Bravo (${BRAVO_HOST}) prerequisites ==="
if bravo_ssh "true" >/dev/null 2>&1; then
  printf '  [OK]      SSH connection to %s\n' "$BRAVO_HOST"
  for cmd in git cmake ninja g++ python3 jq nvidia-smi; do
    if bravo_ssh "command -v '$cmd' >/dev/null 2>&1"; then
      printf '  [OK]      %s\n' "$cmd"
    else
      printf '  [MISSING] %s\n' "$cmd"
      [[ "$cmd" == "cmake" ]] && bravo_missing+=("cmake")
      [[ "$cmd" == "ninja" ]] && bravo_missing+=("ninja")
      [[ "$cmd" == "jq" ]] && bravo_missing+=("jq")
    fi
  done
  if bravo_ssh "command -v nvcc >/dev/null 2>&1 || test -x /opt/cuda/bin/nvcc"; then
    printf '  [OK]      nvcc\n'
  else
    printf '  [MISSING] nvcc (/opt/cuda/bin/nvcc)\n'
    bravo_missing+=("cuda")
  fi
  if bravo_ssh "command -v ccache >/dev/null 2>&1"; then
    printf '  [OK]      ccache\n'
  else
    printf '  [OPT]     ccache (optional — speeds up daily rebuilds)\n'
  fi
  if bravo_ssh "sudo -n true" >/dev/null 2>&1; then
    printf '  [OK]      sudo -n (for nvidia-smi -lgc/-rgc)\n'
  else
    printf '  [WARN]    sudo requires password on Bravo\n'
  fi
else
  printf '  [MISSING] SSH connection to %s failed\n' "$BRAVO_HOST"
fi

echo ""
if (( ${#alpha_missing[@]} > 0 )); then
  printf 'Alpha install command:\n  sudo pacman -S --needed %s\n' "${alpha_missing[*]}"
fi
if (( ${#bravo_missing[@]} > 0 )); then
  printf 'Bravo install command:\n  ssh %s "sudo pacman -S --needed %s"\n' "$BRAVO_HOST" "${bravo_missing[*]}"
fi
if (( ${#alpha_missing[@]} == 0 && ${#bravo_missing[@]} == 0 )); then
  echo "All required build & benchmark prerequisites are present."
fi
