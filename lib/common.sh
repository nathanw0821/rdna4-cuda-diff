#!/usr/bin/env bash
# Common logging, SSH helpers, and LIFO cleanup trap registry.

# Guard against double-sourcing.
if [[ -n "${_RDNA4_COMMON_SH:-}" ]]; then
  return 0
fi
_RDNA4_COMMON_SH=1

declare -ag CLEANUP_STACK=()
declare -ag DIRTY_REASONS=()
declare -ag RUN_WARNINGS=()
DIRTY=0

log_info() {
  printf '[INFO  %s] %s\n' "$(date -u '+%H:%M:%S')" "$*"
}

log_warn() {
  printf '[WARN  %s] %s\n' "$(date -u '+%H:%M:%S')" "$*" >&2
  RUN_WARNINGS+=("$*")
}

log_err() {
  printf '[ERROR %s] %s\n' "$(date -u '+%H:%M:%S')" "$*" >&2
}

log_section() {
  printf '\n=== %s ===\n' "$*"
}

mark_dirty() {
  local reason="$1"
  DIRTY=1
  local existing
  for existing in "${DIRTY_REASONS[@]+"${DIRTY_REASONS[@]}"}"; do
    if [[ "$existing" == "$reason" ]]; then
      return 0
    fi
  done
  DIRTY_REASONS+=("$reason")
}

# Register a shell command to execute on EXIT/INT/TERM in strict LIFO order.
register_cleanup() {
  CLEANUP_STACK+=("$1")
}

_CLEANUP_DONE=0
run_cleanups() {
  if [[ "$_CLEANUP_DONE" -eq 1 ]]; then
    return 0
  fi
  _CLEANUP_DONE=1
  local idx cmd
  for (( idx=${#CLEANUP_STACK[@]} - 1; idx >= 0; idx-- )); do
    cmd="${CLEANUP_STACK[$idx]}"
    if [[ -n "$cmd" ]]; then
      eval "$cmd" || true
    fi
  done
}

install_traps() {
  trap 'run_cleanups' EXIT
  trap 'run_cleanups; exit 130' INT
  trap 'run_cleanups; exit 143' TERM
}

bravo_ssh() {
  local cmd="$*"
  local b64
  b64="$(printf '%s' "$cmd" | base64 -w0)"
  ssh -o BatchMode=yes -o ConnectTimeout=5 "${BRAVO_HOST:-bravo}" \
    "bash -lc 'eval \"\$(printf %s ${b64} | base64 -d)\"'"
}

json_array_from_args() {
  python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@"
}
