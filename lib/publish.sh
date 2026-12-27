#!/usr/bin/env bash
# Strictly isolated repo-local auto-publish with dirty-run guard.
# Stages and pushes ONLY: results/history.jsonl, docs/index.html, docs/badge.svg, docs/feed.xml, README.md.

if [[ -n "${_RDNA4_PUBLISH_SH:-}" ]]; then
  return 0
fi
_RDNA4_PUBLISH_SH=1

ALLOWED_PUBLISH_FILES=("results/history.jsonl" "docs/index.html" "docs/badge.svg" "docs/feed.xml" "README.md")

publish_artifacts() {
  local repo_root="$1"
  local short_sha="$2"
  local run_status="$3"
  local dirty_flag="$4"
  local dry_run="${5:-0}"
  local dirty_reasons_str="${6:-}"

  if [[ "$dry_run" -eq 1 ]]; then
    log_info "PUBLISH SKIPPED: --dry-run active"
    return 0
  fi

  # Dirty-run guard: never auto-publish unpinned, throttled, dirty-VRAM, or build-failed runs.
  if [[ "$dirty_flag" -ne 0 || "$run_status" == "dirty" ]]; then
    log_warn "PUBLISH BLOCKED (dirty-run guard): ${dirty_reasons_str:-run marked dirty}"
    return 0
  fi

  local toplevel
  toplevel="$(git -C "$repo_root" rev-parse --show-toplevel)"
  if [[ "$toplevel" != "$(cd "$repo_root" && pwd)" ]]; then
    log_err "PUBLISH ABORTED: git toplevel '${toplevel}' != repo root '${repo_root}'"
    return 1
  fi

  # Stage ONLY the explicitly allowed generated artifacts that exist.
  local to_add=() f
  for f in "${ALLOWED_PUBLISH_FILES[@]}"; do
    if [[ -e "${repo_root}/${f}" ]]; then
      to_add+=("$f")
    fi
  done
  if (( ${#to_add[@]} > 0 )); then
    git -C "$repo_root" add -- "${to_add[@]}"
  fi

  local staged
  staged="$(git -C "$repo_root" diff --cached --name-only)"
  if [[ -z "$staged" ]]; then
    log_info "PUBLISH: no changes to generated artifacts."
    return 0
  fi

  # Strictly verify no unrelated or forbidden files are staged.
  local file allowed ok
  while IFS= read -r file; do
    [[ -n "$file" ]] || continue
    ok=0
    for allowed in "${ALLOWED_PUBLISH_FILES[@]}"; do
      if [[ "$file" == "$allowed" ]]; then
        ok=1
        break
      fi
    done
    if [[ "$ok" -ne 1 ]]; then
      log_err "PUBLISH ABORTED (isolation guard): unexpected staged file '${file}'"
      git -C "$repo_root" reset -q HEAD -- "$file" || true
      return 1
    fi
  done <<<"$staged"

  local commit_msg="bench(${short_sha}): record daily RDNA 4 vs CUDA diff [${run_status}]"
  git -C "$repo_root" commit -m "$commit_msg"

  if git -C "$repo_root" remote get-url origin >/dev/null 2>&1; then
    local branch
    branch="$(git -C "$repo_root" branch --show-current)"
    git -C "$repo_root" push origin "${branch:-main}"
    log_info "PUBLISH OK: pushed ${commit_msg} to origin/${branch:-main}"
  else
    log_warn "PUBLISH COMMITTED LOCALLY ONLY: no 'origin' remote configured. Add one or run 'gh repo create' manually."
  fi
}
