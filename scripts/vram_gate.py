#!/usr/bin/env python3
"""Strict clean-environment VRAM gate for Alpha (amdgpu fdinfo) and Bravo (nvidia-smi)."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from typing import Any

ESSENTIAL_COMM_EXACT = {
    "kwin_wayland",
    "plasmashell",
    "xwayland",
    "ghostty",
    "konsole",
    "alacritty",
    "kitty",
    "wezterm",
    "foot",
    "sddm",
    "gdm",
    "lightdm",
    "sshd",
    "kded6",
    "ckb-next",
    "plasma-powerdevil",
    "sunshine",
}

ESSENTIAL_COMM_PREFIXES = (
    "xdg-desktop-portal",
    "kwin_",
    "plasma-",
)

BROWSER_KEYWORDS = ("firefox", "rdd process", "chromium", "chrome", "brave", "vivaldi", "zen-bin", "opera")
GAME_KEYWORDS = ("steam", "gamescope", "wine", "proton", "wineserver", ".exe", "gamemode", "lutris")
SERVICE_KEYWORDS = ("comfyui", "ollama", "llama-server", "ggml-rpc-server", "mpvpaper")


def classify_process(name: str, cmdline: str = "") -> tuple[str, bool]:
    """Return (category, is_essential) for a process using GPU VRAM."""
    base = os.path.basename(name).lower()
    cmd_l = cmdline.lower()
    combined = f"{base} {cmd_l}"

    # Check warning categories before essential allowlist so browsers/games/AI are always flagged.
    if any(k in combined for k in BROWSER_KEYWORDS):
        return "browser", False
    if any(k in combined for k in GAME_KEYWORDS):
        return "game", False
    if any(k in combined for k in SERVICE_KEYWORDS) or ("python" in base and "comfy" in cmd_l):
        return "service", False

    if base in ESSENTIAL_COMM_EXACT or base.startswith(ESSENTIAL_COMM_PREFIXES):
        return "essential_desktop", True

    return "other", False


def _read_proc_info(proc_root: str, pid: str) -> tuple[str, str]:
    comm = "?"
    cmdline = ""
    try:
        with open(os.path.join(proc_root, pid, "comm"), encoding="utf-8", errors="replace") as f:
            comm = f.read().strip()
    except OSError:
        pass
    try:
        with open(os.path.join(proc_root, pid, "cmdline"), encoding="utf-8", errors="replace") as f:
            cmdline = f.read().replace("\x00", " ").strip()
    except OSError:
        pass
    return comm, cmdline


def scan_alpha_fdinfo(pci_slot: str, proc_root: str = "/proc") -> list[dict[str, Any]]:
    """Scan Linux /proc/<pid>/fdinfo/* for amdgpu VRAM usage matching pci_slot."""
    # Track max VRAM per (pid, client_id) so duplicated fds to the same DRM client aren't double-counted.
    per_client: dict[tuple[str, str], float] = {}
    size_re = re.compile(r"^drm-memory-vram:\s+(\d+)\s*([KMG]iB|B)?", re.IGNORECASE)
    unit_mult = {"b": 1.0 / (1024 * 1024), "kib": 1.0 / 1024.0, "mib": 1.0, "gib": 1024.0}

    pattern = os.path.join(proc_root, "[0-9]*", "fdinfo", "*")
    for path in glob.glob(pattern):
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue

        if "drm-memory-vram:" not in text:
            continue

        pdev = ""
        client_id = "default"
        vram_mb = 0.0
        for line in text.splitlines():
            if line.startswith("drm-pdev:"):
                pdev = line.split(":", 1)[1].strip()
            elif line.startswith("drm-client-id:"):
                client_id = line.split(":", 1)[1].strip()
            else:
                m = size_re.match(line.strip())
                if m:
                    val = int(m.group(1))
                    unit = (m.group(2) or "KiB").lower()
                    vram_mb = max(vram_mb, val * unit_mult.get(unit, 1.0 / 1024.0))

        if pci_slot and pdev and pdev != pci_slot:
            continue
        if vram_mb < 1.0:
            continue

        parts = os.path.normpath(path).split(os.sep)
        # .../proc/<pid>/fdinfo/<fd>
        pid = parts[-3] if len(parts) >= 3 else "?"
        key = (pid, client_id)
        per_client[key] = max(per_client.get(key, 0.0), vram_mb)

    by_pid: dict[str, float] = {}
    for (pid, _client), mb in per_client.items():
        by_pid[pid] = by_pid.get(pid, 0.0) + mb

    procs: list[dict[str, Any]] = []
    for pid, mb in sorted(by_pid.items(), key=lambda kv: -kv[1]):
        comm, cmdline = _read_proc_info(proc_root, pid)
        category, essential = classify_process(comm, cmdline)
        procs.append(
            {
                "pid": int(pid) if pid.isdigit() else -1,
                "name": comm,
                "cmdline": cmdline[:160],
                "vram_mb": round(mb, 1),
                "category": category,
                "essential": essential,
            }
        )
    return procs


def parse_nvidia_smi_csv(csv_text: str) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits`."""
    procs: list[dict[str, Any]] = []
    for raw_line in csv_text.splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("pid,") or "no running processes" in line.lower():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        pid_str, proc_name, mem_str = parts[0], parts[1], parts[2]
        if mem_str.lower() in ("[n/a]", "n/a", "[not supported]", ""):
            mem_mb = 0.0
        else:
            try:
                mem_mb = float(mem_str.split()[0])
            except ValueError:
                mem_mb = 0.0
        category, essential = classify_process(proc_name, proc_name)
        procs.append(
            {
                "pid": int(pid_str) if pid_str.isdigit() else -1,
                "name": os.path.basename(proc_name),
                "cmdline": proc_name[:160],
                "vram_mb": round(mem_mb, 1),
                "category": category,
                "essential": essential,
            }
        )
    procs.sort(key=lambda p: -p["vram_mb"])
    return procs


def evaluate_gate(host: str, procs: list[dict[str, Any]], threshold_mb: float) -> dict[str, Any]:
    """Evaluate clean-environment VRAM gate and compile warnings."""
    non_essential = [p for p in procs if not p["essential"]]
    total_non_essential_mb = round(sum(p["vram_mb"] for p in non_essential), 1)
    total_all_mb = round(sum(p["vram_mb"] for p in procs), 1)

    warnings: list[str] = []
    quiesceable = False
    for p in non_essential:
        cat = p["category"]
        if cat == "browser":
            warnings.append(f"[{host}] WARNING: browser '{p['name']}' (pid {p['pid']}) is holding {p['vram_mb']:.1f} MiB VRAM")
        elif cat == "game":
            warnings.append(f"[{host}] WARNING: game/launcher '{p['name']}' (pid {p['pid']}) is holding {p['vram_mb']:.1f} MiB VRAM")
        elif cat == "service":
            quiesceable = True
            warnings.append(f"[{host}] WARNING: background service '{p['name']}' (pid {p['pid']}) is holding {p['vram_mb']:.1f} MiB VRAM")

    passed = total_non_essential_mb <= threshold_mb
    if not passed and quiesceable:
        warnings.append(f"[{host}] HINT: re-run with --quiesce to pause known background services safely.")

    return {
        "host": host,
        "threshold_mb": threshold_mb,
        "total_vram_mb": total_all_mb,
        "non_essential_vram_mb": total_non_essential_mb,
        "passed": passed,
        "quiesceable_detected": quiesceable,
        "warnings": warnings,
        "processes": procs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Strict clean-environment VRAM gate.")
    parser.add_argument("--host", required=True, choices=("alpha", "bravo"))
    parser.add_argument("--pci-slot", default="", help="Alpha discrete GPU PCI slot, e.g. 0000:03:00.0")
    parser.add_argument("--proc-root", default="/proc", help="Override /proc path (for testing)")
    parser.add_argument("--input-file", default="", help="Bravo nvidia-smi CSV file ('-' for stdin)")
    parser.add_argument("--threshold-mb", type=float, default=500.0)
    parser.add_argument("--json", action="store_true", help="Emit JSON result")
    args = parser.parse_args(argv)

    if args.host == "alpha":
        procs = scan_alpha_fdinfo(args.pci_slot, proc_root=args.proc_root)
    else:
        if args.input_file == "-":
            csv_text = sys.stdin.read()
        elif args.input_file:
            with open(args.input_file, encoding="utf-8", errors="replace") as f:
                csv_text = f.read()
        else:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                print(f"[bravo] ERROR: nvidia-smi failed: {res.stderr.strip()}", file=sys.stderr)
                return 1
            csv_text = res.stdout
        procs = parse_nvidia_smi_csv(csv_text)

    result = evaluate_gate(args.host, procs, args.threshold_mb)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        status_str = "PASS" if result["passed"] else "ABORT"
        print(
            f"[{args.host}] VRAM gate {status_str}: non-essential={result['non_essential_vram_mb']:.1f} MiB "
            f"(threshold={args.threshold_mb:.1f} MiB, total_tracked={result['total_vram_mb']:.1f} MiB)"
        )
        if procs:
            print(f"  {'PID':>7}  {'VRAM MiB':>9}  {'CLASS':<18}  PROCESS")
            for p in procs:
                marker = " " if p["essential"] else "!"
                print(f"{marker} {p['pid']:>6}  {p['vram_mb']:>9.1f}  {p['category']:<18}  {p['name']}")
        for w in result["warnings"]:
            print(w, file=sys.stderr)

    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
