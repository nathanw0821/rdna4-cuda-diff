# RDNA 4 vs CUDA Daily Diff Harness (`rdna4-cuda-diff`)

> **Live Dashboard & Trend Charts:** [nathanw0821.github.io/rdna4-cuda-diff](https://nathanw0821.github.io/rdna4-cuda-diff/) · Raw JSONL ledger: [`results/history.jsonl`](results/history.jsonl)

Automated, CLI-only daily differential benchmark tracking **`ggml-org/llama.cpp`** across AMD RDNA 4 (ROCm/HIP and Vulkan/RADV) and an NVIDIA Ampere CUDA golden baseline. Built for clean commit-over-commit regression detection and actionable upstream bug reports.

## Latest Summary

<!-- BENCHMARK_TABLE_START -->
**Latest run:** `0e0a8c2e4` · Status: **GREEN** · UTC: `2026-12-24T10:50:41Z` · `amdgpu` level: `manual` (`pinned=True`)

| Model | Lane | Status | PP tok/s | TG tok/s | TTFT (ms) | Peak VRAM (MiB) | PPL Δ vs CUDA |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dense-7b-q4` | `bravo-cuda` | `pass` | 4724.3 ±26.8 | 114.5 ±0.6 | 28.1 | 5706 | baseline |
| `dense-7b-q4` | `alpha-vulkan` | `pass` | 3959.4 ±11.1 | 114.8 ±0.2 | 87.3 | 5678 | 0.0759 |
| `dense-7b-q4` | `alpha-rocm` | `pass` | 3733.6 ±66.7 | 107.1 ±0.0 | 42.1 | 5982 | 0.0209 |
| `dense-7b-q8` | `bravo-cuda` | `pass` | 5092.3 ±44.7 | 87.4 ±0.4 | 24.8 | 8702 | baseline |
| `dense-7b-q8` | `alpha-vulkan` | `pass` | 4130.1 ±17.1 | 76.7 ±0.1 | 65.3 | 8673 | 0.0142 |
| `dense-7b-q8` | `alpha-rocm` | `pass` | 4931.8 ±134.8 | 68.8 ±0.0 | 32.3 | 8977 | 0.0226 |
| `moe-7b-q4` | `bravo-cuda` | `pass` | 15549.4 ±313.3 | 582.6 ±6.1 | 64.6 | 5598 | baseline |
| `moe-7b-q4` | `alpha-vulkan` | `pass` | 12374.0 ±265.6 | 543.6 ±0.3 | 68.2 | 5547 | 0.0780 |
| `moe-7b-q4` | `alpha-rocm` | `pass` | 11750.1 ±660.5 | 279.9 ±0.3 | 52.9 | 5874 | 0.0780 |
<!-- BENCHMARK_TABLE_END -->

## Hardware Matrix

| Host | OS | CPU / RAM | GPU | Backend Lanes |
| --- | --- | --- | --- | --- |
| **Alpha** | CachyOS (Linux) | Ryzen 9 9950X3D · 64 GB DDR5 | RX 9070 XT 16 GB (`gfx1201`) | `alpha-rocm` (HIP), `alpha-vulkan` (RADV) |
| **Bravo** | CachyOS (Linux) | i7-8700K · 32 GB DDR4 | RTX 3080 12 GB (`sm_86`, 240 W cap) | `bravo-cuda` (golden baseline, direct 5GbE SSH) |

## Pinned Models (`config/models.json`)

Fixed permanently across runs to isolate dense bandwidth, quant/dequant kernels, and sparse MoE dispatch without toy workloads:

| Model ID | File | Quant | SHA-256 | Role |
| --- | --- | --- | --- | --- |
| `dense-7b-q4` | `Qwen2.5-7B-Instruct-Q4_K_M.gguf` | `Q4_K_M` | `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423` | Dense 7B baseline |
| `dense-7b-q8` | `Qwen2.5-7B-Instruct-Q8_0.gguf` | `Q8_0` | `9c6a6e61664446321d9c0dd7ee28a0d03914277609e21bc0e1fce4abe780ce1b` | Quant/dequant isolation (~9 GB VRAM) |
| `moe-7b-q4` | `OLMoE-1B-7B-0924-Instruct-Q4_K_M.gguf` | `Q4_K_M` | `3bd9ec48045f526508956ef663c5c11dbb3ef791a06f4e10a6be88379c40e1fe` | Sparse MoE routing/gather |

## Methodology

- **Exact-Commit Builds**: Every run builds the exact same `ggml-org/llama.cpp` SHA out-of-tree across `bravo-cuda`, `alpha-vulkan`, and `alpha-rocm` (with parallel Alpha/Bravo compilation and auto-detected `ccache`).
- **Discrete GPU Pinning**: Dynamically selects Alpha's discrete RX 9070 XT over the CPU iGPU and pins `GGML_VK_VISIBLE_DEVICES=0` / `HIP_VISIBLE_DEVICES=0` / `ROCR_VISIBLE_DEVICES=0`.
- **Clean-VRAM Gate & Safe `--quiesce`**: Aborts if non-essential GPU processes exceed `500 MiB`. With `--quiesce`, pauses only active configured background GPU services and restores them via `EXIT/INT/TERM` traps without touching browsers, desktop sessions, games, or SSH.
- **Sustained-Flat Clocks & 10s Warmup**:
  - Alpha: `power_dpm_force_performance_level=manual`, `pp_power_profile_mode=5` (`COMPUTE`), `pp_dpm_sclk` ceiling step `2` (`2400 MHz`), `pp_dpm_mclk` step `5` (`1258 MHz`), restored on exit.
  - Bravo: 3-rep variance probe; locks `nvidia-smi -lgc 1755,1755` when variance exceeds `1.5%` (power-capped at `240 W`), reset with `nvidia-smi -rgc` on exit.
  - Runs a 10-second warmup at benchmark shapes (`p512 / n128`) before timing each lane/model.
- **Throughput & Numerical Drift**: Records `llama-bench` (`-p 512 -n 128 -ngl 99 -fa 1 -r 5 -o json`), greedy generation (`temp=0`, `seed=42`, `top_k=1`, `top_p=1.0`, `repeat_penalty=1.0`) with an unmeasured 1-token (`-n 1`) warm-up pass before the timed `-n 128` run (warming shader pipelines and page cache before recording TTFT and first token divergence vs CUDA), and 4-chunk perplexity (`config/ppl_corpus.txt`, `-c 512 --chunks 4`) for continuous ΔPPL drift.
- **Full Per-Row Provenance**: Every row in `results/history.jsonl` captures UTC timestamp, `llama.cpp` SHA, kernels, `linux-firmware`, ROCm/Mesa/CUDA/driver versions, clock/power state, peak VRAM, and thermal-throttle status.
- **Regression Alerting**: Compares each run against the last clean green run. Triggers **RED** (and generates `reports/issue_<short_sha>.md` with suspect commits touching `ggml-hip`, `ggml-vulkan`, and core `ggml`) only on crashes, build failures, or `>10%` drops in steady-state throughput (`pp512` / `tg128`). TTFT spikes (`>25%` and `>30 ms`) and relative ΔPPL drift (`>0.5%` vs CUDA) are logged as non-red warnings.

## Usage & Hosting

```bash
./scripts/check_prereqs.sh          # Check Alpha/Bravo toolchains (cmake, ninja, ROCm, CUDA, optional ccache)
cp config/harness.env.example config/harness.env   # Optional local overrides
./scripts/fetch_models.sh           # Download pinned GGUFs, hash SHA-256, rsync to Bravo
./run_diff.sh --dry-run             # Read-only pre-flight check (no builds or mutations)
./run_diff.sh --quiesce --publish   # Full run; --publish commits/pushes clean results only (blocks dirty/unpinned runs)
```

Common flags: `--sha REF`, `--models LIST`, `--lanes LIST`, `--skip-build`, `--no-pin`, `--lock-bravo-clocks`, `--allow-dirty`, `--dry-run`.

- **Static Hosting**: Deploy `docs/` directly via GitHub Pages (`main` / `/docs`) or Cloudflare Pages (build command empty, output dir `docs`). Zero backend DB, zero external CDN requests.
- **Optional Daily Timer**: Disabled systemd user unit templates live under `systemd/`.

## Tests

```bash
bash -n run_diff.sh lib/*.sh scripts/*.sh
python3 -m py_compile scripts/*.py tests/*.py
python3 -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
