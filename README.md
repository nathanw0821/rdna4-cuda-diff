# RDNA 4 vs CUDA Daily Diff Harness (`rdna4-cuda-diff`)

[![RDNA 4 vs CUDA status](https://nathanw0821.github.io/rdna4-cuda-diff/badge.svg)](https://nathanw0821.github.io/rdna4-cuda-diff/)

> **Live Dashboard & Trend Charts:** [nathanw0821.github.io/rdna4-cuda-diff](https://nathanw0821.github.io/rdna4-cuda-diff/) · Atom feed: [`feed.xml`](https://nathanw0821.github.io/rdna4-cuda-diff/feed.xml) · Raw JSONL ledger: [`results/history.jsonl`](results/history.jsonl)

Automated, CLI-only daily differential benchmark tracking **`ggml-org/llama.cpp`** across AMD RDNA 4 (ROCm/HIP and Vulkan/RADV) and an NVIDIA Ampere CUDA golden baseline. Built for clean commit-over-commit regression detection and actionable upstream bug reports.

## Latest Summary

<!-- BENCHMARK_TABLE_START -->
**Latest run:** `f72d445ad` · Status: **GREEN** · UTC: `2026-12-30T11:36:37Z` · `amdgpu` level: `manual` (`pinned=True`) · `pp2048/tg128` · `wikitext-2`

| Model | Lane | Status | PP tok/s | TG tok/s | TTFT (ms) | Peak VRAM (MiB) | Mean KLD (Top-1) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dense-7b-q4` | `bravo-cuda` | `pass` | 4560.9 ±35.3 | 113.3 ±0.6 | 28.4 | 5708 | baseline |
| `dense-7b-q4` | `alpha-vulkan` | `pass` | 3967.3 ±5.1 | 115.8 ±0.8 | 60.3 | 5874 | 0.0012 (98.7%) |
| `dense-7b-q4` | `alpha-rocm` | `pass` | 3591.9 ±189.0 | 107.0 ±0.1 | 42.5 | 6179 | 0.0010 (98.6%) |
| `dense-7b-q8` | `bravo-cuda` | `pass` | 4813.6 ±149.4 | 85.9 ±0.4 | 25.2 | 8704 | baseline |
| `dense-7b-q8` | `alpha-vulkan` | `pass` | 4118.6 ±21.9 | 76.5 ±0.1 | 45.3 | 8869 | 0.0011 (98.2%) |
| `dense-7b-q8` | `alpha-rocm` | `pass` | 4835.6 ±32.5 | 68.5 ±0.1 | 84.0 | 9199 | 0.0012 (98.4%) |
| `moe-7b-q4` | `bravo-cuda` | `pass` | 14711.6 ±128.2 | 591.5 ±3.7 | 82.9 | 5350 | baseline |
| `moe-7b-q4` | `alpha-vulkan` | `pass` | 12226.3 ±35.5 | 544.4 ±0.3 | 68.1 | 5743 | 0.0030 (97.6%) |
| `moe-7b-q4` | `alpha-rocm` | `pass` | 10672.0 ±171.2 | 280.2 ±0.1 | 48.9 | 6071 | 0.0030 (97.6%) |
| `moe-7b-q8` | `bravo-cuda` | `pass` | 14768.5 ±188.2 | 429.8 ±3.7 | 86.0 | 8552 | baseline |
| `moe-7b-q8` | `alpha-vulkan` | `pass` | 14428.0 ±66.2 | 383.3 ±0.4 | 56.3 | 8694 | 0.0032 (96.9%) |
| `moe-7b-q8` | `alpha-rocm` | `pass` | 11855.1 ±552.7 | 260.8 ±0.4 | 40.2 | 9058 | 0.0031 (97.8%) |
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
| `moe-7b-q8` | `OLMoE-1B-7B-0924-Instruct-Q8_0.gguf` | `Q8_0` | `01b8d6d368bec0bb863bc33d0dc02a7dac5c52138e8ec7f3ce900caa17d30f3b` | Sparse MoE Q8_0 quant/dispatch isolation (~8.6 GB VRAM) |

## Methodology

- **Exact-Commit Builds**: Every run builds the exact same `ggml-org/llama.cpp` SHA out-of-tree across `bravo-cuda`, `alpha-vulkan`, and `alpha-rocm` (with parallel Alpha/Bravo compilation and auto-detected `ccache`).
- **Build Flags**: Release (`-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON`, building targets `llama-bench`, `llama-cli`, `llama-perplexity`, and `test-backend-ops`) with upstream defaults (no `-DGGML_HIP_ROCWMMA_FATTN` or extra HIP graph flags):
  - `alpha-rocm`: `-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201`
  - `alpha-vulkan`: `-DGGML_VULKAN=ON`
  - `bravo-cuda`: `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`
- **Dynamic Discrete GPU Pinning**: Resolves Alpha's discrete RX 9070 XT over the CPU iGPU via `vulkaninfo --summary` and `rocminfo` (overridable via `GGML_VK_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES`) and records the resolved device indices in per-row metadata.
- **Clean-VRAM Gate & Safe `--quiesce`**: Aborts if non-essential GPU processes exceed `500 MiB`. With `--quiesce`, pauses only active configured background GPU services and restores them via `EXIT/INT/TERM` traps without touching browsers, desktop sessions, games, or SSH.
- **Sustained-Flat Clocks & 10s Warmup**:
  - Alpha: `power_dpm_force_performance_level=manual`, `pp_power_profile_mode=5` (`COMPUTE`), `pp_dpm_sclk` ceiling step `2` (`2400 MHz`), `pp_dpm_mclk` step `5` (`1258 MHz`), restored on exit. Reports the pinned step clock if RDNA 4 drops to idle sleep (`<500 MHz`) before load.
  - Bravo: 3-rep variance probe; locks `nvidia-smi -lgc 1755,1755` when variance exceeds `1.5%` (power-capped at `240 W`), reset with `nvidia-smi -rgc` on exit. Samples `sw_power_cap` per lane alongside thermal throttle flags.
  - Runs a 10-second warmup at benchmark shapes (`p2048 / n128`) before timing each lane/model.
- **Backend Op Correctness (`test-backend-ops`)**: Runs `test-backend-ops test -o 'MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT,ROPE,RMS_NORM,GET_ROWS,SOFT_MAX' -j 4 --output csv` per lane (skip with `--skip-backend-ops`), turning the run **RED** (`op_fail`) and emitting exact failing op repros on binary/CSV errors or any *new* op failure vs. the previous baseline (unchanged pre-existing op failures stay warnings).
- **Throughput & Numerical Drift (KL-Divergence on WikiText-2)**: Records `llama-bench` (`-p 2048 -n 128 -ngl 99 -fa 1 -r 5 -o json`; larger prompt size cuts ROCm MoE PP launch jitter), greedy generation (`temp=0`, `seed=42`, `top_k=1`, `top_p=1.0`, `repeat_penalty=1.0`) on the single fixed probe prompt with an unmeasured `-n 1` warm-up pass before timed TTFT (word-level divergence labeled `div@word`), and `llama-perplexity --kl-divergence` against Bravo CUDA's saved logits over 8 chunks of official `ggml-org` WikiText-2 (`wiki.test.raw`, fallback `config/ppl_corpus.txt`).
- **Full Per-Row Provenance**: Every row in `results/history.jsonl` captures UTC timestamp, `llama.cpp` SHA, kernels, `linux-firmware`, ROCm/Mesa/CUDA/driver versions, resolved GPU device indices, clock/power state, peak VRAM, thermal-throttle/power-cap status, and benchmark shape metadata (`benchmark_config`).
- **Regression Alerting**: Compares each run against the last clean green run (automatically skipping `pp_tok_s` delta when `bench_pp` changes). Triggers **RED** (and generates `reports/issue_<short_sha>.md` with suspect commits touching `ggml-cuda/hip`, `ggml-vulkan`, core `ggml`, `ggml-cpu/quants.c`, `src/models`, `src/llama-graph.cpp`, and `tools/llama-bench`, plus exact CMake flags, HF model URLs, `test-backend-ops` repros, and `<details>` stderr/build logs) on op failures, crashes, build failures, or `>10%` drops in steady-state throughput. Steady-state throughput jumps (`>+10%`) stay **GREEN** and are highlighted on the dashboard (`perf_improvement`). TTFT spikes (`>25%` and `>30 ms`), mean KLD (`>0.01`), and relative ΔPPL drift (`>0.5%` vs CUDA) are logged as non-red warnings.

## Harness Changelog

- **2026-12-25 (`5090ef288` baseline refresh):** Bumped default `BENCH_PP` from `512` to `2048` (with automatic `pp_tok_s` baseline-skip guard across shape changes), added official `ggml-org` WikiText-2 + `llama-perplexity --kl-divergence` against Bravo CUDA logits, enabled `test-backend-ops` (`-DLLAMA_BUILD_TESTS=ON`, core op filter, `--skip-backend-ops` opt-out; 7-column quoted CSV parsed cleanly with differential `op_fail` detection), added dynamic `vulkaninfo`/`rocminfo` discrete GPU index resolution, fixed pinned pre-load `sclk_active_mhz` readout, added Bravo `sw_power_cap` sampling, trimmed unused prompts from `config/prompts.json`, relabeled word-level diffs as `div@word`, and enriched `reports/issue_<sha>.md` with CMake flags, HF URLs, failing op cases, and `<details>` stderr/build logs. Baseline `backend-ops`: `bravo-cuda` `11806/11806` PASS, `alpha-vulkan` `13276/13276` PASS, `alpha-rocm` `11529/11530` (1 known `MUL_MAT(n=2105344)` precision failure tracked as warning; known upstream rocBLAS bug `ROCm/rocm-libraries#14983` / `ggml-org/llama.cpp#31111`).
- **2026-12-25 (`5090ef288`):** Added `moe-7b-q8` (`OLMoE-1B-7B Q8_0`) to complete the 2×2 `{dense, moe} × {Q4_K_M, Q8_0}` matrix and separate `Q4_K` MoE dequant from ROCm's ~260–280 tok/s MoE dispatch ceiling (hence `moe-7b-q8` trends start at run #4). Also added `ggml/src/ggml-cuda` to suspect-commit filtering, Alpha `hwmon` thermal-throttle sampling, green `>+10%` `perf_improvement` callouts, explicit CMake build-flag provenance, and SVG hover tooltips.
- **2026-12-24 (`0e0a8c2e4`):** Added an unmeasured `-n 1` completion warmup before timed TTFT (eliminating cold shader/page-cache spikes) and made `ttft_ms` alerting warning-only.
- **2026-12-22 (`471dec17a`):** Initial 3-model baseline (`dense-7b-q4`, `dense-7b-q8`, `moe-7b-q4`) across `bravo-cuda`, `alpha-vulkan`, and `alpha-rocm`.

## Usage & Hosting

```bash
./scripts/check_prereqs.sh          # Check Alpha/Bravo toolchains (cmake, ninja, ROCm, CUDA, optional ccache)
cp config/harness.env.example config/harness.env   # Optional local overrides
./scripts/fetch_models.sh           # Download pinned GGUFs, hash SHA-256, rsync to Bravo
./run_diff.sh --dry-run             # Read-only pre-flight check (no builds or mutations)
./run_diff.sh --quiesce --publish   # Full run; --publish commits/pushes clean results only (blocks dirty/unpinned runs)
```

Common flags: `--sha REF`, `--models LIST`, `--lanes LIST`, `--skip-build`, `--skip-backend-ops`, `--no-pin`, `--lock-bravo-clocks`, `--allow-dirty`, `--dry-run`.

- **Static Hosting**: Deploy `docs/` directly via GitHub Pages (`main` / `/docs`) or Cloudflare Pages (build command empty, output dir `docs`). Zero backend DB, zero external CDN requests.
- **Optional Daily Timer**: Disabled systemd user unit templates live under `systemd/`.

## Tests

```bash
bash -n run_diff.sh lib/*.sh scripts/*.sh
python3 -m py_compile scripts/*.py tests/*.py
python3 -m unittest discover -s tests -v
```

## Feedback & Test Requests

- **PR / Commit Runs & Methodology Feedback:** Open a [GitHub Issue](https://github.com/nathanw0821/rdna4-cuda-diff/issues) to request a benchmark run against a specific `llama.cpp` PR or SHA, report a harness bug, or suggest flag/methodology changes.
- **General Discussion:** Use [GitHub Discussions](https://github.com/nathanw0821/rdna4-cuda-diff/discussions) for Q&A, RDNA 4 (`gfx1201`) tuning ideas, or broader benchmark feedback.

## License

MIT — see [LICENSE](LICENSE).
