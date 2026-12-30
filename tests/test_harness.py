#!/usr/bin/env python3
"""Comprehensive stdlib unit tests for the RDNA 4 vs CUDA daily diff harness."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import analyze_regression  # noqa: E402
import generate_report  # noqa: E402
import parse_metrics  # noqa: E402
import validate_schema  # noqa: E402
import vram_gate  # noqa: E402


def make_sample_row(
    sha: str = "a" * 40,
    short_sha: str = "aaaaaaaaa",
    status: str = "green",
    dirty: bool = False,
    pp_rocm: float = 1200.0,
    tg_rocm: float = 85.0,
    ttft_rocm: float = 120.0,
    rocm_status: str = "pass",
    ppl_delta: float = 0.01,
) -> dict:
    return {
        "schema_version": "1.0",
        "run_id": f"20261222T120000Z-{short_sha}",
        "timestamp_utc": "2026-12-22T12:00:00Z",
        "llama_cpp_sha": sha,
        "llama_cpp_short_sha": short_sha,
        "status": status,
        "dirty": dirty,
        "dirty_reasons": ["alpha_unpinned_clocks"] if dirty else [],
        "warnings": [],
        "environment": {
            "alpha": {
                "kernel": "7.3.10-1-cachyos",
                "linux_firmware": "1:20261124-1",
                "rocm_version": "10.2-3",
                "mesa_version": "3:26.3.2-3",
                "gpu_name": "AMD Radeon RX 9070 XT (RADV GFX1201)",
                "amdgpu_dpm": {
                    "card": "card1",
                    "pci_slot": "0000:03:00.0",
                    "performance_level": "auto" if dirty else "manual",
                    "sclk_active_mhz": 2400.0,
                    "sclk_ceiling_mhz": 2400.0,
                    "mclk_active_mhz": 1258.0,
                    "pinned": not dirty,
                },
            },
            "bravo": {
                "kernel": "7.3.9-1-cachyos",
                "linux_firmware": "1:20261124-1",
                "cuda_version": "13.5.1-1",
                "nvidia_driver": "620.85.02",
                "gpu_name": "NVIDIA GeForce RTX 3080",
                "clocks": {
                    "variance_pct": 0.6,
                    "locked": False,
                    "lock_mhz": None,
                    "power_limit_w": 240.0,
                },
            },
        },
        "models": {
            "dense-7b-q4": {
                "filename": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
                "sha256": "deadbeef" * 8,
                "role": "dense_q4",
                "quant": "Q4_K_M",
            }
        },
        "lanes": [
            {
                "lane": "bravo-cuda",
                "model_id": "dense-7b-q4",
                "status": "pass",
                "exit_code": 0,
                "stderr_tail": "",
                "pp_tok_s": 1400.0,
                "pp_stddev": 4.2,
                "tg_tok_s": 90.0,
                "tg_stddev": 0.4,
                "ttft_ms": 100.0,
                "peak_vram_mb": 5900.0,
                "thermal_throttled": False,
                "drift_vs_cuda": {
                    "token_mismatch_count": 0,
                    "total_tokens_compared": 128,
                    "exact_match": True,
                    "ppl_value": 5.42,
                    "ppl_delta": 0.0,
                },
            },
            {
                "lane": "alpha-vulkan",
                "model_id": "dense-7b-q4",
                "status": "pass",
                "exit_code": 0,
                "stderr_tail": "",
                "pp_tok_s": 1100.0,
                "pp_stddev": 5.0,
                "tg_tok_s": 80.0,
                "tg_stddev": 0.5,
                "ttft_ms": 125.0,
                "peak_vram_mb": 6100.0,
                "thermal_throttled": False,
                "drift_vs_cuda": {
                    "token_mismatch_count": 0,
                    "total_tokens_compared": 128,
                    "exact_match": True,
                    "ppl_value": 5.421,
                    "ppl_delta": 0.001,
                },
            },
            {
                "lane": "alpha-rocm",
                "model_id": "dense-7b-q4",
                "status": rocm_status,
                "exit_code": 0 if rocm_status == "pass" else 139,
                "stderr_tail": "" if rocm_status == "pass" else "HIP error: illegal memory access",
                "pp_tok_s": pp_rocm if rocm_status == "pass" else None,
                "pp_stddev": 3.5 if rocm_status == "pass" else None,
                "tg_tok_s": tg_rocm if rocm_status == "pass" else None,
                "tg_stddev": 0.3 if rocm_status == "pass" else None,
                "ttft_ms": ttft_rocm if rocm_status == "pass" else None,
                "peak_vram_mb": 6050.0,
                "thermal_throttled": False,
                "drift_vs_cuda": {
                    "token_mismatch_count": 1 if ppl_delta > 0.02 else 0,
                    "total_tokens_compared": 128,
                    "exact_match": ppl_delta <= 0.02,
                    "ppl_value": 5.42 + ppl_delta if rocm_status == "pass" else None,
                    "ppl_delta": ppl_delta if rocm_status == "pass" else None,
                },
            },
        ],
        "regressions": [],
        "suspect_commits": [],
        "issue_template_path": None,
    }


class TestValidateSchema(unittest.TestCase):
    def test_valid_green_and_dirty_rows(self) -> None:
        self.assertEqual(validate_schema.validate_row(make_sample_row()), [])
        self.assertEqual(validate_schema.validate_row(make_sample_row(status="dirty", dirty=True)), [])

    def test_missing_required_and_bad_enum(self) -> None:
        bad = make_sample_row()
        del bad["llama_cpp_sha"]
        bad["status"] = "purple"
        errs = validate_schema.validate_row(bad)
        self.assertTrue(any("llama_cpp_sha" in e for e in errs))
        self.assertTrue(any("purple" in e for e in errs))


class TestVramGate(unittest.TestCase):
    def test_bravo_csv_abort_and_warnings(self) -> None:
        csv_text = "\n".join(
            [
                "1479, /home/nathanw/Tools/llama.cpp-rpc/ggml-rpc-server, 222",
                "2245, /usr/bin/kwin_wayland, 26",
                "4045, mpvpaper, 701",
                "9999, /usr/bin/firefox, 120",
            ]
        )
        procs = vram_gate.parse_nvidia_smi_csv(csv_text)
        res = vram_gate.evaluate_gate("bravo", procs, 500.0)
        self.assertFalse(res["passed"])
        self.assertTrue(res["quiesceable_detected"])
        self.assertAlmostEqual(res["non_essential_vram_mb"], 1043.0)
        joined = "\n".join(res["warnings"])
        self.assertIn("browser 'firefox'", joined)
        self.assertIn("--quiesce", joined)

    def test_alpha_fdinfo_mock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc_root = Path(tmp) / "proc"
            # Essential desktop compositor (ignored for abort threshold)
            p1 = proc_root / "100"
            (p1 / "fdinfo").mkdir(parents=True)
            (p1 / "comm").write_text("kwin_wayland\n", encoding="utf-8")
            (p1 / "cmdline").write_text("/usr/bin/kwin_wayland", encoding="utf-8")
            (p1 / "fdinfo" / "3").write_text(
                "drm-pdev: 0000:03:00.0\ndrm-client-id: 1\ndrm-memory-vram: 400 MiB\n",
                encoding="utf-8",
            )
            # Duplicate fd for same game client (should NOT double-count)
            p2 = proc_root / "200"
            (p2 / "fdinfo").mkdir(parents=True)
            (p2 / "comm").write_text("steam\n", encoding="utf-8")
            (p2 / "cmdline").write_text("/usr/bin/steam", encoding="utf-8")
            for fd in ("4", "5"):
                (p2 / "fdinfo" / fd).write_text(
                    "drm-pdev: 0000:03:00.0\ndrm-client-id: 7\ndrm-memory-vram: 600 MiB\n",
                    encoding="utf-8",
                )
            # iGPU process (wrong pci_slot -> excluded)
            p3 = proc_root / "300"
            (p3 / "fdinfo").mkdir(parents=True)
            (p3 / "comm").write_text("firefox\n", encoding="utf-8")
            (p3 / "fdinfo" / "6").write_text(
                "drm-pdev: 0000:12:00.0\ndrm-client-id: 9\ndrm-memory-vram: 900 MiB\n",
                encoding="utf-8",
            )

            procs = vram_gate.scan_alpha_fdinfo("0000:03:00.0", proc_root=str(proc_root))
            res = vram_gate.evaluate_gate("alpha", procs, 500.0)
            self.assertFalse(res["passed"])
            self.assertAlmostEqual(res["non_essential_vram_mb"], 600.0)
            self.assertTrue(any("game/launcher 'steam'" in w for w in res["warnings"]))


class TestParseMetrics(unittest.TestCase):
    def test_parse_bench_completion_ppl_drift(self) -> None:
        raw_bench = 'warning noise\n[{"n_prompt":512,"n_gen":0,"avg_ts":1234.56,"stddev_ts":12.3},{"n_prompt":0,"n_gen":128,"avg_ts":88.76,"stddev_ts":0.45}]'
        b = parse_metrics.parse_llama_bench_json(raw_bench)
        self.assertEqual(b["pp_tok_s"], 1234.56)
        self.assertEqual(b["tg_tok_s"], 88.76)

        c = parse_metrics.parse_completion_output(
            "llama_perf_context_print: prompt eval time =   118.42 ms /   32 tokens\nline2",
            "hello world",
        )
        self.assertEqual(c["ttft_ms"], 118.42)

        p = parse_metrics.parse_perplexity_output("Final estimate: PPL = 5.4321 +/- 0.1234")
        self.assertEqual(p["ppl_value"], 5.4321)

        # Real llama-perplexity stderr format with inline timestamp prefix.
        p_stderr = parse_metrics.parse_perplexity_output(
            "0.01.584.575 I perplexity: 0.35 seconds per pass - ETA 0.01.594.733 I Final estimate: PPL = 24.2837 +/- 3.00731"
        )
        self.assertEqual(p_stderr["ppl_value"], 24.2837)

        d = parse_metrics.compute_drift("a b c d", "a x c d", 5.40, 5.45)
        self.assertEqual(d["token_mismatch_count"], 1)
        self.assertEqual(d["total_tokens_compared"], 4)
        self.assertEqual(d["first_divergence_token"], 2)
        self.assertFalse(d["exact_match"])
        self.assertAlmostEqual(d["ppl_delta"], 0.05)

        d_exact = parse_metrics.compute_drift("same text", "same text", 5.40, 5.40)
        self.assertIsNone(d_exact["first_divergence_token"])
        self.assertTrue(d_exact["exact_match"])

    def test_parse_kld_perplexity_output(self) -> None:
        sample = """
====== Perplexity statistics ======
Mean PPL(Q)                   :   6.123456 ±   0.234567
Mean PPL(base)                :   6.110000 ±   0.230000

====== KL divergence statistics ======
Mean    KLD:   0.000412 ±   0.000018
Maximum KLD:   0.041250
99.0%   KLD:   0.003800

====== Token probability statistics ======
Same top p: 99.625 ± 0.120 %
"""
        parsed = parse_metrics.parse_perplexity_output(sample)
        self.assertEqual(parsed["ppl_value"], 6.1235)
        self.assertEqual(parsed["ppl_error"], 0.2346)
        self.assertEqual(parsed["mean_kld"], 0.000412)
        self.assertEqual(parsed["mean_kld_error"], 0.000018)
        self.assertEqual(parsed["max_kld"], 0.04125)
        self.assertEqual(parsed["p99_kld"], 0.0038)
        self.assertEqual(parsed["same_top_p_pct"], 99.625)

    def test_parse_backend_ops_csv(self) -> None:
        # Real 7-column quoted output emitted by llama.cpp's csv_printer (no `passed` column).
        hdr7 = '"backend_name","op_name","op_params","test_mode","supported","error_message","backend_reg_name"'
        pass_raw7 = "\n".join([
            "WARNING: radv is not a conformant Vulkan implementation, testing use only.",
            hdr7,
            '"Vulkan0","MUL_MAT","type_a=q4_0,ne=[64,64]","test","1","",""',
            '"Vulkan0","ROPE","n=64","test","0","not supported",""',
        ])
        res_ok7 = parse_metrics.parse_backend_ops_csv(pass_raw7, "MUL_MAT,ROPE", 0)
        self.assertEqual(res_ok7["status"], "pass")
        self.assertEqual(res_ok7["passed"], 1)
        self.assertEqual(res_ok7["total"], 1)
        self.assertEqual(res_ok7["failed_ops"], [])

        fail_raw7 = "\n".join([
            "ggml_cuda_init: found 1 ROCm devices",
            hdr7,
            '"ROCm0","RMS_NORM","type=f32","test","1","",""',
            '"ROCm0","MUL_MAT","type_a=f16,type_b=f32,m=16,n=2105344","test","1","test failed",""',
        ])
        res_fail7 = parse_metrics.parse_backend_ops_csv(fail_raw7, "RMS_NORM,MUL_MAT", 1)
        self.assertEqual(res_fail7["status"], "fail")
        self.assertEqual(res_fail7["passed"], 1)
        self.assertEqual(res_fail7["total"], 2)
        self.assertEqual(len(res_fail7["failed_ops"]), 1)
        self.assertIn("MUL_MAT", res_fail7["failed_ops"][0])
        self.assertIn("test failed", res_fail7["failed_ops"][0])

        # Also accept 16-column CSV with explicit `passed` column.
        hdr16 = "test_time,build_commit,backend_name,op_name,op_params,test_mode,supported,passed,error_message,time_us,flops,bandwidth_gb_s,memory_kb,n_runs,device_description,backend_reg_name"
        fail_raw16 = "\n".join([
            hdr16,
            '2026-12-25,5090ef288,ROCm0,MUL_MAT,"type_a=q4_0",test,1,1,,0,0,0,0,1,RX 9070 XT,ROCm',
            '2026-12-25,5090ef288,ROCm0,MUL_MAT_ID,"type_a=q4_K,ne=[128,128]",test,1,0,NMSE = 0.05,0,0,0,0,1,RX 9070 XT,ROCm',
        ])
        res_fail16 = parse_metrics.parse_backend_ops_csv(fail_raw16, "MUL_MAT,MUL_MAT_ID", 1)
        self.assertEqual(res_fail16["status"], "fail")
        self.assertEqual(res_fail16["passed"], 1)
        self.assertEqual(res_fail16["total"], 2)
        self.assertIn("MUL_MAT_ID", res_fail16["failed_ops"][0])
        self.assertIn("NMSE = 0.05", res_fail16["failed_ops"][0])

    def test_bravo_thermal_throttle_exact_match(self) -> None:
        # Mirrors the exact parsing logic in lib/bench.sh so "Not Active" never trips True.
        def parse_throttle(lines: list[str]) -> bool:
            throttled = False
            for line in lines:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3 and (
                    parts[1].strip().lower() == "active" or parts[2].strip().lower() == "active"
                ):
                    throttled = True
            return throttled

        self.assertFalse(parse_throttle(["5708, Not Active, Not Active"]))
        self.assertTrue(parse_throttle(["5708, Not Active, Active"]))
        self.assertTrue(parse_throttle(["5708, Active, Not Active"]))

    def test_alpha_vram_thermal_sample_parsing(self) -> None:
        # Mirrors the exact parsing logic in lib/bench.sh for Alpha <vram_mb>,<0|1> samples.
        def parse_alpha(lines: list[str]) -> tuple[float | None, bool]:
            peak = 0.0
            throttled = False
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(",")]
                try:
                    peak = max(peak, float(parts[0]))
                except ValueError:
                    pass
                if len(parts) >= 2 and parts[1].lower() in ("1", "true", "active"):
                    throttled = True
            return (peak if peak > 0 else None), throttled

        self.assertEqual(parse_alpha(["5581,0", "5883,0", "5700"]), (5883.0, False))
        self.assertEqual(parse_alpha(["5581,0", "5883,1"]), (5883.0, True))


class TestRegressionAndIssue(unittest.TestCase):
    def test_relative_ppl_drift_threshold(self) -> None:
        prev = make_sample_row(sha="1" * 40, short_sha="111111111")
        # 0.078 / 43.5 = 0.18% -> below 0.5% warn threshold (should NOT emit drift item).
        curr_ok = make_sample_row(sha="2" * 40, short_sha="222222222", ppl_delta=0.078)
        curr_ok["lanes"][0]["drift_vs_cuda"]["ppl_value"] = 43.5
        curr_ok["lanes"][2]["drift_vs_cuda"]["ppl_value"] = 43.578
        regs_ok = analyze_regression.detect_regressions(curr_ok, prev, ppl_drift_warn_pct=0.5)
        self.assertEqual([r for r in regs_ok if r["kind"] == "drift"], [])

        # 0.50 / 43.5 = 1.15% -> above 0.5% warn threshold (MUST emit drift item).
        curr_warn = make_sample_row(sha="3" * 40, short_sha="333333333", ppl_delta=0.50)
        curr_warn["lanes"][0]["drift_vs_cuda"]["ppl_value"] = 43.5
        curr_warn["lanes"][2]["drift_vs_cuda"]["ppl_value"] = 44.0
        regs_warn = analyze_regression.detect_regressions(curr_warn, prev, ppl_drift_warn_pct=0.5)
        drift_items = [r for r in regs_warn if r["kind"] == "drift"]
        self.assertEqual(len(drift_items), 1)
        self.assertGreater(drift_items[0]["delta_pct"], 1.0)

    def test_green_run_no_issue(self) -> None:
        prev = make_sample_row(sha="1" * 40, short_sha="111111111")
        curr = make_sample_row(sha="2" * 40, short_sha="222222222", pp_rocm=1180.0)
        with tempfile.TemporaryDirectory() as tmp:
            updated, alert = analyze_regression.analyze_row(curr, [prev], reports_dir=tmp)
            self.assertEqual(updated["status"], "green")
            self.assertEqual(alert, "")
            self.assertIsNone(updated["issue_template_path"])
            self.assertEqual(list(Path(tmp).glob("*.md")), [])

    def test_red_regression_filters_suspect_commits_and_closing_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_llama = Path(tmp) / "llama.cpp"
            (fake_llama / "ggml" / "src" / "ggml-hip").mkdir(parents=True)
            (fake_llama / "ggml" / "src" / "ggml-vulkan").mkdir(parents=True)
            (fake_llama / "docs").mkdir(parents=True)

            def g(*args: str) -> str:
                r = subprocess.run(["git", "-C", str(fake_llama), *args], check=True, capture_output=True, text=True)
                return r.stdout.strip()

            g("init", "-b", "main")
            g("config", "user.name", "t")
            g("config", "user.email", "t@example.com")
            (fake_llama / "docs" / "a.md").write_text("base", encoding="utf-8")
            g("add", ".")
            g("commit", "-m", "initial")
            green_sha = g("rev-parse", "HEAD")

            # Unrelated commit (must NOT appear in suspect list)
            (fake_llama / "docs" / "a.md").write_text("unrelated", encoding="utf-8")
            g("add", ".")
            g("commit", "-m", "docs: unrelated change")

            # Relevant commit touching ggml-cuda (MUST appear — HIP kernels live here)
            (fake_llama / "ggml" / "src" / "ggml-cuda").mkdir(parents=True)
            (fake_llama / "ggml" / "src" / "ggml-cuda" / "mmq.cu").write_text("// cuda/hip change", encoding="utf-8")
            g("add", ".")
            g("commit", "-m", "cuda/hip: tune gfx1201 mmq")

            # Relevant commit touching ggml-hip (MUST appear)
            (fake_llama / "ggml" / "src" / "ggml-hip" / "mmq.cu").write_text("// change", encoding="utf-8")
            g("add", ".")
            g("commit", "-m", "hip: change gfx1201 mmq tile")
            red_sha = g("rev-parse", "HEAD")

            prev = make_sample_row(sha=green_sha, short_sha=green_sha[:9], pp_rocm=1200.0)
            curr = make_sample_row(sha=red_sha, short_sha=red_sha[:9], pp_rocm=950.0)  # -20.8% regression

            reports_dir = Path(tmp) / "reports"
            updated, alert = analyze_regression.analyze_row(
                curr, [prev], llama_repo=fake_llama, reports_dir=reports_dir
            )
            self.assertEqual(updated["status"], "red")
            self.assertIn("FAIL_ALERT", alert)
            subjects = [c["subject"] for c in updated["suspect_commits"]]
            self.assertEqual(len(subjects), 2)
            self.assertTrue(any("cuda/hip: tune gfx1201 mmq" in s for s in subjects))
            self.assertTrue(any("hip: change gfx1201 mmq tile" in s for s in subjects))
            self.assertEqual(validate_schema.validate_row(updated), [])

            issue_md = Path(updated["issue_template_path"]).read_text(encoding="utf-8")
            self.assertIn(green_sha, issue_md)
            self.assertIn(red_sha, issue_md)
            self.assertIn(analyze_regression.CLOSING_LINE, issue_md)
            self.assertIn(f"#run-{red_sha[:9]}", issue_md)

    def test_ttft_jitter_ignored_and_large_spike_warns_without_red(self) -> None:
        # 1a) +44% but only +22 ms (below 30 ms absolute floor) -> ignored.
        prev_low = make_sample_row(sha="1" * 40, short_sha="111111111", ttft_rocm=50.0)
        curr_jitter = make_sample_row(sha="2" * 40, short_sha="222222222", ttft_rocm=72.0)
        with tempfile.TemporaryDirectory() as tmp:
            updated, alert = analyze_regression.analyze_row(curr_jitter, [prev_low], reports_dir=tmp)
            self.assertEqual(updated["status"], "green")
            self.assertEqual(updated["regressions"], [])
            self.assertEqual(updated["warnings"], [])
            self.assertEqual(alert, "")
            self.assertIsNone(updated["issue_template_path"])

        # 1b) +20.8% and +25 ms (below both thresholds) -> ignored.
        prev_mid = make_sample_row(sha="1" * 40, short_sha="111111111", ttft_rocm=120.0)
        curr_mid = make_sample_row(sha="3" * 40, short_sha="333333333", ttft_rocm=145.0)
        with tempfile.TemporaryDirectory() as tmp:
            updated, alert = analyze_regression.analyze_row(curr_mid, [prev_mid], reports_dir=tmp)
            self.assertEqual(updated["status"], "green")
            self.assertEqual(updated["regressions"], [])
            self.assertEqual(updated["warnings"], [])
            self.assertEqual(alert, "")
            self.assertIsNone(updated["issue_template_path"])

        # 2) +90% and +45 ms (exceeds both >25% and >30 ms) -> warning-only, status stays green.
        curr_spike = make_sample_row(sha="4" * 40, short_sha="444444444", ttft_rocm=95.0)
        with tempfile.TemporaryDirectory() as tmp:
            updated, alert = analyze_regression.analyze_row(curr_spike, [prev_low], reports_dir=tmp)
            self.assertEqual(updated["status"], "green")
            self.assertEqual(alert, "")
            self.assertIsNone(updated["issue_template_path"])
            ttft_items = [r for r in updated["regressions"] if r["kind"] == "ttft_warn"]
            self.assertEqual(len(ttft_items), 1)
            self.assertEqual([r for r in updated["regressions"] if r["kind"] == "perf_regression"], [])
            self.assertTrue(any("ttft_warn:" in w for w in updated["warnings"]))
            self.assertEqual(validate_schema.validate_row(updated), [])

    def test_perf_improvement_stays_green_and_collects_commits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_llama = Path(tmp) / "llama.cpp"
            (fake_llama / "ggml" / "src" / "ggml-cuda").mkdir(parents=True)

            def g(*args: str) -> str:
                r = subprocess.run(["git", "-C", str(fake_llama), *args], check=True, capture_output=True, text=True)
                return r.stdout.strip()

            g("init", "-b", "main")
            g("config", "user.name", "t")
            g("config", "user.email", "t@example.com")
            (fake_llama / "ggml" / "src" / "ggml-cuda" / "mmq.cu").write_text("// base", encoding="utf-8")
            g("add", ".")
            g("commit", "-m", "base")
            green_sha = g("rev-parse", "HEAD")

            (fake_llama / "ggml" / "src" / "ggml-cuda" / "mmq.cu").write_text("// fast moe", encoding="utf-8")
            g("add", ".")
            g("commit", "-m", "hip: speed up mul_mat_id on gfx1201")
            new_sha = g("rev-parse", "HEAD")

            prev = make_sample_row(sha=green_sha, short_sha=green_sha[:9], tg_rocm=280.0)
            curr = make_sample_row(sha=new_sha, short_sha=new_sha[:9], tg_rocm=350.0)  # +25%
            updated, alert = analyze_regression.analyze_row(
                curr, [prev], llama_repo=fake_llama, reports_dir=Path(tmp) / "reports"
            )
            self.assertEqual(updated["status"], "green")
            self.assertEqual(alert, "")
            self.assertIsNone(updated["issue_template_path"])
            gains = [r for r in updated["regressions"] if r["kind"] == "perf_improvement"]
            self.assertEqual(len(gains), 1)
            self.assertEqual(len(updated["suspect_commits"]), 1)
            self.assertIn("speed up mul_mat_id", updated["suspect_commits"][0]["subject"])
            self.assertEqual(validate_schema.validate_row(updated), [])

            html_gain = generate_report.render_html([prev, updated])
            self.assertIn('class="gain-box"', html_gain)
            self.assertIn("Performance Improvements", html_gain)
            self.assertIn("speed up mul_mat_id", html_gain)

    def test_crash_triggers_fail_alert(self) -> None:
        prev = make_sample_row(sha="1" * 40, short_sha="111111111")
        curr = make_sample_row(sha="3" * 40, short_sha="333333333", rocm_status="crash")
        models_cfg = {
            "models": [
                {
                    "id": "dense-7b-q4",
                    "hf_repo": "bartowski/Qwen2.5-7B-Instruct-GGUF",
                    "download_url": "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmp:
            updated, alert = analyze_regression.analyze_row(curr, [prev], reports_dir=tmp, models_cfg=models_cfg)
            self.assertEqual(updated["status"], "red")
            self.assertIn("CRASH", alert)
            issue_md = Path(updated["issue_template_path"]).read_text(encoding="utf-8")
            self.assertIn("-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201", issue_md)
            self.assertIn("bartowski/Qwen2.5-7B-Instruct-GGUF", issue_md)
            self.assertIn("<details><summary>Stderr / Build Log Tail (alpha-rocm / dense-7b-q4)</summary>", issue_md)
            self.assertIn("HIP error: illegal memory access", issue_md)

    def test_op_fail_kld_warn_and_pp_shape_skip(self) -> None:
        prev = make_sample_row(sha="1" * 40, short_sha="111111111", pp_rocm=3500.0)
        curr = make_sample_row(sha="2" * 40, short_sha="222222222", pp_rocm=1500.0)
        # bench_pp changed 512 -> 2048, so -57% pp_tok_s change must NOT trigger perf_regression.
        curr["benchmark_config"] = {
            "bench_pp": 2048,
            "bench_tg": 128,
            "bench_reps": 5,
            "ppl_corpus": "wikitext-2",
            "ppl_chunks": 8,
            "fa_mode": 1,
        }
        curr["lanes"][2]["drift_vs_cuda"]["mean_kld"] = 0.025  # > 0.01 warn threshold
        with tempfile.TemporaryDirectory() as tmp:
            updated, _ = analyze_regression.analyze_row(curr, [prev], reports_dir=tmp, kld_warn=0.01)
            self.assertEqual(updated["status"], "green")
            self.assertEqual([r for r in updated["regressions"] if r["kind"] == "perf_regression"], [])
            self.assertTrue(any("Skipped pp_tok_s baseline comparison" in w for w in updated["warnings"]))
            self.assertTrue(any(r["kind"] == "drift" and r["metric"] == "mean_kld" for r in updated["regressions"]))

        # 1) Initial baseline op failure (prev has no backend_ops) stays green with warning.
        curr_op = make_sample_row(sha="3" * 40, short_sha="333333333", pp_rocm=3500.0)
        curr_op["backend_ops"] = {
            "alpha-rocm": {
                "status": "fail",
                "ops_filter": "MUL_MAT_ID",
                "passed": 4,
                "total": 5,
                "failed_ops": ["MUL_MAT_ID(type_a=q4_K) — NMSE = 0.05"],
                "exit_code": 1,
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            updated_base, alert_base = analyze_regression.analyze_row(curr_op, [prev], reports_dir=tmp)
            self.assertEqual(updated_base["status"], "green")
            self.assertEqual(alert_base, "")
            self.assertTrue(any("backend_ops_baseline_fail:" in w for w in updated_base["warnings"]))

        # 2) Same unchanged pre-existing failure stays green.
        with tempfile.TemporaryDirectory() as tmp:
            updated_same, _ = analyze_regression.analyze_row(curr_op, [updated_base], reports_dir=tmp)
            self.assertEqual(updated_same["status"], "green")
            self.assertTrue(any("backend_ops_baseline_fail:" in w and "unchanged" in w for w in updated_same["warnings"]))

        # 3) Regression from passing backend_ops (or a new failing op) triggers red op_fail + issue section.
        prev_pass_ops = make_sample_row(sha="4" * 40, short_sha="444444444", pp_rocm=3500.0)
        prev_pass_ops["backend_ops"] = {
            "alpha-rocm": {
                "status": "pass",
                "ops_filter": "MUL_MAT_ID",
                "passed": 5,
                "total": 5,
                "failed_ops": [],
                "exit_code": 0,
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            updated, alert = analyze_regression.analyze_row(curr_op, [prev_pass_ops], reports_dir=tmp)
            self.assertEqual(updated["status"], "red")
            self.assertIn("OP_FAIL", alert)
            issue_md = Path(updated["issue_template_path"]).read_text(encoding="utf-8")
            self.assertIn("### Failing `test-backend-ops` Cases", issue_md)
            self.assertIn("test-backend-ops test -b ROCm0 -o 'MUL_MAT_ID'", issue_md)
            self.assertIn("MUL_MAT_ID(type_a=q4_K) — NMSE = 0.05", issue_md)

        curr_new_fail = json.loads(json.dumps(curr_op))
        curr_new_fail["llama_cpp_sha"] = "5" * 40
        curr_new_fail["llama_cpp_short_sha"] = "555555555"
        curr_new_fail["backend_ops"]["alpha-rocm"]["passed"] = 3
        curr_new_fail["backend_ops"]["alpha-rocm"]["failed_ops"].append("ROPE(n=64) — test failed")
        with tempfile.TemporaryDirectory() as tmp:
            updated_new, alert_new = analyze_regression.analyze_row(curr_new_fail, [updated_base], reports_dir=tmp)
            self.assertEqual(updated_new["status"], "red")
            self.assertIn("OP_FAIL", alert_new)


class TestGenerateReport(unittest.TestCase):
    def test_html_and_readme_update(self) -> None:
        rows = [
            make_sample_row(sha="1" * 40, short_sha="111111111", pp_rocm=1150.0, tg_rocm=82.0),
            make_sample_row(sha="2" * 40, short_sha="222222222", pp_rocm=1220.0, tg_rocm=86.5),
        ]
        html_doc = generate_report.render_html(rows)
        self.assertIn('id="run-111111111"', html_doc)
        self.assertIn('id="run-222222222"', html_doc)
        import re
        self.assertIn('<script id="runs-data" type="application/json">', html_doc)
        m = re.search(r'<script id="runs-data" type="application/json">(.*?)</script>', html_doc, re.DOTALL)
        self.assertIsNotNone(m)
        runs_data = json.loads(m.group(1).replace("<\\/", "</"))
        self.assertIn("111111111", runs_data["sha_to_id"])
        self.assertIn("222222222", runs_data["sha_to_id"])
        old_run = runs_data["runs"][runs_data["sha_to_id"]["111111111"]]
        new_run = runs_data["runs"][runs_data["sha_to_id"]["222222222"]]
        self.assertIn("1150.0", old_run["diff_html"])
        self.assertIn("1220.0", new_run["diff_html"])
        self.assertIn("Historical Diff", old_run["diff_html"])
        self.assertIn("← Latest (222222222)", old_run["diff_html"])
        self.assertIn("Latest Diff", new_run["diff_html"])
        self.assertIn("<svg", html_doc)
        self.assertIn("Environment &amp; Pinned Model SHA-256s", html_doc)
        self.assertIn("https://github.com/ggml-org/llama.cpp/commit/" + "2" * 40, html_doc)
        self.assertIn("https://github.com/nathanw0821/rdna4-cuda-diff", html_doc)
        self.assertIn("https://github.com/nathanw0821/rdna4-cuda-diff/blob/main/results/history.jsonl", html_doc)
        self.assertIn("https://github.com/nathanw0821/rdna4-cuda-diff/issues", html_doc)
        self.assertIn("https://github.com/nathanw0821/rdna4-cuda-diff/discussions", html_doc)
        self.assertIn("-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201", html_doc)
        self.assertIn("<title>alpha-rocm · 222222222", html_doc)
        self.assertIn("<th>CUDA / Driver</th>", html_doc)
        self.assertIn("<th>Regressions</th>", html_doc)
        self.assertIn("<th>Drift</th>", html_doc)
        self.assertIn("±3.5", html_doc)
        self.assertIn("ceiling 2400 MHz", html_doc)
        rows[1]["lanes"][2]["drift_vs_cuda"]["first_divergence_token"] = 17
        rows[1]["lanes"][2]["drift_vs_cuda"]["exact_match"] = False
        html_div = generate_report.render_html(rows)
        self.assertIn("div@word 17", html_div)

        with tempfile.TemporaryDirectory() as tmp:
            rm = Path(tmp) / "README.md"
            rm.write_text(
                "Header\n<!-- BENCHMARK_TABLE_START -->\nold\n<!-- BENCHMARK_TABLE_END -->\nFooter\n",
                encoding="utf-8",
            )
            generate_report.update_readme(rm, generate_report.render_markdown_summary(rows))
            out = rm.read_text(encoding="utf-8")
            self.assertIn("222222222", out)
            self.assertNotIn("\nold\n", out)

    def test_html_and_markdown_kld_and_backend_ops(self) -> None:
        row = make_sample_row(sha="5" * 40, short_sha="555555555")
        row["benchmark_config"] = {
            "bench_pp": 2048,
            "bench_tg": 128,
            "bench_reps": 5,
            "ppl_corpus": "wikitext-2",
            "ppl_chunks": 8,
            "fa_mode": 1,
        }
        row["backend_ops"] = {
            "bravo-cuda": {"status": "pass", "ops_filter": "MUL_MAT", "passed": 10, "total": 10, "failed_ops": [], "exit_code": 0},
            "alpha-vulkan": {"status": "pass", "ops_filter": "MUL_MAT", "passed": 10, "total": 10, "failed_ops": [], "exit_code": 0},
            "alpha-rocm": {"status": "pass", "ops_filter": "MUL_MAT", "passed": 10, "total": 10, "failed_ops": [], "exit_code": 0},
        }
        row["environment"]["alpha"]["vulkan_device_index"] = 0
        row["environment"]["alpha"]["hip_device_index"] = 0
        row["lanes"][0]["power_capped"] = True
        row["lanes"][2]["drift_vs_cuda"].update(
            {
                "ppl_error": 0.12,
                "mean_kld": 0.000412,
                "mean_kld_error": 0.00001,
                "max_kld": 0.025,
                "p99_kld": 0.004,
                "same_top_p_pct": 99.6,
            }
        )
        self.assertEqual(validate_schema.validate_row(row), [])
        html_doc = generate_report.render_html([row])
        self.assertIn("KLD 0.0004 · top1 99.6%", html_doc)
        self.assertIn("Backend Ops", html_doc)
        self.assertIn("-DLLAMA_BUILD_TESTS=ON", html_doc)
        self.assertIn("power-cap", html_doc)
        md = generate_report.render_markdown_summary([row])
        self.assertIn("Mean KLD (Top-1)", md)
        self.assertIn("0.0004 (99.6%)", md)
        self.assertIn("pp2048/tg128", md)
        self.assertIn("wikitext-2", md)

    def test_badge_svg_and_atom_feed(self) -> None:
        import xml.etree.ElementTree as ET

        rows = [
            make_sample_row(sha="1" * 40, short_sha="111111111", pp_rocm=1150.0, tg_rocm=82.0),
            make_sample_row(sha="2" * 40, short_sha="222222222", pp_rocm=1220.0, tg_rocm=86.5),
        ]
        badge = generate_report.render_badge_svg(rows)
        ET.fromstring(badge)
        self.assertIn("RDNA 4 vs CUDA", badge)
        self.assertIn("GREEN · 222222222", badge)
        self.assertIn("#22c55e", badge)

        red_row = make_sample_row(sha="3" * 40, short_sha="333333333", status="red")
        badge_red = generate_report.render_badge_svg([red_row])
        ET.fromstring(badge_red)
        self.assertIn("RED · 333333333", badge_red)
        self.assertIn("#ef4444", badge_red)

        gain_row = make_sample_row(sha="4" * 40, short_sha="444444444", status="green")
        gain_row["regressions"] = [
            {
                "lane": "alpha-rocm",
                "model_id": "moe-7b-q4",
                "metric": "tg_tok_s",
                "prev_value": 280.0,
                "curr_value": 350.0,
                "delta_pct": 25.0,
                "kind": "perf_improvement",
            }
        ]
        feed = generate_report.render_atom_feed(rows + [gain_row])
        ET.fromstring(feed)
        self.assertIn("https://nathanw0821.github.io/rdna4-cuda-diff/feed.xml", feed)
        self.assertIn("#run-222222222", feed)
        self.assertIn("[GREEN +GAIN]", feed)
        self.assertIn("alpha-rocm/moe-7b-q4 tg_tok_s +25.0%", feed)

        html_doc = generate_report.render_html(rows)
        self.assertIn('type="application/atom+xml"', html_doc)
        self.assertIn('href="feed.xml"', html_doc)


class TestPublishGuards(unittest.TestCase):
    def test_dirty_guard_and_isolation_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "results").mkdir()
            (repo / "docs").mkdir()
            (repo / "results" / "history.jsonl").write_text("", encoding="utf-8")
            (repo / "docs" / "index.html").write_text("<html/>", encoding="utf-8")
            (repo / "docs" / "badge.svg").write_text("<svg/>", encoding="utf-8")
            (repo / "docs" / "feed.xml").write_text("<feed/>", encoding="utf-8")
            (repo / "README.md").write_text("hi\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "init", "-b", "main"], check=True, capture_output=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "t"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "t@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "init"], check=True, capture_output=True)

            # 1) Dirty run must NOT commit.
            (repo / "results" / "history.jsonl").write_text("{}\n", encoding="utf-8")
            cmd_dirty = f"source '{REPO_ROOT}/lib/common.sh'; source '{REPO_ROOT}/lib/publish.sh'; publish_artifacts '{repo}' 'abcdef123' 'dirty' 1 0 'alpha_unpinned_clocks'"
            res_dirty = subprocess.run(["bash", "-c", cmd_dirty], capture_output=True, text=True)
            self.assertEqual(res_dirty.returncode, 0)
            self.assertIn("PUBLISH BLOCKED", res_dirty.stderr)
            cnt = subprocess.run(["git", "-C", str(repo), "rev-list", "--count", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
            self.assertEqual(cnt, "1")

            # 2) Forbidden pre-staged file must abort publish.
            (repo / "00_SYSTEM_SPEC.md").write_text("forbidden", encoding="utf-8")
            subprocess.run(["git", "-C", str(repo), "add", "00_SYSTEM_SPEC.md"], check=True)
            cmd_iso = f"source '{REPO_ROOT}/lib/common.sh'; source '{REPO_ROOT}/lib/publish.sh'; publish_artifacts '{repo}' 'abcdef123' 'green' 0 0 ''"
            res_iso = subprocess.run(["bash", "-c", cmd_iso], capture_output=True, text=True)
            self.assertNotEqual(res_iso.returncode, 0)
            self.assertIn("isolation guard", res_iso.stderr)


class TestBuildPruning(unittest.TestCase):
    def test_prune_builds_dir_keeps_newest_and_active(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "builds"
            bdir.mkdir()
            # Five SHA build dirs ordered oldest -> newest by mtime.
            shas = ["111111111", "222222222", "333333333", "444444444", "555555555"]
            for idx, s in enumerate(shas):
                d = bdir / s
                d.mkdir()
                ts = 1700000000 + idx * 100
                os.utime(d, (ts, ts))
            # Non-SHA directory must never be touched.
            (bdir / "keep-me-notes").mkdir()

            # Active SHA is oldest (111111111); keep=3 must retain 111111111 + two newest (555555555, 444444444).
            cmd = f"source '{REPO_ROOT}/lib/common.sh'; source '{REPO_ROOT}/lib/build.sh'; prune_builds_dir '{bdir}' 3 '111111111' 'test'"
            res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, check=True)
            remaining = sorted(p.name for p in bdir.iterdir())
            self.assertEqual(remaining, ["111111111", "444444444", "555555555", "keep-me-notes"])
            self.assertIn("Pruned old build dir: 222222222", res.stdout)
            self.assertIn("Pruned old build dir: 333333333", res.stdout)

    def test_prune_noop_exits_zero_under_set_e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bdir = Path(tmp) / "builds"
            bdir.mkdir()
            (bdir / "111111111").mkdir()
            (bdir / "222222222").mkdir()
            # When <= keep dirs exist, output is empty; must still exit 0 under set -euo pipefail.
            cmd = (
                "set -euo pipefail; "
                f"source '{REPO_ROOT}/lib/common.sh'; source '{REPO_ROOT}/lib/build.sh'; "
                f"out=\"$(prune_builds_dir '{bdir}' 3 '222222222' 'test')\"; "
                "if [[ -n \"$out\" ]]; then log_info \"$out\"; fi"
            )
            res = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
