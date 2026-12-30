#!/usr/bin/env python3
"""Generate static GitHub Pages / Cloudflare Pages docs/index.html and README.md summary table."""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path
from typing import Any

MARKER_START = "<!-- BENCHMARK_TABLE_START -->"
MARKER_END = "<!-- BENCHMARK_TABLE_END -->"
REPO_URL = "https://github.com/nathanw0821/rdna4-cuda-diff"
PAGES_URL = "https://nathanw0821.github.io/rdna4-cuda-diff"

LANE_ORDER = ("bravo-cuda", "alpha-vulkan", "alpha-rocm")
LANE_COLORS = {
    "bravo-cuda": "#76b900",
    "alpha-vulkan": "#38bdf8",
    "alpha-rocm": "#f97316",
}
LANE_LABELS = {
    "bravo-cuda": "Bravo CUDA (RTX 3080)",
    "alpha-vulkan": "Alpha Vulkan (RADV)",
    "alpha-rocm": "Alpha ROCm (HIP)",
}


def load_history(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _fmt_num(val: float | None, decimals: int = 1, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:.{decimals}f}{suffix}"


def _build_svg_chart(rows: list[dict[str, Any]], model_id: str, metric: str, title: str) -> str:
    """Render an inline SVG line chart comparing all three lanes over commit history."""
    width, height = 620, 200
    pad_l, pad_r, pad_t, pad_b = 54, 18, 28, 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    series: dict[str, list[tuple[int, float]]] = {lane: [] for lane in LANE_ORDER}
    vals: list[float] = []
    for idx, row in enumerate(rows):
        for entry in row.get("lanes", []):
            if entry.get("model_id") == model_id and entry.get("status") == "pass":
                v = entry.get(metric)
                if v is not None:
                    series[entry["lane"]].append((idx, float(v)))
                    vals.append(float(v))

    if not vals:
        return (
            f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{html.escape(title)}">'
            f'<rect width="{width}" height="{height}" fill="#0f172a" rx="6"/>'
            f'<text x="{width/2}" y="{height/2}" fill="#64748b" font-size="13" text-anchor="middle">'
            f'{html.escape(title)}: awaiting first benchmark run</text></svg>'
        )

    v_min = min(vals) * 0.9
    v_max = max(vals) * 1.08
    if v_max <= v_min:
        v_max = v_min + 1.0
    n_x = max(len(rows) - 1, 1)

    def sx(i: int) -> float:
        return pad_l + (i / n_x) * plot_w

    def sy(v: float) -> float:
        return pad_t + plot_h - ((v - v_min) / (v_max - v_min)) * plot_h

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{html.escape(title)}">',
        f'<rect width="{width}" height="{height}" fill="#0f172a" rx="6"/>',
        f'<text x="{pad_l}" y="18" fill="#e2e8f0" font-size="12" font-weight="600">{html.escape(title)}</text>',
    ]

    for step in range(4):
        frac = step / 3.0
        yv = v_min + frac * (v_max - v_min)
        yp = sy(yv)
        parts.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" fill="#94a3b8" font-size="10" text-anchor="end">{yv:.0f}</text>')

    for lane in LANE_ORDER:
        pts = series[lane]
        if not pts:
            continue
        color = LANE_COLORS[lane]
        if len(pts) >= 2:
            poly = " ".join(f"{sx(i):.1f},{sy(v):.1f}" for i, v in pts)
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{poly}"/>')
        for i, v in pts:
            r_sha = rows[i]["llama_cpp_short_sha"]
            r_date = rows[i]["timestamp_utc"][:10]
            tip = html.escape(f"{lane} · {r_sha} ({r_date}): {v:.1f} tok/s")
            parts.append(f'<circle cx="{sx(i):.1f}" cy="{sy(v):.1f}" r="3.6" fill="{color}"><title>{tip}</title></circle>')

    first_lbl = html.escape(rows[0]["llama_cpp_short_sha"])
    last_lbl = html.escape(rows[-1]["llama_cpp_short_sha"])
    parts.append(f'<text x="{pad_l}" y="{height - 10}" fill="#94a3b8" font-size="10">{first_lbl}</text>')
    if len(rows) > 1:
        parts.append(f'<text x="{width - pad_r}" y="{height - 10}" fill="#94a3b8" font-size="10" text-anchor="end">{last_lbl}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def _fmt_with_sd_md(val: float | None, sd: float | None, decimals: int = 1) -> str:
    if val is None:
        return "—"
    if sd is None:
        return f"{val:.{decimals}f}"
    return f"{val:.{decimals}f} ±{sd:.{decimals}f}"


def _fmt_with_sd_html(val: float | None, sd: float | None, decimals: int = 1) -> str:
    if val is None:
        return "—"
    if sd is None:
        return f"{val:.{decimals}f}"
    return f'{val:.{decimals}f} <span class="muted">±{sd:.{decimals}f}</span>'


def render_markdown_summary(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return (
            "_No benchmark runs recorded yet. Run `./run_diff.sh` after installing toolchains and fetching models "
            "to populate `results/history.jsonl`, `docs/index.html`, and this table._"
        )

    latest = rows[-1]
    short_sha = latest["llama_cpp_short_sha"]
    status = latest["status"].upper()
    ts = latest["timestamp_utc"]
    alpha = latest["environment"]["alpha"]
    dpm = alpha["amdgpu_dpm"]
    bcfg = latest.get("benchmark_config") or {}
    cfg_note = ""
    if bcfg:
        cfg_note = f" · `pp{bcfg.get('bench_pp', 512)}/tg{bcfg.get('bench_tg', 128)}` · `{bcfg.get('ppl_corpus', 'ppl_corpus.txt')}`"

    has_kld = any(
        e.get("lane") != "bravo-cuda" and (e.get("drift_vs_cuda") or {}).get("mean_kld") is not None
        for e in latest.get("lanes", [])
    )
    drift_hdr = "Mean KLD (Top-1)" if has_kld else "PPL Δ vs CUDA"

    lines = [
        f"**Latest run:** `{short_sha}` · Status: **{status}** · UTC: `{ts}` · "
        f"`amdgpu` level: `{dpm['performance_level']}` (`pinned={dpm['pinned']}`){cfg_note}",
        "",
        f"| Model | Lane | Status | PP tok/s | TG tok/s | TTFT (ms) | Peak VRAM (MiB) | {drift_hdr} |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for entry in latest.get("lanes", []):
        drift = entry.get("drift_vs_cuda") or {}
        if entry["lane"] == "bravo-cuda":
            drift_col = "baseline"
        elif has_kld and drift.get("mean_kld") is not None:
            top1 = drift.get("same_top_p_pct")
            top1_txt = f" ({top1:.1f}%)" if top1 is not None else ""
            drift_col = f"{drift['mean_kld']:.4f}{top1_txt}"
        else:
            drift_col = _fmt_num(drift.get("ppl_delta"), 4)
        lines.append(
            f"| `{entry['model_id']}` | `{entry['lane']}` | `{entry['status']}` | "
            f"{_fmt_with_sd_md(entry.get('pp_tok_s'), entry.get('pp_stddev'), 1)} | "
            f"{_fmt_with_sd_md(entry.get('tg_tok_s'), entry.get('tg_stddev'), 1)} | "
            f"{_fmt_num(entry.get('ttft_ms'), 1)} | {_fmt_num(entry.get('peak_vram_mb'), 0)} | {drift_col} |"
        )
    return "\n".join(lines)


def _render_diff_card(row: dict[str, Any], is_latest: bool = True, latest_short_sha: str = "") -> str:
    """Render the Diff table card for a specific run row."""
    cuda_map = {
        e["model_id"]: e
        for e in row.get("lanes", [])
        if e["lane"] == "bravo-cuda" and e["status"] == "pass"
    }

    table_rows = []
    model_ids = sorted({e["model_id"] for e in row.get("lanes", [])})
    for e in row.get("lanes", []):
        base = cuda_map.get(e["model_id"])
        pp_ratio = "—"
        tg_ratio = "—"
        if e["lane"] != "bravo-cuda" and base:
            if base.get("pp_tok_s") and e.get("pp_tok_s"):
                pp_ratio = f"{e['pp_tok_s'] / base['pp_tok_s']:.2f}x"
            if base.get("tg_tok_s") and e.get("tg_tok_s"):
                tg_ratio = f"{e['tg_tok_s'] / base['tg_tok_s']:.2f}x"
        drift = e.get("drift_vs_cuda") or {}
        drift_title = ""
        if e["lane"] == "bravo-cuda":
            drift_cell = "golden"
        elif drift.get("mean_kld") is not None:
            kld_v = drift["mean_kld"]
            top1_v = drift.get("same_top_p_pct")
            top1_part = f" · top1 {top1_v:.1f}%" if top1_v is not None else ""
            drift_cell = f"KLD {kld_v:.4f}{top1_part}"
            tip_parts = [f"ΔPPL {_fmt_num(drift.get('ppl_delta'), 4)}"]
            if drift.get("max_kld") is not None:
                tip_parts.append(f"max KLD {drift['max_kld']:.4f}")
            if drift.get("p99_kld") is not None:
                tip_parts.append(f"p99 KLD {drift['p99_kld']:.4f}")
            if drift.get("first_divergence_token") is not None:
                tip_parts.append(f"greedy div@word {drift['first_divergence_token']}")
            drift_title = f' title="{html.escape(" · ".join(tip_parts))}"'
        elif drift.get("exact_match") is True:
            drift_cell = f"exact (ΔPPL {_fmt_num(drift.get('ppl_delta'), 4)})"
        else:
            mm = drift.get("token_mismatch_count")
            tot = drift.get("total_tokens_compared")
            first_div = drift.get("first_divergence_token")
            if first_div is not None:
                drift_cell = f"ΔPPL {_fmt_num(drift.get('ppl_delta'), 4)} · div@word {first_div}"
                drift_title = f' title="{html.escape(f"{mm}/{tot} positional word diffs after word {first_div}")}"'
            else:
                drift_cell = f"ΔPPL {_fmt_num(drift.get('ppl_delta'), 4)} ({mm if mm is not None else '—'}/{tot if tot is not None else '—'} words)"
        st_cls = "ok" if e["status"] == "pass" else "bad"
        pcap_pill = ' <span class="pill dirty" title="Power cap active during run">power-cap</span>' if e.get("power_capped") else ""
        table_rows.append(
            f'<tr data-model="{html.escape(e["model_id"])}">'
            f'<td><code>{html.escape(e["model_id"])}</code></td>'
            f'<td><span class="dot" style="background:{LANE_COLORS.get(e["lane"], "#94a3b8")}"></span>'
            f'{html.escape(e["lane"])}</td>'
            f'<td><span class="pill {st_cls}">{html.escape(e["status"].upper())}</span>{pcap_pill}</td>'
            f'<td class="num">{_fmt_with_sd_html(e.get("pp_tok_s"), e.get("pp_stddev"), 1)}</td>'
            f'<td class="num muted">{pp_ratio}</td>'
            f'<td class="num">{_fmt_with_sd_html(e.get("tg_tok_s"), e.get("tg_stddev"), 1)}</td>'
            f'<td class="num muted">{tg_ratio}</td>'
            f'<td class="num">{_fmt_num(e.get("ttft_ms"), 1)}</td>'
            f'<td class="num">{_fmt_num(e.get("peak_vram_mb"), 0)}</td>'
            f'<td{drift_title}>{html.escape(drift_cell)}</td>'
            "</tr>"
        )

    gain_html = ""
    gains = [r for r in row.get("regressions", []) if r.get("kind") == "perf_improvement"]
    if gains:
        gain_items = []
        for g in gains:
            gain_items.append(
                f"<li><code>{html.escape(g['lane'])}</code> / <code>{html.escape(g['model_id'])}</code> — "
                f"<code>{html.escape(g['metric'])}</code>: {g['prev_value']} → {g['curr_value']} "
                f"<strong>({g['delta_pct']:+.2f}%)</strong></li>"
            )
        for c in (row.get("suspect_commits") or [])[:5]:
            gain_items.append(
                f'<li class="muted">Commit <code>{html.escape(c["sha"])}</code> {html.escape(c["subject"])}</li>'
            )
        gain_html = (
            f'<div class="gain-box"><strong>Performance Improvements (&gt;+10%)</strong>'
            f'<ul>{"".join(gain_items)}</ul></div>'
        )

    warn_html = ""
    if row.get("warnings") or row.get("dirty_reasons"):
        items = "".join(
            f"<li>{html.escape(w)}</li>" for w in (row.get("dirty_reasons", []) + row.get("warnings", []))
        )
        warn_html = f'<div class="warn-box"><strong>Warnings / Guard Notes</strong><ul>{items}</ul></div>'

    filter_btns = ['<button class="filter-btn active" data-filter="all">All models</button>']
    for mid in model_ids:
        filter_btns.append(f'<button class="filter-btn" data-filter="{html.escape(mid)}">{html.escape(mid)}</button>')

    heading_label = "Latest Diff" if is_latest else "Historical Diff"
    back_link = ""
    if not is_latest and latest_short_sha:
        back_link = f' <a href="#latest" class="filter-btn" id="back-to-latest">← Latest ({html.escape(latest_short_sha)})</a>'

    return (
        f'<div class="card">'
        f'<div class="card-head"><h2>{heading_label} — <code>{html.escape(row["llama_cpp_short_sha"])}</code>{back_link}</h2>'
        f'<div class="filters">{"".join(filter_btns)}</div></div>'
        f'{gain_html}'
        f'{warn_html}'
        f'<div class="table-wrap"><table id="latest-table"><thead><tr>'
        f'<th>Model</th><th>Lane</th><th>Status</th><th>PP tok/s</th><th>vs CUDA</th>'
        f'<th>TG tok/s</th><th>vs CUDA</th><th>TTFT ms</th><th>Peak VRAM MiB</th><th>Drift vs CUDA</th>'
        f'</tr></thead><tbody>{"".join(table_rows)}</tbody></table></div></div>'
    )


def _render_env_card(row: dict[str, Any]) -> str:
    """Render the Environment & Pinned Model SHA-256s card for a specific run row."""
    lat_alpha = row["environment"]["alpha"]
    lat_bravo = row["environment"]["bravo"]
    lat_dpm = lat_alpha["amdgpu_dpm"]
    lat_bclk = lat_bravo["clocks"]
    bravo_clk_desc = (
        f"locked {lat_bclk['lock_mhz']:.0f} MHz" if lat_bclk.get("locked") and lat_bclk.get("lock_mhz") is not None else "unlocked"
    )
    bravo_plim = f"{lat_bclk['power_limit_w']:.0f} W" if lat_bclk.get("power_limit_w") is not None else "—"
    alpha_clk_label = (
        f"{lat_dpm['performance_level']} / COMPUTE (ceiling {_fmt_num(lat_dpm.get('sclk_ceiling_mhz'), 0)} MHz, "
        f"mclk {_fmt_num(lat_dpm.get('mclk_active_mhz'), 0)} MHz, pinned={str(lat_dpm['pinned']).lower()})"
    )
    model_rows = []
    for mid, minfo in sorted(row.get("models", {}).items()):
        model_rows.append(
            f"<tr><td><code>{html.escape(mid)}</code></td>"
            f"<td><code>{html.escape(minfo['filename'])}</code></td>"
            f"<td><code>{html.escape(minfo['quant'])}</code></td>"
            f"<td><code>{html.escape(minfo['sha256'])}</code></td></tr>"
        )
    bops = row.get("backend_ops")
    tests_flag = "-DLLAMA_BUILD_TESTS=ON" if bops else "-DLLAMA_BUILD_TESTS=OFF"
    bops_row = ""
    if bops:
        parts = []
        tip_parts = []
        for lane_k in LANE_ORDER:
            if lane_k in bops:
                bi = bops[lane_k]
                parts.append(f"{lane_k}: {bi.get('status', 'unknown').upper()} ({bi.get('passed', 0)}/{bi.get('total', 0)})")
                for fop in bi.get("failed_ops") or []:
                    tip_parts.append(f"{lane_k}: {fop}")
        if parts:
            tip_attr = f' title="{html.escape("; ".join(tip_parts))}"' if tip_parts else ""
            bops_row = f'<tr><td>Backend Ops</td><td colspan="2"{tip_attr}><code>{html.escape(" · ".join(parts))}</code></td></tr>'
    return (
        '<div class="card">'
        '<div class="card-head"><h2>Environment &amp; Pinned Model SHA-256s</h2>'
        f'<span class="sub">Snapshot for <code>{html.escape(row["llama_cpp_short_sha"])}</code></span></div>'
        '<div class="table-wrap" style="margin-bottom:14px;"><table>'
        '<thead><tr><th>Component</th><th>Alpha (RX 9070 XT 16GB / gfx1201)</th><th>Bravo (RTX 3080 12GB Baseline)</th></tr></thead>'
        '<tbody>'
        f'<tr><td>Kernel</td><td><code>{html.escape(lat_alpha["kernel"])}</code></td><td><code>{html.escape(lat_bravo["kernel"])}</code></td></tr>'
        f'<tr><td>linux-firmware</td><td><code>{html.escape(lat_alpha["linux_firmware"])}</code></td><td><code>{html.escape(lat_bravo["linux_firmware"])}</code></td></tr>'
        f'<tr><td>Compute Stack</td><td>ROCm <code>{html.escape(lat_alpha["rocm_version"])}</code> · Mesa <code>{html.escape(lat_alpha["mesa_version"])}</code></td>'
        f'<td>CUDA <code>{html.escape(lat_bravo["cuda_version"])}</code> · Driver <code>{html.escape(lat_bravo["nvidia_driver"])}</code></td></tr>'
        '<tr><td>Build Flags</td>'
        f'<td><code>{tests_flag}</code> · ROCm: <code>-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201</code> · Vulkan: <code>-DGGML_VULKAN=ON</code></td>'
        f'<td><code>{tests_flag}</code> · CUDA: <code>-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86</code></td></tr>'
        f'{bops_row}'
        f'<tr><td>Clock / Power State</td><td><code>{html.escape(alpha_clk_label)}</code></td>'
        f'<td>{html.escape(bravo_clk_desc)} · {html.escape(bravo_plim)} cap</td></tr>'
        '</tbody></table></div>'
        '<div class="table-wrap"><table>'
        '<thead><tr><th>Model ID</th><th>Filename</th><th>Quant</th><th>SHA-256</th></tr></thead>'
        f'<tbody>{"".join(model_rows)}</tbody></table></div></div>'
    )


def render_html(rows: list[dict[str, Any]]) -> str:
    runs_data_script = ""
    if not rows:
        badge_cls, badge_txt = "neutral", "NO RUNS YET"
        updated_txt = "—"
        latest_section = (
            '<div class="empty-card">'
            "<h2>Awaiting First Baseline Run</h2>"
            "<p><code>results/history.jsonl</code> is currently empty. Run <code>./scripts/check_prereqs.sh</code>, "
            "<code>./scripts/fetch_models.sh</code>, and <code>./run_diff.sh</code> to populate live measurements.</p>"
            "</div>"
        )
        charts_html = ""
        history_html = '<tr><td colspan="9" class="muted">No runs recorded yet.</td></tr>'
        env_card_html = ""
    else:
        latest = rows[-1]
        latest_ssha = latest["llama_cpp_short_sha"]
        st = latest["status"]
        badge_cls = st if st in ("green", "red", "dirty") else "neutral"
        badge_txt = st.upper()
        updated_txt = html.escape(latest["timestamp_utc"])

        latest_section = _render_diff_card(latest, is_latest=True, latest_short_sha=latest_ssha)
        env_card_html = _render_env_card(latest)

        model_ids = sorted({e["model_id"] for e in latest.get("lanes", [])})
        chart_blocks = []
        for mid in model_ids:
            chart_blocks.append(
                f'<div class="chart-grid" data-chart-model="{html.escape(mid)}">'
                f'{_build_svg_chart(rows, mid, "pp_tok_s", f"{mid} — Prompt Processing (tok/s)")}'
                f'{_build_svg_chart(rows, mid, "tg_tok_s", f"{mid} — Token Generation (tok/s)")}'
                f"</div>"
            )
        charts_html = (
            '<div class="card"><div class="card-head"><h2>Commit-over-Commit Trends</h2>'
            '<div class="legend">'
            + "".join(
                f'<span><i class="dot" style="background:{LANE_COLORS[l]}"></i>{html.escape(LANE_LABELS[l])}</span>'
                for l in LANE_ORDER
            )
            + f"</div></div>{''.join(chart_blocks)}</div>"
        )

        # Build per-run payload for client-side permalink switching (#run-<sha> or #run-<run_id>).
        sha_to_id: dict[str, str] = {}
        runs_map: dict[str, dict[str, str]] = {}
        for row in rows:
            rid = row["run_id"]
            ssha = row["llama_cpp_short_sha"]
            rst = row["status"]
            sha_to_id[ssha] = rid
            is_lat = (rid == latest["run_id"])
            runs_map[rid] = {
                "run_id": rid,
                "short_sha": ssha,
                "badge_cls": rst if rst in ("green", "red", "dirty") else "neutral",
                "badge_txt": rst.upper(),
                "updated_utc": row["timestamp_utc"],
                "diff_html": _render_diff_card(row, is_latest=is_lat, latest_short_sha=latest_ssha),
                "env_html": _render_env_card(row),
            }
        runs_payload = json.dumps(
            {"latest_id": latest["run_id"], "sha_to_id": sha_to_id, "runs": runs_map},
            separators=(",", ":"),
        ).replace("</", "<\\/")
        runs_data_script = f'<script id="runs-data" type="application/json">{runs_payload}</script>'

        seen_shas: set[str] = set()
        hist_rows = []
        for row in reversed(rows):
            full_sha = html.escape(row["llama_cpp_sha"])
            ssha_raw = row["llama_cpp_short_sha"]
            ssha = html.escape(ssha_raw)
            rid = html.escape(row["run_id"])
            # Newest row for a given short_sha keeps #run-<short_sha>; older duplicates use #run-<run_id>.
            anchor_id = f"run-{ssha}" if ssha_raw not in seen_shas else f"run-{rid}"
            seen_shas.add(ssha_raw)
            st_r = row["status"]
            alpha = row["environment"]["alpha"]
            bravo = row["environment"]["bravo"]
            dpm = alpha["amdgpu_dpm"]
            regs = row.get("regressions", [])
            hard_regs = [r for r in regs if r.get("kind") in ("crash", "build_fail", "perf_regression")]
            drift_notes = [r for r in regs if r.get("kind") == "drift"]
            drift_title = html.escape(
                "; ".join(f"{d['lane']}/{d['model_id']} ΔPPL={d['curr_value']}" for d in drift_notes)
                or "No drift notes exceeding warn threshold"
            )
            hist_rows.append(
                f'<tr id="{anchor_id}" data-run-id="{rid}">'
                f'<td><a href="#{anchor_id}" class="run-link" data-run-id="{rid}" title="View metrics for this run"><code>{ssha}</code></a> '
                f'<a href="https://github.com/ggml-org/llama.cpp/commit/{full_sha}" class="muted" title="View upstream llama.cpp commit">↗</a></td>'
                f'<td>{html.escape(row["timestamp_utc"])}</td>'
                f'<td><span class="pill {st_r}">{html.escape(st_r.upper())}</span></td>'
                f'<td><code>{html.escape(alpha["kernel"])}</code></td>'
                f'<td><code>{html.escape(alpha["rocm_version"])}</code> / <code>{html.escape(alpha["mesa_version"])}</code></td>'
                f'<td><code>{html.escape(bravo["cuda_version"])}</code> / <code>{html.escape(bravo["nvidia_driver"])}</code></td>'
                f'<td><code>{html.escape(dpm["performance_level"])}</code> (pinned={str(dpm["pinned"]).lower()})</td>'
                f'<td class="num">{len(hard_regs)}</td>'
                f'<td class="num" title="{drift_title}">{len(drift_notes)}</td>'
                "</tr>"
            )
        history_html = "".join(hist_rows)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RDNA 4 vs CUDA Daily Diff — llama.cpp</title>
  <link rel="alternate" type="application/atom+xml" title="RDNA 4 vs CUDA Daily Diff" href="feed.xml">
  <style>
    :root {{
      --bg: #020617;
      --surface: #0b1120;
      --border: #1e293b;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --green: #22c55e;
      --red: #ef4444;
      --amber: #f59e0b;
      --accent: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: ui-sans-serif, system-ui, -apple-system, sans-serif;
      line-height: 1.5;
    }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      font-size: 0.9em;
      color: #bae6fd;
    }}
    .wrap {{ max-width: 1200px; margin: 0 auto; padding: 24px 16px 48px; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start;
      gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 16px; margin-bottom: 24px;
    }}
    h1 {{ margin: 0 0 6px; font-size: 1.5rem; letter-spacing: -0.02em; }}
    h2 {{ margin: 0; font-size: 1.05rem; }}
    .sub {{ color: var(--muted); font-size: 0.9rem; margin: 0; }}
    .badge-wrap {{ text-align: right; }}
    .badge {{
      display: inline-block; padding: 4px 12px; border-radius: 999px;
      font-weight: 700; font-size: 0.78rem; letter-spacing: 0.06em;
    }}
    .badge.green, .pill.green, .pill.ok {{ background: rgba(34,197,94,0.16); color: #86efac; border: 1px solid rgba(34,197,94,0.4); }}
    .badge.red, .pill.red, .pill.bad {{ background: rgba(239,68,68,0.16); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }}
    .badge.dirty, .pill.dirty {{ background: rgba(245,158,11,0.16); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }}
    .badge.neutral {{ background: rgba(148,163,184,0.15); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.35); }}
    .card, .empty-card {{
      background: var(--surface); border: 1px solid var(--border);
      border-radius: 10px; padding: 18px; margin-bottom: 20px;
    }}
    .card-head {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 14px;
    }}
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .muted {{ color: var(--muted); }}
    .pill {{ padding: 2px 8px; border-radius: 999px; font-size: 0.72rem; font-weight: 700; }}
    .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 6px; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.8rem; color: var(--muted); }}
    .chart-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; margin-bottom: 14px; }}
    .chart {{ width: 100%; height: auto; border: 1px solid var(--border); border-radius: 6px; }}
    .gain-box {{
      background: rgba(34,197,94,0.08); border: 1px solid rgba(34,197,94,0.35);
      border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; font-size: 0.85rem; color: #bbf7d0;
    }}
    .gain-box ul {{ margin: 6px 0 0 18px; padding: 0; }}
    .warn-box {{
      background: rgba(245,158,11,0.08); border: 1px solid rgba(245,158,11,0.35);
      border-radius: 8px; padding: 10px 14px; margin-bottom: 14px; font-size: 0.85rem; color: #fde68a;
    }}
    .warn-box ul {{ margin: 6px 0 0 18px; padding: 0; }}
    .filters {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .filter-btn {{
      background: #0f172a; color: var(--muted); border: 1px solid var(--border);
      border-radius: 6px; padding: 4px 10px; font-size: 0.78rem; cursor: pointer;
    }}
    .filter-btn.active {{ color: var(--text); border-color: var(--accent); background: rgba(56,189,248,0.12); }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    tr:target, tr.selected-run {{ background: rgba(56,189,248,0.16); }}
    footer {{ color: var(--muted); font-size: 0.8rem; margin-top: 24px; border-top: 1px solid var(--border); padding-top: 12px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>RDNA 4 vs CUDA Daily Diff Harness</h1>
        <p class="sub">Alpha: RX 9070 XT 16GB (<code>gfx1201</code>) ROCm + Vulkan vs Bravo: RTX 3080 12GB CUDA golden baseline (<code>ggml-org/llama.cpp</code>)</p>
      </div>
      <div class="badge-wrap">
        <span class="badge {badge_cls}" id="header-badge">{badge_txt}</span>
        <div class="sub" style="margin-top:6px;">Updated UTC: <code id="header-updated">{updated_txt}</code></div>
      </div>
    </header>
    <div id="diff-slot">{latest_section}</div>
    <div id="env-slot">{env_card_html}</div>
    {charts_html}
    <div class="card">
      <div class="card-head"><h2>Run History</h2><span class="sub">{len(rows)} recorded run(s)</span></div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>llama.cpp SHA</th><th>Timestamp (UTC)</th><th>Status</th><th>Kernel</th><th>ROCm / Mesa</th><th>CUDA / Driver</th><th>amdgpu DPM</th><th>Regressions</th><th>Drift</th></tr></thead>
          <tbody>{history_html}</tbody>
        </table>
      </div>
    </div>
    <footer>Static report generated directly from <code>results/history.jsonl</code>. Zero backend DB, zero external CDN dependencies. · <a href="feed.xml">Atom Feed</a> · <a href="{REPO_URL}">Source</a> · <a href="{REPO_URL}/blob/main/results/history.jsonl">Raw ledger</a> · <a href="{REPO_URL}/issues">Feedback / Test Requests</a> · <a href="{REPO_URL}/discussions">Discussions</a></footer>
  </div>
  {runs_data_script}
  <script>
    let activeFilter = 'all';
    const dataEl = document.getElementById('runs-data');
    const RUNS_DATA = dataEl ? JSON.parse(dataEl.textContent) : null;

    function applyFilter(f) {{
      activeFilter = f;
      const btns = Array.from(document.querySelectorAll('#diff-slot button.filter-btn'));
      if (f !== 'all' && !btns.some(b => b.dataset.filter === f)) {{
        activeFilter = 'all';
      }}
      btns.forEach(b => b.classList.toggle('active', b.dataset.filter === activeFilter));
      document.querySelectorAll('#latest-table tbody tr').forEach(tr => {{
        tr.style.display = (activeFilter === 'all' || tr.dataset.model === activeFilter) ? '' : 'none';
      }});
      document.querySelectorAll('.chart-grid').forEach(g => {{
        g.style.display = (activeFilter === 'all' || g.dataset.chartModel === activeFilter) ? '' : 'none';
      }});
    }}

    function bindControls() {{
      document.querySelectorAll('#diff-slot button.filter-btn').forEach(btn => {{
        btn.addEventListener('click', () => applyFilter(btn.dataset.filter));
      }});
      const back = document.getElementById('back-to-latest');
      if (back) {{
        back.addEventListener('click', (ev) => {{
          ev.preventDefault();
          history.replaceState(null, '', '#latest');
          selectRunFromHash(false);
        }});
      }}
    }}

    function selectRunFromHash(scrollToTop) {{
      if (!RUNS_DATA) return;
      const rawHash = (location.hash || '').replace(/^#/, '');
      let targetId = RUNS_DATA.latest_id;
      if (rawHash.startsWith('run-')) {{
        const key = decodeURIComponent(rawHash.slice(4));
        if (RUNS_DATA.runs[key]) {{
          targetId = key;
        }} else if (RUNS_DATA.sha_to_id[key]) {{
          targetId = RUNS_DATA.sha_to_id[key];
        }}
      }}
      const rec = RUNS_DATA.runs[targetId] || RUNS_DATA.runs[RUNS_DATA.latest_id];
      if (!rec) return;

      const diffSlot = document.getElementById('diff-slot');
      const envSlot = document.getElementById('env-slot');
      const badgeEl = document.getElementById('header-badge');
      const updEl = document.getElementById('header-updated');
      if (diffSlot) diffSlot.innerHTML = rec.diff_html;
      if (envSlot) envSlot.innerHTML = rec.env_html;
      if (badgeEl) {{
        badgeEl.className = 'badge ' + rec.badge_cls;
        badgeEl.textContent = rec.badge_txt;
      }}
      if (updEl) updEl.textContent = rec.updated_utc;

      document.querySelectorAll('tr[data-run-id]').forEach(tr => {{
        tr.classList.toggle('selected-run', tr.dataset.runId === rec.run_id);
      }});

      bindControls();
      applyFilter(activeFilter);
      if (scrollToTop && diffSlot) {{
        diffSlot.scrollIntoView({{ behavior: 'smooth', block: 'start' }});
      }}
    }}

    document.querySelectorAll('a.run-link').forEach(a => {{
      a.addEventListener('click', (ev) => {{
        ev.preventDefault();
        const href = a.getAttribute('href');
        if (href && location.hash !== href) {{
          history.pushState(null, '', href);
        }}
        selectRunFromHash(true);
      }});
    }});

    window.addEventListener('hashchange', () => selectRunFromHash(true));
    if (RUNS_DATA) {{
      selectRunFromHash(false);
    }} else {{
      bindControls();
    }}
  </script>
</body>
</html>
"""


def render_badge_svg(rows: list[dict[str, Any]]) -> str:
    """Render a flat shields-style SVG status badge for README/external embeds."""
    label = "RDNA 4 vs CUDA"
    if not rows:
        value = "NO RUNS"
        color = "#64748b"
    else:
        latest = rows[-1]
        st = str(latest.get("status", "unknown")).lower()
        short_sha = latest.get("llama_cpp_short_sha", "unknown")
        if st == "green":
            value = f"GREEN · {short_sha}"
            color = "#22c55e"
        elif st == "red":
            value = f"RED · {short_sha}"
            color = "#ef4444"
        elif st == "dirty":
            value = f"DIRTY · {short_sha}"
            color = "#f59e0b"
        else:
            value = f"{st.upper()} · {short_sha}"
            color = "#64748b"

    # Estimate pixel widths cleanly (no font metrics dependency).
    label_w = max(84, int(len(label) * 6.8 + 16))
    value_w = max(72, int(len(value) * 6.8 + 16))
    total_w = label_w + value_w
    label_x = label_w / 2.0
    value_x = label_w + value_w / 2.0

    esc_label = html.escape(label)
    esc_value = html.escape(value)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="20" role="img" '
        f'aria-label="{esc_label}: {esc_value}">'
        f'<title>{esc_label}: {esc_value}</title>'
        f'<linearGradient id="s" x2="0" y2="100%">'
        f'<stop offset="0" stop-color="#bbb" stop-opacity=".1"/>'
        f'<stop offset="1" stop-opacity=".1"/>'
        f'</linearGradient>'
        f'<clipPath id="r"><rect width="{total_w}" height="20" rx="3" fill="#fff"/></clipPath>'
        f'<g clip-path="url(#r)">'
        f'<rect width="{label_w}" height="20" fill="#1e293b"/>'
        f'<rect x="{label_w}" width="{value_w}" height="20" fill="{color}"/>'
        f'<rect width="{total_w}" height="20" fill="url(#s)"/>'
        f'</g>'
        f'<g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,DejaVu Sans,sans-serif" '
        f'text-rendering="geometricPrecision" font-size="11">'
        f'<text x="{label_x:.1f}" y="14" fill="#010101" fill-opacity=".3">{esc_label}</text>'
        f'<text x="{label_x:.1f}" y="13.5">{esc_label}</text>'
        f'<text x="{value_x:.1f}" y="14" fill="#010101" fill-opacity=".3">{esc_value}</text>'
        f'<text x="{value_x:.1f}" y="13.5">{esc_value}</text>'
        f'</g></svg>\n'
    )


def render_atom_feed(rows: list[dict[str, Any]], max_entries: int = 30) -> str:
    """Render a static Atom 1.0 feed highlighting daily runs, regressions, and >+10% gains."""
    recent = list(reversed(rows[-max_entries:])) if rows else []
    updated = recent[0]["timestamp_utc"] if recent else "1970-01-01T00:00:00Z"

    entries_xml: list[str] = []
    for row in recent:
        ssha = row["llama_cpp_short_sha"]
        full_sha = row["llama_cpp_sha"]
        ts = row["timestamp_utc"]
        st = str(row.get("status", "unknown")).lower()
        regs = row.get("regressions") or []
        gains = [r for r in regs if r.get("kind") == "perf_improvement"]
        hard = [r for r in regs if r.get("kind") in ("crash", "build_fail", "perf_regression", "op_fail")]

        if st == "green" and gains:
            tag = "[GREEN +GAIN]"
        else:
            tag = f"[{st.upper()}]"
        title = f"{tag} llama.cpp {ssha}"

        summary_parts: list[str] = [f"Status: {st.upper()} (dirty={row.get('dirty', False)})."]
        if hard:
            summary_parts.append(f"Regressions/failures: {len(hard)}.")
        if gains:
            gain_str = ", ".join(
                f"{g['lane']}/{g['model_id']} {g['metric']} {g['delta_pct']:+.1f}%"
                for g in gains
            )
            summary_parts.append(f"Speedups: {gain_str}.")

        bo = row.get("backend_ops") or {}
        if bo:
            bo_str = ", ".join(
                f"{lane} {info.get('passed', '?')}/{info.get('total', '?')}"
                for lane, info in bo.items()
            )
            summary_parts.append(f"backend-ops: {bo_str}.")

        tg_notes: list[str] = []
        for mid in ("dense-7b-q4", "moe-7b-q4"):
            lanes = [e for e in row.get("lanes", []) if e.get("model_id") == mid and e.get("tg_tok_s") is not None]
            if lanes:
                vals = ", ".join(f"{e['lane'].replace('alpha-', '').replace('bravo-', '')}={e['tg_tok_s']:.1f}" for e in lanes)
                tg_notes.append(f"{mid} TG ({vals} tok/s)")
        if tg_notes:
            summary_parts.append("; ".join(tg_notes) + ".")

        entry_url = f"{PAGES_URL}/#run-{ssha}"
        entries_xml.append(
            "  <entry>\n"
            f"    <title>{html.escape(title)}</title>\n"
            f"    <id>tag:rdna4-cuda-diff,{ts[:10]}:{html.escape(row['run_id'])}</id>\n"
            f"    <updated>{html.escape(ts)}</updated>\n"
            f'    <link rel="alternate" href="{html.escape(entry_url)}"/>\n'
            f'    <link rel="related" href="https://github.com/ggml-org/llama.cpp/commit/{html.escape(full_sha)}"/>\n'
            f"    <summary>{html.escape(' '.join(summary_parts))}</summary>\n"
            "  </entry>"
        )

    entries_block = "\n".join(entries_xml)
    if entries_block:
        entries_block += "\n"
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<feed xmlns="http://www.w3.org/2005/Atom">\n'
        "  <title>RDNA 4 vs CUDA Daily Diff — llama.cpp</title>\n"
        f"  <id>{PAGES_URL}/feed.xml</id>\n"
        f"  <updated>{html.escape(updated)}</updated>\n"
        f'  <link rel="self" type="application/atom+xml" href="{PAGES_URL}/feed.xml"/>\n'
        f'  <link rel="alternate" type="text/html" href="{PAGES_URL}/"/>\n'
        "  <author><name>nathanw0821</name></author>\n"
        f"{entries_block}"
        "</feed>\n"
    )


def update_readme(readme_path: Path, table_md: str) -> None:
    if not readme_path.exists():
        return
    text = readme_path.read_text(encoding="utf-8")
    pattern = re.compile(
        re.escape(MARKER_START) + r".*?" + re.escape(MARKER_END),
        re.DOTALL,
    )
    replacement = f"{MARKER_START}\n{table_md}\n{MARKER_END}"
    if pattern.search(text):
        new_text = pattern.sub(replacement, text, count=1)
        readme_path.write_text(new_text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate docs/index.html, badge.svg, feed.xml and update README.md table.")
    parser.add_argument("--history", default="results/history.jsonl")
    parser.add_argument("--html-out", default="docs/index.html")
    parser.add_argument("--badge-out", default="", help="Optional path for SVG badge (default: <html_out dir>/badge.svg)")
    parser.add_argument("--feed-out", default="", help="Optional path for Atom feed (default: <html_out dir>/feed.xml)")
    parser.add_argument("--readme", default="README.md")
    args = parser.parse_args(argv)

    rows = load_history(Path(args.history))
    html_out = Path(args.html_out)
    html_out.parent.mkdir(parents=True, exist_ok=True)
    html_out.write_text(render_html(rows), encoding="utf-8")

    badge_out = Path(args.badge_out) if args.badge_out else html_out.parent / "badge.svg"
    badge_out.parent.mkdir(parents=True, exist_ok=True)
    badge_out.write_text(render_badge_svg(rows), encoding="utf-8")

    feed_out = Path(args.feed_out) if args.feed_out else html_out.parent / "feed.xml"
    feed_out.parent.mkdir(parents=True, exist_ok=True)
    feed_out.write_text(render_atom_feed(rows), encoding="utf-8")

    update_readme(Path(args.readme), render_markdown_summary(rows))
    print(f"REPORT OK: {html_out}, {badge_out}, {feed_out} ({len(rows)} row(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
