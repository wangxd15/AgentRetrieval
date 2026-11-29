#!/usr/bin/env python3
"""Generate frontier-lab style 6x6 SVG benchmark chart for AgentRetrieval."""

from __future__ import annotations

from html import escape
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT / "docs" / "assets"

_BAR_FILLS = {
    "ours": "url(#arOursGrad)",
    "oss": "url(#ossGrad)",
    "closed": "url(#closedGrad)",
    "ref": "url(#refGrad)",
}

_LABEL_COLORS = {
    "ours": "#0369a1",
    "oss": "#475569",
    "closed": "#c2410c",
    "ref": "#64748b",
}


def generate_benchmark_sota_svg(out_path: Path) -> None:
    """Render high-density 2x3 grouped-bar chart (1 Ours + 5 baselines per panel)."""
    panels = [
        {
            "title": "EnterpriseRAG-Bench (n=200, 512K docs)",
            "metric": "Official Overall Score (sum C_i*P_i / N)",
            "sub": "511,958 docs · OffLLM 87.5% · Pass 89.0% · -36% tok",
            "bars": [
                ("Ours", "Dense-Free", 83.28, "ours"),
                ("PipesHub", "OSS KG", 93.24, "oss"),
                ("Neurond", "Closed", 92.74, "closed"),
                ("HydraDB", "Closed", 88.70, "closed"),
                ("Onyx", "OSS", 72.40, "oss"),
                ("OpenAI", "Closed", 61.03, "closed"),
            ],
        },
        {
            "title": "LoCoMo (n=150, Unseen Holdout)",
            "metric": "Audited Cat 1-4 J-Score (%)",
            "sub": "LoCoMo_refined (n=146): All-5 91.1% · 100Q 91.3%",
            "bars": [
                ("Ours", "Dense-Free", 89.11, "ours"),
                ("Linger", "OSS", 95.00, "oss"),
                ("Zep", "Closed", 94.70, "closed"),
                ("EverOS", "OSS", 94.61, "oss"),
                ("Hindsight", "OSS KG", 89.61, "oss"),
                ("MemGPT", "OSS", 74.00, "oss"),
            ],
        },
        {
            "title": "HERB (n=150, Unseen)",
            "metric": "Content Quality Score (0-100)",
            "sub": "Pass 90.7% · OffLLM 84.7% · Nugget Rec 90.3%",
            "bars": [
                ("Ours", "Dense-Free", 77.36, "ours"),
                ("Gem-2.5F", "Closed LC", 76.55, "closed"),
                ("CM (Top)", "Closed", 69.97, "closed"),
                ("Oracle", "Gold Ref", 66.90, "ref"),
                ("CM (5.5)", "Closed", 64.37, "closed"),
                ("Raw (5.5)", "Closed", 62.31, "closed"),
            ],
        },
        {
            "title": "WixQA (n=150, Unseen)",
            "metric": "LLM-as-a-Judge Accuracy / Factuality (%)",
            "sub": "Expert 95.8% · Sim 83.5% · CorpusMap Quality 71.7",
            "bars": [
                ("Ours", "Dense-Free", 89.33, "ours"),
                ("E5+4o", "Exp Dense", 85.00, "closed"),
                ("BM25+4o", "Exp OSS", 83.00, "oss"),
                ("E5+4o", "Sim Dense", 77.00, "closed"),
                ("BM25+4o", "Sim OSS", 76.00, "oss"),
                ("CM (Sol)", "WixQA-79", 72.78, "closed"),
            ],
        },
        {
            "title": "LongMemEval-S (n=150, Unseen)",
            "metric": "Overall QA Accuracy (%)",
            "sub": "Cleaned holdout · Pass 86.7% · Disc Recall 100%",
            "bars": [
                ("Ours", "Dense-Free", 88.00, "ours"),
                ("Hindsight", "OSS KG", 94.60, "oss"),
                ("Mem0", "OSS Dense", 94.40, "oss"),
                ("EverOS", "OSS", 94.00, "oss"),
                ("Zep", "Closed", 90.20, "closed"),
                ("Mastra", "OSS", 84.23, "oss"),
            ],
        },
        {
            "title": "MuSiQue (n=150, v2.0.0 TS Engine)",
            "metric": "Answer F1 (0-100, LLM-Wiki Table 1)",
            "sub": "150Q: F1 71.4 / Acc 82.0% · 80Q: F1 77.4 / EM 69.4",
            "bars": [
                ("Ours", "Dense-Free", 71.40, "ours"),
                ("LLM-Wiki", "OSS Wiki", 73.90, "oss"),
                ("LightRAG", "OSS Graph", 65.90, "oss"),
                ("HippoRAG2", "OSS Graph", 62.40, "oss"),
                ("GraphRAG", "OSS Graph", 58.20, "oss"),
                ("RAPTOR", "OSS Tree", 52.20, "oss"),
            ],
        },
    ]

    width, height = 1440, 820
    card_w, card_h = 444, 330
    col_gap, row_gap = 24, 22
    start_x, start_y = 30, 98

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="AgentRetrieval (Dense-Free) vs Open-Source and Closed SOTA Baselines">',
        "  <defs>",
        '    <linearGradient id="arOursGrad" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#38bdf8"/>',
        '      <stop offset="100%" stop-color="#0284c7"/>',
        "    </linearGradient>",
        '    <linearGradient id="ossGrad" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#64748b"/>',
        '      <stop offset="100%" stop-color="#475569"/>',
        "    </linearGradient>",
        '    <linearGradient id="closedGrad" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#fb923c"/>',
        '      <stop offset="100%" stop-color="#ea580c"/>',
        "    </linearGradient>",
        '    <linearGradient id="refGrad" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#cbd5e1"/>',
        '      <stop offset="100%" stop-color="#94a3b8"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>',
        '  <text x="30" y="34" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" font-size="22" font-weight="700" fill="#0f172a">AgentRetrieval vs. Open-Source &amp; Closed SOTA Baselines</text>',
        '  <text x="30" y="55" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" font-size="13" fill="#475569">One universal Dense-Free agent (950Q: gpt-6.1-terra + adaptive_hybrid + jev-1.14.0) vs. 5 published SOTA baselines per benchmark</text>',
        # Clean 4-item high-contrast legend at y=69..79
        '  <rect x="30" y="69" width="12" height="12" rx="3" fill="url(#arOursGrad)"/>',
        '  <text x="48" y="79" font-family="Inter, -apple-system, sans-serif" font-size="12.2" font-weight="700" fill="#0369a1">Ours (Dense-Free Agent)</text>',
        '  <rect x="234" y="69" width="12" height="12" rx="3" fill="url(#ossGrad)"/>',
        '  <text x="252" y="79" font-family="Inter, -apple-system, sans-serif" font-size="12.2" font-weight="600" fill="#475569">Open-Source Baseline</text>',
        '  <rect x="424" y="69" width="12" height="12" rx="3" fill="url(#closedGrad)"/>',
        '  <text x="442" y="79" font-family="Inter, -apple-system, sans-serif" font-size="12.2" font-weight="600" fill="#c2410c">Closed / Dense SOTA</text>',
        '  <rect x="614" y="69" width="12" height="12" rx="3" fill="url(#refGrad)"/>',
        '  <text x="632" y="79" font-family="Inter, -apple-system, sans-serif" font-size="12.2" font-weight="600" fill="#64748b">Oracle / Reference</text>',
    ]

    for idx, panel in enumerate(panels):
        row = idx // 3
        col = idx % 3
        cx0 = start_x + col * (card_w + col_gap)
        cy0 = start_y + row * (card_h + row_gap)

        parts.append(
            f'  <rect x="{cx0}" y="{cy0}" width="{card_w}" height="{card_h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'  <text x="{cx0 + 18}" y="{cy0 + 25}" font-family="Inter, -apple-system, sans-serif" font-size="14.2" font-weight="700" fill="#0f172a">{escape(str(panel["title"]))}</text>'
        )
        parts.append(
            f'  <text x="{cx0 + 18}" y="{cy0 + 43}" font-family="Inter, -apple-system, sans-serif" font-size="11.4" font-weight="600" fill="#0284c7">{escape(str(panel["metric"]))}</text>'
        )
        parts.append(
            f'  <text x="{cx0 + 18}" y="{cy0 + 59}" font-family="Inter, -apple-system, sans-serif" font-size="10.2" fill="#64748b">{escape(str(panel["sub"]))}</text>'
        )

        plot_l = cx0 + 38
        plot_r = cx0 + 428
        plot_w = plot_r - plot_l
        plot_t = cy0 + 78
        plot_b = cy0 + 272
        plot_h = plot_b - plot_t

        def y_pos(val: float) -> float:
            clamped = min(max(val, 0.0), 105.0)
            return plot_t + plot_h * (1.0 - clamped / 105.0)

        for tick in (0, 25, 50, 75, 100):
            yy = y_pos(float(tick))
            if tick == 0:
                parts.append(
                    f'  <line x1="{plot_l}" y1="{yy:.1f}" x2="{plot_r}" y2="{yy:.1f}" stroke="#cbd5e1" stroke-width="1.2"/>'
                )
            else:
                parts.append(
                    f'  <line x1="{plot_l}" y1="{yy:.1f}" x2="{plot_r}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="3 3"/>'
                )
            parts.append(
                f'  <text x="{plot_l - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="9.8" fill="#94a3b8">{tick}</text>'
            )

        bars = panel["bars"]
        n_bars = len(bars)
        slot_w = plot_w / n_bars
        bar_w = 34 if n_bars >= 6 else (42 if n_bars <= 4 else 38)
        base_y = y_pos(0.0)

        for b_idx, (lbl1, lbl2, val, kind) in enumerate(bars):
            bx_c = plot_l + slot_w * (b_idx + 0.5)
            bx = bx_c - bar_w / 2
            by = y_pos(float(val))
            bh = base_y - by
            parts.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="4" fill="{_BAR_FILLS[kind]}"/>'
            )
            parts.append(
                f'  <text x="{bx_c:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="10.2" font-weight="700" fill="{_LABEL_COLORS[kind]}">{float(val):.2f}</text>'
            )
            parts.append(
                f'  <text x="{bx_c:.1f}" y="{base_y + 16:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="9.5" font-weight="700" fill="#0f172a">{escape(lbl1)}</text>'
            )
            parts.append(
                f'  <text x="{bx_c:.1f}" y="{base_y + 29:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="8.4" fill="{_LABEL_COLORS[kind]}">{escape(lbl2)}</text>'
            )

    parts.append(
        f'  <text x="{width - 30}" y="{height - 14}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="10" fill="#64748b">Reference only (non-authoritative): Ours runs gpt-6.1-terra on n=950 subsets (150x5 + 200 EnterpriseRAG); baselines differ in full splits, subsets, and models (e.g. GPT-4o, GPT-4.1-mini, GPT-5.5).</text>'
    )
    parts.append("</svg>\n")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    b_svg = ASSETS_DIR / "benchmark_sota_comparison.svg"
    generate_benchmark_sota_svg(b_svg)
    ET.fromstring(b_svg.read_text(encoding="utf-8"))
    print(f"Generated & validated SVG: {b_svg.relative_to(ROOT)} ({b_svg.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
