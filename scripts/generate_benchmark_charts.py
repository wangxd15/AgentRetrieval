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


def _common_defs() -> list[str]:
    return [
        "  <defs>",
        '    <linearGradient id="arOursGrad" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#38bdf8"/>',
        '      <stop offset="100%" stop-color="#0284c7"/>',
        "    </linearGradient>",
        '    <linearGradient id="arCyanGrad" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#67e8f9"/>',
        '      <stop offset="100%" stop-color="#0891b2"/>',
        "    </linearGradient>",
        '    <linearGradient id="arHorizOurs" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#38bdf8"/>',
        '      <stop offset="100%" stop-color="#0284c7"/>',
        "    </linearGradient>",
        '    <linearGradient id="ossGrad" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#64748b"/>',
        '      <stop offset="100%" stop-color="#475569"/>',
        "    </linearGradient>",
        '    <linearGradient id="ossHorizGrad" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#94a3b8"/>',
        '      <stop offset="100%" stop-color="#64748b"/>',
        "    </linearGradient>",
        '    <linearGradient id="closedGrad" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#fb923c"/>',
        '      <stop offset="100%" stop-color="#ea580c"/>',
        "    </linearGradient>",
        '    <linearGradient id="refGrad" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#cbd5e1"/>',
        '      <stop offset="100%" stop-color="#94a3b8"/>',
        "    </linearGradient>",
        '    <linearGradient id="gainGrad" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#10b981"/>',
        '      <stop offset="100%" stop-color="#059669"/>',
        "    </linearGradient>",
        '    <linearGradient id="p99Grad" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#6366f1"/>',
        '      <stop offset="100%" stop-color="#4338ca"/>',
        "    </linearGradient>",
        '    <linearGradient id="p99GreyGrad" x1="0" y1="0" x2="0" y2="1">',
        '      <stop offset="0%" stop-color="#64748b"/>',
        '      <stop offset="100%" stop-color="#334155"/>',
        "    </linearGradient>",
        "  </defs>",
    ]


def _pill(
    parts: list[str],
    cx: float,
    cy: float,
    text: str,
    fill: str = "#ecfdf5",
    stroke: str = "#6ee7b7",
    text_color: str = "#047857",
    w: float | None = None,
    h: float = 18.0,
    font_size: float = 9.5,
) -> None:
    pw = w if w is not None else max(42.0, len(text) * 6.1 + 12.0)
    px = cx - pw / 2.0
    py = cy - h / 2.0
    parts.append(
        f'  <rect x="{px:.1f}" y="{py:.1f}" width="{pw:.1f}" height="{h:.1f}" rx="{h / 2.0:.1f}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
    )
    parts.append(
        f'  <text x="{cx:.1f}" y="{cy + font_size * 0.35:.1f}" text-anchor="middle" '
        f'font-family="Inter, -apple-system, sans-serif" font-size="{font_size}" font-weight="700" '
        f'fill="{text_color}">{escape(text)}</text>'
    )


def _draw_horizontal_before_after_card(
    parts: list[str],
    x0: float,
    y0: float,
    w: float,
    h: float,
    title: str,
    subtitle: str,
    rows: list[tuple[str, str, str, float, str]],
    footer: str | None = None,
) -> None:
    """Render clean row-normalized before/after bars with exact values + bold green delta pill.

    rows item: (label, base_val_str, ours_val_str, ours_frac_of_base, gain_pill)
    """
    parts.append(
        f'  <rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>'
    )
    parts.append(
        f'  <text x="{x0 + 22}" y="{y0 + 27}" font-family="Inter, -apple-system, sans-serif" '
        f'font-size="14.5" font-weight="700" fill="#0f172a">{escape(title)}</text>'
    )
    parts.append(
        f'  <text x="{x0 + 22}" y="{y0 + 45}" font-family="Inter, -apple-system, sans-serif" '
        f'font-size="11.2" font-weight="600" fill="#0284c7">{escape(subtitle)}</text>'
    )

    area_top = y0 + 62
    area_bottom = y0 + h - (32 if footer else 16)
    row_pitch = (area_bottom - area_top) / max(1, len(rows))
    bar_x = x0 + 22
    pill_cx = x0 + w - 58
    bar_max_w = w - 210

    for i, (lbl, base_str, ours_str, frac, gain) in enumerate(rows):
        ry = area_top + i * row_pitch
        parts.append(
            f'  <text x="{bar_x}" y="{ry + 12:.1f}" font-family="Inter, -apple-system, sans-serif" '
            f'font-size="11.2" font-weight="700" fill="#1e293b">{escape(lbl)}</text>'
        )
        # Baseline full bar (normalized per row to 100%)
        y_base = ry + 18
        parts.append(
            f'  <rect x="{bar_x:.1f}" y="{y_base:.1f}" width="{bar_max_w:.1f}" height="10" rx="3" fill="url(#ossHorizGrad)"/>'
        )
        parts.append(
            f'  <text x="{bar_x + bar_max_w + 8:.1f}" y="{y_base + 8.5:.1f}" font-family="Inter, -apple-system, sans-serif" '
            f'font-size="9.6" font-weight="600" fill="#475569">{escape(base_str)}</text>'
        )
        # Ours bar
        y_ours = ry + 32
        ow = max(6.0, min(bar_max_w, bar_max_w * frac))
        parts.append(
            f'  <rect x="{bar_x:.1f}" y="{y_ours:.1f}" width="{ow:.1f}" height="11" rx="3" fill="url(#arHorizOurs)"/>'
        )
        parts.append(
            f'  <text x="{bar_x + ow + 8:.1f}" y="{y_ours + 9:.1f}" font-family="Inter, -apple-system, sans-serif" '
            f'font-size="10.2" font-weight="700" fill="#0369a1">{escape(ours_str)}</text>'
        )
        # Speedup / savings pill
        _pill(parts, pill_cx, y_base + 11.0, gain, w=72.0, h=22.0, font_size=10.2)

    if footer:
        parts.append(
            f'  <text x="{x0 + 22}" y="{y0 + h - 13:.1f}" font-family="Inter, -apple-system, sans-serif" '
            f'font-size="10" fill="#64748b">{escape(footer)}</text>'
        )


def generate_efficiency_speedup_svg(out_path: Path) -> None:
    """Render 2x2 visual chart for v1.1.0 -> v2.0.0 token savings, 512K speedup & TS startup/query gains."""
    width, height = 1440, 760
    card_w, card_h = 678, 302
    col_gap, row_gap = 24, 22
    start_x, start_y = 30, 96

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="img" aria-label="AgentRetrieval v1.1.0 to v2.0.0 Token Savings and Speedup">',
        *_common_defs(),
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>',
        '  <text x="30" y="34" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" font-size="22" font-weight="700" fill="#0f172a">AgentRetrieval v1.1.0 → v2.0.0: Token Efficiency &amp; Runtime Speedup</text>',
        '  <text x="30" y="55" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" font-size="13" fill="#475569">Same 630Q apples-to-apples comparison (gpt-6.1-terra): Batch Preview/Read token savings, 512K search speedup &amp; zero-Python TS N-API gains</text>',
        '  <rect x="30" y="68" width="12" height="12" rx="3" fill="url(#ossGrad)"/>',
        '  <text x="48" y="78" font-family="Inter, -apple-system, sans-serif" font-size="12" font-weight="600" fill="#475569">v1.1.0 / Python Daemon Baseline</text>',
        '  <rect x="285" y="68" width="12" height="12" rx="3" fill="url(#arOursGrad)"/>',
        '  <text x="303" y="78" font-family="Inter, -apple-system, sans-serif" font-size="12" font-weight="700" fill="#0369a1">v1.2.0 / v2.0.0 (TS + C++17 N-API)</text>',
        '  <rect x="548" y="68" width="16" height="12" rx="6" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>',
        '  <text x="570" y="78" font-family="Inter, -apple-system, sans-serif" font-size="12" font-weight="700" fill="#047857">Verified Savings / Speedup Multiplier</text>',
    ]

    # Panel 1 (Top-Left): Avg Tokens per Query (Same 630Q)
    p1x, p1y = start_x, start_y
    parts.append(
        f'  <rect x="{p1x}" y="{p1y}" width="{card_w}" height="{card_h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>'
    )
    parts.append(
        f'  <text x="{p1x + 22}" y="{p1y + 27}" font-family="Inter, -apple-system, sans-serif" font-size="14.5" font-weight="700" fill="#0f172a">Avg Tokens per Query (Same 630Q, Lower is Better)</text>'
    )
    parts.append(
        f'  <text x="{p1x + 22}" y="{p1y + 45}" font-family="Inter, -apple-system, sans-serif" font-size="11.2" font-weight="600" fill="#0284c7">Batch Preview/Read (K=20, M=8) cuts total LLM tokens by -19.5% to -33.3% (-36.3% on 950Q 512K)</text>'
    )

    plot_l, plot_r = p1x + 52, p1x + card_w - 22
    plot_t, plot_b = p1y + 68, p1y + card_h - 36
    plot_h = plot_b - plot_t
    y_max = 205.0

    def y_tok(val_k: float) -> float:
        return plot_t + plot_h * (1.0 - min(max(val_k, 0.0), y_max) / y_max)

    for tick in (0, 50, 100, 150, 200):
        yy = y_tok(float(tick))
        stroke = "#cbd5e1" if tick == 0 else "#e2e8f0"
        dash = "" if tick == 0 else ' stroke-dasharray="3 3"'
        parts.append(f'  <line x1="{plot_l}" y1="{yy:.1f}" x2="{plot_r}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        parts.append(f'  <text x="{plot_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="9.8" fill="#94a3b8">{tick}K</text>')

    tok_groups = [
        ("512K (150Q)", 132.7, 88.4, "↓ 33.3%"),
        ("HERB (100Q)", 159.3, 113.7, "↓ 28.6%"),
        ("MuSiQue (80Q)", 107.1, 75.8, "↓ 29.2%"),
        ("LongMem (100Q)", 81.2, 60.1, "↓ 26.0%"),
        ("LoCoMo (100Q)", 83.2, 62.2, "↓ 25.2%"),
        ("WixQA (100Q)", 95.3, 76.7, "↓ 19.5%"),
    ]
    slot_w = (plot_r - plot_l) / len(tok_groups)
    bw = 26.0
    gap = 5.0
    base_y = y_tok(0.0)
    for idx, (lbl, v11, v20, delta) in enumerate(tok_groups):
        xc = plot_l + slot_w * (idx + 0.5)
        x1 = xc - bw - gap / 2.0
        x2 = xc + gap / 2.0
        y1 = y_tok(v11)
        y2 = y_tok(v20)
        parts.append(f'  <rect x="{x1:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{base_y - y1:.1f}" rx="4" fill="url(#ossGrad)"/>')
        parts.append(f'  <text x="{x1 + bw / 2:.1f}" y="{y1 - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="9.0" font-weight="600" fill="#475569">{v11:.1f}K</text>')
        parts.append(f'  <rect x="{x2:.1f}" y="{y2:.1f}" width="{bw:.1f}" height="{base_y - y2:.1f}" rx="4" fill="url(#arOursGrad)"/>')
        parts.append(f'  <text x="{x2 + bw / 2:.1f}" y="{y2 - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="9.2" font-weight="700" fill="#0369a1">{v20:.1f}K</text>')
        _pill(parts, xc, min(y1, y2) - 25.0, delta, w=56.0, h=17.0, font_size=9.2)
        parts.append(f'  <text x="{xc:.1f}" y="{base_y + 17:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="10.0" font-weight="700" fill="#0f172a">{escape(lbl)}</text>')

    # Panel 2 (Top-Right): EnterpriseRAG-512K Speedup Breakdown
    _draw_horizontal_before_after_card(
        parts,
        start_x + card_w + col_gap,
        start_y,
        card_w,
        card_h,
        "EnterpriseRAG-512K (1.11M Chunks) Speedup Breakdown",
        "Bottleneck Eliminated: SearchDaemon fell from 68.5% -> 23.0% of E2E wall clock",
        [
            ("Sparse Index Top-50 (1.11M)", "~510 ms (Zvec)", "10.9 ms (ARSPINV1 C++17)", 10.9 / 510.0, "↑ 46.8×"),
            ("Local 512K Search (no JEV)", "19.07 s (Seq)", "1.13 s (ARSPINV1 + Hoist)", 1.13 / 19.07, "↑ 16.9×"),
            ("Live SearchDaemon (+JEV, n=150)", "65.30 s (v1.1.0)", "13.54 s (13.42s on n=200)", 13.54 / 65.30, "↑ 4.82×"),
            ("E2E Query Wall Clock (n=150)", "95.3 s (v1.1.0)", "63.5 s (58.4s on n=200)", 63.5 / 95.3, "↓ 33.4%"),
        ],
    )

    # Panel 3 (Bottom-Left): v2.0.0 Native TS+N-API Cold Startup
    _draw_horizontal_before_after_card(
        parts,
        start_x,
        start_y + card_h + row_gap,
        card_w,
        card_h,
        "v2.0.0 Native TS + C++17 N-API vs. Python: Cold Startup",
        "Zero Python/PyTorch cold import overhead (~6–7s saved per process start)",
        [
            ("LoCoMo (4,573 chunks)", "7,561 ms (Python)", "309 ms (TS+N-API)", 309.0 / 7561.0, "↑ 24.5×"),
            ("MuSiQue (15,141 chunks)", "7,819 ms (Python)", "1,459 ms (TS+N-API)", 1459.0 / 7819.0, "↑ 5.36×"),
            ("EnterpriseRAG-512K (1.11M)", "27,973 ms (Python)", "23,643 ms (TS+N-API)", 23643.0 / 27973.0, "↑ 1.18×"),
        ],
        footer="Includes open_snapshot(preload_sparse=true); 512K startup is I/O-bound scanning 9.2 GiB spatial.sqlite.",
    )

    # Panel 4 (Bottom-Right): v2.0.0 Native TS+N-API Warm Query Latency
    _draw_horizontal_before_after_card(
        parts,
        start_x + card_w + col_gap,
        start_y + card_h + row_gap,
        card_w,
        card_h,
        "v2.0.0 Native TS + C++17 N-API vs. Python: Warm Query Latency",
        "100% parity (125/125 WordPiece & SAG2, 20/20 512K Top-50, 100% Top-15 E2E)",
        [
            ("MuSiQue Multi-Profile Mean", "447.6 ms (Python)", "78.0 ms (TS+N-API)", 78.0 / 447.6, "↑ 5.74×"),
            ("LoCoMo Multi-Profile Mean", "154.4 ms (Python)", "75.0 ms (TS+N-API)", 75.0 / 154.4, "↑ 2.06×"),
            ("512K Neural Sparse Search", "965.6 ms (Python)", "471.8 ms (TS+N-API)", 471.8 / 965.6, "↑ 2.05×"),
            ("512K Statistical BM25 Search", "767.2 ms (Python)", "661.8 ms (TS+N-API)", 661.8 / 767.2, "↑ 1.16×"),
        ],
    )

    parts.append(
        f'  <text x="{width - 30}" y="{height - 12}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="10" fill="#64748b">Horizontal bars in Panels 2–4 normalize each row to 100% of its baseline so cross-scale speedups (1.16x to 46.8x) remain legible.</text>'
    )
    parts.append("</svg>\n")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def generate_v21_sparse_engine_svg(out_path: Path) -> None:
    """Render 2x2 visual chart for v2.1.0 Zero-PyTorch CUDA & AVX2 CPU Learned Sparse Engine."""
    width, height = 1440, 760
    card_w, card_h = 678, 302
    col_gap, row_gap = 24, 22
    start_x, start_y = 30, 96

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="img" aria-label="AgentRetrieval v2.1.0 Zero-PyTorch Learned Sparse Engine Benchmarks">',
        *_common_defs(),
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>',
        '  <text x="30" y="34" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" font-size="22" font-weight="700" fill="#0f172a">AgentRetrieval v2.1.0: Zero-PyTorch Learned Sparse Engine (CUDA &amp; CPU)</text>',
        '  <text x="30" y="55" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" font-size="13" fill="#475569">opensearch-neural-sparse-encoding-multilingual-v1 · Custom Tensor Core FlashAttn + L2-Tiled MLM (RTX 4070 SUPER) &amp; AVX2/F16C CPU</text>',
        '  <rect x="30" y="68" width="12" height="12" rx="3" fill="url(#ossGrad)"/>',
        '  <text x="48" y="78" font-family="Inter, -apple-system, sans-serif" font-size="12" font-weight="600" fill="#475569">PyTorch Baseline</text>',
        '  <rect x="180" y="68" width="12" height="12" rx="3" fill="url(#arOursGrad)"/>',
        '  <text x="198" y="78" font-family="Inter, -apple-system, sans-serif" font-size="12" font-weight="700" fill="#0369a1">v2.1.0 Zero-PyTorch Engine</text>',
        '  <rect x="385" y="68" width="12" height="12" rx="3" fill="url(#arCyanGrad)"/>',
        '  <text x="403" y="78" font-family="Inter, -apple-system, sans-serif" font-size="12" font-weight="600" fill="#0e7490">v2.1.0 E2E (incl. Tokenize+H2D/D2H)</text>',
        '  <rect x="655" y="68" width="16" height="12" rx="6" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1"/>',
        '  <text x="677" y="78" font-family="Inter, -apple-system, sans-serif" font-size="12" font-weight="700" fill="#047857">Speedup / Memory Saved</text>',
    ]

    # Panel 1 (Top-Left): Single-Sample (B=1) GPU Latency (ms, Lower is Better)
    p1x, p1y = start_x, start_y
    parts.append(f'  <rect x="{p1x}" y="{p1y}" width="{card_w}" height="{card_h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    parts.append(f'  <text x="{p1x + 22}" y="{p1y + 27}" font-family="Inter, -apple-system, sans-serif" font-size="14.5" font-weight="700" fill="#0f172a">Single-Sample (B=1) Latency on RTX 4070 SUPER (ms, Lower is Better)</text>')
    parts.append(f'  <text x="{p1x + 22}" y="{p1y + 45}" font-family="Inter, -apple-system, sans-serif" font-size="11.2" font-weight="600" fill="#0284c7">Bucketed CUDA Graphs eliminate Python eager overhead (47%–67% Physical SOL · FP32 cos=0.9999+)</text>')

    p1_l, p1_r, p1_t, p1_b = p1x + 48, p1x + card_w - 24, p1y + 70, p1y + card_h - 38
    p1_h = p1_b - p1_t
    def y_b1(v: float) -> float:
        return p1_t + p1_h * (1.0 - min(max(v, 0.0), 30.0) / 30.0)

    for tk in (0, 5, 10, 15, 20, 25):
        yy = y_b1(float(tk))
        parts.append(f'  <line x1="{p1_l}" y1="{yy:.1f}" x2="{p1_r}" y2="{yy:.1f}" stroke="{"#cbd5e1" if tk==0 else "#e2e8f0"}" stroke-width="1" {"" if tk==0 else "stroke-dasharray=\"3 3\""}/>')
        parts.append(f'  <text x="{p1_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="9.8" fill="#94a3b8">{tk}ms</text>')

    b1_data = [
        ("L=64 (SOL 0.66ms)", 24.10, 1.76, 1.42, "↑ 17.0× GPU"),
        ("L=256 (SOL 1.18ms)", 18.44, 2.94, 2.17, "↑ 8.5× GPU"),
        ("L=512 (SOL 2.43ms)", 22.27, 5.13, 3.65, "↑ 6.1× GPU"),
    ]
    slot1 = (p1_r - p1_l) / len(b1_data)
    bw1 = 36.0
    gap1 = 8.0
    by0 = y_b1(0.0)
    for i, (lbl, pt, e2e, gpu, pill_txt) in enumerate(b1_data):
        xc = p1_l + slot1 * (i + 0.5)
        x_pt = xc - 1.5 * bw1 - gap1
        x_e2e = xc - 0.5 * bw1
        x_gpu = xc + 0.5 * bw1 + gap1
        for bx, val, grad, col, tag in [
            (x_pt, pt, "url(#ossGrad)", "#475569", "PyTorch"),
            (x_e2e, e2e, "url(#arCyanGrad)", "#0e7490", "E2E"),
            (x_gpu, gpu, "url(#arOursGrad)", "#0369a1", "GPU"),
        ]:
            yy = y_b1(val)
            parts.append(f'  <rect x="{bx:.1f}" y="{yy:.1f}" width="{bw1:.1f}" height="{max(3.0, by0 - yy):.1f}" rx="4" fill="{grad}"/>')
            parts.append(f'  <text x="{bx + bw1/2:.1f}" y="{yy - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="9.5" font-weight="700" fill="{col}">{val:.2f}</text>')
        y_e2e = y_b1(e2e)
        y_gpu = y_b1(gpu)
        _pill(parts, (x_e2e + x_gpu + bw1) / 2.0, min(y_e2e, y_gpu) - 27.0, pill_txt, w=76.0, h=18.0, font_size=8.8)
        parts.append(f'  <text x="{xc:.1f}" y="{by0 + 18:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="10.5" font-weight="700" fill="#0f172a">{escape(lbl)}</text>')

    # Panel 2 (Top-Right): Batched Throughput E2E (chunks/s, Higher is Better)
    p2x, p2y = start_x + card_w + col_gap, start_y
    parts.append(f'  <rect x="{p2x}" y="{p2y}" width="{card_w}" height="{card_h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    parts.append(f'  <text x="{p2x + 22}" y="{p2y + 27}" font-family="Inter, -apple-system, sans-serif" font-size="14.5" font-weight="700" fill="#0f172a">Batched Throughput on RTX 4070 SUPER (chunks/s E2E, Higher is Better)</text>')
    parts.append(f'  <text x="{p2x + 22}" y="{p2y + 45}" font-family="Inter, -apple-system, sans-serif" font-size="11.2" font-weight="600" fill="#0284c7">Packed Varlen (0% PAD): ↑ 3.0×–3.8× E2E · GPU up to 763 ch/s (77.6% SOL) · FP32 cos=0.99989</text>')

    p2_l, p2_r, p2_t, p2_b = p2x + 50, p2x + card_w - 22, p2y + 70, p2y + card_h - 38
    p2_h = p2_b - p2_t
    def y_tp(v: float) -> float:
        return p2_t + p2_h * (1.0 - min(max(v, 0.0), 720.0) / 720.0)

    for tk in (0, 200, 400, 600):
        yy = y_tp(float(tk))
        parts.append(f'  <line x1="{p2_l}" y1="{yy:.1f}" x2="{p2_r}" y2="{yy:.1f}" stroke="{"#cbd5e1" if tk==0 else "#e2e8f0"}" stroke-width="1" {"" if tk==0 else "stroke-dasharray=\"3 3\""}/>')
        parts.append(f'  <text x="{p2_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="9.8" fill="#94a3b8">{tk}</text>')

    tp_data = [
        ("B=8", 155.7, 592.9, "↑ 3.8×"),
        ("B=32", 178.1, 589.7, "↑ 3.3×"),
        ("B=64", 179.7, 576.4, "↑ 3.2×"),
        ("B=128", 183.2, 539.2, "↑ 3.0×"),
        ("B=256", 182.2, 542.9, "↑ 3.0×"),
        ("B=512", 163.8, 571.5, "↑ 3.5×"),
        ("B=1024", 0.0, 560.2, "↑ Zero OOM"),
    ]
    slot2 = (p2_r - p2_l) / len(tp_data)
    bw2 = 24.0
    gap2 = 4.0
    by2 = y_tp(0.0)
    for i, (lbl, pt, ours, badge) in enumerate(tp_data):
        xc = p2_l + slot2 * (i + 0.5)
        x1 = xc - bw2 - gap2 / 2.0
        x2 = xc + gap2 / 2.0
        y2 = y_tp(ours)
        if pt > 0:
            y1 = y_tp(pt)
            parts.append(f'  <rect x="{x1:.1f}" y="{y1:.1f}" width="{bw2:.1f}" height="{by2 - y1:.1f}" rx="4" fill="url(#ossGrad)"/>')
            parts.append(f'  <text x="{x1 + bw2/2:.1f}" y="{y1 - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="8.8" font-weight="600" fill="#475569">{pt:.0f}</text>')
        else:
            parts.append(f'  <rect x="{x1:.1f}" y="{by2 - 26:.1f}" width="{bw2:.1f}" height="26" rx="4" fill="#fff7ed" stroke="#ea580c" stroke-width="1" stroke-dasharray="3 2"/>')
            parts.append(f'  <text x="{x1 + bw2/2:.1f}" y="{by2 - 9:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="8.5" font-weight="700" fill="#c2410c">OOM</text>')
        parts.append(f'  <rect x="{x2:.1f}" y="{y2:.1f}" width="{bw2:.1f}" height="{by2 - y2:.1f}" rx="4" fill="url(#arOursGrad)"/>')
        parts.append(f'  <text x="{x2 + bw2/2:.1f}" y="{y2 - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="9.0" font-weight="700" fill="#0369a1">{ours:.0f}</text>')
        _pill(parts, xc, y2 - 25.0, badge, w=(62.0 if "OOM" in badge else 48.0), h=17.0, font_size=8.8)
        parts.append(f'  <text x="{xc:.1f}" y="{by2 + 17:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="10.0" font-weight="700" fill="#0f172a">{lbl}</text>')

    # Panel 3 (Bottom-Left): Peak GPU VRAM Across Batch Sizes (MiB, Lower is Better)
    p3x, p3y = start_x, start_y + card_h + row_gap
    parts.append(f'  <rect x="{p3x}" y="{p3y}" width="{card_w}" height="{card_h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    parts.append(f'  <text x="{p3x + 22}" y="{p3y + 27}" font-family="Inter, -apple-system, sans-serif" font-size="14.5" font-weight="700" fill="#0f172a">Peak GPU VRAM Footprint (MiB, Lower is Better)</text>')
    parts.append(f'  <text x="{p3x + 22}" y="{p3y + 45}" font-family="Inter, -apple-system, sans-serif" font-size="11.2" font-weight="600" fill="#0284c7">L2-Tiled MLM + Online Segment-Max keeps VRAM flat at 636 MiB (↓ 93.6% / 15.5× less @ B=512)</text>')

    p3_l, p3_r, p3_t, p3_b = p3x + 56, p3x + card_w - 22, p3y + 72, p3y + card_h - 38
    p3_h = p3_b - p3_t
    def y_vram(v: float) -> float:
        return p3_t + p3_h * (1.0 - min(max(v, 0.0), 11500.0) / 11500.0)

    for tk, tlbl in [(0, "0"), (2500, "2.5G"), (5000, "5G"), (7500, "7.5G"), (10000, "10G")]:
        yy = y_vram(float(tk))
        parts.append(f'  <line x1="{p3_l}" y1="{yy:.1f}" x2="{p3_r}" y2="{yy:.1f}" stroke="{"#cbd5e1" if tk==0 else "#e2e8f0"}" stroke-width="1" {"" if tk==0 else "stroke-dasharray=\"3 3\""}/>')
        parts.append(f'  <text x="{p3_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="9.8" fill="#94a3b8">{tlbl}</text>')

    vram_data = [
        ("B=8", 1788, 636),
        ("B=32", 2220, 636),
        ("B=64", 2640, 636),
        ("B=128", 3794, 636),
        ("B=256", 6100, 636),
        ("B=512", 9880, 636),
        ("B=1024", 11200, 636),  # OOM marker
    ]
    slot3 = (p3_r - p3_l) / len(vram_data)
    by3 = y_vram(0.0)
    for i, (lbl, pt_mib, our_mib) in enumerate(vram_data):
        xc = p3_l + slot3 * (i + 0.5)
        x1 = xc - bw2 - gap2 / 2.0
        x2 = xc + gap2 / 2.0
        if lbl != "B=1024":
            y1 = y_vram(float(pt_mib))
            parts.append(f'  <rect x="{x1:.1f}" y="{y1:.1f}" width="{bw2:.1f}" height="{by3 - y1:.1f}" rx="4" fill="url(#closedGrad)"/>')
            parts.append(f'  <text x="{x1 + bw2/2:.1f}" y="{y1 - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="8.6" font-weight="700" fill="#c2410c">{pt_mib:,}</text>')
        else:
            y1 = y_vram(10600.0)
            parts.append(f'  <rect x="{x1:.1f}" y="{y1:.1f}" width="{bw2:.1f}" height="{by3 - y1:.1f}" rx="4" fill="#fff7ed" stroke="#ea580c" stroke-width="1.3" stroke-dasharray="4 3"/>')
            parts.append(f'  <text x="{x1 + bw2/2:.1f}" y="{y1 - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="8.8" font-weight="700" fill="#c2410c">OOM</text>')
        y2 = y_vram(float(our_mib))
        parts.append(f'  <rect x="{x2:.1f}" y="{y2:.1f}" width="{bw2:.1f}" height="{by3 - y2:.1f}" rx="4" fill="url(#arOursGrad)"/>')
        parts.append(f'  <text x="{x2 + bw2/2:.1f}" y="{y2 - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="8.8" font-weight="700" fill="#0369a1">636</text>')
        parts.append(f'  <text x="{xc:.1f}" y="{by3 + 17:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="10.0" font-weight="700" fill="#0f172a">{lbl}</text>')

    # Callout banner in open upper-left empty plot area
    parts.append(f'  <rect x="{p3_l + 14}" y="{p3_t + 6}" width="326" height="44" rx="8" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.2"/>')
    parts.append(f'  <text x="{p3_l + 26}" y="{p3_t + 24}" font-family="Inter, -apple-system, sans-serif" font-size="11.3" font-weight="700" fill="#047857">↓ 93.6% VRAM (15.5× Less @ B=512) · Flat 636 MiB</text>')
    parts.append(f'  <text x="{p3_l + 26}" y="{p3_t + 40}" font-family="Inter, -apple-system, sans-serif" font-size="10.2" font-weight="600" fill="#065f46">Runs B=1024 cleanly where PyTorch BF16 OOMs (&gt;9.5 GiB)</text>')

    # Panel 4 (Bottom-Right): Zero-GPU Linux CPU Engine (AVX2/FMA/F16C) vs PyTorch CPU
    p4x, p4y = start_x + card_w + col_gap, start_y + card_h + row_gap
    parts.append(f'  <rect x="{p4x}" y="{p4y}" width="{card_w}" height="{card_h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    parts.append(f'  <text x="{p4x + 22}" y="{p4y + 27}" font-family="Inter, -apple-system, sans-serif" font-size="14.5" font-weight="700" fill="#0f172a">Zero-GPU Linux CPU Engine (AVX2 / FMA / F16C) vs. PyTorch CPU</text>')
    parts.append(f'  <text x="{p4x + 22}" y="{p4y + 45}" font-family="Inter, -apple-system, sans-serif" font-size="11.2" font-weight="600" fill="#0284c7">i7-8700K (libsparse_cpu_engine.so): ↑ 6.49× throughput &amp; ↓ 87.0% (7.70×) lower RSS memory</text>')

    cpu_rows = [
        ("PyTorch CPU BF16/FP32 (B=32)", 1.21, "1.21 ch/s", 3285, "3,285 MiB", "1.0x", "base"),
        ("v2.1.0 FP16-F16C (B=32 · cos=0.99997)", 2.65, "2.65 ch/s", 504, "504 MiB (↓84.7%)", "↑ 2.19×", "ours"),
        ("v2.1.0 A13W8 (B=32 · Top20=19.7/20)", 4.53, "4.53 ch/s", 426, "426 MiB (↓87.0%)", "↑ 3.74×", "ours"),
        ("v2.1.0 INT8-U7 (B=8 · Max Speed)", 7.42, "7.42 ch/s", 427, "427 MiB (↓87.0%)", "↑ 6.49×", "ours"),
    ]
    c_top = p4y + 62
    c_pitch = 56.0
    bx0 = p4x + 22
    tp_bar_w = 270.0
    rss_bar_x = p4x + 418
    rss_bar_w = 135.0
    for i, (lbl, tps, tps_str, rss, rss_str, spd, kind) in enumerate(cpu_rows):
        ry = c_top + i * c_pitch
        parts.append(f'  <text x="{bx0}" y="{ry + 12:.1f}" font-family="Inter, -apple-system, sans-serif" font-size="10.8" font-weight="700" fill="#1e293b">{escape(lbl)}</text>')
        # Throughput bar (scaled to 8.0 ch/s)
        tw = max(8.0, tp_bar_w * (tps / 8.0))
        tgrad = "url(#ossHorizGrad)" if kind == "base" else "url(#arHorizOurs)"
        tcol = "#475569" if kind == "base" else "#0369a1"
        parts.append(f'  <rect x="{bx0:.1f}" y="{ry + 19:.1f}" width="{tw:.1f}" height="14" rx="3.5" fill="{tgrad}"/>')
        parts.append(f'  <text x="{bx0 + tw + 8:.1f}" y="{ry + 29.5:.1f}" font-family="Inter, -apple-system, sans-serif" font-size="10.0" font-weight="700" fill="{tcol}">{escape(tps_str)}</text>')
        # RSS bar (scaled to 3,400 MiB)
        rw = max(8.0, rss_bar_w * (rss / 3400.0))
        rgrad = "url(#closedGrad)" if kind == "base" else "url(#gainGrad)"
        rcol = "#c2410c" if kind == "base" else "#047857"
        parts.append(f'  <text x="{rss_bar_x:.1f}" y="{ry + 12:.1f}" font-family="Inter, -apple-system, sans-serif" font-size="9.4" font-weight="600" fill="#64748b">Peak RSS Memory</text>')
        parts.append(f'  <rect x="{rss_bar_x:.1f}" y="{ry + 19:.1f}" width="{rw:.1f}" height="14" rx="3.5" fill="{rgrad}"/>')
        parts.append(f'  <text x="{rss_bar_x + rw + 6:.1f}" y="{ry + 29.5:.1f}" font-family="Inter, -apple-system, sans-serif" font-size="9.5" font-weight="700" fill="{rcol}">{escape(rss_str)}</text>')
        # Rightmost pill
        if kind != "base":
            _pill(parts, p4x + card_w - 42, ry + 25.0, spd, w=54.0, h=20.0, font_size=10.2)

    parts.append(
        f'  <text x="{width - 30}" y="{height - 12}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="10" fill="#64748b">Frozen real EnterpriseRAG benchmark chunks (avg L=279–306) &amp; 20 queries; Apple Silicon MLX backend (v2.2.0) shares the identical sparse_cuda_engine.h C ABI.</text>'
    )
    parts.append("</svg>\n")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def generate_cross_system_cost_latency_svg(out_path: Path) -> None:
    """Render clean 2x2 vertical bar chart: Token Cost (vs v1.1 & SOTA) and E2E Latency (P95 / P99), Ours leftmost."""
    width, height = 1440, 760
    card_w, card_h = 678, 304
    col_gap, row_gap = 24, 22
    start_x, start_y = 30, 94

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="img" aria-label="User Experience: Token Cost and End-to-End Latency P95 and P99">',
        *_common_defs(),
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.2"/>',
        '  <text x="30" y="34" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" font-size="22" font-weight="700" fill="#0f172a">User Experience: Token Cost &amp; End-to-End Latency (P95 / P99)</text>',
        '  <text x="30" y="54" font-family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" font-size="13" fill="#475569">Ours always shown first (leftmost) · Lower is better across all 4 panels</text>',
        '  <rect x="30" y="67" width="12" height="12" rx="3" fill="url(#arOursGrad)"/>',
        '  <text x="48" y="77" font-family="Inter, -apple-system, sans-serif" font-size="11.8" font-weight="700" fill="#0369a1">Ours (Now / P95)</text>',
        '  <rect x="180" y="67" width="12" height="12" rx="3" fill="url(#p99Grad)"/>',
        '  <text x="198" y="77" font-family="Inter, -apple-system, sans-serif" font-size="11.8" font-weight="700" fill="#4338ca">Ours (P99 Tail)</text>',
        '  <rect x="320" y="67" width="12" height="12" rx="3" fill="url(#ossGrad)"/>',
        '  <text x="338" y="77" font-family="Inter, -apple-system, sans-serif" font-size="11.8" font-weight="600" fill="#475569">v1.1 / OSS Baseline</text>',
        '  <rect x="488" y="67" width="12" height="12" rx="3" fill="url(#closedGrad)"/>',
        '  <text x="506" y="77" font-family="Inter, -apple-system, sans-serif" font-size="11.8" font-weight="600" fill="#c2410c">Closed SOTA / Pre-Compiled*</text>',
    ]

    # ------------------------------------------------------------------
    # Panel 1 (Top-Left): Token Cost vs. v1.1.0 (Ours FIRST)
    # ------------------------------------------------------------------
    p1x, p1y = start_x, start_y
    parts.append(f'  <rect x="{p1x}" y="{p1y}" width="{card_w}" height="{card_h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    parts.append(f'  <text x="{p1x + 22}" y="{p1y + 27}" font-family="Inter, -apple-system, sans-serif" font-size="14.5" font-weight="700" fill="#0f172a">Token Cost vs. v1.1.0 (K Tokens / Query)</text>')
    parts.append(f'  <text x="{p1x + 22}" y="{p1y + 45}" font-family="Inter, -apple-system, sans-serif" font-size="11.2" font-weight="600" fill="#0284c7">Same 630Q: ↓19.5% to ↓33.3% fewer tokens across all 6 benchmarks</text>')

    s1_l, s1_r, s1_t, s1_b = p1x + 48, p1x + card_w - 22, p1y + 72, p1y + card_h - 38
    s1_h = s1_b - s1_t
    y1_max = 205.0

    def y_p1(v: float) -> float:
        return s1_t + s1_h * (1.0 - min(max(v, 0.0), y1_max) / y1_max)

    for tk in (0, 50, 100, 150):
        yy = y_p1(float(tk))
        parts.append(f'  <line x1="{s1_l}" y1="{yy:.1f}" x2="{s1_r}" y2="{yy:.1f}" stroke="{"#cbd5e1" if tk == 0 else "#e2e8f0"}" stroke-width="1" {"" if tk == 0 else "stroke-dasharray=\"3 3\""}/>')
        parts.append(f'  <text x="{s1_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="9.8" fill="#94a3b8">{tk}K</text>')

    p1_groups = [
        ("512K", 88.4, 132.7, "↓33%"),
        ("HERB", 113.7, 159.3, "↓29%"),
        ("MuSiQue", 75.8, 107.1, "↓29%"),
        ("WixQA", 76.7, 95.3, "↓20%"),
        ("LoCoMo", 62.2, 83.2, "↓25%"),
        ("LongMem", 60.1, 81.2, "↓26%"),
    ]
    slot1 = (s1_r - s1_l) / len(p1_groups)
    bw1 = 26.0
    gap1 = 6.0
    by1 = y_p1(0.0)
    for idx, (lbl, v_now, v_old, delta) in enumerate(p1_groups):
        xc = s1_l + slot1 * (idx + 0.5)
        x_now = xc - bw1 - gap1 / 2.0
        x_old = xc + gap1 / 2.0
        y_now = y_p1(v_now)
        y_old = y_p1(v_old)
        # Ours FIRST (Blue)
        parts.append(f'  <rect x="{x_now:.1f}" y="{y_now:.1f}" width="{bw1:.1f}" height="{by1 - y_now:.1f}" rx="4" fill="url(#arOursGrad)"/>')
        parts.append(f'  <text x="{x_now + bw1 / 2:.1f}" y="{y_now - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="9.5" font-weight="700" fill="#0369a1">{v_now:.0f}</text>')
        # v1.1.0 SECOND (Grey)
        parts.append(f'  <rect x="{x_old:.1f}" y="{y_old:.1f}" width="{bw1:.1f}" height="{by1 - y_old:.1f}" rx="4" fill="url(#ossGrad)"/>')
        parts.append(f'  <text x="{x_old + bw1 / 2:.1f}" y="{y_old - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="9.2" font-weight="600" fill="#475569">{v_old:.0f}</text>')
        # Clean bold green savings label above pair
        parts.append(f'  <text x="{xc:.1f}" y="{min(y_now, y_old) - 20:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="10.5" font-weight="700" fill="#059669">{escape(delta)}</text>')
        parts.append(f'  <text x="{xc:.1f}" y="{by1 + 18:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="10.2" font-weight="700" fill="#0f172a">{escape(lbl)}</text>')

    # ------------------------------------------------------------------
    # Panel 2 (Top-Right): Token Cost vs. SOTA (Ours FIRST)
    # ------------------------------------------------------------------
    p2x, p2y = start_x + card_w + col_gap, start_y
    parts.append(f'  <rect x="{p2x}" y="{p2y}" width="{card_w}" height="{card_h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    parts.append(f'  <text x="{p2x + 22}" y="{p2y + 27}" font-family="Inter, -apple-system, sans-serif" font-size="14.5" font-weight="700" fill="#0f172a">Token Cost vs. SOTA (Cumulative K Tokens / Query)</text>')
    parts.append(f'  <text x="{p2x + 22}" y="{p2y + 45}" font-family="Inter, -apple-system, sans-serif" font-size="11.2" font-weight="600" fill="#0284c7">Full multi-turn lifecycle tokens · Ours first in every benchmark</text>')

    s2_l, s2_r, s2_t, s2_b = p2x + 48, p2x + card_w - 22, p2y + 72, p2y + card_h - 46
    s2_h = s2_b - s2_t
    y2_max = 680.0

    def y_p2(v: float) -> float:
        return s2_t + s2_h * (1.0 - min(max(v, 0.0), y2_max) / y2_max)

    for tk in (0, 200, 400, 600):
        yy = y_p2(float(tk))
        parts.append(f'  <line x1="{s2_l}" y1="{yy:.1f}" x2="{s2_r}" y2="{yy:.1f}" stroke="{"#cbd5e1" if tk == 0 else "#e2e8f0"}" stroke-width="1" {"" if tk == 0 else "stroke-dasharray=\"3 3\""}/>')
        parts.append(f'  <text x="{s2_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="9.8" fill="#94a3b8">{tk}K</text>')

    p2_groups = [
        ("EnterpriseRAG", [("Ours", 84.5, "ours"), ("CM", 88.1, "closed"), ("Raw", 206.5, "oss")], None),
        ("HERB", [("Ours", 110.7, "ours"), ("CM", 494.7, "closed"), ("Raw", 598.4, "oss")], "↓78%"),
        ("WixQA", [("Ours", 79.7, "ours"), ("CM", 74.5, "closed"), ("Raw", 337.2, "oss")], None),
        ("MuSiQue", [("Ours", 75.1, "ours"), ("ReadA", 80.0, "closed"), ("NoRetr", 138.9, "oss")], None),
    ]
    slot2 = (s2_r - s2_l) / len(p2_groups)
    bw2 = 30.0
    gap2 = 6.0
    tot_gw2 = 3 * bw2 + 2 * gap2
    by2 = y_p2(0.0)
    bar_fills2 = {"ours": ("url(#arOursGrad)", "#0369a1"), "closed": ("url(#closedGrad)", "#c2410c"), "oss": ("url(#ossGrad)", "#475569")}
    for g_idx, (title_g, bars_g, badge) in enumerate(p2_groups):
        xc = s2_l + slot2 * (g_idx + 0.5)
        gx0 = xc - tot_gw2 / 2.0
        for b_idx, (btag, bval, kind) in enumerate(bars_g):
            bx = gx0 + b_idx * (bw2 + gap2)
            by = y_p2(bval)
            grad, tcol = bar_fills2[kind]
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw2:.1f}" height="{max(3.0, by2 - by):.1f}" rx="4" fill="{grad}"/>')
            val_txt = f"{bval:.0f}" if bval >= 100 else f"{bval:.1f}"
            parts.append(f'  <text x="{bx + bw2 / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="8.8" font-weight="700" fill="{tcol}">{val_txt}</text>')
            parts.append(f'  <text x="{bx + bw2 / 2:.1f}" y="{by2 + 13:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="8.4" font-weight="600" fill="{tcol}">{escape(btag)}</text>')
            if b_idx == 0 and badge:
                parts.append(f'  <text x="{bx + bw2 / 2:.1f}" y="{by - 20:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="10.5" font-weight="700" fill="#059669">{escape(badge)}</text>')
        parts.append(f'  <text x="{xc:.1f}" y="{by2 + 30:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="10.4" font-weight="700" fill="#0f172a">{escape(title_g)}</text>')

    # ------------------------------------------------------------------
    # Panel 3 (Bottom-Left): Two-Color Vertical P95 vs P99 Latency (Ours FIRST)
    # ------------------------------------------------------------------
    p3x, p3y = start_x, start_y + card_h + row_gap
    parts.append(f'  <rect x="{p3x}" y="{p3y}" width="{card_w}" height="{card_h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    parts.append(f'  <text x="{p3x + 22}" y="{p3y + 27}" font-family="Inter, -apple-system, sans-serif" font-size="14.5" font-weight="700" fill="#0f172a">End-to-End Tail Latency: P95 vs. P99 (Seconds)</text>')
    parts.append(f'  <text x="{p3x + 22}" y="{p3y + 45}" font-family="Inter, -apple-system, sans-serif" font-size="11.2" font-weight="600" fill="#0284c7">Two-color vertical bars: Sky Blue = P95 · Indigo = P99 (950Q)</text>')
    # Inline mini-legend in top-right corner of Panel 3
    parts.append(f'  <rect x="{p3x + card_w - 126}" y="{p3y + 18}" width="10" height="10" rx="2.5" fill="url(#arOursGrad)"/>')
    parts.append(f'  <text x="{p3x + card_w - 112}" y="{p3y + 27}" font-family="Inter, -apple-system, sans-serif" font-size="10.2" font-weight="700" fill="#0369a1">P95</text>')
    parts.append(f'  <rect x="{p3x + card_w - 76}" y="{p3y + 18}" width="10" height="10" rx="2.5" fill="url(#p99Grad)"/>')
    parts.append(f'  <text x="{p3x + card_w - 62}" y="{p3y + 27}" font-family="Inter, -apple-system, sans-serif" font-size="10.2" font-weight="700" fill="#4338ca">P99</text>')

    s3_l, s3_r, s3_t, s3_b = p3x + 48, p3x + card_w - 22, p3y + 68, p3y + card_h - 46
    s3_h = s3_b - s3_t
    y3_max = 310.0

    def y_p3(v: float) -> float:
        return s3_t + s3_h * (1.0 - min(max(v, 0.0), y3_max) / y3_max)

    for tk in (0, 100, 200, 300):
        yy = y_p3(float(tk))
        parts.append(f'  <line x1="{s3_l}" y1="{yy:.1f}" x2="{s3_r}" y2="{yy:.1f}" stroke="{"#cbd5e1" if tk == 0 else "#e2e8f0"}" stroke-width="1" {"" if tk == 0 else "stroke-dasharray=\"3 3\""}/>')
        parts.append(f'  <text x="{s3_l - 8}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="9.8" fill="#94a3b8">{tk}s</text>')

    p3_groups = [
        ("LoCoMo", 77.7, 126.6, "ours", None),
        ("MuSiQue", 85.4, 114.4, "ours", None),
        ("LongMem", 85.7, 125.2, "ours", None),
        ("WixQA", 102.4, 127.5, "ours", None),
        ("HERB", 120.8, 144.3, "ours", None),
        ("512K", 129.2, 218.2, "ours", "↓42% P95"),
        ("512K v1.1", 220.7, 274.5, "base", None),
    ]
    slot3 = (s3_r - s3_l) / len(p3_groups)
    bw3 = 23.0
    gap3 = 4.0
    by3 = y_p3(0.0)
    for idx, (lbl, p95, p99, kind, badge) in enumerate(p3_groups):
        xc = s3_l + slot3 * (idx + 0.5)
        x95 = xc - bw3 - gap3 / 2.0
        x99 = xc + gap3 / 2.0
        y95 = y_p3(p95)
        y99 = y_p3(p99)
        f95 = "url(#arOursGrad)" if kind == "ours" else "url(#ossGrad)"
        f99 = "url(#p99Grad)" if kind == "ours" else "url(#p99GreyGrad)"
        c95 = "#0369a1" if kind == "ours" else "#64748b"
        c99 = "#4338ca" if kind == "ours" else "#334155"
        parts.append(f'  <rect x="{x95:.1f}" y="{y95:.1f}" width="{bw3:.1f}" height="{by3 - y95:.1f}" rx="4" fill="{f95}"/>')
        parts.append(f'  <text x="{x95 + bw3 / 2:.1f}" y="{y95 - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="9.0" font-weight="700" fill="{c95}">{p95:.0f}</text>')
        parts.append(f'  <rect x="{x99:.1f}" y="{y99:.1f}" width="{bw3:.1f}" height="{by3 - y99:.1f}" rx="4" fill="{f99}"/>')
        parts.append(f'  <text x="{x99 + bw3 / 2:.1f}" y="{y99 - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="9.0" font-weight="700" fill="{c99}">{p99:.0f}</text>')
        if badge:
            _pill(parts, xc, min(y95, y99) - 22.0, badge, w=66.0, h=17.0, font_size=8.8)
        lcol = "#0f172a" if kind == "ours" else "#64748b"
        parts.append(f'  <text x="{xc:.1f}" y="{by3 + 17:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="10.0" font-weight="700" fill="{lcol}">{escape(lbl)}</text>')

    parts.append(f'  <text x="{p3x + 22}" y="{p3y + card_h - 13}" font-family="Inter, -apple-system, sans-serif" font-size="9.6" fill="#64748b">77%–91% of E2E latency is upstream LLM API / network RTT (local retrieval &lt;1.2s); faster direct APIs cut 512K E2E ↓71% (3.4×).</text>')

    # ------------------------------------------------------------------
    # Panel 4 (Bottom-Right): Cross-System Latency Comparison (Vertical, Ours FIRST)
    # ------------------------------------------------------------------
    p4x, p4y = start_x + card_w + col_gap, start_y + card_h + row_gap
    parts.append(f'  <rect x="{p4x}" y="{p4y}" width="{card_w}" height="{card_h}" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1"/>')
    parts.append(f'  <text x="{p4x + 22}" y="{p4y + 27}" font-family="Inter, -apple-system, sans-serif" font-size="14.5" font-weight="700" fill="#0f172a">Cross-System Latency Comparison (Seconds, Ours First)</text>')
    parts.append(f'  <text x="{p4x + 22}" y="{p4y + 45}" font-family="Inter, -apple-system, sans-serif" font-size="11.2" font-weight="600" fill="#0284c7">Published baselines omit P99; *pre-compiled memory shifts heavy LLM work offline</text>')

    # Split Panel 4 cleanly into Left Subplot (MuSiQue Avg E2E) and Right Subplot (LoCoMo P95)
    split_x = p4x + 398
    parts.append(f'  <line x1="{split_x}" y1="{p4y + 60}" x2="{split_x}" y2="{p4y + card_h - 32}" stroke="#e2e8f0" stroke-width="1.2" stroke-dasharray="4 3"/>')

    # Left Subplot: MuSiQue Avg E2E (s)
    m_l, m_r, m_t, m_b = p4x + 44, split_x - 18, p4y + 78, p4y + card_h - 46
    m_h = m_b - m_t
    y_m_max = 62.0

    def y_m(v: float) -> float:
        return m_t + m_h * (1.0 - min(max(v, 0.0), y_m_max) / y_m_max)

    parts.append(f'  <text x="{m_l}" y="{p4y + 66}" font-family="Inter, -apple-system, sans-serif" font-size="10.2" font-weight="700" fill="#334155">MuSiQue · Avg E2E (s)</text>')
    for tk in (0, 20, 40, 60):
        yy = y_m(float(tk))
        parts.append(f'  <line x1="{m_l}" y1="{yy:.1f}" x2="{m_r}" y2="{yy:.1f}" stroke="{"#cbd5e1" if tk == 0 else "#e2e8f0"}" stroke-width="1" {"" if tk == 0 else "stroke-dasharray=\"3 3\""}/>')
        parts.append(f'  <text x="{m_l - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="9.4" fill="#94a3b8">{tk}s</text>')

    mh_bars = [
        ("Ours", 40.2, "ours"),
        ("PRISMA", 20.8, "oss"),
        ("LLMWiki", 27.1, "oss"),
        ("Hippo2", 38.2, "oss"),
        ("RAPTOR", 40.2, "oss"),
        ("LightRAG", 51.3, "oss"),
    ]
    slot_m = (m_r - m_l) / len(mh_bars)
    bw_m = 26.0
    by_m = y_m(0.0)
    for i, (lbl, val, kind) in enumerate(mh_bars):
        xc = m_l + slot_m * (i + 0.5)
        bx = xc - bw_m / 2.0
        by = y_m(val)
        grad = "url(#arOursGrad)" if kind == "ours" else "url(#ossGrad)"
        tcol = "#0369a1" if kind == "ours" else "#475569"
        parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_m:.1f}" height="{by_m - by:.1f}" rx="4" fill="{grad}"/>')
        parts.append(f'  <text x="{xc:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="9.2" font-weight="700" fill="{tcol}">{val:.0f}s</text>')
        parts.append(f'  <text x="{xc:.1f}" y="{by_m + 16:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="9.0" font-weight="{"700" if kind=="ours" else "600"}" fill="{tcol}">{escape(lbl)}</text>')

    # Right Subplot: LoCoMo P95 (s)
    l_l, l_r, l_t, l_b = split_x + 34, p4x + card_w - 20, p4y + 78, p4y + card_h - 46
    l_h = l_b - l_t
    y_l_max = 95.0

    def y_l(v: float) -> float:
        return l_t + l_h * (1.0 - min(max(v, 0.0), y_l_max) / y_l_max)

    parts.append(f'  <text x="{l_l}" y="{p4y + 66}" font-family="Inter, -apple-system, sans-serif" font-size="10.2" font-weight="700" fill="#334155">LoCoMo · P95 Tail (s)</text>')
    for tk in (0, 30, 60, 90):
        yy = y_l(float(tk))
        parts.append(f'  <line x1="{l_l}" y1="{yy:.1f}" x2="{l_r}" y2="{yy:.1f}" stroke="{"#cbd5e1" if tk == 0 else "#e2e8f0"}" stroke-width="1" {"" if tk == 0 else "stroke-dasharray=\"3 3\""}/>')
        parts.append(f'  <text x="{l_l - 7}" y="{yy + 3.5:.1f}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="9.4" fill="#94a3b8">{tk}s</text>')

    loco_bars = [
        ("Ours", 77.7, "ours", "78s"),
        ("LangMem", 59.82, "oss", "60s"),
        ("CtxFact*", 1.90, "closed", "1.9s"),
        ("Mem0*", 1.44, "closed", "1.4s"),
    ]
    slot_l = (l_r - l_l) / len(loco_bars)
    bw_l = 26.0
    by_l = y_l(0.0)
    for i, (lbl, val, kind, txt) in enumerate(loco_bars):
        xc = l_l + slot_l * (i + 0.5)
        bx = xc - bw_l / 2.0
        by = min(by_l - 4.0, y_l(val))
        grad, tcol = bar_fills2[kind]
        parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw_l:.1f}" height="{by_l - by:.1f}" rx="4" fill="{grad}"/>')
        parts.append(f'  <text x="{xc:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="9.2" font-weight="700" fill="{tcol}">{escape(txt)}</text>')
        parts.append(f'  <text x="{xc:.1f}" y="{by_l + 16:.1f}" text-anchor="middle" font-family="Inter, -apple-system, sans-serif" font-size="9.0" font-weight="{"700" if kind=="ours" else "600"}" fill="{tcol}">{escape(lbl)}</text>')

    parts.append(f'  <text x="{p4x + 22}" y="{p4y + card_h - 13}" font-family="Inter, -apple-system, sans-serif" font-size="9.6" fill="#64748b">*Pre-compiled offline memory (e.g. EverMemOS 942K tok/conv) vs. online agentic search; Linger / CorpusMap latency: —.</text>')

    parts.append(
        f'  <text x="{width - 30}" y="{height - 12}" text-anchor="end" font-family="Inter, -apple-system, sans-serif" font-size="10" fill="#64748b">Reference only: hardware, LLM models, API relays &amp; splits differ across papers.</text>'
    )
    parts.append("</svg>\n")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    outputs = [
        (ASSETS_DIR / "benchmark_sota_comparison.svg", generate_benchmark_sota_svg),
        (ASSETS_DIR / "v11_vs_v20_efficiency_speedup.svg", generate_efficiency_speedup_svg),
        (ASSETS_DIR / "v21_sparse_engine_benchmarks.svg", generate_v21_sparse_engine_svg),
        (ASSETS_DIR / "cross_system_cost_latency_comparison.svg", generate_cross_system_cost_latency_svg),
    ]
    for path, fn in outputs:
        fn(path)
        ET.fromstring(path.read_text(encoding="utf-8"))
        print(f"Generated & validated SVG: {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
