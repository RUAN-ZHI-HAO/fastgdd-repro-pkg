"""Build the revised 25-slide FastClustGDD Group 2 presentation from verified JSON results."""

import json
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC_PPTX = ROOT / "slides_template" / "FastClustGDD_Group2_orig.pptx"
OUT_PPTX = ROOT / "FastClustGDD_Group2_revised.pptx"
ORIG_JSON = HERE / "original_results.json"
FAST_JSON = HERE / "results.json"

FONT_NAME = "Times New Roman"
C_TEXT = RGBColor(0x15, 0x15, 0x15)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BLUE = RGBColor(0x4C, 0x78, 0xB7)
C_TEAL = RGBColor(0x26, 0x81, 0x6D)
C_ORANGE = RGBColor(0xB4, 0x6C, 0x33)
C_PURPLE = RGBColor(0x87, 0x78, 0xA7)
C_SLATE = RGBColor(0x5B, 0x67, 0x76)
C_GLS = RGBColor(0xAE, 0xB7, 0xC1)
C_VIEWS = RGBColor(0xD2, 0xDA, 0xE4)
C_ROW_A = RGBColor(0xD3, 0xDE, 0xED)
C_ROW_B = RGBColor(0xE8, 0xED, 0xF5)
C_ROW_ORIG = RGBColor(0xE4, 0xE8, 0xEE)

DATASET_LABELS = {
    "cora": "Cora",
    "citeseer": "Citeseer",
    "flickr": "Flickr",
    "ogbn-arxiv": "ogbn-arxiv",
    "reddit": "Reddit",
}
DATASET_ORDER = ("cora", "citeseer", "flickr", "ogbn-arxiv", "reddit")


def _load_metrics():
    orig = json.loads(ORIG_JSON.read_text(encoding="utf-8"))["aggregate"]
    fast_raw = json.loads(FAST_JSON.read_text(encoding="utf-8"))
    fast_flat = {}
    for ds, arms in fast_raw["aggregate"].items():
        fast_flat[ds] = {
            arm: {k: v[0] for k, v in vals.items()}
            for arm, vals in arms.items()
        }
    return orig, fast_flat, fast_raw["paired"], fast_raw["acc_margin_pp"]


def _set_run_font(run, size_pt: float, color: RGBColor = C_TEXT, bold: bool | None = None,
                  italic: bool | None = None) -> None:
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.font.color.rgb = color
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", FONT_NAME)


def _set_text(shape, text: str, size_pt: float, color: RGBColor = C_TEXT, bold: bool = False,
              italic: bool = False, align: PP_ALIGN = PP_ALIGN.LEFT,
              anchor: MSO_ANCHOR = MSO_ANCHOR.MIDDLE) -> None:
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = 1270
    tf.margin_right = 1270
    tf.margin_top = 1270
    tf.margin_bottom = 1270
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        run = p.add_run()
        run.text = line
        _set_run_font(run, size_pt, color=color, bold=bold, italic=italic)


def _add_rect(slide, left: int, top: int, width: int, height: int,
              fill_rgb: RGBColor | None = None, line_rgb: RGBColor | None = None,
              line_width_emu: int = 10160):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    if fill_rgb is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_rgb
    if line_rgb is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line_rgb
        sh.line.width = line_width_emu
    return sh


def _add_textbox(slide, left: int, top: int, width: int, height: int, text: str,
                 size_pt: float, color: RGBColor = C_TEXT, bold: bool = False,
                 italic: bool = False, align: PP_ALIGN = PP_ALIGN.LEFT,
                 anchor: MSO_ANCHOR = MSO_ANCHOR.MIDDLE):
    tb = slide.shapes.add_textbox(left, top, width, height)
    _set_text(tb, text, size_pt, color=color, bold=bold, italic=italic, align=align, anchor=anchor)
    return tb


def _add_hline(slide, left: int, top: int, width: int, line_width_emu: int = 11430) -> None:
    conn = slide.shapes.add_connector(1, left, top, left + width, top)
    conn.line.color.rgb = C_TEXT
    conn.line.width = line_width_emu


def _clear_all_shapes(slide) -> None:
    spTree = slide.shapes._spTree
    for child in list(spTree)[2:]:
        spTree.remove(child)


def _init_chrome(slide, header: str, title: str, page_num: int) -> None:
    """Apply the exact Group 2 header, horizontal rules, subtitle, and page number."""
    _clear_all_shapes(slide)
    _add_hline(slide, 685800, 694944, 10808208, 11430)
    _add_hline(slide, 685800, 6144768, 10808208, 11430)
    _add_textbox(
        slide, 758952, 914400, 10698480, 502920, header,
        size_pt=32.0, color=C_TEXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
    )
    _add_textbox(
        slide, 11018520, 6217920, 438912, 201168, str(page_num),
        size_pt=10.0, color=C_TEXT, bold=False, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.TOP,
    )
    if title:
        _add_textbox(
            slide, 932688, 1527048, 10400000, 365760, title,
            size_pt=23.0, color=C_TEXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
        )


def _update_page_number(slide, page_num: int) -> None:
    for sh in slide.shapes:
        if sh.has_text_frame and sh.left > 10500000 and sh.top > 6000000:
            _set_text(sh, str(page_num), 10.0, color=C_TEXT, align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.TOP)
            return


def _update_bottom_note(slide, note: str, size_pt: float = 17.5) -> None:
    for sh in slide.shapes:
        if sh.has_text_frame and 5500000 <= sh.top <= 5950000 and sh.width > 8000000:
            _set_text(sh, note, size_pt, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE)
            return


def _build_slide9_baselines(slide, orig: dict, fast_flat: dict) -> None:
    """NEW Slide 9: explicitly define Original ClustGDD, CAAR-B, Stage 1, and Stage 2."""
    _init_chrome(slide, "Setup", "Four settings for the 600-epoch comparison", 9)

    cards = [
        (
            "Original ClustGDD",
            "KDD 2025 paper",
            C_SLATE,
            "Randomly initialized FC1 (80–2,000 epochs), K-means or MiniBatchKMeans, and multi-view CAAR.",
        ),
        (
            "CAAR-B",
            "Optimized baseline",
            C_BLUE,
            "Class-wise CPU balanced clustering, validation every five epochs and precomputed CAAR propagation.",
        ),
        (
            "FastClustGDD · Stage 1",
            "Primary method (PA-FTR)",
            C_TEAL,
            "Replaces multi-view CAAR with a single coarsened view and Posterior-Anchored Frozen-Teacher Refinement (50 steps; freezes FC1).",
        ),
        (
            "FastClustGDD · Stage 2",
            "Full algorithmic pipeline",
            C_ORANGE,
            "Stage 1 with Ridge-SVD initialization, 250 teacher updates and GPU Sinkhorn assignment within predicted classes.",
        ),
    ]

    x_left = 960120
    tag_w = 2950000
    gap = 180000
    desc_x = x_left + tag_w + gap
    desc_w = 10241280 - tag_w - gap
    y0 = 2010000
    h = 780000
    dy = 865000

    for idx, (name, sub, accent, desc) in enumerate(cards):
        y = y0 + idx * dy
        badge = _add_rect(slide, x_left, y, tag_w, h, fill_rgb=accent, line_rgb=accent, line_width_emu=12700)
        tf = badge.text_frame
        tf.clear()
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = 60000
        tf.margin_right = 60000
        p1 = tf.paragraphs[0]
        p1.alignment = PP_ALIGN.CENTER
        r1 = p1.add_run()
        r1.text = name
        _set_run_font(r1, 17.5, color=C_WHITE, bold=True)
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run()
        r2.text = sub
        _set_run_font(r2, 13.5, color=C_WHITE, italic=True)

        box = _add_rect(slide, desc_x, y, desc_w, h, fill_rgb=C_WHITE, line_rgb=accent, line_width_emu=15240)
        tf2 = box.text_frame
        tf2.clear()
        tf2.word_wrap = True
        tf2.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf2.margin_left = 100000
        tf2.margin_right = 100000
        p = tf2.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = desc
        _set_run_font(r, 14.5, color=C_TEXT)

    _add_textbox(
        slide, 969264, 5600000, 10400000, 480000,
        "Downstream GCN training uses the normalized coarsened graph for Original and identity adjacency for all other settings.",
        size_pt=15.5, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
    )


def _draw_stacked_bars(slide, bars: list[tuple[str, dict]], max_total_s: float,
                       x_label: int = 920000, label_w: int = 2520000,
                       x_bar: int = 3520000, max_bar_w: int = 6360000,
                       x_total: int = 9980000, total_w: int = 1220000,
                       y0: int = 2050000, bar_h: int = 330000, step_y: int = 475000,
                       group_break_after: int | None = None, group_gap: int = 150000,
                       legend_y: int = 4864608, min_seg_label_s: float = 3.5) -> None:
    """Render proportional horizontal stacked timing bars + shared legend."""
    scale = max_bar_w / max_total_s
    y = y0
    for idx, (label, d) in enumerate(bars):
        if group_break_after is not None and idx == group_break_after:
            y += group_gap
        _add_textbox(
            slide, x_label, y - 15000, label_w, bar_h + 30000, label,
            size_pt=16.5, color=C_TEXT, bold=("Stage 2" in label), align=PP_ALIGN.LEFT,
            anchor=MSO_ANCHOR.MIDDLE,
        )
        segs = [
            (d["prop_s"], C_GLS, C_TEXT),
            (d["teacher_s"], C_BLUE, C_WHITE),
            (d["cluster_s"], C_PURPLE, C_WHITE),
            (d["sparsify_s"] + d["coarsen_s"], C_VIEWS, C_TEXT),
            (d["refine_s"] + d.get("finalize_s", 0.0), C_ORANGE, C_WHITE),
        ]
        cur_x = x_bar
        for val_s, fill_c, txt_c in segs:
            w = int(round(val_s * scale))
            if w <= 0:
                continue
            rect = _add_rect(slide, cur_x, y, w, bar_h, fill_rgb=fill_c, line_rgb=None)
            if val_s >= min_seg_label_s and w >= 420000:
                _set_text(rect, f"{val_s:.1f}", 13.5, color=txt_c, bold=True, align=PP_ALIGN.CENTER)
            cur_x += w

        _add_textbox(
            slide, x_total, y - 15000, total_w, bar_h + 30000, f"{d['distill_s']:.2f} s",
            size_pt=16.5, color=C_TEXT, bold=("Stage 2" in label), align=PP_ALIGN.RIGHT,
            anchor=MSO_ANCHOR.MIDDLE,
        )
        y += step_y

    legend_items = [
        ("GLS", C_GLS, 920000, 900000),
        ("Teacher", C_BLUE, 2120000, 1200000),
        ("Clustering", C_PURPLE, 3620000, 1500000),
        ("Views / coarsen", C_VIEWS, 5420000, 2000000),
        ("Refinement (CAAR / PA-FTR)", C_ORANGE, 7720000, 3400000),
    ]
    for name, c, lx, lw in legend_items:
        _add_rect(slide, lx, legend_y + 45000, 210312, 210312, fill_rgb=c, line_rgb=None)
        _add_textbox(
            slide, lx + 274320, legend_y, lw, 300000, name,
            size_pt=14.5, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
        )


def _build_slide10_motivation(slide, orig: dict, fast_flat: dict) -> None:
    """Motivation: compare Original ClustGDD vs CAAR-B bottlenecks."""
    _init_chrome(slide, "Motivation", "Where does the distillation time go?", 10)
    bars = [
        ("arxiv · Original", orig["ogbn-arxiv"]),
        ("arxiv · CAAR-B", fast_flat["ogbn-arxiv"]["caar_b"]),
        ("Reddit · Original", orig["reddit"]),
        ("Reddit · CAAR-B", fast_flat["reddit"]["caar_b"]),
    ]
    max_t = max(d["distill_s"] for _, d in bars)
    _draw_stacked_bars(
        slide, bars, max_t,
        y0=2060000, bar_h=375000, step_y=545000,
        group_break_after=2, group_gap=180000, legend_y=4760000, min_seg_label_s=3.5,
    )

    _add_textbox(
        slide, 920000, 5070000, 10400000, 500000,
        "Original phase times are estimates. Its clustering timer covers fitting only. CAAR-B also includes feature aggregation.",
        size_pt=13.5, color=C_SLATE, italic=True, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
    )
    _add_textbox(
        slide, 969264, 5660136, 10222992, 384048,
        "Original → CAAR-B     " + "   |   ".join(
            f"{DATASET_LABELS[d]} total: {orig[d]['distill_s']:.2f} → {fast_flat[d]['caar_b']['distill_s']:.2f} s"
            for d in ("ogbn-arxiv", "reddit")
        ),
        size_pt=17.5, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
    )


def _build_table(slide, headers: list[str], rows: list[list[str]], col_widths: list[int],
                 x0: int = 760000, y0: int = 2050000, row_h: int = 470000,
                 header_pt: float = 16.0, cell_pt: float = 16.5,
                 bold_cols: set[int] | None = None, highlight_col: int | None = None) -> None:
    bold_cols = bold_cols or set()
    cx = x0
    for hdr, cw in zip(headers, col_widths):
        cell = _add_rect(slide, cx, y0, cw, row_h, fill_rgb=C_BLUE, line_rgb=C_WHITE, line_width_emu=10160)
        _set_text(cell, hdr, header_pt, color=C_WHITE, bold=True, align=PP_ALIGN.CENTER)
        cx += cw
    for i, row in enumerate(rows):
        y = y0 + (i + 1) * row_h
        bg = C_ROW_A if i % 2 == 0 else C_ROW_B
        cx = x0
        for j, (val, cw) in enumerate(zip(row, col_widths)):
            cell_bg = C_ROW_ORIG if j == 1 else bg
            cell = _add_rect(slide, cx, y, cw, row_h, fill_rgb=cell_bg, line_rgb=C_WHITE, line_width_emu=10160)
            is_bold = (j in bold_cols) or (j == 0)
            clr = C_TEAL if (j == highlight_col and not val.startswith("-")) else C_TEXT
            _set_text(cell, val, cell_pt, color=clr, bold=is_bold, align=PP_ALIGN.CENTER)
            cx += cw


def _build_slide17_time(slide, orig: dict, fast_flat: dict) -> None:
    """Distillation time: four-setting comparison Original vs CAAR-B vs Stage 1/2."""
    orig_ratios = [orig[ds]["distill_s"] / fast_flat[ds]["stage2_ridge_paftr"]["distill_s"] for ds in DATASET_ORDER]
    caar_ratios = [fast_flat[ds]["caar_b"]["distill_s"] / fast_flat[ds]["stage2_ridge_paftr"]["distill_s"] for ds in DATASET_ORDER]
    title = (
        f"Distillation time: {min(orig_ratios):.1f}×–{max(orig_ratios):.1f}× vs Original, "
        f"{min(caar_ratios):.1f}×–{max(caar_ratios):.1f}× vs CAAR-B"
    )
    _init_chrome(slide, "Experiments", title, 17)

    headers = ["Dataset", "Original (s)", "CAAR-B (s)", "Stage 1 (s)", "Stage 2 (s)", "vs Orig.", "vs CAAR-B"]
    col_widths = [1750000, 1520000, 1520000, 1460000, 1460000, 1480000, 1480000]
    rows = []
    for ds in DATASET_ORDER:
        t_orig = orig[ds]["distill_s"]
        t_caar = fast_flat[ds]["caar_b"]["distill_s"]
        t_s1 = fast_flat[ds]["stage1_paftr"]["distill_s"]
        t_s2 = fast_flat[ds]["stage2_ridge_paftr"]["distill_s"]
        rows.append([
            DATASET_LABELS[ds],
            f"{t_orig:.3f}",
            f"{t_caar:.3f}",
            f"{t_s1:.3f}",
            f"{t_s2:.3f}",
            f"{t_orig / t_s2:.1f}×",
            f"{t_caar / t_s2:.1f}×",
        ])

    _build_table(slide, headers, rows, col_widths, bold_cols={4, 5, 6}, highlight_col=5)

    saved_orig = [(1.0 - fast_flat[ds]["stage2_ridge_paftr"]["distill_s"] / orig[ds]["distill_s"]) * 100.0 for ds in DATASET_ORDER]
    saved_caar = [(1.0 - fast_flat[ds]["stage2_ridge_paftr"]["distill_s"] / fast_flat[ds]["caar_b"]["distill_s"]) * 100.0 for ds in DATASET_ORDER]
    _add_textbox(
        slide, 760000, 5020000, 10670000, 460000,
        f"Stage 2 cuts distillation time by {min(saved_orig):.1f}%–{max(saved_orig):.1f}% vs Original ClustGDD "
        f"({min(saved_caar):.1f}%–{max(saved_caar):.1f}% vs CAAR-B).",
        size_pt=18.5, color=C_BLUE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
    )
    _add_textbox(
        slide, 760000, 5660136, 10670000, 384048,
        "Speedup divides mean baseline distillation time by mean Stage 2 time. Downstream training is excluded.",
        size_pt=16.5, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
    )


def _build_slide18_breakdown(slide, orig: dict, fast_flat: dict) -> None:
    """Breakdown: 3 bars per dataset (Original, CAAR-B, Stage 2) on ogbn-arxiv and Reddit."""
    _init_chrome(slide, "Experiments", "What contributes to the speedup?", 18)
    bars = [
        ("arxiv · Original", orig["ogbn-arxiv"]),
        ("arxiv · CAAR-B", fast_flat["ogbn-arxiv"]["caar_b"]),
        ("arxiv · Stage 2 (Ours)", fast_flat["ogbn-arxiv"]["stage2_ridge_paftr"]),
        ("Reddit · Original", orig["reddit"]),
        ("Reddit · CAAR-B", fast_flat["reddit"]["caar_b"]),
        ("Reddit · Stage 2 (Ours)", fast_flat["reddit"]["stage2_ridge_paftr"]),
    ]
    max_t = max(d["distill_s"] for _, d in bars)
    _draw_stacked_bars(
        slide, bars, max_t,
        y0=1980000, bar_h=275000, step_y=415000,
        group_break_after=3, group_gap=150000, legend_y=4864608, min_seg_label_s=4.5,
    )
    _add_textbox(
        slide, 969264, 5660136, 10222992, 384048,
        "Original GLS includes other phase-one work. Compare total times across methods.",
        size_pt=17.5, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
    )


def _build_slide19_accuracy(slide, orig: dict, fast_flat: dict, paired: dict, margin: float) -> None:
    """Test accuracy: four-setting comparison at fixed 600-epoch GCN budget."""
    _init_chrome(slide, "Experiments", "Test accuracy: same 600-epoch GCN", 19)

    headers = ["Dataset", "Original (%)", "CAAR-B (%)", "Stage 1 (%)", "Stage 2 (%)", "Δ vs Orig.", "Δ vs CAAR-B"]
    col_widths = [1750000, 1520000, 1520000, 1460000, 1460000, 1480000, 1480000]
    rows = []
    for ds in DATASET_ORDER:
        a_orig = orig[ds]["acc"] * 100.0
        a_caar = fast_flat[ds]["caar_b"]["acc"] * 100.0
        a_s1 = fast_flat[ds]["stage1_paftr"]["acc"] * 100.0
        a_s2 = fast_flat[ds]["stage2_ridge_paftr"]["acc"] * 100.0
        d_orig = a_s2 - a_orig
        d_caar = paired[ds]["stage2_ridge_paftr vs caar_b"]["acc_pp"][0]
        rows.append([
            DATASET_LABELS[ds],
            f"{a_orig:.3f}",
            f"{a_caar:.3f}",
            f"{a_s1:.3f}",
            f"{a_s2:.3f}",
            f"{d_orig:+.3f}",
            f"{d_caar:+.3f}",
        ])

    _build_table(slide, headers, rows, col_widths, bold_cols={4}, highlight_col=None)

    cit_ci = paired["citeseer"]["stage2_ridge_paftr vs caar_b"]["acc_pp"]
    _add_textbox(
        slide, 760000, 4975000, 10670000, 380000,
        f"{sum(paired[d]['stage2_ridge_paftr vs caar_b']['acc_pp'][0] >= -margin for d in DATASET_ORDER)}/5 meet the mean margin vs CAAR-B. "
        + "Vs Original (pp): " + ", ".join(f"{DATASET_LABELS[d]} {100*(fast_flat[d]['stage2_ridge_paftr']['acc']-orig[d]['acc']):+.2f}" for d in ('flickr','ogbn-arxiv','reddit')),
        size_pt=16.5, color=C_TEXT, bold=True, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
    )
    _add_textbox(
        slide, 760000, 5430000, 10670000, 420000,
        f"Citeseer vs CAAR-B: {cit_ci[0]:+.3f} pp. The 95% CI [{cit_ci[1]:+.3f}, {cit_ci[2]:+.3f}] pp "
        + ("crosses" if cit_ci[1] < -margin < cit_ci[2] else "does not cross")
        + f" the −{margin:.1f} pp margin.",
        size_pt=16.5, color=C_ORANGE, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
    )


def _build_slide20_discussion(slide, orig: dict, fast_flat: dict) -> None:
    """Discussion (page 20, before Conclusions): add Original tail recall & fix Ridge limitation."""
    _init_chrome(slide, "Discussion", "Trade-offs beyond overall accuracy", 20)

    _add_textbox(
        slide, 960120, 2020824, 5100000, 374904,
        "Reddit: tail-class recall (%)",
        size_pt=21.0, color=C_TEXT, bold=True, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
    )

    t_orig = orig["reddit"]["tail_recall"] * 100.0
    t_caar = fast_flat["reddit"]["caar_b"]["tail_recall"] * 100.0
    t_s1 = fast_flat["reddit"]["stage1_paftr"]["tail_recall"] * 100.0
    t_s2 = fast_flat["reddit"]["stage2_ridge_paftr"]["tail_recall"] * 100.0

    items = [
        ("Original", t_orig, C_SLATE),
        ("CAAR-B", t_caar, C_BLUE),
        ("Stage 1", t_s1, C_TEAL),
        ("Stage 2", t_s2, C_TEAL),
    ]
    max_bar = 3100000
    for idx, (lbl, val, clr) in enumerate(items):
        y = 2560000 + idx * 540000
        _add_textbox(slide, 960120, y, 1280160, 340000, lbl, size_pt=17.5, color=C_TEXT)
        bw = int(round((val / 100.0) * max_bar))
        _add_rect(slide, 2320000, y + 25000, bw, 280000, fill_rgb=clr, line_rgb=None)
        _add_textbox(slide, 5550000, y, 760000, 340000, f"{val:.1f}%", size_pt=17.5, color=C_TEXT, align=PP_ALIGN.RIGHT)

    ax_orig = orig["ogbn-arxiv"]["tail_recall"] * 100.0
    ax_caar = fast_flat["ogbn-arxiv"]["caar_b"]["tail_recall"] * 100.0
    ax_s2 = fast_flat["ogbn-arxiv"]["stage2_ridge_paftr"]["tail_recall"] * 100.0
    _add_textbox(
        slide, 960120, 4720000, 5500000, 740000,
        (
            f"Reddit Stage 2: {t_s2 - t_orig:+.2f} pp vs Orig., {t_s2 - t_caar:+.1f} pp vs CAAR-B\n"
            f"ogbn-arxiv tail recall: Orig. {ax_orig:.1f}% → CAAR-B {ax_caar:.1f}% → Stage 2 {ax_s2:.1f}% "
            f"({ax_s2 - ax_orig:+.1f} pp vs Orig.)"
        ),
        size_pt=14.5, color=C_ORANGE, bold=True, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
    )

    _add_textbox(
        slide, 6720840, 2020824, 4400000, 374904,
        "Other limitations",
        size_pt=21.0, color=C_TEXT, bold=True, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
    )
    bullets = [
        "• Hard assignments can violate soft capacity targets.",
        "• Ridge-SVD assumes an affine teacher (not directly applicable to nonlinear teachers).",
        "• Flickr Stage 2: tail recall 0.000%, Macro-F1 14.910%.",
    ]
    for idx, btxt in enumerate(bullets):
        _add_textbox(
            slide, 6720840, 2600000 + idx * 780000, 4420000, 700000,
            btxt, size_pt=17.5, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
        )

    _add_textbox(
        slide, 969264, 5660136, 10222992, 384048,
        "Tail recall: bottom ⌊C/4⌋ by training count, if tested. Cora and Citeseer tie across all classes, selecting class 0.",
        size_pt=14.0, color=C_ORANGE, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
    )


def _build_slide21_conclusions(slide, orig: dict, fast_flat: dict) -> None:
    """Conclusions (page 21, after Discussion)."""
    _init_chrome(slide, "Conclusions", "Key algorithmic contributions", 21)

    orig_ratios = [orig[ds]["distill_s"] / fast_flat[ds]["stage2_ridge_paftr"]["distill_s"] for ds in DATASET_ORDER]
    caar_ratios = [fast_flat[ds]["caar_b"]["distill_s"] / fast_flat[ds]["stage2_ridge_paftr"]["distill_s"] for ds in DATASET_ORDER]

    gaps = [100 * (v["stage2_ridge_paftr"]["acc"] - v["caar_b"]["acc"]) for v in fast_flat.values()]
    rd = fast_flat["reddit"]
    tail_gap = 100 * (rd["stage2_ridge_paftr"]["tail_recall"] - rd["caar_b"]["tail_recall"])
    contribs = [
        "PA-FTR refines one synthetic graph with a frozen teacher.",
        "Ridge-SVD: closed-form primal/dual affine teacher warm-start exploiting FC1 (with_relu=False).",
        "GPU Sinkhorn-OT targets similar cluster sizes within each predicted class.",
    ]
    for idx, txt in enumerate(contribs):
        y = 2030000 + idx * 540000
        _add_textbox(slide, 1005840, y, 201168, 365760, "•", size_pt=20.0, color=C_BLUE, bold=True)
        _add_textbox(slide, 1289304, y, 9774936, 460000, txt, size_pt=18.5, color=C_TEXT)

    _add_textbox(
        slide, 960120, 3920000, 10222992, 704088,
        f"Distillation speedup: {min(orig_ratios):.1f}×–{max(orig_ratios):.1f}× vs Original   |   "
        f"{min(caar_ratios):.1f}×–{max(caar_ratios):.1f}× vs CAAR-B",
        size_pt=20.0, color=C_BLUE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
    )
    _add_textbox(
        slide, 969264, 4910328, 10222992, 420624,
        f"Stage 2 vs CAAR-B: accuracy {min(gaps):+.2f} to {max(gaps):+.2f} pp. Reddit tail recall {tail_gap:+.1f} pp.",
        size_pt=17.5, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
    )
    _add_textbox(
        slide, 969264, 5486400, 10222992, 429768,
        "Thank you!  /  Questions?",
        size_pt=24.0, color=C_TEXT, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE,
    )


def _reorder_slides(prs: Presentation, desired_zero_based_indices: list[int]) -> None:
    sldIdLst = prs.slides._sldIdLst
    children = list(sldIdLst)
    for child in children:
        sldIdLst.remove(child)
    for idx in desired_zero_based_indices:
        sldIdLst.append(children[idx])


def main() -> None:
    orig, fast_flat, paired, margin = _load_metrics()
    prs = Presentation(str(SRC_PPTX))
    assert len(prs.slides) == 24, f"Expected 24 source slides, got {len(prs.slides)}"

    # Update Slide 2 (Outline) item 3
    outline = prs.slides[1]
    for sh in outline.shapes:
        if sh.has_text_frame and "3.   Bottlenecks & FastClustGDD" in sh.text_frame.text:
            _set_text(
                sh, "3.   Baselines, Bottlenecks & FastClustGDD",
                25.0, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
            )

    # Add new Slide 9 at end, then reorder into position 8 (0-based)
    new_slide = prs.slides.add_slide(prs.slide_layouts[0])
    _build_slide9_baselines(new_slide, orig, fast_flat)

    order = list(range(0, 8)) + [24] + list(range(8, 18)) + [19, 18] + list(range(20, 24))
    _reorder_slides(prs, order)
    assert len(prs.slides) == 25

    # Slide 4: introduce ClustGDD Theorem 3.1 explicitly in Background
    for sh in prs.slides[3].shapes:
        if sh.has_text_frame and "Balanced sizes + small WCSS" in sh.text_frame.text:
            sh.height = 430000
            _set_text(
                sh,
                "Size balance bounds the mean gap (Thm. 3.1). WCSS relates to the covariance bound (Thm. 3.2 and analysis).",
                17.5, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
            )

    _build_slide10_motivation(prs.slides[9], orig, fast_flat)

    _update_bottom_note(
        prs.slides[10],
        "Algorithmic changes applied atop CAAR-B; downstream GCN budget fixed at 600 epochs.",
        size_pt=17.5,
    )
    _update_bottom_note(
        prs.slides[11],
        "The SVD block represents W₀ if width ≥ rank(W₀). Extra hidden units add small random weights.",
        size_pt=17.5,
    )
    _update_bottom_note(
        prs.slides[12],
        "Soft assignments target equal column totals within each predicted class. Argmax can break this balance.",
        size_pt=17.5,
    )
    _update_bottom_note(
        prs.slides[13],
        "After precomputation, each of 50 updates uses one synthetic graph. No full-graph pass is needed inside the loop.",
        size_pt=17.0,
    )

    # Slide 15: define p̄ₖ and wₖ inline on the PA-FTR loss slide
    for sh in prs.slides[14].shapes:
        if sh.has_text_frame and "Higher confidence" in sh.text_frame.text:
            sh.top = 5600000
            sh.height = 460000
            _set_text(
                sh,
                "Teacher confidence sets γₖ ≤ 0.5. For a 60/40 posterior, γₖ = 0.30. Class weight wₖ scales the hard-label term.",
                15.5, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
            )

    for sh in prs.slides[15].shapes:
        if sh.has_text_frame and sh.text_frame.text.strip() == "•" and sh.top > 5100000:
            sh.top = 5210000
        elif sh.has_text_frame and "Compare CAAR-B" in sh.text_frame.text:
            _set_text(
                sh, "Original, CAAR-B, Stage 1 and Stage 2 use 600 GCN epochs on RTX PRO 6000.",
                18.5, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
            )
        elif sh.has_text_frame and "5 seeds (15–19)" in sh.text_frame.text:
            sh.top = 5210000
            sh.height = 440000
            _set_text(
                sh,
                "5 seeds (15–19) × 5 runs. Pilot (21–22) on Flickr, ogbn-arxiv and Reddit only.",
                16.5, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
            )
        elif sh.has_text_frame and "Evaluate distillation time" in sh.text_frame.text:
            sh.top = 5700000
            sh.height = 400000
            _set_text(
                sh,
                "Transductive (Cora, Citeseer, ogbn-arxiv) & Inductive (Flickr, Reddit); evaluate time, ACC, and tail-class recall.",
                16.5, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.MIDDLE,
            )

    # Fix Slide 6 GLS summation upper index (t = 0, ..., T - 1) to match implementation
    for sh in prs.slides[5].shapes:
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    if "(t = 0, …, T)" in r.text:
                        r.text = r.text.replace("(t = 0, …, T)", "(t = 0, …, T − 1)")

    _build_slide17_time(prs.slides[16], orig, fast_flat)
    _build_slide18_breakdown(prs.slides[17], orig, fast_flat)
    _build_slide19_accuracy(prs.slides[18], orig, fast_flat, paired, margin)
    _build_slide20_discussion(prs.slides[19], orig, fast_flat)
    _build_slide21_conclusions(prs.slides[20], orig, fast_flat)

    for sh in prs.slides[24].shapes:
        if sh.has_text_frame and "same reduction also works for CAAR-B" in sh.text_frame.text:
            _set_text(
                sh, "The same 300-epoch reduction also works for CAAR-B on several datasets.",
                18.5, color=C_TEXT, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
            )

    for idx, slide in enumerate(prs.slides, start=1):
        if idx > 1:
            _update_page_number(slide, idx)

    # Keep the original template intact and apply corrections on every rebuild.
    wording = {
        "Stage 2 is the fair comparison for the three distillation modifications.": "Stage 2 compares the full pipeline with CAAR-B at 600 epochs.",
        "5.   Conclusions": "5.   Discussion and Conclusions",
        "Train GNN": "Trained GNN",
        "Evaluate the trained GNN on the original, uncompressed test graph.": "Evaluate on held-out nodes or on the inductive test graph.",
        "H = ZW       P = softmax(H)": "H = ZW + 𝟙bᵀ    P = softmax(H)",
        "Aggregate edges": "Clear diagonal after pooling",
        "The number of clusters equals the target number of synthetic nodes.": "C̃ᵢₖ = 1/|Cₖ| for members of cluster k and zero otherwise.",
        "Original features Z": "Smoothed features Z",
        "800 - 2000 epochs": "80–2,000 epochs",
        "Q ∝ exp(−D / ε)": "K = exp(−D / ε)     Q = diag(u) K diag(v)",
        "Xfinal = X′ + sΔ,     s = RMS(X′)": "Xfinal = X′ + sΔ,   s = max(RMS(X′), 10⁻⁸)",
        "Steps / learning rate": "Steps / initial learning rate",
        "Teacher frozen; anchor regularizes the mean squared unscaled offset.": "Average posteriors over training members. If there are none, use the whole cluster.",
    }
    for slide in prs.slides:
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    for run in paragraph.runs:
                        run.text = run.text.replace("purity-aware", "confidence-weighted")
                        if run.text in wording:
                            run.text = wording[run.text]
    # Keep the revised deck's source annotations and page-specific explanations.
    from slide_notes import SPEAKER_NOTES, _set_speaker_notes
    template = next(sl.notes_slide.notes_placeholder._element for sl in prs.slides
                    if sl.has_notes_slide and sl.notes_slide.notes_placeholder is not None)
    for page, slide in enumerate(prs.slides, 1):
        tf = slide.notes_slide.notes_text_frame
        title, sep, sources = (tf.text if tf else "").partition("[Sources]")
        if page in {1, 4, 9, 10, 12, 15, 16, 20, 21, 22, 25}:
            title = SPEAKER_NOTES[page]
            if page == 9:
                title = title.replace("第三列 + PA-FTR", "Stage 1").replace("第四列 FastClustGDD", "Stage 2")
            if page == 20:
                title = title.replace("兩圖各取", "兩個資料集各取")
        title = title.replace("這次主報告只講 Stage 2", "這次主報告以 Stage 2 為主")
        sources = sources.replace("fastgdd_repro_pkg.tar(1).gz, ", "")
        _set_speaker_notes(slide, title.rstrip() + ("\\n\\n" + sep + sources if sep else ""), template)
    prs.save(str(OUT_PPTX))
    print(f"WROTE {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
