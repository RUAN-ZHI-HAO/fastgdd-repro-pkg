"""Build the 24-slide talk and six backup slides from the archived deck."""

import json
import math
from copy import deepcopy
from slide_notes import SPEAKER_NOTES, _set_speaker_notes
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC_PPTX = ROOT / "archive" / "FastClustGDD_Group2_revised.pptx"
OUT_PPTX = ROOT / "FastClustGDD_Group2_v2.pptx"
ORIG_JSON = HERE / "original_results.json"
FAST_JSON = HERE / "results.json"
CONV_JSON = HERE / "convergence_results.json"
PRODUCTS_JSON = HERE / "ogbn_products_results.json"
FC1_JSON = HERE / "fc1_five_datasets_results.json"

FONT_NAME = "Times New Roman"

# Palette matching existing deck
C_TEXT = RGBColor(0x1B, 0x24, 0x30)
C_MUTED = RGBColor(0x52, 0x60, 0x71)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BLUE = RGBColor(0x3B, 0x6E, 0xB5)
C_BLUE_LIGHT = RGBColor(0xE8, 0xF0, 0xFA)
C_TEAL = RGBColor(0x1F, 0x7A, 0x67)
C_TEAL_LIGHT = RGBColor(0xE4, 0xF4, 0xF0)
C_ORANGE = RGBColor(0xC2, 0x6D, 0x2D)
C_ORANGE_LIGHT = RGBColor(0xFB, 0xEE, 0xE4)
C_PURPLE = RGBColor(0x7B, 0x68, 0xA6)
C_PURPLE_LIGHT = RGBColor(0xF0, 0xEC, 0xF8)
C_SLATE = RGBColor(0x5B, 0x67, 0x76)
C_SLATE_LIGHT = RGBColor(0xEB, 0xEE, 0xF2)
C_CARD_BG = RGBColor(0xF6, 0xF8, 0xFB)
C_BORDER = RGBColor(0xD3, 0xDC, 0xE6)
C_ROW_A = RGBColor(0xF1, 0xF5, 0xFA)
C_ROW_B = RGBColor(0xFF, 0xFF, 0xFF)
C_RED = RGBColor(0xB8, 0x3B, 0x3B)

DATASET_LABELS = {
    "cora": "Cora",
    "citeseer": "Citeseer",
    "flickr": "Flickr",
    "ogbn-arxiv": "ogbn-arxiv",
    "reddit": "Reddit",
}
DATASET_ORDER = ("cora", "citeseer", "flickr", "ogbn-arxiv", "reddit")


def _load_data():
    orig = json.loads(ORIG_JSON.read_text(encoding="utf-8"))["aggregate"]
    fast_raw = json.loads(FAST_JSON.read_text(encoding="utf-8"))
    fast = {
        ds: {arm: {k: v[0] for k, v in vals.items()} for arm, vals in arms.items()}
        for ds, arms in fast_raw["aggregate"].items()
    }
    conv = json.loads(CONV_JSON.read_text(encoding="utf-8"))
    products = json.loads(PRODUCTS_JSON.read_text(encoding="utf-8"))
    fc1 = json.loads(FC1_JSON.read_text(encoding="utf-8"))
    return orig, fast, fast_raw["paired"], conv, products, fc1


def _style_run(
    run,
    size_pt: float,
    color: RGBColor = C_TEXT,
    bold: bool = False,
    italic: bool = False,
):
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.italic = italic
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", FONT_NAME)


def _set_rich_text(
    shape,
    segments: list[tuple[str, bool] | tuple[str, bool, RGBColor]],
    size_pt: float,
    color: RGBColor = C_TEXT,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.MIDDLE,
    margin_lr: float = 0.08,
    margin_tb: float = 0.04,
):
    """Set mixed bold/regular runs inside a shape's text frame."""
    tf = shape.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)
    p = tf.paragraphs[0]
    p.alignment = align
    for seg in segments:
        txt = seg[0]
        is_bold = seg[1]
        seg_color = seg[2] if len(seg) > 2 else color
        r = p.add_run()
        r.text = txt
        _style_run(r, size_pt, color=seg_color, bold=is_bold)


def _add_rect(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill: RGBColor | None = None,
    line_color: RGBColor | None = None,
    line_pt: float = 1.0,
    rounded: bool = False,
):
    stype = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(
        stype, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    if rounded and len(sh.adjustments) > 0:
        sh.adjustments[0] = 0.08
    if fill is not None:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    else:
        sh.fill.background()
    if line_color is not None:
        sh.line.color.rgb = line_color
        sh.line.width = Pt(line_pt)
    else:
        sh.line.fill.background()
    return sh


def _add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    segments: list,
    size_pt: float,
    color: RGBColor = C_TEXT,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.MIDDLE,
):
    tb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    _set_rich_text(
        tb,
        segments,
        size_pt,
        color=color,
        align=align,
        anchor=anchor,
        margin_lr=0.04,
        margin_tb=0.02,
    )
    return tb


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    accent: RGBColor,
    title: str,
    body_segments: list,
    bg: RGBColor = C_CARD_BG,
    title_size: float = 17.0,
    body_size: float = 14.5,
):
    """Editable visual card with top/left accent bar, bold title, and rich-text body."""
    _add_rect(
        slide,
        left,
        top,
        width,
        height,
        fill=bg,
        line_color=C_BORDER,
        line_pt=0.75,
        rounded=True,
    )
    _add_rect(
        slide, left, top, width, 0.09, fill=accent, line_color=None, rounded=False
    )
    _add_textbox(
        slide,
        left + 0.14,
        top + 0.15,
        width - 0.28,
        0.42,
        [(title, True, accent)],
        title_size,
        align=PP_ALIGN.LEFT,
        anchor=MSO_ANCHOR.TOP,
    )
    _add_textbox(
        slide,
        left + 0.14,
        top + 0.56,
        width - 0.28,
        height - 0.64,
        body_segments,
        body_size,
        color=C_TEXT,
        align=PP_ALIGN.LEFT,
        anchor=MSO_ANCHOR.TOP,
    )


def _clear_slide_body(slide, keep_subtitle: bool = True):
    """Remove all shapes below the header/subtitle while preserving chrome, title, page num."""
    to_remove = []
    for sh in slide.shapes:
        # Preserve background/header shapes (top < 1.6 in) and page number (top > 6.65 in, left > 11.5 in)
        if sh.top < Inches(1.62):
            continue
        if sh.top > Inches(6.65) and sh.left > Inches(11.5):
            continue
        if (
            keep_subtitle
            and sh.top < Inches(2.10)
            and sh.height < Inches(0.55)
            and sh.has_text_frame
        ):
            continue
        to_remove.append(sh)
    for sh in to_remove:
        sh._element.getparent().remove(sh._element)


def _set_subtitle(slide, text: str):
    for sh in slide.shapes:
        if (
            Inches(1.55) <= sh.top <= Inches(2.05)
            and sh.has_text_frame
            and sh.height < Inches(0.55)
        ):
            _set_rich_text(
                sh,
                [(text, True, C_TEXT)],
                22.0,
                align=PP_ALIGN.LEFT,
                anchor=MSO_ANCHOR.MIDDLE,
                margin_lr=0.0,
            )
            return


def _replace_terms_in_slide(slide):
    """Replace internal dev names across all remaining shapes on a slide."""
    replacements = [
        ("CAAR-B (Eng. Baseline)", "ClustGDD-Bal"),
        ("CAAR-B (Eng.)", "ClustGDD-Bal"),
        ("CAAR-B", "ClustGDD-Bal"),
        ("Stage 2 (Ours)", "FastClustGDD"),
        ("FastClustGDD · Stage 2", "FastClustGDD"),
        ("FastClustGDD · Stage 1", "+ PA-FTR"),
        ("Stage 2", "FastClustGDD"),
        ("Stage 1", "+ PA-FTR"),
        ("Stage 3", "300-epoch GCN"),
        ("hard_scale", "s_hard"),
        ("tail_beta", "β_tail"),
        ("(t = 0, …, T)", "(t = 0, …, T − 1)"),
    ]
    for sh in slide.shapes:
        if sh.has_text_frame:
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    for old, new in replacements:
                        if old in r.text:
                            r.text = r.text.replace(old, new)


def _sync_backup_chrome(slide, ref_slide=None):
    """Bold Backup slide title and ensure bottom horizontal rule matches main slides."""
    if len(slide.shapes) > 2 and slide.shapes[2].has_text_frame:
        _set_rich_text(slide.shapes[2], [(slide.shapes[2].text.strip(), True)], 29, margin_lr=0)
    if ref_slide is not None:
        has_bottom_rule = any(
            sh.top > Inches(6.4) and sh.height < Inches(0.08) and sh.width > Inches(9.0)
            for sh in slide.shapes
        )
        if not has_bottom_rule:
            for rsh in ref_slide.shapes:
                if rsh.top > Inches(6.4) and rsh.height < Inches(0.08) and rsh.width > Inches(9.0):
                    slide.shapes._spTree.insert_element_before(deepcopy(rsh._element), "p:extLst")
                    break


def _build_slide22_backup_ridge(slide, ref_slide=None):
    """Visual Primal vs Dual cards + bolded note."""
    _sync_backup_chrome(slide, ref_slide)
    _clear_slide_body(slide)
    _set_subtitle(slide, "Closed-form Ridge initialization (Primal / Dual switching)")

    top_eq = _add_rect(slide, 0.85, 2.22, 11.63, 0.64, fill=C_SLATE_LIGHT, rounded=True)
    _set_rich_text(
        top_eq,
        [
            ("Center features & labels:   ", True),
            ("Zc = Ztrain − mean(Ztrain),     Yc = Y − mean(Y)", False),
        ],
        17.0,
        align=PP_ALIGN.CENTER,
    )

    _add_card(
        slide,
        0.85,
        3.04,
        5.65,
        1.82,
        C_BLUE,
        "Primal Form  (Ntrain ≥ d)",
        [
            ("W₀ = (ZcᵀZc + λI)⁻¹ ZcᵀYc\n\n", True),
            ("d × d system", True, C_BLUE),
            (" (large N)", False),
        ],
        title_size=17.5,
        body_size=16.5,
    )
    _add_card(
        slide,
        6.83,
        3.04,
        5.65,
        1.82,
        C_TEAL,
        "Dual Form  (Ntrain < d)",
        [
            ("W₀ = Zcᵀ (ZcZcᵀ + λI)⁻¹ Yc\n\n", True),
            ("N × N system", True, C_TEAL),
            (" (small N)", False),
        ],
        title_size=17.5,
        body_size=16.5,
    )

    bias_box = _add_rect(
        slide,
        0.85,
        5.04,
        11.63,
        0.58,
        fill=C_CARD_BG,
        line_color=C_BORDER,
        line_pt=0.75,
        rounded=True,
    )
    _set_rich_text(
        bias_box,
        [
            ("Unpenalized bias:  ", True),
            ("b₀ = mean(Y) − mean(Ztrain) W₀", False),
            ("   |   Audit (≤256 rows): max |ΔW| ", False),
            ("< 10⁻⁴", True, C_TEAL),
        ],
        16.0,
        align=PP_ALIGN.CENTER,
    )

    foot = _add_rect(slide, 0.85, 5.80, 11.63, 0.56, fill=C_BLUE_LIGHT, rounded=True)
    _set_rich_text(
        foot,
        [
            ("λ = 1.0", True),
            ("  ·  SVD into 2 linear layers  ·  ", False),
            ("250-step CE fine-tuning", True),
        ],
        15.5,
        align=PP_ALIGN.CENTER,
    )


def _build_slide23_backup_sinkhorn(slide, ref_slide=None):
    """Visual 2-stage flow for Sinkhorn-OT."""
    _sync_backup_chrome(slide, ref_slide)
    _clear_slide_body(slide)
    _set_subtitle(slide, "Capacity-aware soft assignment within each predicted class")

    _add_card(
        slide,
        0.85,
        2.25,
        5.55,
        2.80,
        C_BLUE,
        "Step 1: GPU Warm-Up",
        [
            ("• ", False),
            ("Proportional k clusters", True),
            (" per predicted class\n\n", False),
            ("• ", False),
            ("GPU K-means++", True),
            (" init (pool ≤ 4,096)\n\n", False),
            ("• Up to ", False),
            ("8 Lloyd iterations", True),
            ("", False),
        ],
        title_size=17.5,
        body_size=16.0,
    )
    _add_card(
        slide,
        6.93,
        2.25,
        5.55,
        2.80,
        C_TEAL,
        "Step 2: Log-Space Sinkhorn-OT",
        [
            ("Dᵢⱼ = ‖ hᵢ − μⱼ ‖²,    K = exp(−D / ε)\n\n", True),
            ("Q = diag(u) K diag(v)   s.t.  ", True),
            ("Σⱼ Qᵢⱼ ≈ 1,  Σᵢ Qᵢⱼ ≈ M / k\n\n", True, C_TEAL),
            ("• ", False),
            ("6 rounds × 20 log-space steps", True),
            ("", False),
        ],
        title_size=17.5,
        body_size=15.5,
    )

    arr = _add_rect(slide, 6.46, 3.44, 0.42, 0.42, fill=C_TEAL, rounded=True)
    _set_rich_text(arr, [("→", True, C_WHITE)], 18.0, align=PP_ALIGN.CENTER)

    foot = _add_rect(
        slide,
        0.85,
        5.32,
        11.63,
        0.80,
        fill=C_ORANGE_LIGHT,
        line_color=C_ORANGE,
        line_pt=0.75,
        rounded=True,
    )
    _set_rich_text(
        foot,
        [
            ("Post-step: ", True, C_ORANGE),
            ("argmax + farthest-point repair", True),
            (" → fast approximate balance, ", False),
            ("no strict cap.", True),
        ],
        15.5,
        align=PP_ALIGN.CENTER,
    )


def _build_slide24_backup_paftr(slide, ref_slide=None):
    """Clean formulas + readable parameter table (no raw snake_case names)."""
    _sync_backup_chrome(slide, ref_slide)
    _clear_slide_body(slide)
    _set_subtitle(slide, "PA-FTR loss and selected hyperparameters")

    _add_rect(
        slide,
        0.85,
        2.22,
        6.10,
        3.35,
        fill=C_CARD_BG,
        line_color=C_BORDER,
        line_pt=0.75,
        rounded=True,
    )
    _add_rect(slide, 0.85, 2.22, 6.10, 0.09, fill=C_TEAL)
    _add_textbox(
        slide, 1.02, 2.38, 5.75, 0.38, [("Core Equations", True, C_TEAL)], 17.0
    )
    _add_textbox(
        slide,
        1.02,
        2.80,
        5.75,
        2.70,
        [
            ("Propagation polynomial:\n", True, C_MUTED),
            ("M = (1 − α) Σ αᵗ (A′)ᵗ,   t = 0, …, Tpost − 1\n\n", False),
            ("Cluster posterior & confidence:\n", True, C_MUTED),
            ("p̄ₖ = mean softmax(Hᵢ / τ),   uₖ = max(p̄ₖ)\n\n", False),
            ("RMS-scaled residual:\n", True, C_MUTED),
            ("Xfinal = X′ + sΔ,   s = max(RMS(X′), 10⁻⁸)", False),
        ],
        15.0,
        anchor=MSO_ANCHOR.TOP,
    )

    # Right hyperparameter table
    hx1, hw1 = 7.20, 3.25
    hx2, hw2 = 10.45, 2.03
    h1 = _add_rect(slide, hx1, 2.22, hw1, 0.46, fill=C_BLUE)
    h2 = _add_rect(slide, hx2, 2.22, hw2, 0.46, fill=C_BLUE)
    _set_rich_text(h1, [("Hyperparameter", True, C_WHITE)], 14.0, align=PP_ALIGN.CENTER)
    _set_rich_text(h2, [("Selected Value", True, C_WHITE)], 14.0, align=PP_ALIGN.CENTER)

    params = [
        ("Hard-label scale (s_hard)", "0.5"),
        ("Temperature (τ)", "1.0"),
        ("Frequency mix (β_tail)", "0.25"),
        ("Anchor weight (λ_anc)", "0.4"),
        ("Refinement steps", "50"),
        ("Initial learning rate", "0.08 (cosine)"),
    ]
    y = 2.68
    for idx, (k, v) in enumerate(params):
        bg = C_ROW_A if idx % 2 == 0 else C_ROW_B
        c1 = _add_rect(
            slide, hx1, y, hw1, 0.48, fill=bg, line_color=C_BORDER, line_pt=0.5
        )
        c2 = _add_rect(
            slide, hx2, y, hw2, 0.48, fill=bg, line_color=C_BORDER, line_pt=0.5
        )
        _set_rich_text(c1, [(k, False)], 13.5, align=PP_ALIGN.LEFT)
        _set_rich_text(c2, [(v, True, C_TEAL)], 13.5, align=PP_ALIGN.CENTER)
        y += 0.48

    foot = _add_rect(slide, 0.85, 5.82, 11.63, 0.56, fill=C_BLUE_LIGHT, rounded=True)
    _set_rich_text(
        foot,
        [
            (
                "L = mean[γₖ w(yₖ) CE + (1 − γₖ) τ² KL] + λ_anc mean(Δ²)       γₖ = 0.5 uₖ",
                True,
                C_BLUE,
            )
        ],
        14.5,
        align=PP_ALIGN.CENTER,
    )


def cpu_request_gb(arm):
    import re
    match = re.search(r"DefaultCPUAllocator:.*?allocate (\d+) bytes", arm.get("error", ""))
    if not match:
        raise ValueError("Slide 22 requires a documented CPU allocation failure")
    return int(match[1]) / 1e9


def _build_slide22_products_scale(slide, products):
    """Main Slide 22: Million-scale test on ogbn-products (scale, OOM, accuracy, total speedup)."""
    arms = products["arms"]
    fast_a = arms["FastClustGDD"]
    p1_a = arms["+ PA-FTR"]
    speedup = p1_a["distill_s"] / fast_a["distill_s"]
    acc_diff = fast_a["gcn"]["test_acc"] - p1_a["gcn"]["test_acc"]
    page(slide, "FastClustGDD on 2.45 million nodes")
    label(slide, .8, 1.54, 11.7, f"ogbn-products   ·   {products['synthetic_nodes']} synthetic nodes   ·   Machine B   ·   single seed {products['seed']}", 17, C_MUTED)
    for x, w, title in [(3.25, 6.1, "Recorded distillation time"), (9.55, 2.85, "Test accuracy")]:
        label(slide, x, 2.24, w, title, 19, C_TEXT, True)
    for i, (name, arm, color) in enumerate([("+ PA-FTR", p1_a, C_ORANGE), ("FastClustGDD", fast_a, C_TEAL)]):
        y = 2.97 + i * .85
        label(slide, .78, y, 2.42, name, 19, color, True, align=PP_ALIGN.LEFT)
        width = 4.86 * arm["distill_s"] / p1_a["distill_s"]
        _add_rect(slide, 3.25, y+.07, width, .34, color)
        label(slide, 3.31+width, y, 1.38, f"{arm['distill_s']:.1f} s", 18, color, True, align=PP_ALIGN.LEFT)
        label(slide, 9.55, y, 2.85, f"{arm['gcn']['test_acc']:.2f}%", 21, color, True)
    label(slide, 3.25, 4.68, 6.1, f"{speedup:.1f}× faster", 29, C_TEAL, True, .62)
    label(slide, 9.45, 4.68, 3.05, f"{acc_diff:+.2f} pp", 29, C_TEAL, True, .62)
    _add_rect(slide, .86, 5.64, 11.6, .018, C_BORDER)
    label(slide, .8, 5.85, 11.7, "ClustGDD-Bal ran out of CPU memory before evaluation.", 18, C_SLATE, True)


def _build_slide23_products_breakdown(slide, products):
    base, fast = (products["arms"][k] for k in ("+ PA-FTR", "FastClustGDD"))
    ratio = base["distill_s"] / fast["distill_s"]
    page(slide, f"Where does the {ratio:.1f}× speedup on ogbn-products come from?")
    for x, name, color in [(3.56, "+ PA-FTR", C_ORANGE), (6.25, "FastClustGDD", C_TEAL)]:
        _add_rect(slide, x, 1.83, .24, .24, color)
        label(slide, x+.32, 1.71, 2.55, name, 18, color, True, align=PP_ALIGN.LEFT)
    label(slide, 10.4, 1.71, 2, "Speedup", 18, C_TEXT, True)
    stages = [("Clustering + init.", ("cluster_s",)), ("Teacher FC1", ("teacher_s",)),
              ("GLS", ("prop_s",)), ("Coarsen + refine", ("coarsen_s", "refine_s"))]
    for i, (name, keys) in enumerate(stages):
        y = 2.44 + .90*i
        label(slide, .81, y+.05, 2.6, name, 18, C_TEXT, True, align=PP_ALIGN.LEFT)
        times = [sum(arm[k] for k in keys) for arm in (base, fast)]
        for j, (value, color) in enumerate(zip(times, (C_ORANGE, C_TEAL))):
            width = value * 5.18 / base["cluster_s"]
            _add_rect(slide, 3.56, y+j*.32, width, .24, color)
            label(slide, 3.62+width, y+j*.32-.06, 1.48, f"{value:.2f} s", 15, color, True, .36, PP_ALIGN.LEFT)
        label(slide, 10.4, y+.04, 2, f"{times[0]/times[1]:.1f}×", 23 if i<2 else 18, C_TEAL if i<2 else C_MUTED, True)
    label(slide, .8, 6.05, 11.7, f"Seed {products['seed']}   ·   Recorded times exclude refinement setup and downstream GCN training.", 16, C_MUTED)


def _products_appendix(slide, products):
    arms = products["arms"]
    fast_a = arms["FastClustGDD"]
    p1_a = arms["+ PA-FTR"]
    t_spd = p1_a["teacher_s"] / fast_a["teacher_s"]
    c_spd = p1_a["cluster_s"] / fast_a["cluster_s"]
    tot_spd = p1_a["distill_s"] / fast_a["distill_s"]
    page(slide, "Recorded distillation times on ogbn-products")
    label(slide, .8, 1.56, 11.7, f"Machine B   ·   RTX A6000   ·   seed {products['seed']}", 18, C_MUTED)
    table = slide.shapes.add_table(6, 4, Inches(.86), Inches(2.25), Inches(11.6), Inches(3.62)).table
    col_ws = [3.8, 2.5, 3.0, 2.3]
    for ci, cw in enumerate(col_ws):
        table.columns[ci].width = Inches(cw)

    rows = [
        ("Stage", "+ PA-FTR", "FastClustGDD", "Speedup"),
        ("GLS Propagation", f"{p1_a['prop_s']:.2f} s", f"{fast_a['prop_s']:.2f} s", f"{p1_a['prop_s']/fast_a['prop_s']:.1f}×"),
        ("Teacher FC1", f"{p1_a['teacher_s']:.2f} s", f"{fast_a['teacher_s']:.2f} s", f"{t_spd:.1f}×"),
        ("Balanced Clustering", f"{p1_a['cluster_s']:.2f} s", f"{fast_a['cluster_s']:.2f} s", f"{c_spd:.1f}×"),
        ("Coarsen + PA-FTR", f"{p1_a['coarsen_s'] + p1_a['refine_s']:.2f} s", f"{fast_a['coarsen_s'] + fast_a['refine_s']:.2f} s", f"{(p1_a['coarsen_s']+p1_a['refine_s'])/(fast_a['coarsen_s']+fast_a['refine_s']):.1f}×"),
        ("Recorded total", f"{p1_a['distill_s']:.2f} s", f"{fast_a['distill_s']:.2f} s", f"{tot_spd:.1f}×"),
    ]
    for ri, rvals in enumerate(rows):
        for ci, val in enumerate(rvals):
            cell = table.cell(ri, ci)
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = C_BLUE
                col = C_WHITE
                bld = True
            elif ri == 5:
                cell.fill.fore_color.rgb = C_TEAL_LIGHT
                col = C_TEAL if ci >= 2 else C_TEXT
                bld = True
            else:
                cell.fill.fore_color.rgb = C_ROW_A if ri % 2 else C_WHITE
                col = C_TEAL if (ci == 3 and ri in (2, 3)) else C_TEXT
                bld = (ci == 0) or (ci == 3 and ri in (2, 3))
            _set_rich_text(cell, [(val, bld, col)], 18 if ri in (0, 5) else 17, align=PP_ALIGN.CENTER, margin_lr=0.04)

    label(slide, .8, 6.05, 11.7, "Totals exclude refinement setup and downstream GCN training.", 17, C_MUTED)


BASE = "caar_b"
FULL = "stage2_ridge_paftr"
ARMS = (None, BASE, "stage1_paftr", FULL)
NAMES = ("Original", "ClustGDD-Bal", "+ PA-FTR", "FastClustGDD")
COLORS = (C_SLATE, C_BLUE, C_ORANGE, C_TEAL)


def label(
    s, x, y, w, txt, size=20, color=C_TEXT, bold=False, h=0.48, align=PP_ALIGN.CENTER
):
    return _add_textbox(s, x, y, w, h, [(txt, bold, color)], size, align=align)


def discard(sh):
    sh._element.getparent().remove(sh._element)


def page(s, title):
    # Retain the two horizontal rules and slide number of the source master.
    for sh in list(s.shapes)[4:]:
        discard(sh)
    head = s.shapes[2]
    head.width = Inches(11.9)
    head.height = Inches(0.68)
    _set_rich_text(head, [(title, True)], 29, margin_lr=0)
    return s


def graph(s, source, x, y, scale, condensed=False):
    # Reuse the original node and edge artwork from slide 3.
    for i in (range(49, 55) if condensed else range(7, 49)):
        sh = next(a for a in source.shapes if a.name == f"Shape {i}")
        el = deepcopy(sh._element)
        el.find(".//p:cNvPr", el.nsmap).set("id", str(s.shapes._next_shape_id))
        s.shapes._spTree.insert_element_before(el, "p:extLst")
        obj = s.shapes[-1]
        obj.left = Inches(x + (sh.left / 914400 - (5.5 if condensed else 1.3)) * scale)
        obj.top = Inches(y + (sh.top / 914400 - (2.7 if condensed else 2.5)) * scale)
        obj.width, obj.height = int(sh.width * scale), int(sh.height * scale)


def flow(s, words, y, colors, size=22):
    gap = 0.62
    box_w = (11.8 - gap * (len(words) - 1)) / len(words)
    for j, (word, color) in enumerate(zip(words, colors)):
        x = 0.76 + j * (box_w + gap)
        label(s, x, y, box_w, word, size, color, True, 0.78)
        if j:
            label(s, x - gap + 0.03, y, gap - 0.06, "→", 24, C_MUTED, h=0.78)


def matrix_example(s,x,y,w,rows,color,step=.6):
    table=s.shapes.add_table(len(rows),len(rows[0]),Inches(x),Inches(y),Inches(w),Inches(step*len(rows))).table
    for i,row in enumerate(rows):
        for j,value in enumerate(row):
            cell=table.cell(i,j)
            active=value==max(row) and value!=0
            cell.fill.solid()
            cell.fill.fore_color.rgb=color if active else C_ROW_A
            txt=f"{value:.2f}" if isinstance(value,float) else str(value)
            _set_rich_text(cell,[(txt,active,C_WHITE if active else C_TEXT)],18,align=PP_ALIGN.CENTER,margin_lr=.01)


def _add_method_badge(slide, is_ours: bool):
    """Place a top-right badge stating Original ClustGDD vs. Our Improvement."""
    txt = "Our Improvement · FastClustGDD" if is_ours else "Original ClustGDD (KDD 2025)"
    fill = C_TEAL if is_ours else C_SLATE
    sh = _add_rect(slide, 9.25, 0.22, 3.32, 0.40, fill=fill, rounded=True)
    _set_rich_text(sh, [(txt, True, C_WHITE)], 13.0, align=PP_ALIGN.CENTER, margin_lr=0.06, margin_tb=0.02)


def methods(p, orig, fast):
    s, src = p.slides[0], p.slides[2]
    _set_rich_text(s.shapes[3], [("FastClustGDD", True, C_TEAL)], 42)
    s.shapes[3].top = Inches(0.98)
    s.shapes[3].height = Inches(0.82)
    for sh in list(s.shapes):
        if sh.has_text_frame and 2.9 < sh.left / 914400 < 3.3 and sh.top / 914400 > 4.4:
            sh.width = Inches(1.20)
    for sh in list(s.shapes)[14:20]:
        sh.left -= Inches(2.28)
        sh.width = Inches(1.83)
    graph(s, src, 8.45, 4.1, 0.95)
    label(s, 10.83, 4.64, 0.6, "→", 26)
    graph(s, src, 11.4, 4.35, 0.84, True)
    s = page(p.slides[1], "How can we speed up graph distillation?")
    graph(s, src, 1.25, 2.78, 1.1)
    label(s, 4.05, 3.34, 0.85, "→", 32, h=0.76)
    graph(s, src, 5, 3.03, 1.15, True)
    for j, txt in enumerate(
        (
            "How ClustGDD works",
            "Where time goes",
            "Three changes",
            "Speed and accuracy",
            "Tail-class recall",
        )
    ):
        label(s, 7.3, 2.05 + 0.82 * j, 0.65, f"{j+1:02}", 20, C_TEAL, True)
        label(s, 8.18, 2.05 + 0.82 * j, 4.35, txt, 21, align=PP_ALIGN.LEFT)
    for n, title in {
        3: "Training on a smaller graph",
        4: "What should the clusters preserve?",
        6: "From graph features to class scores",
        7: "Each cluster becomes one node",
        13: "GPU Sinkhorn-OT balances soft assignments",
    }.items():
        s = p.slides[n - 1]
        for sh in list(s.shapes):
            if (
                sh.has_text_frame
                and sh.text
                and (1.6 < sh.top / 914400 < 2.05 or 6.05 < sh.top / 914400 < 6.65)
            ):
                discard(sh)
        _set_rich_text(s.shapes[2], [(title, True)], 29)
    for sh in p.slides[2].shapes:
        if sh.has_text_frame and "held-out nodes" in sh.text:
            _set_rich_text(
                sh,
                [
                    ("Evaluate on ", False),
                    ("held-out nodes", True),
                    (" or on the ", False),
                    ("inductive test graph", True),
                    (".", False),
                ],
                17,
                align=PP_ALIGN.CENTER,
            )
    s7_rich = {
        "X′": [("X′ = C̃ᵀZ\n", True, C_TEAL), ("Average ", False), ("GLS features", True)],
        "A′": [("A′ = C̃ᵀÃC̃\n", True, C_TEAL), ("Clear diagonal", True), (" after pooling", False)],
        "Y′": [("Y′ = argmax(Hcenter)\n", True, C_TEAL), ("Use ", False), ("center logits", True)],
    }
    for sh in p.slides[6].shapes:
        if sh.has_text_frame:
            for prefix, segs in s7_rich.items():
                if sh.text.lstrip().startswith(prefix):
                    _set_rich_text(sh, segs, 17, align=PP_ALIGN.LEFT)
                    break
    for sh in p.slides[5].shapes:
        if sh.has_text_frame and sh.text.startswith("H ="):
            _set_rich_text(
                sh,
                [("H", True, C_TEAL), (" = ZW + b         P = softmax(H)", False)],
                23,
                align=PP_ALIGN.CENTER,
            )
    s = p.slides[3]
    for sh in list(s.shapes):
        if sh.has_text_frame and sh.text.startswith(("FID", "WCSS")):
            discard(sh)
    label(s, 0.9, 5.02, 5.6, "FID compares means and covariances", 20, C_BLUE, True)
    label(s, 6.55, 5.02, 5.9, "WCSS measures within-cluster spread", 20, C_TEAL, True)
    s = page(p.slides[4], "ClustGDD first groups nodes, then refines features")
    graph(s, src, 1.24, 2.56, 1.04)
    label(s, 4.0, 3.22, 0.7, "→", 30)
    graph(s, src, 5.68, 2.69, 1.35, True)
    label(s, 8.25, 3.22, 0.7, "→", 30)
    label(s, 9.1, 3.02, 3.25, "X′ + βΔ", 33, C_TEAL, True, 0.8)
    for j, txt in enumerate(("Original graph", "K-means on logits", "CAAR refinement")):
        label(s, 0.8 + 4.1 * j, 5, 3.55, txt, 21, C_TEXT, True)
    s = page(p.slides[7], "CAAR trains a shared classifier on multiple views")
    # Row 0: Original graph (with full graph mini artwork)
    _add_rect(s, 0.78, 1.98, 4.15, 1.85, fill=C_CARD_BG, line_color=C_BORDER, line_pt=0.75, rounded=True)
    graph(s, src, 0.96, 2.15, 0.62)
    label(s, 2.45, 2.28, 2.38, "Original graph", 19, C_BLUE, True)
    label(s, 2.45, 2.86, 2.38, "Training labels", 17)
    label(s, 4.95, 2.62, 0.80, "↘", 32, h=0.75)

    # Row 1: Class-specific graphs (3 distinct colored-border views)
    _add_rect(s, 0.78, 4.22, 4.15, 1.95, fill=C_CARD_BG, line_color=C_BORDER, line_pt=0.75, rounded=True)
    for k, (v_col, v_bg, v_lbl) in enumerate([
        (C_BLUE, C_BLUE_LIGHT, "Class 1"),
        (C_TEAL, C_TEAL_LIGHT, "Class 2"),
        (C_ORANGE, C_ORANGE_LIGHT, "Class K"),
    ]):
        vx = 0.94 + k * 1.30
        _add_rect(s, vx, 4.35, 1.22, 1.05, fill=v_bg, line_color=v_col, line_pt=1.0, rounded=True)
        graph(s, src, vx + 0.16, 4.44, 0.50, True)
        label(s, vx, 5.10, 1.22, v_lbl, 14, v_col, True, h=0.26)
    label(s, 0.85, 5.55, 4.0, "Class-specific graphs + synthetic labels", 15.5, C_BLUE, True)
    label(s, 4.95, 4.68, 0.80, "↗", 32, h=0.75)

    _set_rich_text(
        _add_rect(s, 5.82, 3.55, 1.90, 0.82, fill=C_TEAL_LIGHT, line_color=C_TEAL, line_pt=1.0, rounded=True),
        [("FC2", True, C_TEAL)], 30, align=PP_ALIGN.CENTER,
    )
    label(s, 7.80, 3.60, 0.75, "→", 30)
    _set_rich_text(
        _add_rect(s, 8.62, 3.55, 3.80, 0.82, fill=C_BLUE_LIGHT, line_color=C_BLUE, line_pt=1.0, rounded=True),
        [("Update ", False, C_TEXT), ("FC2", True, C_BLUE), (" and ", False, C_TEXT), ("Δ", True, C_TEAL)],
        21, align=PP_ALIGN.CENTER,
    )

    s = page(p.slides[8], "Four pipelines share the same 600-epoch GCN test")
    for j, (name, detail_segs) in enumerate(
        zip(
            NAMES,
            (
                [("ClustGDD with ", False), ("K-means", True), (" and ", False), ("CAAR", True)],
                [("CPU balancing", True), (", cached propagation, ", False), ("identity adjacency", True)],
                [("Single-view refinement", True), (" with a ", False), ("frozen teacher", True)],
                [("Ridge-SVD", True), (" and ", False), ("GPU Sinkhorn-OT", True)],
            ),
        )
    ):
        y = 1.98 + 1.05 * j
        label(s, 0.95, y, 3.2, name, 23, COLORS[j], True)
        _add_textbox(s, 4.52, y, 8.0, 0.48, detail_segs, 19, align=PP_ALIGN.LEFT)
        if j < 3:
            label(s, 2.26, y + 0.50, 0.6, "↓", 24, C_MUTED)
    _add_textbox(
        s, 0.95, 6.04, 11.4, 0.48,
        [
            ("Original", True, C_BLUE),
            (" uses coarsened A′; the other three use ", False, C_MUTED),
            ("identity I.", True, C_TEAL),
        ],
        16.0, align=PP_ALIGN.CENTER,
    )

    # New Slide 10 (index 9): Why build on ClustGDD-Bal before accelerating?
    s10 = page(p.slides[9], "Why build on ClustGDD-Bal before accelerating?")
    for pi, (ds, ds_lbl) in enumerate([("ogbn-arxiv", "ogbn-arxiv (40 classes)"), ("reddit", "Reddit (41 classes)")]):
        px = 0.85 + pi * 6.02
        _add_rect(s10, px, 1.92, 5.62, 3.86, fill=C_CARD_BG, line_color=C_BORDER, line_pt=0.75, rounded=True)
        _add_textbox(s10, px + 0.20, 2.02, 5.22, 0.40, [(ds_lbl, True, C_TEXT)], 18.5, align=PP_ALIGN.LEFT)
        for mi, (mkey, mtitle) in enumerate([("acc", "Test Accuracy"), ("tail_recall", "Tail-Class Recall")]):
            my = 2.55 + mi * 1.58
            v_o = orig[ds][mkey] * 100.0
            v_b = fast[ds][BASE][mkey] * 100.0
            diff_pp = v_b - v_o
            _add_textbox(
                s10, px + 0.20, my, 5.22, 0.34,
                [(mtitle + "   ", True, C_MUTED), (f"({diff_pp:+.2f} pp)", True, C_TEAL)],
                15.0, align=PP_ALIGN.LEFT,
            )
            for bi, (lbl, val, col) in enumerate([("Original", v_o, C_SLATE), ("ClustGDD-Bal", v_b, C_BLUE)]):
                by = my + 0.40 + bi * 0.46
                _add_textbox(s10, px + 0.20, by, 1.55, 0.36, [(lbl, bi == 1, col)], 13.5, align=PP_ALIGN.LEFT)
                bw = max(0.14, (val / 100.0) * 2.55)
                _add_rect(s10, px + 1.82, by + 0.06, bw, 0.24, fill=col, rounded=True)
                _add_textbox(s10, px + 1.90 + bw, by, 0.95, 0.36, [(f"{val:.1f}%", True, col)], 14.0, align=PP_ALIGN.LEFT)
    foot10 = _add_rect(s10, 0.85, 5.95, 11.63, 0.54, fill=C_BLUE_LIGHT, line_color=C_BLUE, line_pt=0.75, rounded=True)
    _set_rich_text(
        foot10,
        [
            ("ClustGDD-Bal gains ", False),
            ("+2.1 to +3.9 pp ACC", True, C_BLUE),
            (" and ", False),
            ("+23 to +34 pp tail recall", True, C_TEAL),
            (" — at ", False),
            ("+10–13 s CPU balancing.", True, C_ORANGE),
        ],
        15.5, align=PP_ALIGN.CENTER,
    )

    s = page(p.slides[11], "Three changes to the distillation pipeline")
    for i, (a, b, c) in enumerate(
        zip(
            ("Teacher", "Clustering", "Refinement"),
            ("Random start", "CPU greedy", "Multi-view CAAR"),
            ("Ridge-SVD", "GPU Sinkhorn-OT", "PA-FTR"),
        )
    ):
        x = 0.8 + 4 * i
        label(s, x, 2, 3.65, a, 23, C_TEXT, True)
        label(s, x, 3.03, 3.65, b, 21, C_BLUE)
        label(s, x, 3.95, 3.65, "↓", 30)
        label(s, x, 4.99, 3.65, c, 23, C_TEAL, True)
    _add_textbox(
        s, 0.85, 5.95, 11.63, 0.48,
        [("PA-FTR", True, C_TEAL), (": Posterior-Anchored Frozen-Teacher Refinement", False, C_MUTED)],
        16.5, align=PP_ALIGN.CENTER,
    )
    s = page(p.slides[12], "Ridge-SVD initializes both layers from training labels")
    _add_textbox(
        s, .85, 1.84, 11.6, 0.48,
        [("We fit ", False), ("one linear map", True), (" to training labels, then ", False), ("split it across two layers.", True)],
        20, align=PP_ALIGN.CENTER,
    )
    for x, title, data, col in [
        (1.1, "Ridge weights", [[4,0],[0,1],[0,0]], C_BLUE),
        (5.15, "First layer", [[2,0],[0,1],[0,0]], C_TEAL),
        (9.2, "Second layer", [[2,0],[0,1]], C_TEAL),
    ]:
        label(s,x,2.65,3,title,21,col,True)
        matrix_example(s,x+.38,3.38+(3-len(data))*.3,2.24,data,col)
    for x,t in [(4.16,"="),(8.21,"×")]:
        label(s,x,3.86,.9,t,30,C_TEXT,True,.75)
    label(s,.85,5.49,11.6,"Example with two hidden units",17,C_SLATE)
    _add_textbox(
        s, .85, 6.04, 11.6, 0.48,
        [("We then fine-tune both layers for ", False, C_TEXT), ("250 steps.", True, C_TEAL)],
        21, align=PP_ALIGN.CENTER,
    )
    s = page(p.slides[13], "GPU Sinkhorn-OT balances weights by predicted class")
    _add_textbox(
        s, .8, 1.8, 11.7, 0.48,
        [("Each row represents one node. The ", False), ("larger weight", True), (" selects the cluster ", False), ("before empty-cluster repair.", True)],
        19, align=PP_ALIGN.CENTER,
    )
    for x,title,rows,tot,col in [
        (1.0,"Initial weights",[[.82,.18],[.79,.21],[.71,.29],[.18,.82]],None,C_BLUE),
        (5.1,"Balanced weights",[[.70,.30],[.65,.35],[.55,.45],[.10,.90]],None,C_TEAL),
        (9.2,"Final clusters",[["A"],["A"],["A"],["B"]],"3 in A, 1 in B",C_ORANGE),
    ]:
        label(s,x,2.48,3.1,title,20,col,True)
        if len(rows[0])==2:
            for j,t in enumerate("AB"):
                label(s,x+.25+1.3*j,2.99,1.3,t,16,C_TEXT,True)
        matrix_example(s,x+.25,3.48,2.6,rows,col,.5)
        if len(rows[0]) == 2:
            for j in range(2):
                total = sum(row[j] for row in rows)
                label(s,x+.25+1.3*j,5.54,1.3,f"{total:.2f}",18,col,True)
        else:
            label(s,x,5.54,3.1,tot,18,col,True)
    label(s, 3.92, 3.76, 1.36, "Sinkhorn", 14.5, C_TEAL, True, h=0.34)
    label(s, 3.92, 4.12, 1.36, "→", 28)
    label(s, 3.92, 4.62, 1.36, "row & col norm", 11.5, C_MUTED, False, h=0.32)
    label(s, 8.02, 3.76, 1.36, "argmax", 14.5, C_ORANGE, True, h=0.34)
    label(s, 8.02, 4.12, 1.36, "→", 28)
    _add_textbox(
        s, .8, 6.15, 11.7, 0.48,
        [("In this example, ", False, C_TEXT), ("equal total weights", True, C_TEAL), (" still give ", False, C_TEXT), ("unequal cluster sizes.", True, C_ORANGE)],
        19, align=PP_ALIGN.CENTER,
    )
    s = page(p.slides[14], "PA-FTR keeps the teacher fixed and adjusts features")
    for j, (a, b, c, d) in enumerate(
        [
            ("CAAR", "One view per class", "Train a new classifier (FC2)", "Update FC2 and features"),
            ("PA-FTR", "One coarsened graph", "Reuse the frozen teacher (FC1)", "Update features for 50 steps"),
        ]
    ):
        x = 1.05 + 5.95 * j
        col = (C_BLUE, C_TEAL)[j]
        label(s, x, 1.94, 5.2, a, 24, col, True)
        if not j:
            for k, (vc, vbg, vlbl) in enumerate([
                (C_BLUE, C_BLUE_LIGHT, "C₁"),
                (C_TEAL, C_TEAL_LIGHT, "C₂"),
                (C_ORANGE, C_ORANGE_LIGHT, "Cₖ"),
            ]):
                vx = x + 0.30 + 1.58 * k
                _add_rect(s, vx, 2.58, 1.44, 1.32, fill=vbg, line_color=vc, line_pt=1.0, rounded=True)
                graph(s, src, vx + 0.14, 2.66, 0.68, True)
                label(s, vx, 3.60, 1.44, vlbl, 12.5, vc, True, h=0.26)
        else:
            _add_rect(s, x + 1.72, 2.58, 1.76, 1.32, fill=C_TEAL_LIGHT, line_color=C_TEAL, line_pt=1.2, rounded=True)
            graph(s, src, x + 2.04, 2.67, 0.78, True)
        for k, txt in enumerate([b, c, d]):
            label(
                s, x, 4.02 + 0.65 * k, 5.2, txt, 21, col if k == 2 else C_TEXT, k == 2
            )
    _add_textbox(
        s, 0.85, 6.06, 11.63, 0.44,
        [("PA-FTR", True, C_TEAL), (" = Posterior-Anchored Frozen-Teacher Refinement", False, C_MUTED)],
        15.5, align=PP_ALIGN.CENTER,
    )
    s = page(p.slides[15], "Teacher confidence sets the hard-label weight")
    for j, (title, share, a, b) in enumerate(
        [
            ("Teacher probabilities", 0.6, "A  60%", "B  40%"),
            ("Before class weighting", 0.3, "CE  30%", "KL  70%"),
        ]
    ):
        x = 1.03 + 6.13 * j
        label(s, x, 2.25, 5.1, title, 22, C_TEXT, True)
        for left, w, txt, col in [
            (x, share, a, C_BLUE),
            (x + 5.1 * share, 1 - share, b, C_TEAL),
        ]:
            _set_rich_text(
                _add_rect(s, left, 3.35, 5.1 * w, 0.88, col),
                [(txt, True, C_WHITE)],
                19,
                align=PP_ALIGN.CENTER,
            )
    label(s, 6.19, 3.49, 0.9, "→", 30)
    label(s, 0.9, 4.77, 11.5, "γ = 0.5 × 0.60 = 0.30", 25, C_TEAL, True)
    _add_textbox(
        s, 0.9, 5.64, 11.5, 0.48,
        [("A separate ", False, C_TEXT), ("anchor penalty", True, C_TEXT), (" limits ", False, C_TEXT), ("feature drift.", True, C_TEXT)],
        19, align=PP_ALIGN.CENTER,
    )


def breakdown(s, orig, fast, after):
    page(
        s,
        (
            "Where does distillation time go?"
            if not after
            else "Clustering + refinement on ogbn-arxiv and Reddit take < 0.3 s"
        ),
    )
    if not after:
        cols = [
            RGBColor(0x63, 0x72, 0x80),  # muted slate
            RGBColor(0x47, 0x69, 0x94),  # muted blue
            C_PURPLE,                    # vivid clustering bottleneck
            RGBColor(0xDC, 0xE2, 0xEA),  # muted views
            C_ORANGE,                    # vivid refinement bottleneck
        ]
    else:
        cols = [C_SLATE, C_BLUE, C_PURPLE, C_BORDER, C_ORANGE]
    for i, name in enumerate(
        ("Prep + GLS", "Teacher", "Clustering", "Graph views", "Refinement")
    ):
        x = 0.93 + 2.32 * i
        _add_rect(s, x, 1.97, 0.2, 0.2, cols[i])
        label(s, x + 0.28, 1.83, 2, name, 16, align=PP_ALIGN.LEFT)

    x_start = 3.28 if not after else 2.82
    scale_x = 0.155 if not after else 0.098
    tot_x = 11.02 if not after else 7.75
    for j, ds in enumerate(("ogbn-arxiv", "reddit")):
        y = 2.5 + j * (1.85 if after else 1.70)
        label(s, 0.9, y, 2.1, DATASET_LABELS[ds], 19, C_TEXT, True, align=PP_ALIGN.LEFT)
        for i in ([1, 3] if after else [0, 1]):
            v = orig[ds] if not i else fast[ds][ARMS[i]]
            y += 0.58
            label(
                s,
                0.88,
                y,
                2.42 if not after else 1.92,
                NAMES[i] + ("*" if not i else ""),
                17 if not after else 15.5,
                COLORS[i],
                True,
                align=PP_ALIGN.LEFT,
            )
            x = x_start
            for key, col in zip(
                ("prop_s", "teacher_s", "cluster_s", "views", "refine_s"), cols
            ):
                val = v[key] if key != "views" else v["sparsify_s"] + v["coarsen_s"]
                w = val * scale_x
                if w > 0:
                    box = _add_rect(s, x, y + 0.04, w, 0.39, col)
                    if w > (0.74 if not after else 0.54):
                        _set_rich_text(
                            box,
                            [(f"{val:.1f}", True, C_WHITE)],
                            14.5 if not after else 12.5,
                            align=PP_ALIGN.CENTER,
                            margin_lr=0,
                            margin_tb=0,
                        )
                x += w
            label(s, tot_x, y, 1.25, f"{v['distill_s']:.2f} s", 17 if not after else 15.5, COLORS[i], True, align=PP_ALIGN.LEFT)

    if not after:
        # Two crisp KPI pills + concise estimate note
        p1 = _add_rect(s, 0.90, 5.98, 3.60, 0.52, fill=C_PURPLE_LIGHT, line_color=C_PURPLE, line_pt=0.75, rounded=True)
        _set_rich_text(p1, [("CPU Balancing:  ", False, C_TEXT), ("10–13 s", True, C_PURPLE)], 15.5, align=PP_ALIGN.CENTER)
        p2 = _add_rect(s, 4.70, 5.98, 3.85, 0.52, fill=C_ORANGE_LIGHT, line_color=C_ORANGE, line_pt=0.75, rounded=True)
        _set_rich_text(p2, [("CAAR Refinement:  ", False, C_TEXT), ("34%–56%", True, C_ORANGE)], 15.5, align=PP_ALIGN.CENTER)
        _add_textbox(
            s, 8.70, 5.98, 3.85, 0.52,
            [("*Original times are estimates (fit only).", False, C_MUTED)],
            13.5, align=PP_ALIGN.LEFT,
        )
    else:
        # Right-hand Zoom-In card for Clustering + Refinement (< 0.3 s)
        _add_rect(s, 9.05, 2.48, 3.55, 3.38, fill=C_CARD_BG, line_color=C_TEAL, line_pt=1.0, rounded=True)
        _add_textbox(s, 9.20, 2.58, 3.25, 0.38, [("Zoom: FastClustGDD (< 0.3 s)", True, C_TEAL)], 14.5, align=PP_ALIGN.LEFT)
        _add_textbox(s, 9.20, 2.94, 3.25, 0.30, [("Clustering + Refinement (0–0.30 s)", False, C_MUTED)], 12.0, align=PP_ALIGN.LEFT)
        z_max_w = 2.25
        for zi, ds in enumerate(("ogbn-arxiv", "reddit")):
            zy = 3.45 + zi * 1.15
            c_s = fast[ds][FULL]["cluster_s"]
            r_s = fast[ds][FULL]["refine_s"]
            tot_cr = c_s + r_s
            _add_textbox(s, 9.20, zy, 3.25, 0.32, [(DATASET_LABELS[ds], True, C_TEXT)], 14.5, align=PP_ALIGN.LEFT)
            cw = (c_s / 0.30) * z_max_w
            rw = (r_s / 0.30) * z_max_w
            cbox = _add_rect(s, 9.22, zy + 0.38, cw, 0.38, C_PURPLE)
            if cw > 0.65:
                _set_rich_text(cbox, [(f"{c_s:.2f}", True, C_WHITE)], 11.5, align=PP_ALIGN.CENTER, margin_lr=0, margin_tb=0)
            _add_rect(s, 9.22 + cw, zy + 0.38, rw, 0.38, C_ORANGE)
            _add_textbox(
                s, 9.28 + cw + rw, zy + 0.36, 1.05, 0.42,
                [(f"{tot_cr:.2f} s", True, C_TEAL)], 13.5, align=PP_ALIGN.LEFT,
            )
        _add_textbox(
            s, 0.85, 6.02, 11.6, 0.48,
            [("FastClustGDD", True, C_TEAL), (" spends ", False, C_MUTED), ("5.1 s", True, C_TEXT), (" on Reddit ", False, C_MUTED), ("preparation and smoothing.", True, C_MUTED)],
            17, align=PP_ALIGN.CENTER,
        )


def results(p, orig, fast, paired, conv):
    breakdown(p.slides[10], orig, fast, False)
    breakdown(p.slides[18], orig, fast, True)
    s = page(p.slides[16], "Five graphs shrink to 30–90 synthetic nodes each")
    for x, w, t in [
        (0.85, 2, "Dataset"),
        (3, 5.4, "Original nodes (log scale)"),
        (10.65, 1.85, "Synthetic nodes"),
    ]:
        label(s, x, 1.95, w, t, 20 if x == 3 else 18, C_MUTED, True)
    for j, (ds, n, m) in enumerate(
        zip(DATASET_ORDER, [2708, 3327, 89250, 169343, 232965], [35, 30, 44, 90, 76])
    ):
        y = 2.54 + 0.61 * j
        label(s, 0.85, y, 2, DATASET_LABELS[ds], 18, C_TEXT, True)
        w = math.log10(n) / math.log10(232965) * 5.4
        _add_rect(s, 3, y + 0.12, w, 0.26, C_BLUE)
        label(s, 3.09 + w, y, 1.45, f"{n:,}", 17, align=PP_ALIGN.LEFT)
        label(s, 10.65, y, 1.85, str(m), 21, C_TEAL, True)
    for j, t in enumerate(
        ["5 distillation seeds", "5 GCN runs per seed", "600 epochs per run"]
    ):
        label(s, 0.82 + 3.9 * j, 5.86, 3.85, t, 20, C_TEAL, True)
    s = page(p.slides[17], "FastClustGDD speeds up distillation on all five graphs")
    speeds = [orig[d]["distill_s"] / fast[d][FULL]["distill_s"] for d in DATASET_ORDER]
    label(s, 1, 1.88, 11.3, "Speedup relative to Original ClustGDD", 20, C_MUTED)
    for j, (ds, v) in enumerate(zip(DATASET_ORDER, speeds)):
        y = 2.61 + 0.74 * j
        label(s, 0.85, y, 2.13, DATASET_LABELS[ds], 20, C_TEXT, True)
        w = 7.96 * v / max(speeds)
        _add_rect(s, 3.07, y + 0.035, w, 0.41, C_TEAL)
        label(s, 3.18 + w, y, 1.32, f"{v:.1f}×", 20, C_TEAL, True, align=PP_ALIGN.LEFT)
    s = page(p.slides[19], "Mean accuracy stays within the 1 pp loss margin")
    label(
        s,
        0.85,
        1.77,
        11.7,
        "FastClustGDD minus ClustGDD-Bal in percentage points (95% CI)",
        19,
        C_MUTED,
    )
    diffs = [paired[d][FULL + " vs " + BASE]["acc_pp"] for d in DATASET_ORDER]

    def pos(v):
        return 5.55 + v * 1.25

    for i in range(-2, 5):
        c = C_ORANGE if i == -1 else C_MUTED
        label(s, pos(i) - 0.44, 2.29, 0.88, str(i), 16, c, True)
        if i == -1:
            for k in range(15):
                _add_rect(s, pos(i)-.009, 2.8+k*.2, .018, .115, c)
        else:
            _add_rect(s, pos(i)-.009, 2.8, .018, 2.97, c if i == 0 else C_BORDER)
    for j, (ds, (mean, lo, hi)) in enumerate(zip(DATASET_ORDER, diffs)):
        y = 3.02 + 0.62 * j
        col = C_ORANGE if lo < -1 else C_TEAL
        label(s, 0.77, y - 0.24, 2.02, DATASET_LABELS[ds], 18, C_TEXT, True)
        _add_rect(s, pos(lo), y - 0.022, pos(hi) - pos(lo), 0.044, col)
        for v in (lo, hi):
            _add_rect(s, pos(v) - 0.014, y - 0.095, 0.028, 0.19, col)
        label(s, pos(mean) - 0.2, y - 0.25, 0.4, "●", 22, col, True, 0.5)
        label(s, 10.83, y - 0.24, 1.54, f"{mean:+.2f}", 19, col, True)
    label(
        s,
        0.87,
        5.97,
        11.6,
        "Citeseer’s interval crosses the −1 pp margin.",
        19,
        C_ORANGE,
        True,
    )
    s = page(p.slides[20], "Reddit accuracy masks a drop in tail-class recall")
    for g, (key, title) in enumerate(
        [("acc", "Accuracy"), ("tail_recall", "Tail-class recall")]
    ):
        y = 1.94 + 2.16 * g
        label(s, 0.92, y, 4, title, 20, C_TEXT, True, align=PP_ALIGN.LEFT)
        for i, a in enumerate([BASE, FULL]):
            v = fast["reddit"][a][key]
            cy = y + 0.58 + i * 0.53
            col = [C_BLUE, C_TEAL][i]
            label(
                s, 0.9, cy, 2.45, NAMES[1 + 2 * i], 17, col, True, align=PP_ALIGN.LEFT
            )
            _add_rect(s, 3.24, cy + 0.06, v * 5.45, 0.35, col)
            label(s, 3.3 + v * 5.45, cy, 1.49, f"{100*v:.3f}%", 16, col, True)
        delta = paired["reddit"][FULL + " vs " + BASE][key + "_pp"][0]
        label(
            s,
            10.25,
            y + 0.81,
            2.25,
            f"{delta:+.3f} pp",
            21,
            C_ORANGE if g else C_TEXT,
            True,
        )
    _add_textbox(
        s, 0.9, 6, 11.5, 0.48,
        [("Tail recall", True, C_TEXT), (" averages recall for the ", False, C_MUTED), ("10 least frequent", True, C_TEXT), (" of 41 classes by training count.", False, C_MUTED)],
        17, align=PP_ALIGN.CENTER,
    )
    s = page(p.slides[23], "FastClustGDD accelerates distillation at a cost")
    tail = paired["reddit"][FULL + " vs " + BASE]["tail_recall_pp"][0]
    for j, (v, a, b) in enumerate(
        [
            (
                f"{min(speeds):.1f}–{max(speeds):.1f}×",
                "Distillation speedup",
                "vs. Original",
            ),
            (
                f"{sum(x[0]>=-1 for x in diffs)} / 5",
                "Mean ΔACC ≥ −1 pp",
                "vs. ClustGDD-Bal",
            ),
            (f"{tail:+.1f} pp", "Reddit tail recall", "vs. ClustGDD-Bal"),
        ]
    ):
        x = 0.79 + j * 3.91
        label(s, x, 2.22, 3.9, v, 36, C_ORANGE if j == 2 else C_TEAL, True, 0.84)
        label(s, x, 3.29, 3.9, a, 20, C_TEXT, True)
        label(s, x, 3.86, 3.9, b, 17, C_MUTED)
    label(s, 3.72, 4.29, 5.9, "Citeseer’s 95% CI crosses −1 pp.", 16, C_ORANGE, True)
    flow(s, ["Ridge-SVD", "GPU Sinkhorn-OT", "PA-FTR"], 4.89, [C_TEAL] * 3)
    label(s, 0.9, 5.99, 11.6, "Questions?", 19, C_MUTED)
    s = page(p.slides[27], "Halving GCN training costs Citeseer over 4 pp")
    label(
        s,
        0.83,
        1.81,
        11.7,
        "Accuracy loss from 600 to 300 epochs (percentage points)",
        19,
        C_MUTED,
    )
    for j, ds in enumerate(DATASET_ORDER):
        y = 2.6 + 0.69 * j
        label(s, 0.85, y, 2.15, DATASET_LABELS[ds], 19, C_TEXT, True)
        for i, a in enumerate([BASE, "stage2"]):
            v = conv["datasets"][ds]
            loss = v[a + "_600"]["acc"][0] - v[a + "_300"]["acc"][0]
            w = loss * 1.54
            if w > 0:
                _add_rect(s, 3.12, y + i * 0.3, w, 0.215, [C_BLUE, C_TEAL][i])
            label(
                s,
                3.17 + w,
                y + i * 0.3 - 0.055,
                1.08,
                f"{loss:.2f}",
                15,
                [C_BLUE, C_TEAL][i],
                True,
                0.32,
                PP_ALIGN.LEFT,
            )
    for j, k in enumerate([1, 3]):
        label(s, 3.3 + 3.34 * j, 6.04, 3.34, NAMES[k], 18, COLORS[k], True)


def appendix(p, orig, fast, n, key, title, highlight_best=False):
    s = p.slides.add_slide(p.slides[8].slide_layout)
    for sh in list(s.shapes):
        discard(sh)
    for sh in list(p.slides[8].shapes)[:4]:
        s.shapes._spTree.insert_element_before(deepcopy(sh._element), "p:extLst")
    _set_rich_text(s.shapes[3], [(str(n), False)], 12)
    page(s, title)
    table = s.shapes.add_table(
        6, 5, Inches(0.87), Inches(2.14), Inches(11.58), Inches(3.72)
    ).table
    for i, ds in enumerate([None, *DATASET_ORDER]):
        row_vals = (
            [(orig[ds] if jj == 1 else fast[ds][ARMS[jj - 1]])[key] for jj in range(1, 5)]
            if i else []
        )
        best_j = (1 + (min if key == "distill_s" else max)(range(4), key=lambda idx: row_vals[idx])) if (i and highlight_best) else -1
        for j, name in enumerate(["Dataset", *NAMES]):
            cell = table.cell(i, j)
            col = COLORS[j - 1] if j else C_TEXT
            if not i:
                t = name
            elif not j:
                t = DATASET_LABELS[ds]
            else:
                value = row_vals[j - 1]
                t = f"{value:.2f} s" if key == "distill_s" else f"{value:.2%}"
            cell.fill.solid()
            if not i:
                cell.fill.fore_color.rgb = col
            elif j == best_j:
                cell.fill.fore_color.rgb = C_TEAL_LIGHT if j == 4 else C_BLUE_LIGHT
            else:
                cell.fill.fore_color.rgb = C_ROW_A if i % 2 else C_WHITE
            _set_rich_text(
                cell,
                [(t, not i or j == 0 or (j == 4 and not highlight_best) or (j == best_j), C_WHITE if not i else col)],
                17,
                align=PP_ALIGN.CENTER,
                margin_lr=0.02,
            )
    _add_textbox(
        s, 0.8, 6, 11.7, 0.48,
        (
            [("All four pipelines use the same ", False, C_MUTED), ("600-epoch GCN", True, C_TEXT), (" evaluation. ", False, C_MUTED), ("Shaded cells mark row best.", True, C_TEAL)]
            if highlight_best
            else [("All four pipelines use the same ", False, C_MUTED), ("600-epoch GCN", True, C_TEXT), (" evaluation.", False, C_MUTED)]
        ),
        17, align=PP_ALIGN.CENTER,
    )


def notes_for_v2(products, fc1):
    other_gap = max(abs(row["fast_fc1_acc_mean_pct"] - row["base_fc1_acc_mean_pct"])
                    for name, row in fc1["datasets"].items() if name != "citeseer")
    arms = products["arms"]
    fast_a = arms["FastClustGDD"]
    p1_a = arms["+ PA-FTR"]
    bal_a = arms["ClustGDD-Bal"]
    tot_spd = p1_a["distill_s"] / fast_a["distill_s"]
    t_spd = p1_a["teacher_s"] / fast_a["teacher_s"]
    c_spd = p1_a["cluster_s"] / fast_a["cluster_s"]
    acc_diff = fast_a["gcn"]["test_acc"] - p1_a["gcn"]["test_acc"]
    pre_caar_s = bal_a["pre_caar_elapsed_s"]
    request_gb = cpu_request_gb(bal_a)
    cs_fc1_gain = (
        fc1["datasets"]["citeseer"]["fast_fc1_acc_mean_pct"]
        - fc1["datasets"]["citeseer"]["base_fc1_acc_mean_pct"]
    )
    old = dict(SPEAKER_NOTES)
    old.update(
        {
            2: "今天我們先看 ClustGDD 怎麼把左邊的大圖壓縮成右邊的小圖，再找出最花時間的步驟。我們會逐一介紹三項改動，接著用五個標準資料集與百萬節點的 ogbn-products 回答兩個問題。蒸餾能快多少？整體準確率接近時，少數類別還能辨識得好嗎？",
            9: "這四列由上到下逐步改動。Original 採上游蒸餾、一般 K-means、多視圖 CAAR 與正規化的粗化鄰接矩陣；第二列 ClustGDD-Bal 為工程均衡基線，改用類別內 CPU 均衡分群、每五輪驗證、預計算傳播與單位矩陣。\n第三列只換成 PA-FTR，最後一列同時加入 Ridge-SVD 與 GPU Sinkhorn-OT，無法分開歸因。下一頁我們先比較 ClustGDD-Bal 相對於 Original 的效果，再看時間瓶頸。",
            10: "延續上一頁，ClustGDD-Bal 雖然在大圖帶來 +2.1 到 +3.9 pp 的準確率與尾類提升，總蒸餾時間卻比 Original 多 2 到 6 秒，主因就是紫色這塊 CPU 均衡分群多花了約 10 到 13 秒，而 ogbn-arxiv 與 Reddit 的 CAAR 精煉分別再占約 27.5 與 15.5 秒（56% 與 34%）。\n星號表示 Original 的階段時間是估計值，分群僅計擬合時間，因此跨流程比較請看最右側總秒數。",
            11: "這三欄以 ClustGDD-Bal 為起點。依執行順序，我們先用 Ridge-SVD 初始化教師，再以 GPU Sinkhorn-OT 做類別內分群，最後用 PA-FTR（Posterior-Anchored Frozen-Teacher Refinement，後驗錨定凍結教師精煉）微調合成特徵。實驗順序則先替換精煉，接著一起改教師與分群。",
            12: f"我們先用訓練節點的特徵和標籤解脊迴歸，讓教師一開始就能利用標籤資訊。兩層之間沒有 ReLU 或批次正規化，所以我們能把一個線性映射拆成兩層。\n左邊是簡化的權重範例，省略偏差項。第一個方向的權重是 4，兩層各乘 2 就能還原。一般矩陣要先做奇異值分解，再讓兩層各分到奇異值的平方根。實作中額外通道保留小幅隨機權重，完整映射只近似原解。\n最後我們微調 250 步。Cora 和 Citeseer 原本只跑 80 和 120 步，這兩組的更新次數反而增加。我們比較五個資料集的教師準確率。Citeseer 提升 {cs_fc1_gain:.2f} 個百分點，其餘四組的平均差距絕對值最多 {other_gap:.2f} 個百分點。初始化、正則化和更新次數一起改變，目前無法拆出正則化的獨立效果。",
            13: "我們在同一預測類別內，把節點分到 A、B 兩群。CPU 版本逐點檢查容量，GPU 版本可以同時調整整張權重表。我們希望每列加總接近 1，每欄的總權重接近節點數除以群數。\n這四個節點是示例。左邊 A、B 的總權重是 2.50 和 1.50，中間調整到各 2。請看第三列，0.55 只比 0.45 多一點，這個節點仍然整個歸入 A。最後 A 有三個節點、B 有一個。\n我們在 GPU 上以 K-means++ 初始化，做 6 輪更新，每輪進行 20 步對數空間的 Sinkhorn 迭代。每輪按最大權重指派節點，遇到空群就用距離原中心較遠的節點補位，但群大小仍可能不同。詳見 fastgdd/clustering.py。",
            14: "左邊的 CAAR 為每個類別建立專屬稀疏視圖，還要搭配原圖訓練新分類器 FC2，並更新合成特徵。圖中以三類為例。\n右邊是我們提出的 PA-FTR（Posterior-Anchored Frozen-Teacher Refinement，後驗錨定凍結教師精煉），直接沿用前面訓練好的教師 FC1。我們先算出每群的平均預測機率，再讓教師讀取單一粗化圖的特徵。預測和目標有落差時，我們把梯度傳回輸入，只調整特徵殘差 Δ，教師權重保持固定。\n預先計算後，這 50 步不用反覆走訪原圖，但仍須計算輸入梯度。固定步數不保證收斂。下一頁用兩類的例子說明目標怎麼設定。詳見 fastgdd/refiner.py。",
            16: "長條採對數尺度表示原圖節點數，右側數字是合成節點數。Cora、Citeseer 和 ogbn-arxiv 採轉導式評估，Flickr 和 Reddit 採歸納式評估。原圖依序有 7、6、7、40、41 個類別。Reddit 從 232,965 個節點縮至 76 個，約占原圖的 0.03%。\n我們固定下游 GCN 為 600 輪，使用種子 15 到 19，每個蒸餾種子各跑五次 GCN。先在種子內平均，再用五個種子配對比較。封存設定記載的試選種子為 21 和 22，缺少完整的歷史試選紀錄，因此無法回溯確認每個參數的選取過程。",
            17: "每條長條都用 Original 的平均蒸餾秒數除以 FastClustGDD 的平均蒸餾秒數，沒有計入下游訓練。最長的 Cora 是 43.3 倍，最短的 Citeseer 是 1.8 倍。以 ogbn-arxiv 為例，43.43 秒縮短到 2.50 秒。Reddit 則從 44.44 秒縮短到 8.84 秒。\n若改用 ClustGDD-Bal 比較，五個資料集的加速倍率介於 2.9 到 35.0 倍。倍率用未四捨五入的時間計算，四組的秒數列在第 29 頁。",
            18: "這張改用 ClustGDD-Bal 當基準，左側使用相同 50 秒尺度，右側則將 FastClustGDD 的分群與精煉放大到 0–0.30 秒區間。\n在 ogbn-arxiv 上，分群與精煉從 12.6 + 27.5 秒降至 0.165 + 0.053 秒（合計 0.22 秒）；在 Reddit 上從 9.9 + 15.5 秒降至 0.219 + 0.054 秒（合計 0.27 秒）。Reddit 剩下的 8.84 秒裡，前處理與 GLS 就占約 5.1 秒。",
            19: "每個點都是 FastClustGDD 減去 ClustGDD-Bal 的配對平均準確率差，單位是百分點。橫線是五個蒸餾種子的 95% 信賴區間。零表示兩者平均相同，橘色虛線是我們容許下降 1 個百分點的界線。\n五個平均值都達標，但 Citeseer 平均差為 −0.964，區間為 [−1.778, −0.150]，仍可能下降超過 1 個百分點。因此我們只能說平均值符合設定，無法宣稱五組皆已證實非劣性。完整準確率在第 30 頁。",
            20: "先看上面兩條。Reddit 的準確率只差 −0.075 個百分點。再看下方，尾類召回率卻從 79.391% 降到 67.816%，相差約 11.575 個百分點。兩項差值都用未四捨五入的數值計算。\n我們將 41 類依訓練頻率排序，取最少的 10 類，排除沒有測試樣本者，再平均各類召回率。尾類召回率的主要降幅出現在引入 PA-FTR 的階段；補充教師實測顯示 Fast FC1 仍保有與原教師相近的尾類辨識能力（83.76% 對 83.84%），因此教師品質下降較難解釋整體落差，而單視圖傳播、凍結教師、精煉目標與更新策略均可能影響少數類別，仍需進一步控制變因消融確認。此外，Flickr 尾類召回率也為零，Macro-F1 只有 14.910%；Cora 與 Citeseer 各類皆有 20 筆訓練樣本，同分時只取到類別 0，不宜用來推論長尾效果。",
            21: f"我們用 Ridge-SVD 初始化教師，以 GPU Sinkhorn-OT 做軟均衡分群，再透過 PA-FTR 重用教師。在五個標準資料集上，蒸餾相對 Original 快了 1.8 到 43.3 倍，平均準確率差皆符合負 1 個百分點門檻（但 Citeseer 信賴區間跨界），Reddit 尾類召回率下降約 11.6 個百分點。\n在 245 萬節點的 ogbn-products 單種子壓力測試上（獨立於前五組統計），FastClustGDD 在 Machine B 上依封存分段時間比 + PA-FTR 快 {tot_spd:.1f} 倍且準確率高 {acc_diff:+.2f} 個百分點，避開了多視圖 CAAR 的 CPU 記憶體溢位。下一步我們最想了解的是，如何在保留加速效果的同時改善少數類別的辨識。謝謝大家，歡迎提問。",
            25: "這是獨立的收斂實驗。每組上方藍條是 ClustGDD-Bal，下方綠條是 FastClustGDD。長度表示 600 輪減去 300 輪的準確率。三個大圖的降幅在 0.16 個百分點內，但 Citeseer 分別下降 4.43 和 4.99 個百分點，所以主比較仍固定 600 輪。\n另以 ClustGDD-Bal 600 輪最佳驗證準確率的平均值減去 0.5 個百分點為門檻，Cora 的 ClustGDD-Bal 有 19/25 次達標，平均 174.5 輪。FastClustGDD 有 25/25 次達標，平均 48.6 輪。這兩個平均只計入達標的訓練。",
        }
    )
    old[6] = "我們先在圖上做多跳平滑，得到特徵 Z。教師 FC1 用訓練標籤學習分類。推論時關閉 dropout，兩層仿射映射可以合寫成 H = ZW + b。分群使用分數 H，後面 PA-FTR 才會用到機率 P。\n轉導式資料集在全圖上計算分數。Flickr 和 Reddit 採歸納式設定，分群只用訓練圖。"
    old[7] = "我們把每群合併成一個節點。以 Cora 為例，7 個類別共分成 35 群。指派矩陣每欄除以該群的節點數後，便能用同一組權重平均特徵、粗化鄰接矩陣，再清除對角線。\n圖中的 Hcenter 是分群演算法回傳的中心分數。原版在 ogbn-arxiv 和 Reddit 使用 MiniBatchKMeans，中心未必等於最後分群的精確平均。其他三組流程會依最終指派重算群平均分數。合成標籤取中心分數最高的類別。"
    old[8] = "CAAR 會建立各類別的稀疏視圖，讓新的分類器 FC2 同時學習原圖訓練標籤與合成標籤。圖中的兩條箭頭都指向同一個分類器。每步更新 FC2 和特徵殘差 Δ，並反覆計算原圖節點與各視圖的預測。歸納式資料集在這裡使用訓練圖。"
    old[15] += " 左圖是教師對兩類的預測，右圖是乘上類別權重前的損失係數。兩種顏色在右圖分別代表交叉熵與 KL 散度。"
    old[22] += f" 在 Citeseer，Fast FC1 的平均測試準確率比 Base FC1 高 {cs_fc1_gain:.2f} 個百分點。這組比較同時改動初始化與訓練預算。"
    old[23] += " 式中的 Q 是軟分配矩陣，兩個加總條件是迭代目標。每輪取最大權重來更新群中心，因此即使各欄總權重相同，最後每群節點數也可能不同。"
    old[24] += " 公式中的 λ_anc 代表特徵錨定權重，γ 是硬標籤係數，w 是類別權重。溫度 τ 設為 1，因此軟標籤項中的溫度平方也是 1。 教師用傳播後的 M Xfinal 計算損失，下游取得的是 Xfinal。0.25 是反頻率項的混合比例。混合後先把權重限制在 0.5 到 4，再除以合成節點的平均權重。"

    notes = {i: old[i] for i in range(1, 10)}
    notes[10] = (
        "在看加速拆解之前，先說明為什麼我們選擇以 ClustGDD-Bal 作為出發點。在 ogbn-arxiv 與 Reddit 兩張大圖上，ClustGDD-Bal 相較原版分別將準確率提高了 2.09 與 3.91 個百分點，更把尾類召回率從 3.7% 拉高到 27.0%、從 45.1% 拉高到 79.4%。\n"
        "這反映了均衡分群與單位矩陣帶來的整體品質提升，但代價是 CPU 均衡分群多花了約 10 到 13 秒。接下來看下一頁的時間拆解，就能明白多出來的時間花在哪裡。"
    )
    for old_idx in range(10, 21):
        notes[old_idx + 1] = old[old_idx]
    notes[22] = (
        f"接下來看百萬節點規模的 ogbn-products 壓力測試（245 萬節點、6,186 萬條無向邊、47 類，壓縮至 196 個合成節點，單一種子 15）。這裡需先區隔硬體：前五個資料集在配備 96 GB RTX PRO 6000 Blackwell 與 128 執行緒雙路 EPYC 的 Machine A 上執行；這頁與下一頁則在配備 48 GB RTX A6000 與 32 執行緒 Intel i9-13900K（62 GiB RAM）的 Machine B 上進行同機對照，兩台機器不可跨機混比秒數。\n"
        f"圖中先看完成的兩組：橘色是 + PA-FTR（封存蒸餾分段時間 {p1_a['distill_s']:.1f} 秒，測試準確率 {p1_a['gcn']['test_acc']:.2f}%），綠色是 FastClustGDD（{fast_a['distill_s']:.1f} 秒，準確率 {fast_a['gcn']['test_acc']:.2f}%）。以未捨入數據計算，FastClustGDD 快了 {tot_spd:.1f} 倍、測試準確率反高出 {acc_diff:+.2f} 個百分點，且 GPU 峰值顯存僅 {fast_a['peak_gb']:.2f} GB。\n"
        f"底部灰字的 ClustGDD-Bal 前置已花約 {pre_caar_s:.2f} 秒，進入 47 視圖稀疏化時因單次要求配置 {request_gb:.2f} GB 連續 CPU 記憶體而 OOM 失敗，未列入加速倍率。需注意 {request_gb:.2f} GB 為 CPU 系統記憶體配置失敗，{fast_a['peak_gb']:.2f} GB 為 GPU 峰值顯存，兩者屬不同記憶體類型，應分開解讀。"
    )
    notes[23] = (
        f"這頁拆解 ogbn-products 在 Machine B（RTX A6000）上的 {tot_spd:.1f} 倍加速來源，上下成對長條共用相同秒數尺度，由最長的兩段往下看。\n"
        f"最大瓶頸落在 CPU 均衡分群（含循序容量指派與合成節點初始化），合計 {p1_a['cluster_s']:.1f} 秒（占 + PA-FTR 總時間 {p1_a['cluster_s']/p1_a['distill_s']:.0%}）；改用 GPU Sinkhorn-OT 後縮短至 {fast_a['cluster_s']:.2f} 秒（{c_spd:.1f} 倍加速）。其次是教師訓練，Ridge-SVD + 250 步微調從 {p1_a['teacher_s']:.1f} 秒降至 {fast_a['teacher_s']:.2f} 秒（{t_spd:.1f} 倍加速），且 Fast FC1 與 Base FC1 測試準確率幾乎一致（{fast_a['teacher_acc']:.2f}% 對 {p1_a['teacher_acc']:.2f}%）。\n"
        f"下方 GLS 兩組皆為 {p1_a['prop_s']:.2f} 秒，粗化加精煉從 {p1_a['coarsen_s'] + p1_a['refine_s']:.2f} 秒略增至 {fast_a['coarsen_s'] + fast_a['refine_s']:.2f} 秒（本次 PA-FTR 更新僅 {fast_a['refine_s']:.2f} 秒）。完整分段與總和見第 31 頁；這是單種子封存結果，未含精煉準備與下游訓練，新版腳本另計準備時間，不能直接套用原倍率。"
    )
    for old_idx in range(21, 26):
        notes[old_idx + 3] = old[old_idx]
    notes[29] = "這張表補充第 18 頁的四組平均蒸餾秒數。從第二欄方法換到第三欄方法，可以看出換用 PA-FTR 後的變化。再到最後一欄，教師初始化與分群方式一起改變。原版的各階段拆分有估計成分，這裡比較總耗時。資料取自 original_results.json 與 results.json。"
    notes[30] = "這張表補充第 20 頁，各列底色標示該資料集的最高準確率。若改與 Original 比較，ogbn-arxiv 和 Reddit 分別增加 2.603 與 3.830 個百分點，但這涵蓋整套流程和下游鄰接矩陣的差異。若要判斷負 1 個百分點的門檻，請比較 ClustGDD-Bal 與 FastClustGDD，並回到第 20 頁查看配對區間。資料取自 original_results.json 與 results.json。"
    return notes


def main():
    orig, fast, paired, conv, products, fc1 = _load_data()
    prs = Presentation(str(SRC_PPTX))
    template = next(
        s.notes_slide.notes_placeholder._element
        for s in prs.slides
        if s.has_notes_slide and s.notes_slide.notes_placeholder is not None
    )
    # Insert New Slide 10 (Why build on ClustGDD-Bal?) right after Slide 9
    prs.slides.add_slide(prs.slides[8].slide_layout)
    sld_id_lst = prs.slides._sldIdLst
    new_sld = sld_id_lst[-1]
    sld_id_lst.remove(new_sld)
    sld_id_lst.insert(9, new_sld)
    for sh in list(prs.slides[9].shapes):
        discard(sh)
    for sh in list(prs.slides[8].shapes)[:4]:
        prs.slides[9].shapes._spTree.insert_element_before(deepcopy(sh._element), "p:extLst")

    # Insert Slides 22 & 23 (ogbn-products scale + breakdown on Machine B A6000) right after Slide 21
    for insert_pos in (21, 22):
        prs.slides.add_slide(prs.slides[8].slide_layout)
        new_s = sld_id_lst[-1]
        sld_id_lst.remove(new_s)
        sld_id_lst.insert(insert_pos, new_s)
        for sh in list(prs.slides[insert_pos].shapes):
            discard(sh)
        for sh in list(prs.slides[8].shapes)[:4]:
            prs.slides[insert_pos].shapes._spTree.insert_element_before(deepcopy(sh._element), "p:extLst")

    methods(prs, orig, fast)
    results(prs, orig, fast, paired, conv)
    _build_slide22_products_scale(prs.slides[21], products)
    _build_slide23_products_breakdown(prs.slides[22], products)
    ref_chrome = prs.slides[8]
    _build_slide22_backup_ridge(prs.slides[24], ref_chrome)
    _build_slide23_backup_sinkhorn(prs.slides[25], ref_chrome)
    _build_slide24_backup_paftr(prs.slides[26], ref_chrome)
    appendix(prs, orig, fast, 29, "distill_s", "Mean distillation time by pipeline", highlight_best=True)
    appendix(prs, orig, fast, 30, "acc", "Mean test accuracy after 600 GCN epochs", highlight_best=True)
    extra = prs.slides.add_slide(prs.slides[8].slide_layout)
    for sh in list(extra.shapes):
        discard(sh)
    for sh in list(prs.slides[8].shapes)[:4]:
        extra.shapes._spTree.insert_element_before(deepcopy(sh._element), "p:extLst")
    _products_appendix(extra, products)
    for snum in (5, 6, 7, 8):
        _add_method_badge(prs.slides[snum - 1], is_ours=False)
    for snum in (12, 13, 14, 15, 16, 22, 23, 25, 26, 27):
        _add_method_badge(prs.slides[snum - 1], is_ours=True)
    notes = notes_for_v2(products, fc1)
    notes[31] = "我們將同一台機器、同一種子的四段時間各自加總，用 + PA-FTR 的秒數除以 FastClustGDD 的秒數。倍率和總和均以原始精度計算。分群包含初始化。這次只測一個種子，不能據此推論平均效能。"
    for i, s in enumerate(prs.slides, 1):
        _replace_terms_in_slide(s)
        for sh in s.shapes:
            if sh.has_text_frame and sh.top > Inches(6.65) and sh.left > Inches(11.5):
                _set_rich_text(sh, [(str(i), False)], 12)
                break
        _set_speaker_notes(s, notes[i], template)
        for fld in s.notes_slide._element.findall(f".//{qn('a:fld')}"):
            if fld.get("type") == "slidenum":
                t_el = fld.find(qn("a:t"))
                if t_el is not None:
                    t_el.text = str(i)
    prs.save(str(OUT_PPTX))
    print(f"WROTE {OUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    main()
