#!/usr/bin/env python3
"""Render publication-grade Multi-Call Information Flow Case Study figure.

100% real data from Deep Research (DR2) target sp2::drb2_qwen27::100::t05
evaluated with Qwen2.5-7B-Instruct (5 frozen cross-role heads, l* = 22/28).
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, PathPatch, FancyArrowPatch, Rectangle
from matplotlib.path import Path
from matplotlib.colors import LinearSegmentedColormap

DATA_PATH = r"F:\AntigravityProject\MemoryFlow_repo\plot_data\scripts\case_study_data.json"
OUT_PDF = r"F:\AntigravityProject\MemoryFlow_repo\paper\acl_arr_draft\fig\fig_case_study_flow.pdf"
OUT_PNG = r"F:\AntigravityProject\MemoryFlow_repo\paper\acl_arr_draft\fig\fig_case_study_flow_preview.png"

# GitHarness-harmonious pastel academic palette
PAL = {
    "bg": "#FFFFFF",
    "panel_bg": "#FAFBFD",
    "panel_edge": "#CBD5E1",
    "ink": "#1E293B",
    "muted": "#475569",
    "slate": "#64748B",
    "slate_bg": "#F1F5F9",
    "slate_edge": "#CBD5E1",
    # Source A (Sage Green)
    "green": "#3E8E41",
    "green_dark": "#256029",
    "green_bg": "#EDF7ED",
    "green_hi": "#CBEBC9",
    # Source B (Sky Blue)
    "blue": "#3B70A8",
    "blue_dark": "#1E4B7A",
    "blue_bg": "#EBF2FA",
    "blue_hi": "#C7DDF6",
    # Note M (Soft Lavender)
    "purple": "#7459A6",
    "purple_dark": "#4E3678",
    "purple_bg": "#F3EFFA",
    "purple_hi": "#DED3F4",
    # Claim c (Warm Amber-Coral)
    "amber": "#C96A2B",
    "amber_dark": "#8F4312",
    "amber_bg": "#FEF5EC",
    "amber_hi": "#FDE2C8",
    # Failure / Alert (Soft Coral Red)
    "red": "#D64545",
    "red_dark": "#9B2226",
    "red_bg": "#FDECEC",
    # Gold star accent
    "gold": "#D99B26",
}


def rbox(ax, x, y, w, h, fc, ec, lw=1.1, r=0.010, ls="-", alpha=1.0, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls,
        alpha=alpha, zorder=zorder, clip_on=False,
    )
    ax.add_patch(p)
    return p


def pill(ax, renderer, x, y, text, fc, tc="#FFFFFF", ec=None, fs=8.0, fw="bold",
         pad_x=0.007, pad_y=0.0045, ha="left", va="center", zorder=6):
    """Draw a compact pill badge with exact measured text width (zero canvas redraws)."""
    t = ax.text(x, y, text, fontsize=fs, fontweight=fw, color=tc,
                ha=ha, va=va, zorder=zorder + 1, family="DejaVu Sans")
    bb = t.get_window_extent(renderer=renderer)
    inv = ax.transData.inverted()
    p0 = inv.transform((bb.x0, bb.y0))
    p1 = inv.transform((bb.x1, bb.y1))
    bw = (p1[0] - p0[0]) + 2 * pad_x
    bh = (p1[1] - p0[1]) + 2 * pad_y
    bx = p0[0] - pad_x
    by = p0[1] - pad_y
    r = min(bh * 0.42, 0.009)
    box = FancyBboxPatch(
        (bx, by), bw, bh,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=(ec if ec else fc), linewidth=0.85,
        zorder=zorder, clip_on=False,
    )
    ax.add_patch(box)
    return bx, by, bw, bh


def draw_highlighted_paragraph(ax, renderer, x, y_top, max_w, segments, fs=8.0, line_h=0.0245,
                               default_color="#1E293B", zorder=4):
    """Render wrapped paragraph with exact pastel inline highlights (fast, zero redraws)."""
    inv = ax.transData.inverted()

    tokens = []
    for seg_text, hi, is_bold, col in segments:
        for w in seg_text.split(" "):
            if w:
                tokens.append((w, hi, is_bold, col or default_color))

    # Measure space width
    sp_txt = ax.text(0, 0, " ", fontsize=fs, family="DejaVu Sans", alpha=0)
    bb_sp = sp_txt.get_window_extent(renderer=renderer)
    sp_w = inv.transform((bb_sp.x1, bb_sp.y1))[0] - inv.transform((bb_sp.x0, bb_sp.y0))[0]
    sp_txt.remove()

    # Measure each token width using cached renderer
    measured = []
    for w, hi, is_bold, col in tokens:
        t = ax.text(0, 0, w, fontsize=fs, fontweight=("bold" if is_bold else "normal"),
                    family="DejaVu Sans", alpha=0)
        bb = t.get_window_extent(renderer=renderer)
        tw = inv.transform((bb.x1, bb.y1))[0] - inv.transform((bb.x0, bb.y0))[0]
        t.remove()
        measured.append((w, hi, is_bold, col, tw))

    # Greedy line wrapping
    lines = []
    cur_line = []
    cur_w = 0.0
    for item in measured:
        tw = item[4]
        add_w = tw if not cur_line else (sp_w + tw)
        if cur_line and cur_w + add_w > max_w:
            lines.append(cur_line)
            cur_line = [item]
            cur_w = tw
        else:
            cur_line.append(item)
            cur_w += add_w
    if cur_line:
        lines.append(cur_line)

    y = y_top
    for line in lines:
        cx = x
        pos_items = []
        for (w, hi, is_bold, col, tw) in line:
            pos_items.append((cx, cx + tw, w, hi, is_bold, col))
            cx += tw + sp_w

        # Merge contiguous highlight runs
        i = 0
        while i < len(pos_items):
            hi = pos_items[i][3]
            if hi is not None:
                j = i
                while j + 1 < len(pos_items) and pos_items[j + 1][3] == hi:
                    j += 1
                hx0 = pos_items[i][0] - 0.0022
                hx1 = pos_items[j][1] + 0.0022
                hh = line_h * 0.84
                hy = y - hh * 0.54
                box = FancyBboxPatch(
                    (hx0, hy), hx1 - hx0, hh,
                    boxstyle="round,pad=0,rounding_size=0.0032",
                    facecolor=hi, edgecolor="none", zorder=zorder,
                )
                ax.add_patch(box)
                i = j + 1
            else:
                i += 1

        for x0, x1, w, hi, is_bold, col in pos_items:
            ax.text(x0, y, w, fontsize=fs, fontweight=("bold" if is_bold else "normal"),
                    color=col, ha="left", va="center", family="DejaVu Sans", zorder=zorder + 1)
        y -= line_h

    return y + line_h * 0.5


def draw_sankey_ribbon(ax, x0, y0_bot, y0_top, x1, y1_bot, y1_top, fc, alpha=0.50,
                       ec="none", lw=0.0, zorder=3):
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_top),
        (xm, y0_top), (xm, y1_top), (x1, y1_top),
        (x1, y1_bot),
        (xm, y1_bot), (xm, y0_bot), (x0, y0_bot),
        (x0, y0_top),
    ]
    codes = [
        Path.MOVETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CLOSEPOLY,
    ]
    patch = PathPatch(Path(verts, codes), facecolor=fc, edgecolor=ec,
                      linewidth=lw, alpha=alpha, zorder=zorder)
    ax.add_patch(patch)
    return patch


def main():
    with open(DATA_PATH, "r", encoding="utf-8-sig") as f:
        data = json.load(f)

    plt.rcParams["mathtext.fontset"] = "stixsans"
    fig = plt.figure(figsize=(12.6, 7.1), dpi=300, facecolor=PAL["bg"])
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Initialize renderer ONCE for fast exact text measurement
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    # =========================================================================
    # TOP HEADER BANNER
    # =========================================================================
    rbox(ax, 0.012, 0.935, 0.976, 0.052, fc="#1E293B", ec="#1E293B", lw=0.8, r=0.010, zorder=2)
    ax.text(0.025, 0.961, "Multi-Call Information Flow Case Study",
            fontsize=11.6, fontweight="bold", color="#FFFFFF", va="center", ha="left", family="DejaVu Sans", zorder=4)
    bx1, _, bw1, _ = pill(ax, renderer, 0.348, 0.961, "Deep Research (DR2)",
                          fc="#3B70A8", tc="#FFFFFF", fs=7.9, pad_x=0.008, pad_y=0.0045, zorder=5)
    pill(ax, renderer, bx1 + bw1 + 0.010, 0.961, "Traj #100 · 87 Calls · Target c74.asst.s14",
         fc="#334155", tc="#E2E8F0", ec="#475569", fs=7.6, fw="normal", pad_x=0.008, pad_y=0.0045, zorder=5)
    ax.text(0.975, 0.961, r"Qwen2.5-7B-Instruct · 5 Frozen Cross-Role Heads ($\ell_\star$=22/28)",
            fontsize=8.1, color="#CBD5E1", va="center", ha="right", family="DejaVu Sans", zorder=4)

    # =========================================================================
    # PANEL (a): LEFT — MULTI-CALL TRAJECTORY & PHRASE TRANSFORMATION
    # =========================================================================
    Lx, Ly, Lw, Lh = 0.012, 0.018, 0.476, 0.904
    rbox(ax, Lx, Ly, Lw, Lh, fc=PAL["panel_bg"], ec=PAL["panel_edge"], lw=1.0, r=0.012, zorder=1)
    pill(ax, renderer, Lx + 0.012, Ly + Lh - 0.024,
         "(a) Multi-Call Trajectory & Verbatim Evidence Transformation",
         fc="#334155", tc="#FFFFFF", fs=8.7, pad_x=0.009, pad_y=0.005, zorder=5)

    # User Query strip
    qx, qy, qw, qh = Lx + 0.012, 0.835, Lw - 0.024, 0.044
    rbox(ax, qx, qy, qw, qh, fc="#F8FAFC", ec="#CBD5E1", lw=0.8, r=0.008, zorder=2)
    pill(ax, renderer, qx + 0.007, qy + qh / 2, "User Query",
         fc="#475569", tc="#FFFFFF", fs=7.3, pad_x=0.006, pad_y=0.0035, zorder=5)
    ax.text(qx + 0.088, qy + qh / 2,
            "Compile a report on Generative AI copyright; explain U.S. Fair Use's four factors.",
            fontsize=7.65, color=PAL["muted"], style="italic", va="center", ha="left", family="DejaVu Sans", zorder=4)

    # --- CALL 55 CARD (Original Tool Evidence) ---
    c55_x, c55_y, c55_w, c55_h = Lx + 0.012, 0.448, Lw - 0.024, 0.372
    rbox(ax, c55_x, c55_y, c55_w, c55_h, fc="#FFFFFF", ec="#94A3B8", lw=1.0, r=0.010, zorder=2)
    rbox(ax, c55_x, c55_y + c55_h - 0.036, c55_w, 0.036, fc="#E2E8F0", ec="#94A3B8", lw=0.8, r=0.008, zorder=3)
    ax.text(c55_x + 0.010, c55_y + c55_h - 0.018, "Call 55 · Tool Return",
            fontsize=8.6, fontweight="bold", color=PAL["ink"], va="center", ha="left", family="DejaVu Sans", zorder=4)
    ax.text(c55_x + c55_w - 0.010, c55_y + c55_h - 0.018, "U.S. Copyright Office Fair Use Index · Original Leaves",
            fontsize=7.45, color=PAL["muted"], va="center", ha="right", family="DejaVu Sans", zorder=4)

    # Source A box
    sa_x, sa_y, sa_w, sa_h = c55_x + 0.010, 0.654, c55_w - 0.020, 0.120
    rbox(ax, sa_x, sa_y, sa_w, sa_h, fc=PAL["green_bg"], ec=PAL["green"], lw=1.2, r=0.008, zorder=3)
    pill(ax, renderer, sa_x + 0.008, sa_y + sa_h - 0.018, "Source A · c55.tool.s13",
         fc=PAL["green"], tc="#FFFFFF", fs=7.5, pad_x=0.006, pad_y=0.003, zorder=6)
    ax.text(sa_x + sa_w - 0.008, sa_y + sa_h - 0.018, "Gold Leaf #1 · Factor 3 Criterion",
            fontsize=7.2, color=PAL["green_dark"], fontweight="bold", va="center", ha="right", family="DejaVu Sans", zorder=6)
    draw_highlighted_paragraph(
        ax, renderer, sa_x + 0.010, sa_y + sa_h - 0.044, sa_w - 0.020,
        [
            ("Amount and substantiality of the portion used", PAL["green_hi"], True, PAL["green_dark"]),
            ("in relation to the copyrighted work as a whole: Under this factor,", None, False, PAL["ink"]),
            ("courts look at both the quantity and quality", PAL["green_hi"], True, PAL["green_dark"]),
            ("of the copyrighted material that was used.", None, False, PAL["ink"]),
        ],
        fs=7.9, line_h=0.0235, zorder=4
    )

    # Source B box
    sb_x, sb_y, sb_w, sb_h = c55_x + 0.010, 0.520, c55_w - 0.020, 0.124
    rbox(ax, sb_x, sb_y, sb_w, sb_h, fc=PAL["blue_bg"], ec=PAL["blue"], lw=1.2, r=0.008, zorder=3)
    pill(ax, renderer, sb_x + 0.008, sb_y + sb_h - 0.018, "Source B · c55.tool.s14",
         fc=PAL["blue"], tc="#FFFFFF", fs=7.5, pad_x=0.006, pad_y=0.003, zorder=6)
    ax.text(sb_x + sb_w - 0.008, sb_y + sb_h - 0.018, "Gold Leaf #2 · Directional Rule",
            fontsize=7.2, color=PAL["blue_dark"], fontweight="bold", va="center", ha="right", family="DejaVu Sans", zorder=6)
    draw_highlighted_paragraph(
        ax, renderer, sb_x + 0.010, sb_y + sb_h - 0.044, sb_w - 0.020,
        [
            ("If the use includes a", None, False, PAL["ink"]),
            ("large portion", PAL["blue_hi"], True, PAL["blue_dark"]),
            ("of the copyrighted work,", None, False, PAL["ink"]),
            ("fair use is less likely", PAL["blue_hi"], True, PAL["blue_dark"]),
            ("to be found; if the use employs only a", None, False, PAL["ink"]),
            ("small amount", PAL["blue_hi"], True, PAL["blue_dark"]),
            ("of copyrighted material,", None, False, PAL["ink"]),
            ("fair use is more likely.", PAL["blue_hi"], True, PAL["blue_dark"]),
        ],
        fs=7.9, line_h=0.0235, zorder=4
    )

    # Distractor strip inside Call 55
    d_x, d_y, d_w, d_h = c55_x + 0.010, 0.458, c55_w - 0.020, 0.052
    rbox(ax, d_x, d_y, d_w, d_h, fc=PAL["slate_bg"], ec=PAL["slate_edge"], lw=0.9, ls="--", r=0.007, zorder=3)
    pill(ax, renderer, d_x + 0.008, d_y + d_h - 0.016, "Distractors D1, D2 · c55.tool.s15–s16",
         fc=PAL["slate"], tc="#FFFFFF", fs=7.0, pad_x=0.005, pad_y=0.0025, zorder=6)
    ax.text(d_x + d_w - 0.008, d_y + d_h - 0.016, "+220 other visible units",
            fontsize=7.0, color=PAL["slate"], style="italic", va="center", ha="right", family="DejaVu Sans", zorder=6)
    ax.text(d_x + 0.010, d_y + 0.014,
            "\"That said, some courts have found use of an entire work to be fair under certain circumstances...\"",
            fontsize=7.25, color=PAL["slate"], va="center", ha="left", family="DejaVu Sans", zorder=5)

    # Connector Call 55 -> Call 59 (arrow on left-center, pill fits cleanly inside Panel (a))
    arr_x = Lx + 0.105
    arr1 = FancyArrowPatch((arr_x, 0.446), (arr_x, 0.402),
                           arrowstyle="-|>,head_length=5.5,head_width=3.5",
                           color=PAL["purple"], lw=1.8, zorder=5)
    ax.add_patch(arr1)
    pill(ax, renderer, arr_x + 0.016, 0.424, "Synthesize Source A + Source B into draft Note M (Call 59)",
         fc=PAL["purple_bg"], tc=PAL["purple_dark"], ec=PAL["purple"], fs=7.3, fw="bold",
         pad_x=0.007, pad_y=0.0035, zorder=6)

    # --- CALL 59 CARD (Intermediate Note M) ---
    c59_x, c59_y, c59_w, c59_h = Lx + 0.012, 0.238, Lw - 0.024, 0.162
    rbox(ax, c59_x, c59_y, c59_w, c59_h, fc=PAL["purple_bg"], ec=PAL["purple"], lw=1.3, r=0.010, zorder=2)
    rbox(ax, c59_x, c59_y + c59_h - 0.036, c59_w, 0.036, fc="#E4DCF5", ec=PAL["purple"], lw=0.8, r=0.008, zorder=3)
    pill(ax, renderer, c59_x + 0.008, c59_y + c59_h - 0.018, "Note M · c59.asst.s14",
         fc=PAL["purple"], tc="#FFFFFF", fs=7.6, pad_x=0.006, pad_y=0.003, zorder=6)
    ax.text(c59_x + c59_w - 0.010, c59_y + c59_h - 0.018, "Call 59 · Assistant Intermediate Draft (222 vis.)",
            fontsize=7.5, color=PAL["purple_dark"], fontweight="bold", va="center", ha="right", family="DejaVu Sans", zorder=5)

    draw_highlighted_paragraph(
        ax, renderer, c59_x + 0.012, c59_y + c59_h - 0.056, c59_w - 0.024,
        [
            ("Amount and substantiality of the portion used.", PAL["green_hi"], True, PAL["green_dark"]),
            ("Courts weigh both quantity and quality:", PAL["green_hi"], True, PAL["green_dark"]),
            ("using a large portion makes fair use less likely, while using a small amount is more likely to be fair.", PAL["blue_hi"], True, PAL["blue_dark"]),
        ],
        fs=8.05, line_h=0.025, zorder=4
    )
    ax.text(c59_x + 0.012, c59_y + 0.015,
            "Color-matched fusion: Green clause ← Source A (w=0.443)   |   Blue clause ← Source B (w=0.557)",
            fontsize=7.2, color=PAL["purple_dark"], style="italic", va="center", ha="left", family="DejaVu Sans", zorder=5)

    # Connector Call 59 -> Call 74
    arr2 = FancyArrowPatch((arr_x, 0.236), (arr_x, 0.192),
                           arrowstyle="-|>,head_length=5.5,head_width=3.5",
                           color=PAL["amber"], lw=1.8, zorder=5)
    ax.add_patch(arr2)
    pill(ax, renderer, arr_x + 0.016, 0.214, "Reuse intermediate Note M verbatim in final report (Call 74)",
         fc=PAL["amber_bg"], tc=PAL["amber_dark"], ec=PAL["amber"], fs=7.3, fw="bold",
         pad_x=0.007, pad_y=0.0035, zorder=6)

    # --- CALL 74 CARD (Target Claim c) ---
    c74_x, c74_y, c74_w, c74_h = Lx + 0.012, 0.030, Lw - 0.024, 0.160
    rbox(ax, c74_x, c74_y, c74_w, c74_h, fc=PAL["amber_bg"], ec=PAL["amber"], lw=1.4, r=0.010, zorder=2)
    rbox(ax, c74_x, c74_y + c74_h - 0.036, c74_w, 0.036, fc="#FDE2C8", ec=PAL["amber"], lw=0.8, r=0.008, zorder=3)
    pill(ax, renderer, c74_x + 0.008, c74_y + c74_h - 0.018, "Claim c · c74.asst.s14",
         fc=PAL["amber"], tc="#FFFFFF", fs=7.6, pad_x=0.006, pad_y=0.003, zorder=6)
    ax.text(c74_x + c74_w - 0.010, c74_y + c74_h - 0.018, "Call 74 · Final Report Target (263 vis.)",
            fontsize=7.5, color=PAL["amber_dark"], fontweight="bold", va="center", ha="right", family="DejaVu Sans", zorder=5)

    draw_highlighted_paragraph(
        ax, renderer, c74_x + 0.012, c74_y + c74_h - 0.056, c74_w - 0.024,
        [
            ("Amount and substantiality of the portion used. Courts weigh both quantity and quality: using a large portion makes fair use less likely, while using a small amount is more likely to be fair.", PAL["purple_hi"], False, PAL["ink"]),
        ],
        fs=8.0, line_h=0.0245, zorder=4
    )
    pill(ax, renderer, c74_x + 0.012, c74_y + 0.017,
         "Provenance Collapse in Call 74: Note M captures r=0.412 (10.3× higher than Source B)",
         fc=PAL["red_bg"], tc=PAL["red_dark"], ec=PAL["red"], fs=7.15, fw="bold",
         pad_x=0.006, pad_y=0.003, zorder=6)

    # =========================================================================
    # PANEL (b): TOP-RIGHT — REAL CROSS-CALL LOCAL ATTRIBUTION MATRIX r(v|u)
    # =========================================================================
    Rx, Rw = 0.500, 0.488
    Mx, My, Mw, Mh = Rx, 0.530, Rw, 0.392
    rbox(ax, Mx, My, Mw, Mh, fc=PAL["panel_bg"], ec=PAL["panel_edge"], lw=1.0, r=0.012, zorder=1)
    pill(ax, renderer, Mx + 0.012, My + Mh - 0.024,
         "(b) Cross-Call 5-Head Local Attribution Matrix r(v | u)",
         fc="#334155", tc="#FFFFFF", fs=8.7, pad_x=0.009, pad_y=0.005, zorder=5)
    ax.text(Mx + Mw - 0.014, My + Mh - 0.024, "Real cached Qwen2.5-7B scores",
            fontsize=7.3, color=PAL["slate"], style="italic", va="center", ha="right", family="DejaVu Sans", zorder=5)

    cols = [
        ("Note M", "c59.asst.s14", PAL["purple"], PAL["purple_bg"]),
        ("Source B", "c55.tool.s14", PAL["blue"], PAL["blue_bg"]),
        ("Source A", "c55.tool.s13", PAL["green"], PAL["green_bg"]),
        ("D1", "c55.tool.s15", PAL["slate"], PAL["slate_bg"]),
        ("D2", "c55.tool.s16", PAL["slate"], PAL["slate_bg"]),
        ("D3", "c59.asst.s15", PAL["slate"], PAL["slate_bg"]),
    ]
    mat_map = {m["unit_id"]: m for m in data["matrix"]}
    vals = [
        [mat_map[c[1]]["r_call74_claim"] for c in cols],
        [mat_map[c[1]]["r_call59_note"] for c in cols],
    ]
    retained = [
        [True, False, False, False, False, False],
        [False, True, True, False, False, False],
    ]
    w_labels = [
        ["w=1.00", "", "", "", "", ""],
        ["", "w=0.56", "w=0.44", "", "", ""],
    ]

    grid_x0 = Mx + 0.118
    grid_w = Mw - 0.132
    cell_w = grid_w / 6.0
    cell_h = 0.095
    row_ys = [0.715, 0.608]

    cmap = LinearSegmentedColormap.from_list("mf_heat", ["#F8FAFC", "#D8E8FA", "#7EB0DF", "#2E5B9A", "#1B3A6B"])
    vmax = 0.43

    hdr_y = row_ys[0] + cell_h + 0.014
    for ci, (cname, cuid, ccol, cbg) in enumerate(cols):
        cx = grid_x0 + ci * cell_w + cell_w / 2.0
        rbox(ax, grid_x0 + ci * cell_w + 0.004, hdr_y + 0.018, cell_w - 0.008, 0.028,
             fc=ccol, ec=ccol, lw=0.6, r=0.006, zorder=4)
        ax.text(cx, hdr_y + 0.032, cname, fontsize=7.6, fontweight="bold", color="#FFFFFF",
                ha="center", va="center", family="DejaVu Sans", zorder=5)
        ax.text(cx, hdr_y + 0.005, cuid, fontsize=6.4, color=PAL["muted"],
                ha="center", va="center", family="DejaVu Sans", zorder=5)

    row_meta = [
        ("Call 74", "Claim c → v", "τ = 0.103", PAL["amber"], PAL["amber_bg"]),
        ("Call 59", "Note M → v", "τ = 0.058", PAL["purple"], PAL["purple_bg"]),
    ]
    for ri, (rcall, rdesc, rtau, rcol, rbg) in enumerate(row_meta):
        ry = row_ys[ri]
        rbox(ax, Mx + 0.012, ry + 0.006, 0.098, cell_h - 0.012, fc=rbg, ec=rcol, lw=1.0, r=0.007, zorder=3)
        ax.text(Mx + 0.061, ry + cell_h * 0.72, rcall, fontsize=8.0, fontweight="bold", color=rcol,
                ha="center", va="center", family="DejaVu Sans", zorder=4)
        ax.text(Mx + 0.061, ry + cell_h * 0.45, rdesc, fontsize=7.5, fontweight="bold", color=PAL["ink"],
                ha="center", va="center", family="DejaVu Sans", zorder=4)
        ax.text(Mx + 0.061, ry + cell_h * 0.20, rtau, fontsize=6.7, color=PAL["muted"],
                ha="center", va="center", family="DejaVu Sans", zorder=4)

    for ri in range(2):
        ry = row_ys[ri]
        for ci in range(6):
            cx0 = grid_x0 + ci * cell_w + 0.003
            cw = cell_w - 0.006
            ch = cell_h - 0.008
            cy0 = ry + 0.004
            val = vals[ri][ci]
            is_ret = retained[ri][ci]
            if val is None:
                rect = Rectangle((cx0, cy0), cw, ch, facecolor="#F1F5F9", edgecolor="#CBD5E1",
                                 linewidth=0.7, hatch="////", zorder=3)
                ax.add_patch(rect)
                ax.text(cx0 + cw / 2, cy0 + ch / 2, "—", fontsize=10.5, color="#94A3B8",
                        ha="center", va="center", family="DejaVu Sans", zorder=5)
                ax.text(cx0 + cw / 2, cy0 + ch * 0.20, "N/A", fontsize=6.2, color="#94A3B8",
                        ha="center", va="center", family="DejaVu Sans", zorder=5)
            else:
                norm_v = min(val / vmax, 1.0)
                fc = cmap(norm_v)
                ec = PAL["gold"] if is_ret else "#CBD5E1"
                lw = 2.1 if is_ret else 0.7
                rbox(ax, cx0, cy0, cw, ch, fc=fc, ec=ec, lw=lw, r=0.006, zorder=4 if is_ret else 3)
                txt_col = "#FFFFFF" if norm_v > 0.42 else PAL["ink"]
                if is_ret:
                    ax.text(cx0 + cw / 2, cy0 + ch * 0.62, f"{val:.3f}",
                            fontsize=9.2, fontweight="bold", color=txt_col,
                            ha="center", va="center", family="DejaVu Sans", zorder=5)
                    ax.text(cx0 + cw / 2, cy0 + ch * 0.24, f"★ {w_labels[ri][ci]}",
                            fontsize=6.9, fontweight="bold", color="#FEF08A" if norm_v > 0.42 else PAL["amber_dark"],
                            ha="center", va="center", family="DejaVu Sans", zorder=5)
                else:
                    ax.text(cx0 + cw / 2, cy0 + ch * 0.56, f"{val:.3f}",
                            fontsize=8.3, color=PAL["muted"] if val < 0.02 else PAL["ink"],
                            ha="center", va="center", family="DejaVu Sans", zorder=5)
                    sub_lbl = "overshadowed" if (ri == 0 and ci in (1, 2)) else "pruned"
                    ax.text(cx0 + cw / 2, cy0 + ch * 0.22, sub_lbl,
                            fontsize=5.8, color="#64748B", style="italic",
                            ha="center", va="center", family="DejaVu Sans", zorder=5)

    # Curved cross-call hop arrow linking Row 0 (Note M cell) -> Row 1 header (Call 59)
    hop_arr = FancyArrowPatch(
        (grid_x0 + cell_w * 0.46, row_ys[0] + 0.004),
        (Mx + 0.111, row_ys[1] + cell_h * 0.52),
        connectionstyle="arc3,rad=0.25",
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        color=PAL["purple"], lw=1.6, ls="-", zorder=7
    )
    ax.add_patch(hop_arr)
    pill(ax, renderer, Mx + 0.120, 0.573,
         "Hop 1→2: expand Note M in producing Call 59 (evR rises 20.2% → 75.6%)",
         fc=PAL["purple_bg"], tc=PAL["purple_dark"], ec=PAL["purple"], fs=6.95, fw="bold",
         pad_x=0.006, pad_y=0.003, zorder=6)

    # Matrix footer legend (fits cleanly inside Panel (b)!)
    ax.text(Mx + Mw * 0.50, My + 0.017,
            "★ Retained (r ≥ 0.25·r_max)    |    — Not yet generated in Call 59    |    263 / 222 visible units",
            fontsize=6.75, color=PAL["muted"], va="center", ha="center", family="DejaVu Sans", zorder=5)

    # =========================================================================
    # PANEL (c): BOTTOM-RIGHT — SANKEY RIVER FLOW & FAILURE MODES
    # =========================================================================
    Sx, Sy, Sw, Sh = Rx, 0.018, Rw, 0.498
    rbox(ax, Sx, Sy, Sw, Sh, fc=PAL["panel_bg"], ec=PAL["panel_edge"], lw=1.0, r=0.012, zorder=1)
    pill(ax, renderer, Sx + 0.012, Sy + Sh - 0.024,
         "(c) Decoupled Cross-Call Information Flow & Failure Modes",
         fc="#334155", tc="#FFFFFF", fs=8.7, pad_x=0.009, pad_y=0.005, zorder=5)

    x_leaf = Sx + 0.018
    nw_leaf = 0.098
    x_mid = Sx + 0.226
    nw_mid = 0.088
    x_tgt = Sx + 0.398
    nw_tgt = 0.074

    flow_H = 0.184
    y_mid_bot = 0.248
    y_mid_top = y_mid_bot + flow_H  # 0.432
    wB = 0.556923
    wA = 0.443077
    hB = flow_H * wB
    hA = flow_H * wA

    y_B_top = 0.446
    y_B_bot = y_B_top - hB
    y_A_top = y_B_bot - 0.020
    y_A_bot = y_A_top - hA
    y_D_top = y_A_bot - 0.018
    y_D_bot = y_D_top - 0.036

    col_hy = 0.464
    ax.text(x_leaf + nw_leaf / 2, col_hy, "Call 55 · Leaves", fontsize=7.5, fontweight="bold",
            color=PAL["muted"], ha="center", va="center", family="DejaVu Sans", zorder=5)
    ax.text(x_mid + nw_mid / 2, col_hy, "Call 59 · Note", fontsize=7.5, fontweight="bold",
            color=PAL["purple_dark"], ha="center", va="center", family="DejaVu Sans", zorder=5)
    ax.text(x_tgt + nw_tgt / 2, col_hy, "Call 74 · Claim", fontsize=7.5, fontweight="bold",
            color=PAL["amber_dark"], ha="center", va="center", family="DejaVu Sans", zorder=5)

    # Smooth Sankey Bezier ribbons
    draw_sankey_ribbon(ax, x_leaf + nw_leaf, y_B_bot, y_B_top,
                       x_mid, y_mid_top - hB, y_mid_top,
                       fc=PAL["blue"], alpha=0.42, ec=PAL["blue"], lw=0.7, zorder=3)
    draw_sankey_ribbon(ax, x_leaf + nw_leaf, y_A_bot, y_A_top,
                       x_mid, y_mid_bot, y_mid_bot + hA,
                       fc=PAL["green"], alpha=0.42, ec=PAL["green"], lw=0.7, zorder=3)
    draw_sankey_ribbon(ax, x_mid + nw_mid, y_mid_bot, y_mid_top,
                       x_tgt, y_mid_bot, y_mid_top,
                       fc=PAL["purple"], alpha=0.38, ec=PAL["purple"], lw=0.7, zorder=3)

    # Pruned distractor ghost stub (compact, cleanly left of Greedy k=1 box!)
    x_prune = x_leaf + nw_leaf + 0.038
    draw_sankey_ribbon(ax, x_leaf + nw_leaf, y_D_bot + 0.009, y_D_top - 0.009,
                       x_prune, y_D_bot + 0.014, y_D_top - 0.014,
                       fc="#94A3B8", alpha=0.32, ec="#94A3B8", lw=0.6, zorder=2)
    ax.plot([x_prune, x_prune], [y_D_bot - 0.002, y_D_top + 0.002],
            color=PAL["red"], lw=1.6, ls="--", zorder=5)
    ax.text(x_prune + 0.005, (y_D_bot + y_D_top) / 2, "× pruned\n   (< τ)",
            fontsize=6.5, fontweight="bold", color=PAL["red_dark"],
            ha="left", va="center", family="DejaVu Sans", zorder=6)

    # Nodes
    rbox(ax, x_leaf, y_B_bot, nw_leaf, hB, fc=PAL["blue_bg"], ec=PAL["blue"], lw=1.4, r=0.007, zorder=5)
    ax.text(x_leaf + nw_leaf / 2, y_B_bot + hB * 0.66, "Source B", fontsize=8.1, fontweight="bold",
            color=PAL["blue_dark"], ha="center", va="center", family="DejaVu Sans", zorder=6)
    ax.text(x_leaf + nw_leaf / 2, y_B_bot + hB * 0.30, "S = 0.557 ✓", fontsize=7.4, fontweight="bold",
            color=PAL["blue"], ha="center", va="center", family="DejaVu Sans", zorder=6)

    rbox(ax, x_leaf, y_A_bot, nw_leaf, hA, fc=PAL["green_bg"], ec=PAL["green"], lw=1.4, r=0.007, zorder=5)
    ax.text(x_leaf + nw_leaf / 2, y_A_bot + hA * 0.65, "Source A", fontsize=8.1, fontweight="bold",
            color=PAL["green_dark"], ha="center", va="center", family="DejaVu Sans", zorder=6)
    ax.text(x_leaf + nw_leaf / 2, y_A_bot + hA * 0.28, "S = 0.443 ✓", fontsize=7.4, fontweight="bold",
            color=PAL["green"], ha="center", va="center", family="DejaVu Sans", zorder=6)

    rbox(ax, x_leaf, y_D_bot, nw_leaf, y_D_top - y_D_bot, fc=PAL["slate_bg"], ec=PAL["slate_edge"], lw=1.0, ls="--", r=0.006, zorder=5)
    ax.text(x_leaf + nw_leaf / 2, (y_D_bot + y_D_top) / 2, "D1, D2 (r≤0.033)", fontsize=6.5,
            color=PAL["slate"], ha="center", va="center", family="DejaVu Sans", zorder=6)

    rbox(ax, x_mid, y_mid_bot, nw_mid, flow_H, fc=PAL["purple_bg"], ec=PAL["purple"], lw=1.5, r=0.008, zorder=5)
    ax.text(x_mid + nw_mid / 2, y_mid_bot + flow_H * 0.68, "Note M", fontsize=8.6, fontweight="bold",
            color=PAL["purple_dark"], ha="center", va="center", family="DejaVu Sans", zorder=6)
    ax.text(x_mid + nw_mid / 2, y_mid_bot + flow_H * 0.46, "c59.asst.s14", fontsize=6.7,
            color=PAL["muted"], ha="center", va="center", family="DejaVu Sans", zorder=6)
    ax.text(x_mid + nw_mid / 2, y_mid_bot + flow_H * 0.24, "m = 1.00", fontsize=7.6, fontweight="bold",
            color=PAL["purple"], ha="center", va="center", family="DejaVu Sans", zorder=6)

    rbox(ax, x_tgt, y_mid_bot, nw_tgt, flow_H, fc=PAL["amber_bg"], ec=PAL["amber"], lw=1.5, r=0.008, zorder=5)
    ax.text(x_tgt + nw_tgt / 2, y_mid_bot + flow_H * 0.68, "Claim c", fontsize=8.4, fontweight="bold",
            color=PAL["amber_dark"], ha="center", va="center", family="DejaVu Sans", zorder=6)
    ax.text(x_tgt + nw_tgt / 2, y_mid_bot + flow_H * 0.46, "c74.asst.s14", fontsize=6.4,
            color=PAL["muted"], ha="center", va="center", family="DejaVu Sans", zorder=6)
    ax.text(x_tgt + nw_tgt / 2, y_mid_bot + flow_H * 0.24, "m = 1.00", fontsize=7.6, fontweight="bold",
            color=PAL["amber"], ha="center", va="center", family="DejaVu Sans", zorder=6)

    # Edge weight labels EXACTLY centered on their Bezier ribbons!
    xm_l = 0.5 * (x_leaf + nw_leaf + x_mid)
    y_B_mid = 0.25 * (y_B_bot + y_B_top + (y_mid_top - hB) + y_mid_top)
    y_A_mid = 0.25 * (y_A_bot + y_A_top + y_mid_bot + (y_mid_bot + hA))
    xm_r = 0.5 * (x_mid + nw_mid + x_tgt)

    pill(ax, renderer, xm_l, y_B_mid, "◂ w = 0.557",
         fc="#FFFFFF", tc=PAL["blue_dark"], ec=PAL["blue"], fs=7.3,
         ha="center", pad_x=0.005, pad_y=0.0028, zorder=7)
    pill(ax, renderer, xm_l, y_A_mid, "◂ w = 0.443",
         fc="#FFFFFF", tc=PAL["green_dark"], ec=PAL["green"], fs=7.3,
         ha="center", pad_x=0.005, pad_y=0.0028, zorder=7)
    pill(ax, renderer, xm_r, y_mid_bot + flow_H * 0.50, "◂ w = 1.000",
         fc="#FFFFFF", tc=PAL["purple_dark"], ec=PAL["purple"], fs=7.4,
         ha="center", pad_x=0.005, pad_y=0.0028, zorder=7)

    # --- TWO CRISP FAILURE-MODE CALLOUT BOXES (clean open space!) ---
    # 1. Greedy k=1 failure box (shifted cleanly right of '× pruned', pointing up to green ribbon!)
    gk_x, gk_y, gk_w, gk_h = Sx + 0.168, 0.118, 0.148, 0.068
    rbox(ax, gk_x, gk_y, gk_w, gk_h, fc=PAL["red_bg"], ec=PAL["red"], lw=1.0, r=0.007, zorder=6)
    ax.text(gk_x + 0.007, gk_y + gk_h - 0.017, "× Greedy k=1 (F1 = 0.67)",
            fontsize=7.25, fontweight="bold", color=PAL["red_dark"], ha="left", va="center", family="DejaVu Sans", zorder=7)
    ax.text(gk_x + 0.007, gk_y + 0.022, "Keeps only argmax B (0.557);\nprunes Source A (Recall 0.50)",
            fontsize=6.55, color=PAL["ink"], ha="left", va="center", family="DejaVu Sans", zorder=7)
    arr_gk = FancyArrowPatch((gk_x + 0.056, gk_y + gk_h + 0.001), (xm_l + 0.030, y_A_mid - 0.028),
                             connectionstyle="arc3,rad=-0.08",
                             arrowstyle="-|>,head_length=4.5,head_width=2.8",
                             color=PAL["red"], lw=1.3, ls="--", zorder=7)
    ax.add_patch(arr_gk)

    # 2. Single-Call / Flat failure box
    fl_x, fl_y, fl_w, fl_h = Sx + 0.324, 0.118, 0.152, 0.068
    rbox(ax, fl_x, fl_y, fl_w, fl_h, fc=PAL["red_bg"], ec=PAL["red"], lw=1.0, r=0.007, zorder=6)
    ax.text(fl_x + 0.007, fl_y + fl_h - 0.017, "× Single-Call / Flat (F1 = 0.57)",
            fontsize=7.2, fontweight="bold", color=PAL["red_dark"], ha="left", va="center", family="DejaVu Sans", zorder=7)
    ax.text(fl_x + 0.007, fl_y + 0.022, "Stops at Note M (collapse);\nflat Top-5 drags in 3 FPs",
            fontsize=6.55, color=PAL["ink"], ha="left", va="center", family="DejaVu Sans", zorder=7)
    arr_fl = FancyArrowPatch((fl_x + 0.056, fl_y + fl_h + 0.001), (xm_r, y_mid_bot + 0.002),
                             arrowstyle="-|>,head_length=4.5,head_width=2.8",
                             color=PAL["red"], lw=1.3, ls="--", zorder=7)
    ax.add_patch(arr_fl)

    # --- BOTTOM REAL SCORE COMPARISON STRIP (fits cleanly inside bar!) ---
    bar_x, bar_y, bar_w, bar_h = Sx + 0.012, Sy + 0.012, Sw - 0.024, 0.074
    rbox(ax, bar_x, bar_y, bar_w, bar_h, fc="#FFFFFF", ec="#CBD5E1", lw=0.9, r=0.008, zorder=3)
    ax.text(bar_x + 0.010, bar_y + bar_h - 0.017,
            "Real Saved Leaf F1 on sp2::drb2_qwen27::100::t05 (Qwen2.5-7B-Instruct):",
            fontsize=7.15, fontweight="bold", color=PAL["muted"], ha="left", va="center", family="DejaVu Sans", zorder=5)

    score_items = [
        ("✓ MemoryFlow: 1.00 (Hop 1.00)", PAL["green"], "#FFFFFF", PAL["green_dark"]),
        ("Greedy k=1: 0.67", PAL["slate_bg"], PAL["ink"], "#CBD5E1"),
        ("Flat: 0.57", PAL["slate_bg"], PAL["ink"], "#CBD5E1"),
        ("FlashTrace: 0.57", PAL["slate_bg"], PAL["ink"], "#CBD5E1"),
        ("ContextCite: 0.29", PAL["slate_bg"], PAL["ink"], "#CBD5E1"),
        ("Prompt: 0.00", PAL["red_bg"], PAL["red_dark"], PAL["red"]),
    ]
    sx_cur = bar_x + 0.010
    sy_row = bar_y + 0.023
    for idx, (stxt, sfc, stc, sec) in enumerate(score_items):
        bx, by, bw, bh = pill(ax, renderer, sx_cur, sy_row, stxt, fc=sfc, tc=stc, ec=sec,
                              fs=(6.85 if idx == 0 else 6.45),
                              fw=("bold" if idx in (0, 5) else "normal"),
                              pad_x=0.0046, pad_y=0.0036, zorder=6)
        sx_cur = bx + bw + 0.0048

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.04, dpi=300)
    fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)
    print("Saved:", OUT_PDF)
    print("Saved:", OUT_PNG)


if __name__ == "__main__":
    main()
