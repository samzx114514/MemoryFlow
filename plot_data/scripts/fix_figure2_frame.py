#!/usr/bin/env python3
"""Surgically fix the two hard notation/subscript bugs in Figure 2 (frame.pdf).

Fixes:
  1. Bottom-left 'Selected Heads + Weights' box:
       h_3 h_2 h_3 h_4 h_3  -->  h_1 h_2 h_3 h_4 h_5
  2. Bottom-right 'Early Termination' box:
       L_1 ... L_k -> L_k^+ -> L_{k+1} ... L_L
       --> L_1 ... L_{l*-1} -> L_{l*} -> L_{l*+1} ... L_L
     aligned with Section 3.4 notation (l* = deepest selected layer),
     with crisp 'Stop at l*' badge, 'Skipped' label over dimmed layers,
     and updated bottom caption 'Stop at l* (Deepest Selected Layer, Q/K Extraction)'.

Preserves 100% of original vector artwork in frame.pdf (leaves frame.pdf untouched).
"""

import io
import os
import pymupdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

SRC_PDF = r"F:\AntigravityProject\MemoryFlow_repo\paper\acl_arr_draft\fig\frame.pdf"
OUT_PDF = r"F:\AntigravityProject\MemoryFlow_repo\paper\acl_arr_draft\fig\frame_fixed.pdf"
OUT_PNG = r"F:\AntigravityProject\MemoryFlow_repo\paper\acl_arr_draft\fig\frame_fixed_preview.png"


def render_text_pdf_bytes(text, fontsize=18, color="#080B0E", width_pt=60, height_pt=26,
                          fontweight="bold", family="DejaVu Sans", math_fontset="stixsans"):
    """Render crisp transparent vector PDF snippet (supports mixed text + $math$)."""
    plt.rcParams["mathtext.fontset"] = math_fontset
    fig = plt.figure(figsize=(width_pt / 72.0, height_pt / 72.0), dpi=300)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.patch.set_alpha(0.0)
    ax.set_xlim(0, width_pt)
    ax.set_ylim(0, height_pt)
    ax.axis("off")
    ax.text(width_pt * 0.5, height_pt * 0.50, text, fontsize=fontsize, color=color,
            ha="center", va="center", fontweight=fontweight, family=family)
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", transparent=True)
    plt.close(fig)
    return buf.getvalue()


def render_badge_pdf_bytes(text, fc, ec, tc, fontsize=10.5, width_pt=82, height_pt=20,
                           math_fontset="stixsans"):
    """Render crisp rounded vector pill badge in true pt coordinates (true circular corners)."""
    plt.rcParams["mathtext.fontset"] = math_fontset
    fig = plt.figure(figsize=(width_pt / 72.0, height_pt / 72.0), dpi=300)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.patch.set_alpha(0.0)
    ax.set_xlim(0, width_pt)
    ax.set_ylim(0, height_pt)
    ax.axis("off")
    pad = 1.2
    box = FancyBboxPatch(
        (pad, pad), width_pt - 2 * pad, height_pt - 2 * pad,
        boxstyle="round,pad=0,rounding_size=6.0",
        facecolor=fc, edgecolor=ec, linewidth=1.15,
    )
    ax.add_patch(box)
    ax.text(width_pt * 0.5, height_pt * 0.50, text, fontsize=fontsize, color=tc,
            ha="center", va="center", fontweight="bold", family="DejaVu Sans")
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", transparent=True)
    plt.close(fig)
    return buf.getvalue()


def overlay_pdf(page, pdf_bytes, rect):
    src = pymupdf.open("pdf", pdf_bytes)
    page.show_pdf_page(rect, src, 0, overlay=True)
    src.close()


def main():
    doc = pymupdf.open(SRC_PDF)
    page = doc[0]

    # -------------------------------------------------------------------------
    # STEP 1: Redact ONLY the buggy text spans (fill=False preserves vector bg!)
    # -------------------------------------------------------------------------
    pill_boxes = [
        (129.7, 465.0, 161.2, 493.5),  # h1 (was h3)
        (163.5, 465.0, 195.0, 493.5),  # h2
        (197.2, 465.0, 228.8, 493.5),  # h3
        (230.2, 465.0, 261.8, 493.5),  # h4
        (263.2, 465.0, 294.7, 493.5),  # h5 (was h3)
    ]
    for (x0, y0, x1, y1) in pill_boxes:
        page.add_redact_annot(pymupdf.Rect(x0 + 4, y0 + 2, x1 - 4, y1 - 2), fill=False)

    layer_boxes = [
        (806.2, 560.9, 870.0, 609.7),   # Box 1: L_1
        (921.7, 560.9, 985.5, 609.7),   # Box 2: L_{l*-1}
        (1012.5, 560.9, 1076.3, 609.7), # Box 3: L_{l*}
        (1105.5, 560.9, 1169.3, 609.7), # Box 4: L_{l*+1}
        (1219.5, 560.9, 1283.2, 609.7), # Box 5: L_L
    ]
    for (x0, y0, x1, y1) in layer_boxes:
        page.add_redact_annot(pymupdf.Rect(x0 + 6, y0 + 2, x1 - 6, y0 + 26.5), fill=False)

    # Bottom caption under brace
    page.add_redact_annot(pymupdf.Rect(875.0, 624.0, 1215.0, 650.0), fill=False)

    page.apply_redactions(
        images=pymupdf.PDF_REDACT_IMAGE_NONE,
        graphics=pymupdf.PDF_REDACT_LINE_ART_NONE,
    )

    # -------------------------------------------------------------------------
    # STEP 2: Overlay crisp vector labels
    # -------------------------------------------------------------------------
    # 2a. Selected Heads: h_1 .. h_5
    for idx, (x0, y0, x1, y1) in enumerate(pill_boxes, start=1):
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1) + 0.5
        w, h = 28.0, 24.0
        pdf_b = render_text_pdf_bytes(rf"$\boldsymbol{{h}}_{{{idx}}}$", fontsize=17.0,
                                      color="#080B0E", width_pt=w, height_pt=h)
        overlay_pdf(page, pdf_b, pymupdf.Rect(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))

    # 2b. Early Termination Layer Labels (Section 3.4: l_\star)
    layer_specs = [
        (layer_boxes[0], r"$\boldsymbol{L}_{1}$", "#070809", 18.0),
        (layer_boxes[1], r"$\boldsymbol{L}_{\ell_{\!\star}\!-1}$", "#070809", 16.5),
        (layer_boxes[2], r"$\boldsymbol{L}_{\ell_{\!\star}}$", "#14499E", 18.5),
        (layer_boxes[3], r"$\boldsymbol{L}_{\ell_{\!\star}\!+1}$", "#9E9E9E", 16.5),
        (layer_boxes[4], r"$\boldsymbol{L}_{L}$", "#9E9E9E", 18.0),
    ]
    for (x0, y0, x1, y1), tex, col, fsz in layer_specs:
        cx = 0.5 * (x0 + x1)
        cy = y0 + 14.4
        w, h = 58.0, 24.0
        pdf_b = render_text_pdf_bytes(tex, fontsize=fsz, color=col, width_pt=w, height_pt=h)
        overlay_pdf(page, pdf_b, pymupdf.Rect(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))

    # 2c. Crisp "Stop at l*" callout pill right above Box 3
    bx3_cx = 0.5 * (1012.5 + 1076.3)
    stop_pill = render_badge_pdf_bytes(
        r"Stop at $\ell_{\!\star}$",
        fc="#E6F0FC", ec="#2D6DC7", tc="#14499E",
        fontsize=10.2, width_pt=78, height_pt=20,
    )
    overlay_pdf(page, stop_pill, pymupdf.Rect(bx3_cx - 39, 536.0, bx3_cx + 39, 556.0))

    # 2d. Subtle dimmed "Skipped" badge above Boxes 4-5
    sk_cx = 0.5 * (1105.5 + 1283.2)
    skip_pill = render_badge_pdf_bytes(
        r"Skipped ($\ell_{\!\star}\!+\!1 \dots L$)",
        fc="#F3F4F6", ec="#CBD5E1", tc="#8C939E",
        fontsize=9.6, width_pt=132, height_pt=20,
    )
    overlay_pdf(page, skip_pill, pymupdf.Rect(sk_cx - 66, 536.0, sk_cx + 66, 556.0))

    # 2e. Clean bottom caption (regular bold sans + math $\ell_\star$, ZERO missing glyphs!)
    cap_cx = 0.5 * (806.2 + 1283.2)
    cap_w, cap_h = 460.0, 26.0
    cap_b = render_text_pdf_bytes(
        r"Stop at $\ell_{\!\star}$: Deepest Selected Layer (Q/K Extraction)",
        fontsize=15.0, color="#080B0E", width_pt=cap_w, height_pt=cap_h,
        fontweight="bold", family="DejaVu Sans", math_fontset="stixsans",
    )
    overlay_pdf(page, cap_b, pymupdf.Rect(cap_cx - cap_w / 2, 624.5, cap_cx + cap_w / 2, 650.5))

    os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
    doc.save(OUT_PDF, garbage=4, deflate=True)
    doc.close()

    # Re-open saved PDF to render verification previews (ensures embedded fonts/XObjects round-trip cleanly)
    vdoc = pymupdf.open(OUT_PDF)
    vpage = vdoc[0]
    vpage.get_pixmap(dpi=250).save(OUT_PNG)
    scratch = r"C:\Users\25779\.gemini\antigravity\brain\7ebe4a42-6e77-47c6-9cf1-2076b32a13a3\scratch"
    os.makedirs(scratch, exist_ok=True)
    vpage.get_pixmap(clip=pymupdf.Rect(90, 430, 455, 505), dpi=300).save(os.path.join(scratch, "fixed_heads_v2.png"))
    vpage.get_pixmap(clip=pymupdf.Rect(780, 515, 1300, 660), dpi=300).save(os.path.join(scratch, "fixed_early_v2.png"))
    vdoc.close()
    print("Saved:", OUT_PDF)
    print("Saved:", OUT_PNG)


if __name__ == "__main__":
    main()
