"""Build a single <1 MB submission PDF combining all output screenshots, code summary, and Problem 2 architecture."""

from __future__ import annotations

import io
from pathlib import Path

from PIL import Image
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "outputs"
PDF_PATH = OUT_DIR / "VizExperts_Submission.pdf"


def _compressed_rl_image(img_path: Path, max_w_pt: float, max_h_pt: float, jpeg_width: int = 1280, quality: int = 78) -> RLImage:
    """Resize and JPEG-compress an output PNG in memory so the combined PDF stays well under 1 MB."""
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w > jpeg_width:
            new_h = int(h * (jpeg_width / w))
            rgb = rgb.resize((jpeg_width, new_h), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        buf.seek(0)

    aspect = rgb.size[1] / rgb.size[0]
    draw_w = max_w_pt
    draw_h = draw_w * aspect
    if draw_h > max_h_pt:
        draw_h = max_h_pt
        draw_w = draw_h / aspect
    return RLImage(buf, width=draw_w, height=draw_h)


def _draw_p2_diagram(width_pt: float = 490, height_pt: float = 235) -> Drawing:
    """Create a crisp vector architecture diagram for Problem Statement 2."""
    d = Drawing(width_pt, height_pt)

    def box(x: float, y: float, w: float, h: float, title: str, sub: str, fill: colors.Color, stroke: colors.Color):
        d.add(Rect(x, y, w, h, rx=5, ry=5, fillColor=fill, strokeColor=stroke, strokeWidth=1.2))
        d.add(String(x + w / 2, y + h - 13, title, textAnchor="middle", fontName="Helvetica-Bold", fontSize=7.5, fillColor=colors.HexColor("#111827")))
        if sub:
            d.add(String(x + w / 2, y + 6, sub, textAnchor="middle", fontName="Helvetica", fontSize=6.3, fillColor=colors.HexColor("#374151")))

    def arrow(x1: float, y1: float, x2: float, y2: float):
        d.add(Line(x1, y1, x2, y2, strokeColor=colors.HexColor("#4B5563"), strokeWidth=1.1))
        # Simple arrowhead at (x2, y2)
        if abs(x2 - x1) >= abs(y2 - y1):
            dx = 4 if x2 > x1 else -4
            d.add(Polygon([x2, y2, x2 - dx, y2 + 2.5, x2 - dx, y2 - 2.5], fillColor=colors.HexColor("#4B5563"), strokeWidth=0))
        else:
            dy = 4 if y2 > y1 else -4
            d.add(Polygon([x2, y2, x2 - 2.5, y2 - dy, x2 + 2.5, y2 - dy], fillColor=colors.HexColor("#4B5563"), strokeWidth=0))

    c_in = colors.HexColor("#EFF6FF")
    s_in = colors.HexColor("#2563EB")
    c_proc = colors.HexColor("#F0FDF4")
    s_proc = colors.HexColor("#16A34A")
    c_met = colors.HexColor("#FEFCE8")
    s_met = colors.HexColor("#CA8A04")
    c_out = colors.HexColor("#FDF2F8")
    s_out = colors.HexColor("#DB2777")

    # Row 1 (Inputs & Calibration)
    box(10, 195, 145, 32, "3D CAD + Mask + Part JSON", "Nominal geometry & tolerances", c_in, s_in)
    box(175, 195, 140, 32, "Camera Calibration (K, dist)", "PnP / Depth -> px-to-mm scale", c_proc, s_proc)
    box(335, 195, 145, 32, "Real Assembly Image", "RGB / RGB-D factory capture", c_in, s_in)

    # Row 2 (Registration & Segmentation)
    box(40, 138, 185, 32, "Stage 1-2: 6-DoF Pose & CAD Projection", "PnP + Edge/Silhouette ECC alignment", c_proc, s_proc)
    box(265, 138, 185, 32, "Stage 3: CAD-Prompted Localization", "SAM / Template search in expanded ROI", c_proc, s_proc)

    # Row 3 (Metrology Engines)
    box(40, 78, 185, 34, "Stage 4A: Location & Pose Check", "Metric offset (dx,dy,dz mm), IoU, dTheta", c_met, s_met)
    box(265, 78, 185, 34, "Stage 4B: Dimension Metrology", "Plane-rectified Circle / OBB / Hex fit (mm)", c_met, s_met)

    # Row 4 (Decision & Output)
    box(105, 14, 280, 36, "Stage 5: Tolerance Rule Engine & Visual Diff Report", "PASS | ABSENT | MISLOCATED | OUT_OF_SPEC_DIM  (JSON + Overlay)", c_out, s_out)

    # Arrows
    arrow(155, 211, 175, 211)
    arrow(335, 211, 315, 211)
    arrow(132, 195, 132, 170)
    arrow(245, 195, 165, 170)
    arrow(407, 195, 365, 170)
    arrow(225, 154, 265, 154)
    arrow(132, 138, 132, 112)
    arrow(200, 138, 310, 112)
    arrow(357, 138, 357, 112)
    arrow(310, 138, 180, 112)
    arrow(132, 78, 200, 50)
    arrow(357, 78, 290, 50)

    return d


def build_pdf() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm,
        title="VizExperts CAD-to-Real Inspection Submission",
    )

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=15, leading=18, textColor=colors.HexColor("#111827"), spaceAfter=4)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11.5, leading=14, textColor=colors.HexColor("#1F2937"), spaceBefore=6, spaceAfter=4)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=8.8, leading=12, textColor=colors.HexColor("#374151"), spaceAfter=4)
    caption = ParagraphStyle("Caption", parent=styles["Normal"], fontSize=8.2, leading=10.5, textColor=colors.HexColor("#4B5563"), spaceBefore=2, spaceAfter=6)
    code_style = ParagraphStyle("Code", parent=styles["Code"], fontSize=7.4, leading=9.5, textColor=colors.HexColor("#111827"), backColor=colors.HexColor("#F3F4F6"))

    avail_w = A4[0] - 28 * mm

    story = []

    # ---------------- PAGE 1 ----------------
    story.append(Paragraph("VizExperts Assignment — CAD-to-Real Part Inspection", h1))
    story.append(
        Paragraph(
            "<b>Problem Statement 1 (Working Code):</b> Identifies whether each part in the CAD stencil mask and JSON map is "
            "<b>PRESENT</b> (highlighted in green on both Real &amp; CAD images) or <b>ABSENT</b> (highlighted in red) in the real photo. "
            "Pipeline: (1) Red-channel stencil extraction + 3x3 erosion filtering of 1-px anti-aliasing artifacts; "
            "(2) gradient-domain ECC affine alignment; (3) multi-cue scoring via eroded interior intensity spread, Sobel gradient magnitude, "
            "and boundary edge coverage.",
            body,
        )
    )

    summary_rows = [
        ["Dataset / Real Image", "Visible CAD Parts", "Present", "Absent", "Key Finding"],
        ["TestCase1 / BG_00.png", "14 (of 32 JSON)", "14", "0", "All visible parts detected"],
        ["TestCase1 / BG_00_TestImage.png", "14 (of 32 JSON)", "12", "2", "Top-right washer [10] & nut [24] absent"],
        ["TestCase1 / BG_00_TestImage3.png", "14 (of 32 JSON)", "13", "1", "Top-left nut [25] absent; washer [7] present"],
        ["TestCase1 / BG_00_TestImage2.png", "14 (of 32 JSON)", "13", "1*", "Top-right washer [10] shifted off CAD slot"],
        ["TestCase2 / BG_00.png", "8 (of 32 JSON)", "6", "2", "Top bolts [30], [31] absent; ECC aligned"],
    ]
    tbl = Table(summary_rows, colWidths=[48 * mm, 28 * mm, 16 * mm, 16 * mm, 74 * mm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F2937")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.6),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F9FAFB")]),
                ("ALIGN", (1, 0), (3, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 5 * mm))

    story.append(_compressed_rl_image(OUT_DIR / "TestCase1_BG_00_result.png", avail_w, 92 * mm))
    story.append(Paragraph("<b>Fig 1. TestCase1 / BG_00.png:</b> Baseline assembly — all 14 visible CAD parts detected as PRESENT (green).", caption))

    story.append(_compressed_rl_image(OUT_DIR / "TestCase1_BG_00_TestImage_result.png", avail_w, 92 * mm))
    story.append(Paragraph("<b>Fig 2. TestCase1 / BG_00_TestImage.png:</b> Top-right washer [10] &amp; hex nut [24] detected as ABSENT (red).", caption))

    # ---------------- PAGE 2 ----------------
    story.append(PageBreak())
    story.append(Paragraph("Problem Statement 1 — Additional Test Cases (TestCase1 &amp; TestCase2)", h2))

    story.append(_compressed_rl_image(OUT_DIR / "TestCase1_BG_00_TestImage3_result.png", avail_w, 80 * mm))
    story.append(Paragraph("<b>Fig 3. TestCase1 / BG_00_TestImage3.png:</b> Top-left hex nut [25] detected as ABSENT while washer [7] underneath remains PRESENT.", caption))

    story.append(_compressed_rl_image(OUT_DIR / "TestCase1_BG_00_TestImage2_result.png", avail_w, 80 * mm))
    story.append(Paragraph("<b>Fig 4. TestCase1 / BG_00_TestImage2.png:</b> Shifted top-right washer [10] leaves its upper-right CAD region empty (addressed as MISLOCATED in Problem 2).", caption))

    story.append(_compressed_rl_image(OUT_DIR / "TestCase2_BG_00_result.png", avail_w, 80 * mm))
    story.append(Paragraph("<b>Fig 5. TestCase2 / BG_00.png:</b> Gradient ECC aligns CAD to Real (cc 0.61 -&gt; 0.80); missing top bolts [30], [31] highlighted in RED.", caption))

    # ---------------- PAGE 3 ----------------
    story.append(PageBreak())
    story.append(Paragraph("Problem Statement 2 — High-Level Architecture (Location &amp; Dimension Verification)", h1))
    story.append(
        Paragraph(
            "To verify whether detected parts are at the <b>correct location/orientation</b> and have the <b>correct physical dimensions</b> "
            "compared to the CAD model, the pipeline extends into a five-stage geometric metrology architecture:",
            body,
        )
    )
    story.append(_draw_p2_diagram(width_pt=avail_w, height_pt=235))
    story.append(Spacer(1, 3 * mm))

    stages = [
        (
            "1. Camera Calibration &amp; Metric Scale Recovery:",
            "Undistort real imagery using camera intrinsics (K, distortion). Recover pixel-to-millimeter scale via 6-DoF PnP against known CAD housing dimensions (or planar homography H on mounted faces / RGB-D depth).",
        ),
        (
            "2. 6-DoF CAD-to-Real Pose Estimation &amp; Projection:",
            "Estimate rigid transform (R, t) via keypoint/contour matching and refine with edge/silhouette ECC. Render expected CAD masks M_CAD, nominal centroids c_CAD, orientations theta_CAD, and nominal dimensions D_CAD (in mm).",
        ),
        (
            "3. CAD-Prompted Instance Segmentation &amp; Local Search:",
            "Expand each CAD bounding box by search radius r_search and run prompted segmentation (e.g., SAM / FastSAM) + normalized gradient template matching to find the actual observed mask M_Real even when a part is shifted (like BG_00_TestImage2.png).",
        ),
        (
            "4A. Location &amp; Orientation Verification:",
            "Back-project observed and CAD centroids onto the CAD surface plane to measure metric displacement delta_p (mm), mask IoU, and orientation delta_theta via minAreaRect/PCA (modulo part symmetry such as 60 deg for hex nuts).",
        ),
        (
            "4B. Dimension Verification:",
            "Warp M_Real onto the local CAD tangent plane via plane homography to remove perspective foreshortening. Fit geometric primitives (circle/ellipse for washers, OBB/polygon for plates, across-flats for hex nuts) and compare against CAD +/- tolerance.",
        ),
        (
            "5. Tolerance Rule Engine &amp; Audit Output:",
            "Classify each part as PASS, ABSENT, MISLOCATED (e.g., TestImage2 shifted bolt/washer: delta_p &gt; tol_pos while size passes), or OUT_OF_SPEC_DIM, outputting vector displacement overlays and JSON metrology logs.",
        ),
    ]
    for title_t, desc_t in stages:
        story.append(Paragraph(f"<b>{title_t}</b> {desc_t}", body))

    # ---------------- PAGE 4 ----------------
    story.append(PageBreak())
    story.append(Paragraph("Problem Statement 1 — Code Architecture &amp; Verification Summary", h1))
    story.append(
        Paragraph(
            "<b>Repository Layout:</b> <code>main.py</code> (CLI) | <code>src/loader.py</code> (JSON + Red-channel mask + AA filtering) | "
            "<code>src/align.py</code> (gradient ECC alignment) | <code>src/detector.py</code> (exposure-normalized, denoised scorer) | "
            "<code>src/visualize.py</code> (2x2 green/red comparison board + JSON) | <code>tests/test_pipeline.py</code> (16 unit, CLI, E2E &amp; robustness tests).",
            body,
        )
    )
    story.append(Paragraph("<b>Key Implementation Highlights:</b>", h2))
    story.append(
        Paragraph(
            "- <b>Red-Channel Stencil &amp; Anti-Aliasing Cleanup:</b> <code>Mask_00_00.bmp</code> stores integer stencil IDs in the Red channel; "
            "1-px blended boundary artifacts vanish under 3x3 morphological erosion, isolating the 14 (TestCase1) and 8 (TestCase2) genuinely visible CAD parts.<br/>"
            "- <b>Exposure Normalization &amp; Denoising:</b> Normalizes foreground median intensity to 90.0 and applies a 5x5 median filter before texture/edge extraction, "
            "eliminating all 15 photometric decision flips across darker/brighter/blur/JPEG-Q40/noise tests and flagging borderline scores with <code>?</code>.<br/>"
            "- <b>Automated Verification:</b> <code>python -m unittest discover -s tests -v</code> passed <b>16/16 tests</b> covering loader error paths, "
            "affine sanity bounds, single-image CLI execution, photometric robustness, and all 5 real test images.",
            body,
        )
    )
    story.append(Paragraph("<b>Core Detection Logic (src/detector.py):</b>", h2))
    snippet = (
        "s_range = min(1.0, max(0.0, (in_range - 20.0) / 45.0))<br/>"
        "s_grad  = min(1.0, in_grad / 20.0)<br/>"
        "s_bnd   = min(1.0, bnd_cov / 0.80)<br/>"
        "gate    = min(1.0, bnd_cov / 0.45) * min(1.0, in_range / 42.0)<br/>"
        "score   = (0.40 * s_range + 0.30 * s_grad + 0.30 * s_bnd) * gate<br/>"
        "is_present = score &gt;= 0.55"
    )
    story.append(Paragraph(snippet, code_style))
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("<b>CLI Usage:</b>", h2))
    cli_snip = (
        "pip install -r requirements.txt<br/>"
        "python main.py --all<br/>"
        "python main.py --cad FG_00.png --real BG_00.png --mask Mask_00_00.bmp --json 0000.json<br/>"
        "python -m unittest discover -s tests -v"
    )
    story.append(Paragraph(cli_snip, code_style))

    doc.build(story)
    return PDF_PATH


if __name__ == "__main__":
    out = build_pdf()
    size_kb = out.stat().st_size / 1024.0
    print(f"Generated {out} ({out.stat().st_size} bytes / {size_kb:.1f} KB)")
