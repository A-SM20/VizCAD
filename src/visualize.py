"""Visualization and JSON report generation for part presence inspection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

from src.detector import PartDetectionResult
from src.loader import PartSpec

GREEN = (40, 210, 80)
RED = (45, 50, 240)
DARK_BG = (24, 26, 32)
PANEL_BG = (34, 37, 46)
TEXT_WHITE = (242, 244, 248)
TEXT_MUTED = (170, 176, 190)


def _shorten_name(name: str, max_len: int = 24) -> str:
    """Shorten verbose CAD part names (e.g. hex nut BRep names) for clean labels."""
    if len(name) <= max_len:
        return name
    if "hex nut" in name.lower() and "_" in name:
        suffix = name.split("_")[-1]
        return f"hex_nut_{suffix}"
    return name[: max_len - 3] + "..."


def _draw_parts_overlay(
    base_bgr: np.ndarray,
    parts_by_sv: Dict[int, PartSpec],
    results: List[PartDetectionResult],
    target_status: str,
    color: Tuple[int, int, int],
    panel_w: int = 900,
    panel_h: int = 675,
) -> np.ndarray:
    """Resize image to panel dimensions and highlight parts matching target_status."""
    orig_h, orig_w = base_bgr.shape[:2]
    canvas = cv2.resize(base_bgr, (panel_w, panel_h), interpolation=cv2.INTER_AREA)
    sx = panel_w / orig_w
    sy = panel_h / orig_h

    overlay = canvas.copy()
    selected = [r for r in results if r.status == target_status]

    # Sort largest first so small fasteners draw on top of plates
    selected_sorted = sorted(selected, key=lambda r: r.area_pixels, reverse=True)

    label_positions: List[Tuple[int, int, str]] = []

    for r in selected_sorted:
        part = parts_by_sv.get(r.stencil_value)
        if part is None or part.mask is None:
            continue

        small_mask = cv2.resize(part.mask, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
        is_large = r.area_pixels >= 100_000

        if not is_large:
            overlay[small_mask > 0] = color

        cnts, _ = cv2.findContours(small_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        thickness = 2 if is_large else 2
        cv2.drawContours(canvas, cnts, -1, color, thickness)
        cv2.drawContours(overlay, cnts, -1, color, thickness)

        if not is_large and r.bbox is not None:
            bx, by, bw, bh = r.bbox
            cx = int((bx + bw * 0.5) * sx)
            cy = int(by * sy) - 6
            cy = max(18, min(panel_h - 10, cy))
            label_positions.append((cx, cy, f"[{r.stencil_value}] {_shorten_name(r.name, 16)}"))

    alpha = 0.38
    canvas = cv2.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0)

    # Re-draw crisp contours after blending
    for r in selected_sorted:
        part = parts_by_sv.get(r.stencil_value)
        if part is None or part.mask is None:
            continue
        small_mask = cv2.resize(part.mask, (panel_w, panel_h), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(small_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, cnts, -1, color, 2)

        if target_status == "ABSENT" and r.bbox is not None:
            bx, by, bw, bh = r.bbox
            x0 = max(2, int(bx * sx) - 8)
            y0 = max(2, int(by * sy) - 8)
            x1 = min(panel_w - 3, int((bx + bw) * sx) + 8)
            y1 = min(panel_h - 3, int((by + bh) * sy) + 8)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 3)

    # Draw compact labels avoiding overlaps
    placed_boxes: List[Tuple[int, int, int, int]] = []
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.42
    for cx, cy, text in label_positions:
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, 1)
        lx = max(4, min(panel_w - tw - 8, cx - tw // 2))
        ly = cy
        # Nudge vertically if overlapping an earlier label
        for _ in range(6):
            overlap = any(
                not (lx + tw + 4 < px0 or lx > px1 or ly < py0 or ly - th - 4 > py1)
                for px0, py0, px1, py1 in placed_boxes
            )
            if not overlap:
                break
            ly = ly + th + 10 if ly + th + 18 < panel_h else max(th + 6, ly - th - 10)

        placed_boxes.append((lx - 2, ly - th - 4, lx + tw + 4, ly + 4))
        cv2.rectangle(canvas, (lx - 2, ly - th - 4), (lx + tw + 4, ly + 3), (15, 17, 22), -1)
        cv2.rectangle(canvas, (lx - 2, ly - th - 4), (lx + tw + 4, ly + 3), color, 1)
        cv2.putText(canvas, text, (lx + 1, ly - 1), font, font_scale, TEXT_WHITE, 1, cv2.LINE_AA)

    if target_status == "ABSENT" and len(selected) == 0:
        badge = "0 ABSENT PARTS DETECTED"
        (tw, th), _ = cv2.getTextSize(badge, font, 0.65, 2)
        bx0 = 18
        by0 = panel_h - 52
        cv2.rectangle(canvas, (bx0, by0), (bx0 + tw + 24, by0 + th + 20), (20, 60, 30), -1)
        cv2.rectangle(canvas, (bx0, by0), (bx0 + tw + 24, by0 + th + 20), GREEN, 2)
        cv2.putText(canvas, badge, (bx0 + 12, by0 + th + 10), font, 0.65, TEXT_WHITE, 2, cv2.LINE_AA)

    return canvas


def _add_panel_header(panel: np.ndarray, title: str, accent: Tuple[int, int, int]) -> np.ndarray:
    """Attach a crisp title header bar above an image panel."""
    bar_h = 38
    h, w = panel.shape[:2]
    out = np.full((h + bar_h, w, 3), PANEL_BG, dtype=np.uint8)
    out[bar_h:, :] = panel
    cv2.rectangle(out, (0, 0), (6, bar_h), accent, -1)
    cv2.putText(
        out,
        title,
        (16, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        TEXT_WHITE,
        2,
        cv2.LINE_AA,
    )
    return out


def _build_summary_sidebar(
    results: List[PartDetectionResult],
    title_text: str,
    height: int,
    width: int = 480,
) -> np.ndarray:
    """Create a structured right-hand inspection report panel."""
    sidebar = np.full((height, width, 3), PANEL_BG, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    present = [r for r in results if r.status == "PRESENT"]
    absent = [r for r in results if r.status == "ABSENT"]
    occluded = [r for r in results if r.status == "OCCLUDED_IN_CAD"]

    y = 34
    cv2.putText(sidebar, "INSPECTION REPORT", (20, y), font, 0.72, TEXT_WHITE, 2, cv2.LINE_AA)
    y += 26
    cv2.putText(sidebar, title_text[:46], (20, y), font, 0.46, TEXT_MUTED, 1, cv2.LINE_AA)
    y += 18
    cv2.line(sidebar, (20, y), (width - 20, y), (70, 75, 90), 1)
    y += 28

    # Summary KPIs
    cv2.putText(sidebar, f"PRESENT : {len(present)}", (20, y), font, 0.58, GREEN, 2, cv2.LINE_AA)
    cv2.putText(sidebar, f"ABSENT  : {len(absent)}", (210, y), font, 0.58, RED, 2, cv2.LINE_AA)
    y += 24
    cv2.putText(
        sidebar,
        f"OCCLUDED IN CAD VIEW : {len(occluded)} (of {len(results)} JSON parts)",
        (20, y),
        font,
        0.43,
        TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )
    y += 18
    cv2.line(sidebar, (20, y), (width - 20, y), (70, 75, 90), 1)
    y += 26

    # Absent section first
    cv2.putText(sidebar, "ABSENT PARTS (REAL IMAGE)", (20, y), font, 0.52, RED, 2, cv2.LINE_AA)
    y += 22
    if not absent:
        cv2.putText(sidebar, "None - all visible CAD parts found.", (24, y), font, 0.45, TEXT_WHITE, 1, cv2.LINE_AA)
        y += 22
    else:
        for r in absent:
            line = f"[{r.stencil_value:2d}] {_shorten_name(r.name, 26):<26} score={r.confidence:.2f}{' ?' if getattr(r, 'low_confidence', False) else ''}"
            cv2.putText(sidebar, line, (24, y), font, 0.44, (130, 140, 255), 1, cv2.LINE_AA)
            y += 21

    y += 12
    cv2.line(sidebar, (20, y), (width - 20, y), (70, 75, 90), 1)
    y += 24

    # Present section
    cv2.putText(sidebar, "PRESENT PARTS (REAL & CAD)", (20, y), font, 0.52, GREEN, 2, cv2.LINE_AA)
    y += 22
    for r in present:
        if y > height - 30:
            cv2.putText(sidebar, "... (see JSON report for full list)", (24, y), font, 0.42, TEXT_MUTED, 1, cv2.LINE_AA)
            break
        line = f"[{r.stencil_value:2d}] {_shorten_name(r.name, 26):<26} score={r.confidence:.2f}{' ?' if getattr(r, 'low_confidence', False) else ''}"
        cv2.putText(sidebar, line, (24, y), font, 0.44, TEXT_WHITE, 1, cv2.LINE_AA)
        y += 21

    return sidebar


def render_inspection_board(
    cad_bgr: np.ndarray,
    real_bgr: np.ndarray,
    parts: List[PartSpec],
    results: List[PartDetectionResult],
    case_label: str,
    output_image_path: Path | str,
    output_json_path: Path | str | None = None,
    alignment_applied: bool = False,
) -> Path:
    """Render a 2x2 CAD/Real Present/Absent comparison board and optional JSON report."""
    output_image_path = Path(output_image_path)
    output_image_path.parent.mkdir(parents=True, exist_ok=True)

    parts_by_sv = {p.stencil_value: p for p in parts}
    pw, ph = 800, 600

    p_real_present = _add_panel_header(
        _draw_parts_overlay(real_bgr, parts_by_sv, results, "PRESENT", GREEN, pw, ph),
        "1A. REAL IMAGE - PRESENT PARTS (GREEN)",
        GREEN,
    )
    p_cad_present = _add_panel_header(
        _draw_parts_overlay(cad_bgr, parts_by_sv, results, "PRESENT", GREEN, pw, ph),
        "1B. CAD IMAGE - PRESENT PARTS (GREEN)",
        GREEN,
    )
    p_real_absent = _add_panel_header(
        _draw_parts_overlay(real_bgr, parts_by_sv, results, "ABSENT", RED, pw, ph),
        "2A. REAL IMAGE - ABSENT PARTS (RED)",
        RED,
    )
    p_cad_absent = _add_panel_header(
        _draw_parts_overlay(cad_bgr, parts_by_sv, results, "ABSENT", RED, pw, ph),
        "2B. CAD IMAGE - ABSENT PARTS (RED)",
        RED,
    )

    pad = 12
    top_row = np.hstack([p_real_present, np.full((p_real_present.shape[0], pad, 3), DARK_BG, dtype=np.uint8), p_cad_present])
    bot_row = np.hstack([p_real_absent, np.full((p_real_absent.shape[0], pad, 3), DARK_BG, dtype=np.uint8), p_cad_absent])
    grid = np.vstack([top_row, np.full((pad, top_row.shape[1], 3), DARK_BG, dtype=np.uint8), bot_row])

    sidebar = _build_summary_sidebar(results, case_label, height=grid.shape[0], width=480)
    board = np.hstack([grid, np.full((grid.shape[0], pad, 3), DARK_BG, dtype=np.uint8), sidebar])

    # Outer border padding
    bordered = cv2.copyMakeBorder(board, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=DARK_BG)
    cv2.imwrite(str(output_image_path), bordered)

    if output_json_path is not None:
        output_json_path = Path(output_json_path)
        output_json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "case": case_label,
            "alignment_applied": alignment_applied,
            "summary": {
                "total_json_parts": len(results),
                "present": sum(r.status == "PRESENT" for r in results),
                "absent": sum(r.status == "ABSENT" for r in results),
                "occluded_in_cad": sum(r.status == "OCCLUDED_IN_CAD" for r in results),
            },
            "parts": [r.to_dict() for r in results],
        }
        with output_json_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    return output_image_path
