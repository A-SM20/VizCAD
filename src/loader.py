"""Data loading and CAD mask cleaning utilities."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PartSpec:
    """Represents a single CAD assembly part from the part map JSON."""

    node_id: int
    name: str
    stencil_value: int
    raw_pixels: int
    clean_pixels: int
    visible_in_cad: bool
    mask: Optional[np.ndarray] = None  # uint8 binary (0/1) mask at full resolution
    bbox: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)


@dataclass
class LoadedCase:
    """Container for a loaded CAD-to-Real inspection test case."""

    cad_bgr: np.ndarray
    real_bgr: np.ndarray
    stencil_map: np.ndarray
    parts: List[PartSpec]

    @property
    def visible_parts(self) -> List[PartSpec]:
        """Parts genuinely visible in the CAD mask after removing AA speckles."""
        return [p for p in self.parts if p.visible_in_cad]

    @property
    def occluded_parts(self) -> List[PartSpec]:
        """Parts listed in JSON that are occluded or absent from the CAD viewpoint."""
        return [p for p in self.parts if not p.visible_in_cad]


def _extract_stencil_channel(mask_img: np.ndarray) -> np.ndarray:
    """Extract the integer stencil ID plane from a 2D or 3-channel BGR mask image.

    CAD renderers frequently store stencil IDs in the Red channel (index 2 in BGR)
    with B=0, G=0. Reading with IMREAD_GRAYSCALE would scale values by 0.299 and
    corrupt stencil IDs, so we select the Red channel (or the active non-zero plane).
    """
    if mask_img.ndim == 2:
        return mask_img
    if mask_img.shape[2] >= 3:
        b_max = int(mask_img[:, :, 0].max())
        g_max = int(mask_img[:, :, 1].max())
        r_max = int(mask_img[:, :, 2].max())
        if b_max == 0 and g_max == 0 and r_max > 0:
            return mask_img[:, :, 2]
        if np.array_equal(mask_img[:, :, 0], mask_img[:, :, 2]):
            return mask_img[:, :, 2]
        # Fallback: pick channel with highest max stencil value
        best_ch = int(np.argmax([b_max, g_max, r_max]))
        return mask_img[:, :, best_ch]
    return mask_img[:, :, 0]


def _load_part_entries(json_path: Path) -> list[dict]:
    """Load part metadata entries regardless of the top-level JSON key."""
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for val in data.values():
            if isinstance(val, list):
                return val
    raise ValueError(f"Unsupported part-map JSON structure in {json_path}")


def load_case(
    cad_path: Path | str,
    real_path: Path | str,
    mask_path: Path | str,
    json_path: Path | str,
    min_part_area: int = 200,
) -> LoadedCase:
    """Load CAD image, real image, CAD stencil mask, and part JSON metadata.

    Connected components of each stencil ID that vanish under a 3x3 morphological
    erosion are anti-aliased boundary blending artifacts and are filtered out.
    """
    cad_path = Path(cad_path)
    real_path = Path(real_path)
    mask_path = Path(mask_path)
    json_path = Path(json_path)

    cad_bgr = cv2.imread(str(cad_path), cv2.IMREAD_COLOR)
    if cad_bgr is None:
        raise FileNotFoundError(f"Failed to read CAD image: {cad_path}")

    real_bgr = cv2.imread(str(real_path), cv2.IMREAD_COLOR)
    if real_bgr is None:
        raise FileNotFoundError(f"Failed to read real image: {real_path}")

    mask_raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if mask_raw is None:
        raise FileNotFoundError(f"Failed to read mask image: {mask_path}")

    stencil_map = _extract_stencil_channel(mask_raw)

    if cad_bgr.shape[:2] != stencil_map.shape[:2]:
        raise ValueError(
            f"CAD image shape {cad_bgr.shape[:2]} does not match mask shape {stencil_map.shape[:2]}"
        )
    if real_bgr.shape[:2] != cad_bgr.shape[:2]:
        logger.warning(
            "Real image shape %s differs from CAD shape %s; resizing real image to match.",
            real_bgr.shape[:2],
            cad_bgr.shape[:2],
        )
        real_bgr = cv2.resize(
            real_bgr,
            (cad_bgr.shape[1], cad_bgr.shape[0]),
            interpolation=cv2.INTER_AREA,
        )

    entries = _load_part_entries(json_path)
    erode_kernel = np.ones((3, 3), dtype=np.uint8)
    parts: List[PartSpec] = []

    for entry in entries:
        sv = int(entry["StencilValue"])
        name = str(entry["Name"])
        node_id = int(entry.get("NodeId", 0))

        raw_mask = (stencil_map == sv).astype(np.uint8)
        raw_pixels = int(raw_mask.sum())

        if raw_pixels == 0:
            parts.append(PartSpec(node_id, name, sv, 0, 0, False))
            continue

        eroded = cv2.erode(raw_mask, erode_kernel)
        if int(eroded.sum()) == 0:
            # Pure 1-px anti-aliasing edge artifact
            parts.append(PartSpec(node_id, name, sv, raw_pixels, 0, False))
            continue

        _, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask)
        keep_ids = set(np.unique(labels[eroded > 0]).tolist()) - {0}
        clean_area = sum(int(stats[cid, cv2.CC_STAT_AREA]) for cid in keep_ids)

        if clean_area < min_part_area:
            parts.append(PartSpec(node_id, name, sv, raw_pixels, clean_area, False))
            continue

        clean_mask = np.isin(labels, list(keep_ids)).astype(np.uint8)
        ys, xs = np.where(clean_mask > 0)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bbox = (x0, y0, x1 - x0 + 1, y1 - y0 + 1)

        parts.append(
            PartSpec(
                node_id=node_id,
                name=name,
                stencil_value=sv,
                raw_pixels=raw_pixels,
                clean_pixels=clean_area,
                visible_in_cad=True,
                mask=clean_mask,
                bbox=bbox,
            )
        )

    logger.info(
        "Loaded %d parts (%d visible in CAD, %d occluded/AA-filtered).",
        len(parts),
        sum(p.visible_in_cad for p in parts),
        sum(not p.visible_in_cad for p in parts),
    )
    return LoadedCase(cad_bgr=cad_bgr, real_bgr=real_bgr, stencil_map=stencil_map, parts=parts)
