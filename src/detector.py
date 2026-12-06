"""Multi-cue part presence/absence detection for CAD-to-Real inspection."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import List, Optional

import cv2
import numpy as np

from src.loader import PartSpec

logger = logging.getLogger(__name__)

# Photometric normalisation. The score thresholds below were tuned on TestCase1/BG_00, whose
# median foreground intensity is ~90. Every real image is rescaled so its foreground median
# matches this reference, which makes the fixed thresholds independent of exposure.
REFERENCE_MEDIAN = 90.0
DENOISE_KSIZE = 5  # median filter applied before texture cues (suppresses sensor noise / JPEG blocks)

SMALL_PART_THRESHOLD = 0.55
LARGE_PART_THRESHOLD = 0.45
LOW_CONFIDENCE_MARGIN = 0.06  # |score - threshold| below this is reported as low confidence


@dataclass
class PartDetectionResult:
    """Detection outcome and diagnostic metrics for a single CAD part."""

    stencil_value: int
    name: str
    node_id: int
    status: str  # "PRESENT", "ABSENT", or "OCCLUDED_IN_CAD"
    confidence: float
    area_pixels: int
    bbox: Optional[tuple[int, int, int, int]]
    interior_range: Optional[float] = None
    interior_grad_mean: Optional[float] = None
    boundary_coverage: Optional[float] = None
    low_confidence: bool = False

    def to_dict(self) -> dict:
        """Return JSON-serializable summary dictionary."""
        return asdict(self)


def _foreground_roi(parts: List[PartSpec], shape: tuple[int, int]) -> Optional[np.ndarray]:
    """Union of all CAD-visible part masks: the pixels where the assembly should be."""
    roi = np.zeros(shape, dtype=np.uint8)
    for part in parts:
        if part.visible_in_cad and part.mask is not None and part.mask.shape == shape:
            roi |= part.mask.astype(np.uint8)
    return roi if roi.any() else None


def _compute_image_features(
    bgr: np.ndarray, roi: Optional[np.ndarray] = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normalised grayscale intensity, Sobel gradient magnitude, and binary edge map.

    The image is median-filtered (so noise and compression artefacts do not read as texture)
    and its gain is rescaled so the foreground median equals REFERENCE_MEDIAN (so a darker or
    brighter photo produces the same scores).
    """
    gray_u8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_u8 = cv2.medianBlur(gray_u8, DENOISE_KSIZE)
    gray = gray_u8.astype(np.float32)
    sample = gray[roi > 0] if roi is not None else gray
    gain = REFERENCE_MEDIAN / max(1.0, float(np.median(sample)))
    gray *= gain
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.hypot(gx, gy)
    edge_bin = (grad_mag > 18.0).astype(np.uint8)
    return gray, grad_mag, edge_bin


def detect_parts(
    parts: List[PartSpec],
    real_bgr: np.ndarray,
    large_part_area: int = 100_000,
) -> List[PartDetectionResult]:
    """Classify each part in the JSON part list as PRESENT, ABSENT, or OCCLUDED_IN_CAD."""
    roi = _foreground_roi(parts, real_bgr.shape[:2])
    real_gray, real_grad, real_edges = _compute_image_features(real_bgr, roi)

    # Precompute two dilated edge maps: tight (11x11) for fasteners, wider (25x25) for large housings
    edges_tight = cv2.dilate(real_edges, np.ones((11, 11), dtype=np.uint8))
    edges_wide = cv2.dilate(real_edges, np.ones((25, 25), dtype=np.uint8))
    bnd_kernel = np.ones((5, 5), dtype=np.uint8)

    results: List[PartDetectionResult] = []

    for part in parts:
        if not part.visible_in_cad or part.mask is None or part.bbox is None:
            results.append(
                PartDetectionResult(
                    stencil_value=part.stencil_value,
                    name=part.name,
                    node_id=part.node_id,
                    status="OCCLUDED_IN_CAD",
                    confidence=0.0,
                    area_pixels=part.clean_pixels,
                    bbox=None,
                )
            )
            continue

        cm = part.mask
        _, _, bw, bh = part.bbox
        min_dim = min(bw, bh)

        bnd = cv2.dilate(cm, bnd_kernel) - cv2.erode(cm, bnd_kernel)
        bnd_pixels = int(bnd.sum())

        if part.clean_pixels >= large_part_area:
            # Large structural plates/housings have flat painted interiors; verify boundary edges
            bnd_cov = float(edges_wide[bnd > 0].mean()) if bnd_pixels > 0 else 0.0
            is_present = bnd_cov >= LARGE_PART_THRESHOLD
            results.append(
                PartDetectionResult(
                    stencil_value=part.stencil_value,
                    name=part.name,
                    node_id=part.node_id,
                    status="PRESENT" if is_present else "ABSENT",
                    confidence=round(bnd_cov, 4),
                    area_pixels=part.clean_pixels,
                    bbox=part.bbox,
                    boundary_coverage=round(bnd_cov, 4),
                    low_confidence=abs(bnd_cov - LARGE_PART_THRESHOLD) < LOW_CONFIDENCE_MARGIN,
                )
            )
            continue

        bnd_cov = float(edges_tight[bnd > 0].mean()) if bnd_pixels > 0 else 0.0

        # Erode proportionally to sample the pure part interior without rim leakage
        er_rad = max(2, min(15, int(0.12 * min_dim)))
        k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er_rad + 1, 2 * er_rad + 1))
        inner = cv2.erode(cm, k_er)
        if int(inner.sum()) < 50:
            inner = cm

        inner_bool = inner > 0
        vals = real_gray[inner_bool]
        mags = real_grad[inner_bool]

        p5, p95 = np.percentile(vals, [5, 95])
        in_range = float(p95 - p5)
        in_grad = float(mags.mean())

        s_range = min(1.0, max(0.0, (in_range - 20.0) / 45.0))
        s_grad = min(1.0, in_grad / 20.0)
        s_bnd = min(1.0, bnd_cov / 0.80)
        gate = min(1.0, bnd_cov / 0.45) * min(1.0, in_range / 42.0)
        score = (0.40 * s_range + 0.30 * s_grad + 0.30 * s_bnd) * gate

        is_present = score >= SMALL_PART_THRESHOLD

        results.append(
            PartDetectionResult(
                stencil_value=part.stencil_value,
                name=part.name,
                node_id=part.node_id,
                status="PRESENT" if is_present else "ABSENT",
                confidence=round(score, 4),
                area_pixels=part.clean_pixels,
                bbox=part.bbox,
                interior_range=round(in_range, 2),
                interior_grad_mean=round(in_grad, 2),
                boundary_coverage=round(bnd_cov, 4),
                low_confidence=abs(score - SMALL_PART_THRESHOLD) < LOW_CONFIDENCE_MARGIN,
            )
        )

    present_n = sum(r.status == "PRESENT" for r in results)
    absent_n = sum(r.status == "ABSENT" for r in results)
    unsure = [r.stencil_value for r in results if r.low_confidence]
    logger.info("Detection complete: %d PRESENT, %d ABSENT.", present_n, absent_n)
    if unsure:
        logger.warning("Low-confidence decisions (score within %.2f of threshold): %s", LOW_CONFIDENCE_MARGIN, unsure)
    return results
