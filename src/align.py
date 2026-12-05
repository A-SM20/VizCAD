"""Coarse-to-fine CAD-to-Real image alignment using gradient-domain ECC."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

import cv2
import numpy as np

from src.loader import LoadedCase, PartSpec

logger = logging.getLogger(__name__)


@dataclass
class AlignmentResult:
    """Result of aligning CAD imagery and part masks to the real camera frame."""

    applied: bool
    cc_identity: float
    cc_aligned: float
    warp_matrix: np.ndarray  # 2x3 affine matrix in full-res pixel coordinates
    aligned_cad_bgr: np.ndarray
    aligned_parts: List[PartSpec]


def _gradient_map(bgr: np.ndarray, blur_ksize: int = 7) -> np.ndarray:
    """Compute a normalized, smoothed Sobel gradient magnitude map."""
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (5, 5), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    mag = cv2.GaussianBlur(mag, (blur_ksize, blur_ksize), 0)
    peak = float(mag.max())
    return mag / (peak + 1e-6)


def _is_valid_affine(warp: np.ndarray, width: int, height: int) -> bool:
    """Reject degenerate or extreme affine warps caused by background clutter."""
    a = warp[:, :2]
    det = float(np.linalg.det(a))
    if det <= 0:
        return False
    scale = float(np.sqrt(det))
    if not (0.85 <= scale <= 1.18):
        return False
    # Check shear / anisotropy via singular values
    svals = np.linalg.svd(a, compute_uv=False)
    if svals[0] / (svals[1] + 1e-6) > 1.15:
        return False
    # Translation sanity (< 12% of image size)
    if abs(float(warp[0, 2])) > 0.12 * width or abs(float(warp[1, 2])) > 0.12 * height:
        return False
    return True


def align_cad_to_real(
    case: LoadedCase,
    downscale: float = 0.25,
    min_cc_gain: float = 0.05,
) -> AlignmentResult:
    """Estimate an affine CAD-to-Real alignment in gradient space when beneficial.

    If CAD and Real images are already closely aligned (as in TestCase1), ECC gain
    over identity is small or driven by background clutter, so identity is kept.
    If there is a genuine global shift/scale offset (as in TestCase2), the affine
    warp is applied to the CAD render and all visible part masks.
    """
    h, w = case.cad_bgr.shape[:2]
    sw, sh = max(64, int(w * downscale)), max(64, int(h * downscale))

    cad_s = cv2.resize(case.cad_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    real_s = cv2.resize(case.real_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

    fg_obj = np.zeros((h, w), dtype=np.uint8)
    for part in case.visible_parts:
        if part.mask is not None:
            fg_obj |= part.mask
    fg_s = cv2.resize(fg_obj, (sw, sh), interpolation=cv2.INTER_NEAREST)

    # Tight ROI around CAD assembly avoids pulling alignment toward background clutter
    roi = cv2.dilate(fg_s, np.ones((15, 15), dtype=np.uint8))

    cad_edge = _gradient_map(cad_s)
    real_edge = _gradient_map(real_s)

    roi_bool = roi > 0
    if int(roi_bool.sum()) < 100:
        identity = np.eye(2, 3, dtype=np.float32)
        return AlignmentResult(False, 0.0, 0.0, identity, case.cad_bgr, case.parts)

    cc_id = float(np.corrcoef(cad_edge[roi_bool], real_edge[roi_bool])[0, 1])

    warp_init = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5)
    try:
        cc_ecc, warp_ecc = cv2.findTransformECC(
            real_edge,
            cad_edge,
            warp_init,
            cv2.MOTION_AFFINE,
            criteria,
            inputMask=roi,
        )
    except cv2.error as exc:
        logger.warning("ECC alignment did not converge (%s); keeping identity.", exc)
        identity = np.eye(2, 3, dtype=np.float32)
        return AlignmentResult(False, cc_id, cc_id, identity, case.cad_bgr, case.parts)

    warp_full = warp_ecc.copy()
    warp_full[0, 2] /= downscale
    warp_full[1, 2] /= downscale

    if (cc_ecc - cc_id) >= min_cc_gain and _is_valid_affine(warp_full, w, h):
        logger.info(
            "Applied CAD-to-Real affine alignment (ECC cc %.4f -> %.4f).",
            cc_id,
            cc_ecc,
        )
        aligned_cad = cv2.warpAffine(case.cad_bgr, warp_full, (w, h), flags=cv2.INTER_LINEAR)
        aligned_parts: List[PartSpec] = []
        for p in case.parts:
            if not p.visible_in_cad or p.mask is None:
                aligned_parts.append(p)
                continue
            wm = cv2.warpAffine(p.mask, warp_full, (w, h), flags=cv2.INTER_NEAREST)
            ys, xs = np.where(wm > 0)
            if len(xs) == 0:
                aligned_parts.append(
                    PartSpec(p.node_id, p.name, p.stencil_value, p.raw_pixels, 0, False)
                )
                continue
            bbox = (
                int(xs.min()),
                int(ys.min()),
                int(xs.max() - xs.min() + 1),
                int(ys.max() - ys.min() + 1),
            )
            aligned_parts.append(
                PartSpec(
                    node_id=p.node_id,
                    name=p.name,
                    stencil_value=p.stencil_value,
                    raw_pixels=p.raw_pixels,
                    clean_pixels=int(wm.sum()),
                    visible_in_cad=True,
                    mask=wm,
                    bbox=bbox,
                )
            )
        return AlignmentResult(True, cc_id, float(cc_ecc), warp_full, aligned_cad, aligned_parts)

    logger.info(
        "Keeping identity alignment (cc_id=%.4f, cc_ecc=%.4f, gain=%.4f).",
        cc_id,
        cc_ecc,
        cc_ecc - cc_id,
    )
    identity = np.eye(2, 3, dtype=np.float32)
    return AlignmentResult(False, cc_id, cc_id, identity, case.cad_bgr, case.parts)
