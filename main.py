"""CLI entrypoint for CAD-to-Real Part Presence Inspection (Problem Statement 1)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.align import align_cad_to_real
from src.detector import detect_parts
from src.loader import load_case
from src.visualize import render_inspection_board

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("main")


def run_single(
    cad_path: Path,
    real_path: Path,
    mask_path: Path,
    json_path: Path,
    out_dir: Path,
    case_label: str,
    disable_align: bool = False,
) -> Path:
    """Run full load -> align -> detect -> visualize pipeline for one real image."""
    case = load_case(cad_path, real_path, mask_path, json_path)

    if disable_align:
        aligned_cad = case.cad_bgr
        aligned_parts = case.parts
        alignment_applied = False
    else:
        align_res = align_cad_to_real(case)
        aligned_cad = align_res.aligned_cad_bgr
        aligned_parts = align_res.aligned_parts
        alignment_applied = align_res.applied

    results = detect_parts(aligned_parts, case.real_bgr)

    safe_name = case_label.replace("/", "_").replace("\\", "_").replace(" ", "_")
    out_img = out_dir / f"{safe_name}_result.png"
    out_json = out_dir / f"{safe_name}_report.json"

    render_inspection_board(
        cad_bgr=aligned_cad,
        real_bgr=case.real_bgr,
        parts=aligned_parts,
        results=results,
        case_label=case_label,
        output_image_path=out_img,
        output_json_path=out_json,
        alignment_applied=alignment_applied,
    )
    logger.info("Saved visualization: %s", out_img)
    return out_img


def run_all_datasets(data_root: Path, out_dir: Path) -> None:
    """Run inspection on all downloaded TestCase1 and TestCase2 images."""
    tc1_dir = data_root / "TestCase1"
    if tc1_dir.exists():
        for real_name in [
            "BG_00.png",
            "BG_00_TestImage.png",
            "BG_00_TestImage2.png",
            "BG_00_TestImage3.png",
        ]:
            real_path = tc1_dir / real_name
            if real_path.exists():
                run_single(
                    cad_path=tc1_dir / "FG_00.png",
                    real_path=real_path,
                    mask_path=tc1_dir / "Mask_00_00.bmp",
                    json_path=tc1_dir / "0000.json",
                    out_dir=out_dir,
                    case_label=f"TestCase1/{real_path.stem}",
                )

    tc2_dir = data_root / "TestCase2"
    if tc2_dir.exists():
        real_path = tc2_dir / "BG_00.png"
        if real_path.exists():
            run_single(
                cad_path=tc2_dir / "FG_00.png",
                real_path=real_path,
                mask_path=tc2_dir / "Mask_00_00.bmp",
                json_path=tc2_dir / "0000.json",
                out_dir=out_dir,
                case_label="TestCase2/BG_00",
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Identify CAD parts present or absent in a real assembly image."
    )
    parser.add_argument("--all", action="store_true", help="Run on all datasets under --data-dir")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Root data directory")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Output directory")
    parser.add_argument("--cad", type=Path, help="Path to CAD image (<>_CAD.png / FG_00.png)")
    parser.add_argument("--real", type=Path, help="Path to Real image (<>_Real.jpeg / BG_00.png)")
    parser.add_argument("--mask", type=Path, help="Path to Mask image (<>_Mask.png / Mask_00_00.bmp)")
    parser.add_argument("--json", type=Path, help="Path to part map JSON (<>_PartNamesToPixelMap.json)")
    parser.add_argument("--label", type=str, default="Inspection", help="Case title for output")
    parser.add_argument("--no-align", action="store_true", help="Disable ECC CAD-to-Real alignment")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.all:
        run_all_datasets(args.data_dir, args.out_dir)
        return

    if not all([args.cad, args.real, args.mask, args.json]):
        raise SystemExit(
            "Provide --all or specify all four of --cad, --real, --mask, and --json."
        )

    run_single(
        cad_path=args.cad,
        real_path=args.real,
        mask_path=args.mask,
        json_path=args.json,
        out_dir=args.out_dir,
        case_label=args.label,
        disable_align=args.no_align,
    )


if __name__ == "__main__":
    main()
