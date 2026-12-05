"""Automated unit, edge-case, CLI, and end-to-end tests for Problem Statement 1."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.align import _is_valid_affine, align_cad_to_real
from src.detector import detect_parts
from src.loader import LoadedCase, PartSpec, _extract_stencil_channel, load_case

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data"


class TestLoaderUnit(unittest.TestCase):
    """Unit and failure-path tests for src/loader.py."""

    def test_extract_stencil_channel_variants(self):
        plane = np.array([[0, 5], [12, 255]], dtype=np.uint8)
        self.assertTrue(np.array_equal(_extract_stencil_channel(plane), plane))

        bgr_red = np.zeros((2, 2, 3), dtype=np.uint8)
        bgr_red[:, :, 2] = plane
        self.assertTrue(np.array_equal(_extract_stencil_channel(bgr_red), plane))

        bgr_eq = np.stack([plane, plane, plane], axis=-1)
        self.assertTrue(np.array_equal(_extract_stencil_channel(bgr_eq), plane))

    def test_aa_speckle_filtering_and_dynamic_json_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cad = np.zeros((80, 80, 3), dtype=np.uint8)
            real = np.zeros((80, 80, 3), dtype=np.uint8)
            mask = np.zeros((80, 80, 3), dtype=np.uint8)

            # SV=1: genuine 24x24 block (576 px)
            mask[10:34, 10:34, 2] = 1
            # SV=2: 1-px thin AA line artifact (50 px)
            mask[50, 10:60, 2] = 2

            cv2.imwrite(str(tmp_dir / "cad.png"), cad)
            cv2.imwrite(str(tmp_dir / "real.png"), real)
            cv2.imwrite(str(tmp_dir / "mask.bmp"), mask)
            with (tmp_dir / "map.json").open("w", encoding="utf-8") as f:
                json.dump(
                    {
                        "arbitrary_key.bmp": [
                            {"NodeId": 1, "Name": "real_part", "StencilValue": 1},
                            {"NodeId": 2, "Name": "aa_artifact", "StencilValue": 2},
                            {"NodeId": 3, "Name": "occluded", "StencilValue": 3},
                        ]
                    },
                    f,
                )

            loaded = load_case(
                tmp_dir / "cad.png",
                tmp_dir / "real.png",
                tmp_dir / "mask.bmp",
                tmp_dir / "map.json",
            )
            self.assertEqual([p.stencil_value for p in loaded.visible_parts], [1])
            self.assertEqual({p.stencil_value for p in loaded.occluded_parts}, {2, 3})

    def test_error_paths_and_real_resize(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            cad = np.zeros((64, 64, 3), dtype=np.uint8)
            real_big = np.zeros((128, 128, 3), dtype=np.uint8)
            mask_ok = np.zeros((64, 64, 3), dtype=np.uint8)
            mask_bad = np.zeros((32, 32, 3), dtype=np.uint8)

            cv2.imwrite(str(tmp_dir / "cad.png"), cad)
            cv2.imwrite(str(tmp_dir / "real_big.png"), real_big)
            cv2.imwrite(str(tmp_dir / "mask_ok.bmp"), mask_ok)
            cv2.imwrite(str(tmp_dir / "mask_bad.bmp"), mask_bad)
            with (tmp_dir / "good.json").open("w", encoding="utf-8") as f:
                json.dump([{"Name": "p", "StencilValue": 1}], f)
            with (tmp_dir / "bad.json").open("w", encoding="utf-8") as f:
                json.dump({"not_a_list": "invalid"}, f)

            with self.assertRaises(FileNotFoundError):
                load_case(tmp_dir / "missing.png", tmp_dir / "real_big.png", tmp_dir / "mask_ok.bmp", tmp_dir / "good.json")

            with self.assertRaises(ValueError):
                load_case(tmp_dir / "cad.png", tmp_dir / "real_big.png", tmp_dir / "mask_bad.bmp", tmp_dir / "good.json")

            with self.assertRaises(ValueError):
                load_case(tmp_dir / "cad.png", tmp_dir / "real_big.png", tmp_dir / "mask_ok.bmp", tmp_dir / "bad.json")

            loaded = load_case(tmp_dir / "cad.png", tmp_dir / "real_big.png", tmp_dir / "mask_ok.bmp", tmp_dir / "good.json")
            self.assertEqual(loaded.real_bgr.shape, (64, 64, 3))


class TestAlignAndDetectorUnit(unittest.TestCase):
    """Unit tests for alignment sanity checks and detector edge cases."""

    def test_is_valid_affine_bounds(self):
        self.assertTrue(_is_valid_affine(np.eye(2, 3, dtype=np.float32), 1000, 1000))
        self.assertFalse(_is_valid_affine(np.array([[0.5, 0, 0], [0, 0.5, 0]], dtype=np.float32), 1000, 1000))
        self.assertFalse(_is_valid_affine(np.array([[1.4, 0, 0], [0, 1.4, 0]], dtype=np.float32), 1000, 1000))
        self.assertFalse(_is_valid_affine(np.array([[1.0, 0, 300], [0, 1.0, 0]], dtype=np.float32), 1000, 1000))
        self.assertFalse(_is_valid_affine(np.array([[-1.0, 0, 0], [0, 1.0, 0]], dtype=np.float32), 1000, 1000))

    def test_align_empty_roi_returns_identity(self):
        blank = np.zeros((256, 256, 3), dtype=np.uint8)
        case = LoadedCase(
            cad_bgr=blank,
            real_bgr=blank,
            stencil_map=np.zeros((256, 256), dtype=np.uint8),
            parts=[PartSpec(0, "occluded", 1, 0, 0, False)],
        )
        res = align_cad_to_real(case)
        self.assertFalse(res.applied)
        self.assertTrue(np.allclose(res.warp_matrix, np.eye(2, 3, dtype=np.float32)))

    def test_detect_missing_large_part_and_occluded(self):
        mask = np.zeros((500, 500), dtype=np.uint8)
        mask[50:450, 50:450] = 1
        parts = [
            PartSpec(0, "big_housing", 2, 160000, 160000, True, mask=(mask == 1).astype(np.uint8), bbox=(50, 50, 400, 400)),
            PartSpec(0, "hidden_nut", 3, 0, 0, False),
        ]
        blank_real = np.full((500, 500, 3), 120, dtype=np.uint8)
        results = detect_parts(parts, blank_real)
        self.assertEqual(results[0].status, "ABSENT")
        self.assertEqual(results[1].status, "OCCLUDED_IN_CAD")


class TestCADPartInspectionE2E(unittest.TestCase):
    """End-to-end verification across TestCase1, TestCase2, and CLI execution."""

    def _run_case(self, tc_name: str, real_filename: str):
        tc_dir = DATA_ROOT / tc_name
        case = load_case(
            cad_path=tc_dir / "FG_00.png",
            real_path=tc_dir / real_filename,
            mask_path=tc_dir / "Mask_00_00.bmp",
            json_path=tc_dir / "0000.json",
        )
        align_res = align_cad_to_real(case)
        results = detect_parts(align_res.aligned_parts, case.real_bgr)
        by_sv = {r.stencil_value: r for r in results}
        return case, align_res, results, by_sv

    def test_tc1_all_present(self):
        case, _, results, _ = self._run_case("TestCase1", "BG_00.png")
        self.assertEqual(len(results), 32)
        self.assertEqual(len(case.visible_parts), 14)
        absent = [r for r in results if r.status == "ABSENT"]
        self.assertEqual(len(absent), 0, f"Unexpected absent parts: {[r.name for r in absent]}")

    def test_tc1_missing_top_right_bolt_and_washer(self):
        _, _, results, by_sv = self._run_case("TestCase1", "BG_00_TestImage.png")
        absent_svs = {r.stencil_value for r in results if r.status == "ABSENT"}
        self.assertEqual(absent_svs, {10, 24})
        self.assertEqual(by_sv[10].name, "large_washer_1")
        self.assertEqual(by_sv[24].status, "ABSENT")

    def test_tc1_shifted_top_right_washer_flagged_at_cad_slot(self):
        _, _, results, by_sv = self._run_case("TestCase1", "BG_00_TestImage2.png")
        absent_svs = {r.stencil_value for r in results if r.status == "ABSENT"}
        self.assertEqual(absent_svs, {10})
        self.assertEqual(by_sv[24].status, "PRESENT")

    def test_tc1_missing_top_left_nut_washer_present(self):
        _, _, results, by_sv = self._run_case("TestCase1", "BG_00_TestImage3.png")
        absent_svs = {r.stencil_value for r in results if r.status == "ABSENT"}
        self.assertEqual(absent_svs, {25})
        self.assertEqual(by_sv[7].status, "PRESENT")

    def test_tc2_alignment_and_missing_top_bolts(self):
        case, align_res, results, by_sv = self._run_case("TestCase2", "BG_00.png")
        self.assertEqual(len(case.visible_parts), 8)
        self.assertTrue(align_res.applied)
        self.assertGreater(align_res.cc_aligned, align_res.cc_identity + 0.05)
        absent_svs = {r.stencil_value for r in results if r.status == "ABSENT"}
        self.assertEqual(absent_svs, {30, 31})
        self.assertEqual(by_sv[28].status, "PRESENT")
        self.assertEqual(by_sv[29].status, "PRESENT")
        self.assertEqual(by_sv[32].status, "PRESENT")

    def test_cli_single_case_and_error_exit(self):
        bad = subprocess.run(
            [sys.executable, str(REPO_ROOT / "main.py")],
            capture_output=True,
            text=True,
            cwd=str(REPO_ROOT),
        )
        self.assertNotEqual(bad.returncode, 0)

        tc2 = DATA_ROOT / "TestCase2"
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "main.py"),
                    "--cad",
                    str(tc2 / "FG_00.png"),
                    "--real",
                    str(tc2 / "BG_00.png"),
                    "--mask",
                    str(tc2 / "Mask_00_00.bmp"),
                    "--json",
                    str(tc2 / "0000.json"),
                    "--out-dir",
                    str(out_dir),
                    "--label",
                    "CLI_Verify",
                    "--no-align",
                ],
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            out_img = out_dir / "CLI_Verify_result.png"
            out_json = out_dir / "CLI_Verify_report.json"
            self.assertTrue(out_img.exists())
            self.assertTrue(out_json.exists())

            img = cv2.imread(str(out_img))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape[2], 3)
            with out_json.open("r", encoding="utf-8") as f:
                report = json.load(f)
            self.assertFalse(report["alignment_applied"])
            self.assertEqual(report["summary"]["total_json_parts"], 32)


if __name__ == "__main__":
    unittest.main()
