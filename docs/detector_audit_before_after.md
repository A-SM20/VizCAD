# Detector Debugging & Before/After Audit (`robust_detector.patch`)

## 1. Debug Root-Cause Analysis

### Symptom / Failure Reproduction
While the baseline `src/detector.py` achieved exact decisions on all 5 original test images, photometric stress testing across 5 realistic perturbations (`0.7x` darker, `1.3x` brighter, `7px` Gaussian blur, JPEG quality `40`, and Gaussian noise $\sigma=8$) produced **15 decision flips across 25 perturbed runs**:
- **Under-exposure (`0.7x` darker)**: Present parts `[16] M8_nuts_3` and `[27] hex nut ... 1.003` dropped below `0.55` and flipped `PRESENT` $\rightarrow$ `ABSENT`.
- **Over-exposure (`1.3x` brighter), JPEG compression (`Q=40`), or sensor noise ($\sigma=8$)**: Absent parts `[25]` (`TestCase1/BG_00_TestImage3.png`), `[31]` (`TestCase2/BG_00.png`), and `[10]` (`TestCase1/BG_00_TestImage2.png`) inflated above `0.55` and flipped `ABSENT` $\rightarrow$ `PRESENT`.

### Root Cause
In `src/detector.py` (`_compute_image_features`), raw grayscale intensities were fed directly into fixed thresholds (`(in_range - 20) / 45`, `in_grad / 20`, and Sobel edge threshold `18.0`) without exposure normalization or high-frequency noise suppression.
- Alignment (`src/align.py`) was verified as **not** the source of instability because `_gradient_map` normalizes by peak gradient magnitude (`TestCase2` ECC correlation remained `0.78–0.80` across dark, bright, and noisy inputs).

### Fix Applied (`VizCAD_review/robust_detector.patch`)
1. **Exposure Normalization (`REFERENCE_MEDIAN = 90.0`)**: Computes `_foreground_roi` (union of all CAD-visible part masks) and scales grayscale intensity so the assembly median matches `90.0`.
2. **Median Denoising (`DENOISE_KSIZE = 5`)**: Applies a `5x5` median filter prior to intensity range, Sobel gradient, and binary edge computation, suppressing JPEG blocking and Gaussian sensor noise.
3. **Named Thresholds & Low-Confidence Flagging**: Extracts `SMALL_PART_THRESHOLD = 0.55`, `LARGE_PART_THRESHOLD = 0.45`, and `LOW_CONFIDENCE_MARGIN = 0.06`, adding `low_confidence` to JSON reports, logging warnings, and rendering ` ?` in `src/visualize.py` sidebars.
4. **Regression Coverage (`TestRobustness`)**: Adds 4 automated robustness tests covering photometric perturbations across `TestCase1/BG_00`, `TestCase1/BG_00_TestImage3`, `TestCase2/BG_00`, and synthetic washer erasure (`cv2.inpaint`).

---

## 2. Quantitative Before vs. After Audit

### A. Overall Summary

| Metric | Before Patch | After Patch | Delta |
|---|---:|---:|---|
| Clean test image accuracy (`5` images) | 5 / 5 expected | 5 / 5 expected | Unchanged |
| Photometric perturbation flips (`5 images x 5 perturbations`) | **15 flips** | **0 flips** | **-15 (100% eliminated)** |
| `TestCase2` full-pipeline (`align + detect`) under `0.7x`, `1.3x`, `noise` | 1 / 3 exact (`1.3x` & `noise` missed `[31]`) | **3 / 3 exact** (`{30, 31}`) | **+2 fixed** |
| Single-part `cv2.inpaint` erasure detection (`TestCase1/BG_00`) | 11 / 13 caught | **12 / 13 caught** | **+1 (`[16] M8_nuts_3` caught)** |
| Automated test suite (`tests/test_pipeline.py`) | 12 / 12 | **16 / 16** | **+4 robustness tests** |

---

### B. Photometric Perturbation Flip Audit (Before vs. After)

| Image | Perturbation | Part (`SV`) | Before Score (Status) | After Status |
|---|---|---|---|---|
| `TestCase1/BG_00` | `darker_x0.7` | `16` (`M8_nuts_3`) | `0.8038 -> 0.5476` (`ABSENT`) | **No flip (`PRESENT`)** |
| `TestCase1/BG_00` | `darker_x0.7` | `27` (`hex_nut_1.003`) | `0.6167 -> 0.2829` (`ABSENT`) | **No flip (`PRESENT`)** |
| `TestCase1/BG_00_TestImage` | `darker_x0.7` | `27` (`hex_nut_1.003`) | `0.6221 -> 0.2855` (`ABSENT`) | **No flip (`PRESENT`)** |
| `TestCase1/BG_00_TestImage2` | `darker_x0.7` | `16` (`M8_nuts_3`) | `0.8019 -> 0.5453` (`ABSENT`) | **No flip (`PRESENT`)** |
| `TestCase1/BG_00_TestImage2` | `darker_x0.7` | `27` (`hex_nut_1.003`) | `0.6214 -> 0.2853` (`ABSENT`) | **No flip (`PRESENT`)** |
| `TestCase1/BG_00_TestImage2` | `brighter_x1.3` | `10` (`large_washer_1`) | `0.5091 -> 0.7421` (`PRESENT`) | **No flip (`ABSENT`)** |
| `TestCase1/BG_00_TestImage2` | `jpeg_q40` | `10` (`large_washer_1`) | `0.5091 -> 0.5701` (`PRESENT`) | **No flip (`ABSENT`)** |
| `TestCase1/BG_00_TestImage2` | `noise_sigma8` | `10` (`large_washer_1`) | `0.5091 -> 0.7070` (`PRESENT`) | **No flip (`ABSENT`)** |
| `TestCase1/BG_00_TestImage3` | `darker_x0.7` | `16` (`M8_nuts_3`) | `0.8039 -> 0.5492` (`ABSENT`) | **No flip (`PRESENT`)** |
| `TestCase1/BG_00_TestImage3` | `darker_x0.7` | `27` (`hex_nut_1.003`) | `0.6544 -> 0.3231` (`ABSENT`) | **No flip (`PRESENT`)** |
| `TestCase1/BG_00_TestImage3` | `brighter_x1.3` | `25` (`hex_nut_1.017`) | `0.4865 -> 0.7939` (`PRESENT`) | **No flip (`ABSENT`)** |
| `TestCase1/BG_00_TestImage3` | `jpeg_q40` | `25` (`hex_nut_1.017`) | `0.4865 -> 0.5899` (`PRESENT`) | **No flip (`ABSENT`)** |
| `TestCase1/BG_00_TestImage3` | `noise_sigma8` | `25` (`hex_nut_1.017`) | `0.4865 -> 0.8222` (`PRESENT`) | **No flip (`ABSENT`)** |
| `TestCase2/BG_00` | `brighter_x1.3` | `31` (`Bolts_M8_1`) | `0.4095 -> 0.7373` (`PRESENT`) | **No flip (`ABSENT`)** |
| `TestCase2/BG_00` | `noise_sigma8` | `31` (`Bolts_M8_1`) | `0.4095 -> 0.8809` (`PRESENT`) | **No flip (`ABSENT`)** |

---

### C. Key Clean-Image Score Margins (Before vs. After)

| Image & Part | Expected | Before Score | After Score | Margin Improvement |
|---|---|---:|---:|---|
| `TestImage3` `[25] hex_nut_1.017` | `ABSENT` | `0.4865` | **`0.4273`** | `-0.0592` further below `0.55` (clears low-conf margin) |
| `TestImage2` `[10] large_washer_1` | `ABSENT` (at CAD slot) | `0.5091` | **`0.4620`** | `-0.0471` further below `0.55` |
| `TestCase2` `[30] Bolts_M8_2` | `ABSENT` | `0.1995` | **`0.0895`** | `-0.1100` cleaner separation |
| `TestCase2` `[31] Bolts_M8_1` | `ABSENT` | `0.4095` | **`0.2586`** | `-0.1509` cleaner separation |
| `BG_00` `[27] hex_nut_1.003` | `PRESENT` | `0.6167` | `0.5988` (`?`) | Correctly flagged `low_confidence: true` (`|score - 0.55| < 0.06`) |

---

### D. Remaining Known Limits
1. **Crude/scribbled edits & side-edge slivers**: In `TestCase1/BG_00`, synthetically inpainting `[27] hex_nut_1.003` (a narrow side-profile edge sliver next to the patterned tablecloth) still scores `0.9335` because Telea inpainting fills the region with high-contrast tablecloth texture. Full template/learned appearance matching (covered in `docs/problem2_architecture.md`) is required to reject non-part textures.
2. **Displaced parts policy (`TestCase1/BG_00_TestImage2.png`)**: Problem 1 evaluates part presence **at the expected CAD slot** after global alignment; when `large_washer_1` (`10`) and `hex_nut_1.021` (`24`) are shifted together, `10` is flagged `ABSENT` (`0.4620`) because part of its CAD ring becomes bare metal, while Problem 2 handles shifted parts explicitly as `MISLOCATED`.
