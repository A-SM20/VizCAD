# CAD-to-Real Part Inspection

Solution for the VizExperts assignment covering:
- **Problem Statement 1**: Detecting which CAD parts are **present** vs. **absent** in a real assembly image and rendering visual highlights for both.
- **Problem Statement 2**: High-level architecture for verifying **location (position/orientation)** and **dimensions** against CAD tolerances (`docs/problem2_architecture.md`).

## Project Structure

- `main.py` — CLI entrypoint (`--all` or single-image mode).
- `src/loader.py` — Loads key-agnostic part JSON, CAD/Real images, Red-channel stencil masks, and removes 1-pixel anti-aliasing boundary speckles.
- `src/align.py` — Gradient-domain ECC affine CAD-to-Real registration with sanity gates.
- `src/detector.py` — Exposure-normalized, median-denoised multi-cue presence/absence scorer combining eroded interior intensity range, gradient energy, and boundary edge coverage, plus low-confidence flagging (`?`).
- `src/visualize.py` — Generates 2×2 CAD/Real Present (green) & Absent (red) comparison boards + inspection sidebar and JSON reports.
- `docs/problem2_architecture.md` — High-level architecture and metrology specification for Problem Statement 2.
- `docs/detector_audit_before_after.md` — Root-cause debug report and quantitative before/after robustness audit.
- `tests/test_pipeline.py` — Automated unit, CLI, E2E, and photometric robustness verification across `TestCase1` and `TestCase2`.

> **Note on Displaced Parts (`TestCase1/BG_00_TestImage2.png`)**: Problem Statement 1 checks part presence **at the expected CAD slot** after global alignment (so a shifted washer leaving bare metal inside its CAD slot is flagged `ABSENT` at that slot). Detecting shifted parts as `MISLOCATED` with metric displacement is handled by the Problem Statement 2 architecture in `docs/problem2_architecture.md`.

## Setup & Usage

```bash
pip install -r requirements.txt
```

Run on all downloaded datasets (`data/TestCase1` and `data/TestCase2`):
```bash
python main.py --all
```

Run on a single custom case:
```bash
python main.py --cad path/to/FG_00.png --real path/to/BG_00.png --mask path/to/Mask_00_00.bmp --json path/to/0000.json --label MyCase
```

Run automated tests:
```bash
python -m unittest discover -s tests -v
```
