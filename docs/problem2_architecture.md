# Problem Statement 2: High-Level Architecture for Part Location & Dimension Verification

## 1. Objective

Extend Problem Statement 1 (part presence/absence) into a geometric metrology pipeline that verifies whether every detected physical part in the real image is:
1. **At the correct location and orientation** relative to the CAD assembly (e.g., catching a shifted fastener like `TestCase1/BG_00_TestImage2.png`).
2. **Manufactured/installed with the correct dimensions** within engineering tolerances compared to the CAD model.

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    A["Inputs: 3D CAD Model / Render + Stencil Mask + Part JSON"] --> B["Camera Calibration & Intrinsics (K, dist)"]
    R["Input: Real Assembly Image (RGB or RGB-D)"] --> B
    B --> C["Stage 1: 6-DoF CAD-to-Real Pose Estimation (PnP / Silhouette + Edge ECC)"]
    C --> D["Stage 2: Projected CAD Masks & Nominal Geometry (Expected Centroids, BBoxes, Dimensions in mm)"]
    R --> E["Stage 3: CAD-Prompted Instance Segmentation & Local Search (SAM / Edge-Refined GrabCut)"]
    D --> E
    E --> F["Observed Real Part Masks & Contours"]
    D --> G["Stage 4A: Location & Pose Verification (Centroid Offset, IoU, Angle Delta)"]
    F --> G
    D --> H["Stage 4B: Dimension Verification (Primitive Fitting + Pixel-to-mm Backprojection)"]
    F --> H
    G --> I["Stage 5: Tolerance Rule Engine (PASS / ABSENT / MISLOCATED / OUT_OF_SPEC)"]
    H --> I
    I --> J["Visual Diff Overlay + Metrology Audit Report (JSON / UI)"]
```

---

## 3. Component Breakdown

### Stage 1: Camera Calibration & Metric Scale Recovery
Pixel coordinates alone cannot verify real-world dimensions unless scale is known:
- **Camera Intrinsics ($K$) & Distortion**: Obtain focal lengths $(f_x, f_y)$, principal point $(c_x, c_y)$, and radial/tangential distortion coefficients $(k_1, k_2, p_1, p_2)$ via offline checkerboard/ChArUco calibration, and undistort the real image before measurement.
- **Scale Recovery (Pixel $\leftrightarrow$ Millimeter)**:
  - *Option A (Preferred — Known CAD Dimensions + 6-DoF Pose)*: Recover the rigid camera-to-CAD transform $(R, t)$ via PnP (2D–3D correspondences on the main housing corners/edges) or RGB-D depth alignment. Since the CAD housing's physical dimensions in mm are known, $(R, t)$ and $K$ yield exact pixel-to-mm scale at every surface plane.
  - *Option B (2D Planar Approximation)*: For parts mounted on a planar face (such as bolts and washers on the front box plate), compute the planar homography $H$ mapping the CAD front plane (in mm) directly to the real image plane.

### Stage 2: 6-DoF Registration & Expected CAD Projection
Instead of assuming the camera is pre-aligned with a static render:
- **Coarse Alignment**: Use keypoint/contour matching (or a vision-based 6-DoF pose estimator such as FoundationPose / MegaPose) between the CAD model and real image to get an initial $(R_0, t_0)$.
- **Fine Alignment**: Refine $(R, t)$ by minimizing silhouette + Sobel edge reprojection error (or gradient-domain ECC when viewpoints are near-canonical, as in `src/align.py`).
- **Expected Part Priors**: Render the aligned CAD model and stencil mask to produce, for each visible part $i$:
  - Expected binary mask $M_i^{\text{CAD}}$, centroid $\mathbf{c}_i^{\text{CAD}}$, principal orientation $\theta_i^{\text{CAD}}$, and nominal 3D/2D dimensions $D_i^{\text{CAD}}$ (width, height, diameter in mm).

### Stage 3: CAD-Prompted Instance Segmentation & Part Localization
In Problem 1, presence is evaluated strictly inside $M_i^{\text{CAD}}$. To check if a part shifted (e.g., `BG_00_TestImage2.png`), we must find **where the physical part actually is**:
- **Search ROI**: Expand $M_i^{\text{CAD}}$ by a maximum search radius $r_{\text{search}}$ (e.g., $2\times$ part diameter) to form a local search window.
- **Part Localization & Segmentation**:
  1. **Prompted Foundation Segmentation**: Feed the search box / center prompts into a segmentation model (e.g., SAM / FastSAM fine-tuned on industrial fasteners) to extract candidate physical part masks inside the ROI.
  2. **Geometric / Template Verification**: Confirm part identity via normalized gradient cross-correlation (NGCC) or multi-scale edge chamfer matching against the CAD part template $F_i^{\text{CAD}}$, yielding the **observed real mask** $M_i^{\text{Real}}$ and observed centroid $\mathbf{c}_i^{\text{Real}}$.
  - If no candidate passes the presence/appearance score anywhere in the search ROI, classify as `ABSENT`.

### Stage 4: Metrology Engine (Location & Dimension Verification)

#### 4A. Location & Orientation Verification
Compare $M_i^{\text{Real}}$ against $M_i^{\text{CAD}}$:
1. **Metric Position Error**: Back-project $\mathbf{c}_i^{\text{Real}}$ and $\mathbf{c}_i^{\text{CAD}}$ onto the part's CAD surface plane (via $(R, t)$ and $K$) to compute metric displacement:
   $$\Delta \mathbf{p}_i = \|\mathbf{P}_i^{\text{Real}} - \mathbf{P}_i^{\text{CAD}}\|_2 \quad (\text{in mm})$$
   Also track directional offsets $(\Delta x, \Delta y)$ in the local plane frame.
2. **Mask Overlap (IoU)**:
   $$\text{IoU}_i = \frac{|M_i^{\text{Real}} \cap M_i^{\text{CAD}}|}{|M_i^{\text{Real}} \cup M_i^{\text{CAD}}|}$$
3. **Orientation Error ($\Delta \theta_i$)**: Fit a minimum-area oriented bounding box (`cv2.minAreaRect`) or PCA major axis to both masks (or hex vertices for hex bolts) and measure $|\theta_i^{\text{Real}} - \theta_i^{\text{CAD}}|$ modulo part symmetry (e.g., $60^\circ$ for hex nuts, rotation-invariant for circular washers).

#### 4B. Dimension Verification
Measure physical size from the rectified (perspective-corrected) contour of $M_i^{\text{Real}}$:
1. **Perspective Rectification**: Warp each part's observed contour onto its local CAD tangent plane using the plane homography $H_{\text{plane}}$ derived from $(R, t)$ and $K$, eliminating foreshortening bias.
2. **Primitive Fitting by Part Class**:
   - **Washers / Cylindrical Holes**: Fit outer & inner circles/ellipses (`cv2.fitEllipse` / RANSAC circle) $\rightarrow$ measure outer diameter $D_{\text{outer}}$, inner diameter $D_{\text{inner}}$, and circularity.
   - **Plates / Brackets**: Fit minimum-area rectangle / polygon $\rightarrow$ measure width $W$, height $H$, and area $A$ in $\text{mm}^2$.
   - **Hex Nuts / Bolts**: Fit circumscribed/inscribed hexagon (across-flats distance $S$, across-corners $e$).
3. **Dimension Error**:
   $$\epsilon_{\text{dim}} = |D_i^{\text{Real}} - D_i^{\text{CAD}}| \quad (\text{and relative error } \frac{\epsilon_{\text{dim}}}{D_i^{\text{CAD}}})$$

### Stage 5: Tolerance Rule Engine & Inspection Output
Evaluate each part against CAD engineering tolerances $(\tau_{\text{pos}}, \tau_{\text{IoU}}, \tau_{\text{angle}}, \tau_{\text{dim}})$ configured per part type:
- **`ABSENT`**: Part not found within search ROI.
- **`MISLOCATED`**: Part found, but $\Delta \mathbf{p}_i > \tau_{\text{pos}}$ or $\text{IoU}_i < \tau_{\text{IoU}}$ (or $\Delta\theta_i > \tau_{\text{angle}}$ for non-symmetric parts).
- **`OUT_OF_SPEC_DIM`**: Part found at correct location, but $|\text{dim}_{\text{Real}} - \text{dim}_{\text{CAD}}| > \tau_{\text{dim}}$.
- **`PASS`**: Present, correctly located, and dimensionally within tolerance.

#### Example Walkthrough on `TestCase1/BG_00_TestImage2.png`
In `BG_00_TestImage2.png`, the top-right bolt (`hex nut ... 1.021`) and washer (`large_washer_1`) are physically present on the plate but shifted down-left relative to CAD:
- **Stage 3** locates the shifted washer/bolt cluster inside the search ROI around `[10]` / `[24]`.
- **Stage 4A** measures a non-zero centroid offset $\Delta \mathbf{p}$ and reduced IoU against $M^{\text{CAD}}$, exceeding $\tau_{\text{pos}}$ while **Stage 4B** confirms the washer/bolt diameter matches CAD within $\tau_{\text{dim}}$.
- **Stage 5** outputs **`MISLOCATED`** (with a vector arrow from the expected CAD center to the actual center) instead of a simple `PASS` or `ABSENT`.

---

## 4. Production Considerations & Failure Mitigation
- **Perspective & Foreshortening**: Always rectify contours onto the CAD surface plane via $K$ and $(R, t)$ before measuring dimensions; raw pixel area fails when parts lie on slanted faces.
- **Occlusion & Lighting**: Combine RGB appearance with structured light / stereo depth when available so dark shadows are not confused with part edges during segmentation.
- **Sub-pixel Edge Localization**: Use Steger / Canny sub-pixel edge refinement on rectified ROIs to achieve $< 0.2\text{ px}$ repeatability for tight-tolerance metrology.
