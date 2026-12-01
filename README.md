# SmartCut AI – Intelligent Image Background Removal System

---

## 1. Project Title
**SmartCut AI – Intelligent Image Background Removal System**

---

## 2. Project Introduction
**SmartCut AI** is an interactive, CPU-friendly Visual Computing web application designed for clean, high-resolution foreground extraction and background replacement. Built with Streamlit and ONNX Runtime, it combines automated salient object segmentation (**U2-Net**) for single-subject photos with interactive point-prompt instance segmentation (**MobileSAM**) for multi-person and group photographs.

---

## 3. Project Overview
Traditional background removal tools either require tedious manual lasso tracing or rely purely on single-salient-object models that fail when multiple people appear in a frame. SmartCut AI solves both problems in a unified two-step studio workflow:

1. **Landing & Upload:** Users drag and drop an image (`PNG`, `JPG`, `JPEG`, `WEBP`, up to `15 MB`), which is validated, EXIF-oriented, and normalized.
2. **Segmentation & Studio:** Users choose between **Automatic** mode (U2-Net with optional edge matting, guided filtering, and edge color decontamination) or **Manual** mode (MobileSAM point-click selection with dual-scale ROI refinement, multi-person selection, and **Edit Selection**), then preview and export transparent `PNG` or white-flattened `JPEG` cutouts with custom filenames.

---

## 4. Key Features
- **AI-Based Automatic Background Removal (U2-Net):** One-click salient foreground extraction via `rembg` and ONNX Runtime, with optional fine edge matting (`alpha_matting`).
- **Interactive Manual Subject Selection (MobileSAM):** Click directly on any person in a group photograph to highlight and isolate their silhouette immediately using TinyViT + multi-mask ONNX decoding.
- **Controlled Dual-Scale ROI Refinement:** Refines subject boundaries on high-resolution images within a padded subject-centered region to recover thin limbs while preserving full-image context.
- **Multiple-Person Selection:** Select multiple people sequentially with color-coded semi-transparent overlays and live selection counts.
- **Edit Selection Workflow:** Return from Background Studio to the manual canvas at any time without losing existing masks or precomputed embeddings, allowing additional subjects to be added or selections cleared.
- **Background Studio:**
  - **Transparent** background preview over a checkerboard canvas.
  - **Solid Color** replacement with a custom color picker and quick presets (`White`, `Black`, `Blue`, `Green`, `Gray`).
  - **Custom Background Image** compositing with `Crop to Fit (Cover)` and `Fill Frame (Stretch)` fitting modes.
- **Custom Filename PNG & JPEG Downloads:** Unified `"Save your image"` dialog with filename sanitization, duplicate-extension prevention, lossless transparent `PNG` export, and white-flattened `JPEG` (95% quality) export.
- **Input Validation & Preprocessing:** Checks empty files, `15 MB` size limit, allowed formats (`PNG`, `JPG`, `JPEG`, `WEBP`), image integrity, EXIF orientation correction, and proportional downscaling above `1920 px`.
- **Original RGB Preservation:** Preserves original interior foreground RGB pixel values without blurring or color distortion.

---

## 5. Technologies Used
- **Python 3.11+ / 3.14** — Core programming language.
- **Streamlit** — Interactive multi-view web UI, session state, and modal download dialog.
- **streamlit-image-coordinates** — Interactive canvas click coordinate capture for manual subject selection.
- **rembg & U2-Net** — Pretrained salient object detection (`u2net.onnx`) for automatic background removal.
- **MobileSAM (ONNX)** — Lightweight TinyViT image encoder (`mobile_sam_image_encoder.onnx`) and multi-mask decoder (`sam_mask_decoder_multi.onnx`) executed on CPU.
- **ONNX Runtime** — High-performance CPU inference engine (`CPUExecutionProvider`).
- **OpenCV (`opencv-python-headless`)** — Morphological operations, contours, guided box filtering, and GrabCut support.
- **Pillow (PIL)** — Image loading, EXIF transposition, resizing, alpha compositing, and PNG/JPEG byte encoding.
- **NumPy & SciPy** — Mask array operations, connected-component labeling, selective hole filling, and Gaussian anti-aliasing.
- **PyMatting** — Foreground color estimation (`estimate_foreground_ml`) for edge color decontamination in the automatic pipeline.

---

## 6. How It Works
1. **Upload & Validation:** The user uploads an image on the landing page. `validate_image()` verifies size ($\le 15\text{ MB}$), format (`PNG`, `JPG`, `JPEG`, `WEBP`), and file integrity. `preprocess_image()` applies EXIF orientation and scales images exceeding `1920 px` proportionally.
2. **Mode Selection:** The editor presents two clickable mode cards: **Automatic** and **Manual**.
3. **Segmentation:**
   - **Automatic:** `remove_background()` runs cached U2-Net inference, refines edges with `refine_alpha_mask()` (using `fast_guided_filter()` and size-aware hole filling), and removes color fringing via `decontaminate_edge_colors()`.
   - **Manual:** `compute_mobilesam_embedding()` computes the image embedding once and caches it in session state. Each click calls `segment_point_mobilesam()`, which maps canvas coordinates to original image space, decodes the person mask, applies dual-scale ROI refinement when beneficial, and updates the colored overlay via `create_mask_overlay()`. Clicking **Apply Selection** combines all selected masks via `combine_point_masks()`.
4. **Background Studio & Export:** Users switch between **Transparent**, **Solid color**, and **Custom background image** modes, optionally click **Edit Selection** to adjust manual selections, and download the final `PNG` or `JPEG` through the **Save your image** dialog.

---

## 7. Application Screenshots

| Landing Page | Editor Mode Selection |
| :---: | :---: |
| ![Landing Page](screenshots/home.png) | ![Editor Mode Selection](screenshots/editor.png) |

| Manual Subject Selection | Transparent Output |
| :---: | :---: |
| ![Manual Selection](screenshots/manual_selection.png) | ![Transparent Output](screenshots/transparent_output.png) |

| Background Studio | Custom Background Replacement |
| :---: | :---: |
| ![Background Studio](screenshots/background_studio.png) | ![Background Replacement](screenshots/background_replacement.png) |

| Before & After Comparison | Custom Filename Download |
| :---: | :---: |
| ![Before and After](screenshots/before_after.png) | ![Download Dialog](screenshots/download.png) |

---

## 8. Methodology
SmartCut AI separates automatic salient extraction and interactive manual instance extraction into two independent refinement pipelines so neither degrades the other:

- **Automatic Pipeline (U2-Net):** Designed for soft probability masks (`0..255`). It suppresses background speckles, fills small internal shadow voids while preserving arm/leg background loops, aligns mask edges to RGB luminance via a fast guided filter (`fast_guided_filter`), and unmixes edge background colors with `pymatting.estimate_foreground_ml` while locking confident interior pixels bit-exact.
- **Manual Pipeline (MobileSAM):** Designed for binary instance masks. It computes a `1024`-scale TinyViT embedding once per image, disambiguates whole-person vs. sub-part candidates, bridges narrow high-contrast seams (such as necklines), performs controlled dual-scale ROI refinement for high-resolution subjects, and builds a dedicated anti-aliased alpha mask (`_build_mobilesam_alpha`) without applying U2-Net's global minimum-component filter—preserving thin fingers, hands, and limbs along with original RGB values.

---

## 9. Project Architecture
```text
User Upload (Landing Page)
        │
        ▼
validate_image() & preprocess_image()   [modules/image_processor.py]
        │
        ├───────────────────────────────┐
        ▼                               ▼
[Automatic Mode]                [Manual Mode]
U2-Net (rembg)                  MobileSAM ONNX (TinyViT + Decoder)
  ├─ refine_alpha_mask()          ├─ compute_mobilesam_embedding() (cached)
  ├─ fast_guided_filter()         ├─ segment_point_mobilesam() + ROI refine
  └─ decontaminate_edge_colors()  ├─ create_mask_overlay() & Edit Selection
                                  └─ combine_point_masks() + _build_mobilesam_alpha()
        │                               │
        └───────────────┬───────────────┘
                        ▼
               Background Studio (RGBA)
         ├─ Transparent
         ├─ apply_solid_background()
         └─ apply_custom_background()
                        │
                        ▼
      Save Your Image Dialog → encode_image_to_bytes() (PNG / JPEG)
```

For additional technical details, see [ARCHITECTURE.md](ARCHITECTURE.md), [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md), and [docs/TECHNOLOGIES.md](docs/TECHNOLOGIES.md).

---

## 10. Project Structure
```text
SmartCut-AI/
├── app.py                        # Main Streamlit frontend & session workflow
├── requirements.txt              # Verified Python dependencies
├── verify_env.py                 # Environment & U2-Net session verification script
├── test_backend.py               # Automated unit & integration test suite
├── ARCHITECTURE.md               # Pipeline architecture notes
├── README.md                     # Project overview & setup guide
├── LICENSE                       # MIT License
├── .gitignore                    # Git ignore rules
├── modules/
│   ├── __init__.py               # Package exports
│   ├── background_remover.py     # U2-Net, MobileSAM ONNX, GrabCut, alpha refinement
│   └── image_processor.py        # Validation, EXIF preprocessing, compositing, encoding
├── docs/
│   ├── PROJECT_DOCUMENTATION.md  # Detailed academic project documentation
│   └── TECHNOLOGIES.md           # Libraries, models, and technical stack reference
├── screenshots/                  # Application UI and output screenshots
├── assets/                       # Static assets directory
└── outputs/                      # Local export directory
```

---

## 11. Installation and Setup

### Prerequisites
- Python 3.11 or higher (tested on Python 3.14).
- Internet access on first run to automatically download pretrained ONNX model weights:
  - **U2-Net (`u2net.onnx`, ~176 MB):** Downloaded automatically by `rembg` to `~/.u2net/` (or `~/.rembg/`).
  - **MobileSAM (`mobile_sam_image_encoder.onnx` ~28.2 MB, `sam_mask_decoder_multi.onnx` ~16.5 MB):** Downloaded automatically from Hugging Face (`Acly/MobileSAM`) to `~/.smartcut/models/mobilesam/`.

### Setup Steps (Windows PowerShell)
```powershell
# 1. Navigate to the project directory
cd D:\SMARTCUT_AI\SmartCut-AI

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. (Optional) Verify environment and U2-Net initialization
python verify_env.py
```

---

## 12. Running the Application
```powershell
streamlit run app.py
```
Then open the local URL shown in the terminal (by default `http://localhost:8501`) in your browser.

---

## 13. Testing
Run the automated backend unit and integration test suite:
```powershell
python -m unittest -v test_backend
```
The suite in `test_backend.py` covers image validation, EXIF/proportional preprocessing, U2-Net inference, GrabCut, MobileSAM point segmentation, Edit Selection workflows, thin-limb alpha preservation, edge color decontamination, background compositing, and PNG/JPEG byte encoding.

---

## 14. Limitations
- **Overlapping Subjects in Crowded Scenes:** When two people overlap directly (e.g., one person's dark hair or arm resting directly over another person's dark clothing), single-point MobileSAM prompts may still merge or clip the overlapping boundary.
- **CPU Inference Latency on Large Photos:** Initial MobileSAM image encoding and per-subject ROI encoding run on CPU via ONNX Runtime, taking roughly 1–2 seconds on `1440 × 1920` images (subsequent cached clicks on the same ROI are faster).
- **Maximum Input Resolution & Size:** Uploaded images are capped at `15 MB`, and images exceeding `1920 px` on the longest side are proportionally downscaled during preprocessing.
- **First-Run Model Download:** First execution requires internet connectivity to download the U2-Net and MobileSAM ONNX weights.

---

## 15. Team Members

| S.No. | Name | Enrollment Number | Division |
| :---: | :--- | :---: | :---: |
| 1 | CH Hanith Nagendra | 92400110957 | 5EU8 |
| 2 | T Kiran Kumar | 92400110945 | 5EU8 |
| 3 | A Pavan Arjun | 92400110326 | 5EU8 |

---

## 16. Project Information
- **University:** Marwadi University
- **Department:** CSE – AI & DS
- **Project Type:** Visual Computing Mini Project
- **Subject:** Visual Computing
- **Subject Code:** 01AD0504
- **Faculty Guide:** Dr. Shikha Sain
- **Division:** 5EU8

---

## 17. Acknowledgements
We sincerely thank **Dr. Shikha Sain** and the Department of **CSE – AI & DS**, **Marwadi University**, for their guidance and support throughout this Visual Computing mini project. We also acknowledge the open-source contributors behind **U2-Net**, **MobileSAM**, **rembg**, **ONNX Runtime**, **Streamlit**, **OpenCV**, and **PyMatting**.
