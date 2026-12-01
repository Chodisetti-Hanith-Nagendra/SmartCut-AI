# SmartCut AI – Technical Project Documentation

**Project:** SmartCut AI – Intelligent Image Background Removal System  
**University:** Marwadi University | **Department:** CSE – AI & DS  
**Subject:** Visual Computing (`01AD0504`) | **Division:** 5EU8  
**Faculty Guide:** Dr. Shikha Sain  

---

## 1. Abstract
SmartCut AI is a web-based Visual Computing application for automated and interactive image background removal and compositing. The system addresses two complementary real-world scenarios: single-subject foreground extraction using **U2-Net** salient object detection, and multi-subject / group-photograph isolation using **MobileSAM** ONNX interactive point-prompt segmentation. Built with a Streamlit frontend and modular Python backend running entirely on CPU via ONNX Runtime, SmartCut AI provides transparent PNG export, solid and custom backdrop replacement, multi-person mask combination, an iterative Edit Selection workflow, and sanitized custom-filename downloads.

---

## 2. Introduction
Background removal is a foundational Visual Computing task used in e-commerce product photography, portrait editing, graphic design, and content creation. Achieving clean cutouts requires separating foreground subjects from complex backgrounds while preserving fine boundaries such as hair, clothing edges, arms, and hands, and maintaining original foreground RGB pixel fidelity. SmartCut AI combines deep learning saliency detection with interactive prompt-guided segmentation in an intuitive two-screen web studio.

---

## 3. Problem Statement
Automated salient object detection models such as U2-Net perform well on single prominent subjects, but often isolate only one dominant subject or merge/drop secondary people in crowded group photographs. Conversely, traditional manual selection tools (such as polygon lassos or bounding-box GrabCut) demand tedious user effort. There is a need for an accessible CPU-compatible system that supports both one-click automatic segmentation and fast click-to-select multi-person isolation without sacrificing boundary quality or original foreground colors.

---

## 4. Objectives
- Provide a clean, two-step web interface (Landing Upload $\rightarrow$ Editor & Background Studio).
- Support reliable automatic background removal for single-subject photos using **U2-Net**.
- Support interactive point-click person selection for group photos using **MobileSAM** ONNX on CPU.
- Enable multi-person mask accumulation and an **Edit Selection** workflow to add or adjust selections.
- Preserve original foreground RGB details and fine boundaries while preventing halo artifacts.
- Support Transparent, Solid Color, and Custom Image background compositing with lossless `PNG` and flattened `JPEG` downloads under user-specified filenames.

---

## 5. Existing System
Existing background removal approaches typically fall into two categories:
1. **Classical Graph/Color-Based Tools (e.g., GrabCut, Magic Wand):** Require bounding boxes or stroke scribbles and struggle when foreground clothing colors resemble background textures.
2. **Single-Mode Automatic AI Removers:** Rely solely on salient object detection, giving users no interactive control over which individuals in a group photograph are kept or removed.

---

## 6. Proposed System
SmartCut AI integrates **dual segmentation modes** inside a single modular pipeline:
- **Automatic Mode:** Uses cached U2-Net inference (`rembg`) paired with edge-guided alpha refinement (`fast_guided_filter`) and PyMatting foreground color decontamination (`decontaminate_edge_colors`).
- **Manual Mode:** Uses cached MobileSAM TinyViT image embeddings (`mobile_sam_image_encoder.onnx`) and multi-mask point decoding (`sam_mask_decoder_multi.onnx`), enhanced with candidate disambiguation, morphological seam bridging, controlled dual-scale ROI refinement (`_refine_mobilesam_roi`), and a dedicated MobileSAM alpha builder (`_build_mobilesam_alpha`).

---

## 7. System Architecture
The application is divided into three layers:
1. **Presentation Layer (`app.py`):** Manages Streamlit page configuration, custom CSS styling, session state (`current_page`, `editor_view`, `seg_mode`, `selected_masks`, `mobilesam_embedding`), interactive canvas capture (`streamlit_image_coordinates`), Background Studio previews, and the `"Save your image"` modal dialog.
2. **Segmentation Layer (`modules/background_remover.py`):** Handles ONNX session caching, U2-Net inference, MobileSAM encoding/decoding, dual-scale ROI refinement, GrabCut fallback, mask overlay rendering, and pipeline-specific alpha refinement.
3. **Image Processing Layer (`modules/image_processor.py`):** Handles file validation, EXIF orientation correction, proportional downscaling, solid/custom background compositing, filename sanitization, and PNG/JPEG byte encoding.

---

## 8. Image Preprocessing
Implemented in `modules/image_processor.py`:
- **`validate_image()`:** Checks non-empty byte streams, enforces the `15 MB` (`15 * 1024 * 1024` bytes) ceiling, checks format membership in `{"PNG", "JPEG", "JPG", "WEBP"}`, and runs `Image.verify()` to reject corrupted files.
- **`preprocess_image()`:** Applies `ImageOps.exif_transpose()` to fix smartphone camera rotation tags, normalizes color mode (`RGB` or `RGBA` if transparency exists), and proportionally downscales images exceeding `1920 px` (`DEFAULT_MAX_DIMENSION`) using `Image.Resampling.LANCZOS`.

---

## 9. U2-Net Background Removal
Implemented in `get_segmentation_session()` and `remove_background()` in `modules/background_remover.py`:
- Initializes and caches a `rembg` ONNX Runtime session (`u2net`) in `_SESSION_CACHE` so weights are not reloaded per request.
- Supports standard mask prediction (`session.predict`) as well as optional `alpha_matting=True` (`rembg.remove(..., alpha_matting=True, alpha_matting_erode_size=4)`).
- Feeds raw masks through `refine_alpha_mask(raw_mask, guide_image=base_rgb)` and `decontaminate_edge_colors(base_rgb, refined_alpha)`.

---

## 10. MobileSAM Interactive Segmentation
Implemented in `ensure_mobilesam_models()`, `get_mobilesam_sessions()`, `compute_mobilesam_embedding()`, `_refine_mobilesam_roi()`, and `segment_point_mobilesam()`:
- **Model Management:** Automatically downloads `mobile_sam_image_encoder.onnx` and `sam_mask_decoder_multi.onnx` to `~/.smartcut/models/mobilesam/` if not already cached.
- **CPU Session Caching:** Configures `ort.SessionOptions()` with `ORT_ENABLE_ALL`, `intra_op_num_threads = min(8, os.cpu_count() or 4)`, and `inter_op_num_threads = 1` on `CPUExecutionProvider`.
- **Embedding Reuse:** `compute_mobilesam_embedding()` scales the longest side to `1024 px` and computes the `[1, 256, 64, 64]` embedding once per uploaded image.
- **Point Decoding & Disambiguation:** Maps canvas click coordinates to original and encoder coordinates, bridges sub-pixel neckline/garment seams with a `7×7` elliptical `cv2.MORPH_CLOSE`, rejects clicks outside bounds or covering `> 45%` (`max_area_ratio = 0.45`), and disambiguates Candidate 3 (whole person) from Candidate 2 (sub-part) using IoU drop and area-ratio checks.
- **Controlled Dual-Scale ROI Refinement (`_refine_mobilesam_roi`):** When a subject occupies a smaller region of a high-resolution photo (`roi_scale > full_scale * 1.15`), crops a padded ROI, caches the ROI embedding in `_ROI_EMBEDDING_CACHE`, prompts with the user click + a safe `65th` percentile interior anchor (+ a fast 2nd decoder pass if an outstretched limb is detected), validates `area_ratio` (`0.85..1.22`) and IoU (`>= 0.82`), and fuses conservatively.

---

## 11. Mask Combination and Alpha Refinement
SmartCut AI keeps the two refinement pipelines strictly separate:
- **Automatic Pipeline (`refine_alpha_mask` + `decontaminate_edge_colors`):**
  1. Removes small background speckles (`min_size = max(40, int(0.0008 * size))`).
  2. Applies size-aware selective hole filling (`max_fill_area = min(1500, max(400, int(0.005 * size)))`) so small dark-clothing voids solidify while arm/leg background loops remain open.
  3. Runs `fast_guided_filter(radius=2, eps=1e-3)` using the RGB image as guide.
  4. Runs `pymatting.estimate_foreground_ml` on semi-transparent edge pixels (`0.05 < alpha < 0.92`) while copying original RGB bit-exact on `alpha >= 0.92`.
- **Manual Pipeline (`combine_point_masks` + `_build_mobilesam_alpha`):**
  1. Computes the logical OR union of all masks in `selected_masks`.
  2. Filters only tiny isolated specks (`<= 16 px`) so legitimate detached hands, fingers, and thin limbs are never removed on high-resolution photos.
  3. Fills only tiny pinholes (`<= 200 px`), preserving arm-body gaps.
  4. Applies `0.45 px` Gaussian edge anti-aliasing while locking the `3×3`-eroded core at `255` and preserving 100% bit-exact original RGB via `putalpha()`.

---

## 12. Background Replacement
Implemented in `modules/image_processor.py`:
- **`apply_solid_background(foreground_rgba, hex_color)`:** Parses hex colors via `ImageColor.getrgb()`, builds an opaque RGBA canvas, composites via `Image.alpha_composite()`, and returns RGB.
- **`apply_custom_background(foreground_rgba, background_image, fit_mode)`:** Supports `"cover"` (aspect-preserving `ImageOps.fit` with `LANCZOS`) and `"stretch"` (direct `resize`), then composites the foreground over the backdrop using `Image.alpha_composite()`.

---

## 13. Output Generation
Implemented in `encode_image_to_bytes()`, `sanitize_filename()`, and `download_modal()` in `app.py`:
- **Filename Sanitization:** Strips path traversals, illegal filesystem characters, and duplicate extensions while defaulting safely if blank.
- **PNG Export:** Saves lossless RGBA PNG (`optimize=True`) with full alpha transparency preserved.
- **JPEG Export:** Pastes RGBA foreground over a pure white `(255, 255, 255)` canvas using the alpha channel as mask and encodes at `quality=95`.

---

## 14. Testing and Validation
Validation is implemented in `test_backend.py` using Python's `unittest` framework (`TestImageValidation`, `TestImagePreprocessing`, `TestAIBackgroundRemoval`, `TestGuidedGrabCutSegmentation`, `TestBackgroundReplacement`, `TestOutputEncoding`, `TestMobileSAMPointSegmentation`, `TestPerformanceAndCaching`, and `TestCutoutQualityAndDecontamination`) alongside live end-to-end browser verification in Chrome.

---

## 15. Limitations
- Overlapping subjects in dense group photos (e.g., an adjacent person's head directly behind a subject's shoulder or a hand resting on another person's trousers) can still cause single-click MobileSAM boundary ambiguity.
- Running TinyViT image encoding on CPU introduces roughly 1–2 seconds of latency for the initial full-image and first uncached ROI pass on `1440 × 1920` images.
- Uploads are limited to `15 MB` and `1920 px` max dimension.

---

## 16. Future Scope
- Optional negative-click refinement directly in the Manual canvas UI to exclude adjacent overlapping subjects with a single right-click or toggle.
- GPU / DirectML execution provider support when compatible hardware is detected.
- Batch processing support for multiple images.

---

## 17. Conclusion
SmartCut AI demonstrates how combining salient object detection (U2-Net) with prompt-driven foundation segmentation (MobileSAM) and edge-aware post-processing yields a practical, responsive, and user-friendly Visual Computing application capable of handling both single-subject and complex group photographs on standard CPU hardware.
