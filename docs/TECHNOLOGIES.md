# SmartCut AI – Technologies & Libraries Reference

This document summarizes the actual frameworks, AI models, and Python libraries used in **SmartCut AI**, their roles, and where they are used in the codebase.

---

## 1. Web Application & UI

| Technology | Purpose in SmartCut AI | Where Used |
| :--- | :--- | :--- |
| **Streamlit** (`streamlit>=1.30.0`) | Provides the two-step web interface (Landing Page and Editor / Background Studio), session state management (`st.session_state`), `@st.dialog` download modal, and file upload/download widgets. | `app.py` |
| **streamlit-image-coordinates** (`streamlit-image-coordinates>=0.4.0`) | Renders the interactive image canvas in Manual mode and captures exact `(x, y)` click coordinates and rendered dimensions for coordinate mapping. | `app.py` |

---

## 2. Deep Learning Models & Inference

| Technology / Model | Purpose in SmartCut AI | Where Used |
| :--- | :--- | :--- |
| **U2-Net via `rembg`** (`rembg>=2.0.50`) | Pretrained Salient Object Detection model (`u2net.onnx`) used for one-click **Automatic** background removal and optional `alpha_matting`. | `modules/background_remover.py` (`get_segmentation_session`, `remove_background`) |
| **MobileSAM (ONNX)** (`Acly/MobileSAM`) | Lightweight Segment Anything variant pairing a TinyViT image encoder (`mobile_sam_image_encoder.onnx`) with a multi-mask prompt decoder (`sam_mask_decoder_multi.onnx`) for interactive **Manual** point-click person selection and dual-scale ROI refinement. | `modules/background_remover.py` (`ensure_mobilesam_models`, `compute_mobilesam_embedding`, `_refine_mobilesam_roi`, `segment_point_mobilesam`) |
| **ONNX Runtime** (`onnxruntime>=1.16.0`) | Executes both U2-Net and MobileSAM ONNX graphs on CPU (`CPUExecutionProvider`) with graph optimization (`ORT_ENABLE_ALL`) and tuned thread settings (`intra_op_num_threads`, `inter_op_num_threads`), removing any PyTorch/Torchvision runtime requirement. | `modules/background_remover.py` |

---

## 3. Image Processing, Refinement & Math

| Technology | Purpose in SmartCut AI | Where Used |
| :--- | :--- | :--- |
| **Pillow (PIL)** (`pillow>=10.0.0`) | Handles image decoding, format/corruption verification (`Image.verify`), smartphone EXIF orientation correction (`ImageOps.exif_transpose`), proportional LANCZOS downscaling, alpha compositing (`Image.alpha_composite`), and PNG/JPEG byte encoding. | `modules/image_processor.py`, `modules/background_remover.py`, `app.py` |
| **NumPy** (`numpy>=1.24.0`) | Powers tensor preparation for ONNX Runtime, boolean mask unions, bounding-box coordinate slicing, and pixel-level alpha blending. | `modules/background_remover.py`, `app.py`, `test_backend.py` |
| **OpenCV Headless** (`opencv-python-headless>=4.8.0`) | Used for morphological closing/erosion/dilation (`cv2.morphologyEx`, `cv2.erode`, `cv2.dilate`), contour extraction and overlay borders (`cv2.findContours`, `cv2.drawContours`), integral box filtering in `fast_guided_filter()` (`cv2.boxFilter`), and GrabCut segmentation (`cv2.grabCut`). | `modules/background_remover.py` |
| **SciPy** (`scipy>=1.10.0`) | Provides connected-component labeling (`scipy.ndimage.label`), component area summation (`ndi.sum`), topological hole filling (`ndi.binary_fill_holes`), and boundary anti-aliasing (`ndi.gaussian_filter`). | `modules/background_remover.py` |
| **PyMatting** (`pymatting>=1.1.0`) | Estimates unmixed foreground colors (`pymatting.estimate_foreground_ml`) along semi-transparent edges in the Automatic pipeline to eliminate white/dark halos while preserving core foreground RGB pixels bit-exact. | `modules/background_remover.py` (`decontaminate_edge_colors`) |

---

## 4. Testing & Verification

| Tool | Purpose in SmartCut AI | Where Used |
| :--- | :--- | :--- |
| **unittest** (Python Standard Library) | Runs automated unit and integration tests for validation, preprocessing, U2-Net, GrabCut, MobileSAM, Edit Selection, thin-limb preservation, decontamination, compositing, and PNG/JPEG encoding. | `test_backend.py` |
| **verify_env.py** | Standalone environment check confirming library imports, ONNX Runtime CPU providers, and U2-Net session initialization. | `verify_env.py` |
