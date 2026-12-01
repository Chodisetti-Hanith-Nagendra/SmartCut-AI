# Architecture Specification: SmartCut AI
**Intelligent Image Background Removal System**  
*College Minor Project – Visual Computing*

---

## 1. System Overview & Philosophy

**SmartCut AI** is a lightweight, high-performance image background removal application designed for a college-level Visual Computing minor project. It isolates the primary subject (salient object) from any standard photograph and generates a transparent alpha matte without relying on external paid APIs, cloud services, or external database backends.

### Key Tenets for a 3-Hour College Minor Project:
- **Zero Cloud Costs / Paid APIs:** Runs 100% locally on standard hardware.
- **Fast Development Scope:** Utilizes Python with Streamlit for an immediate reactive UI, combined with `rembg` (powered by the pre-trained U2-Net deep learning model).
- **Clean Modularity:** Strict separation of UI (presentation), image manipulation (preprocessing & compositing), AI inference (segmentation), and export (I/O).
- **Stateless & In-Memory:** All operations process directly in RAM via `io.BytesIO`, avoiding unnecessary filesystem bottlenecks and disk cleanup routines.

---

## 2. Architectural Layers

The system is decomposed into four discrete, decoupled layers:

```
┌─────────────────────────────────────────────────────────────┐
│                       1. FRONTEND                           │
│                Streamlit UI (`app.py`)                      │
│   • File Uploader Widget        • Original / Result Views   │
│   • Background Options (Color/Image) • Download Triggers    │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                   2. IMAGE PROCESSING                       │
│             `modules/image_processor.py`                    │
│   • File type & size validation • Image scaling / EXIF fix  │
│   • Alpha blending & canvas compositing (Pillow & NumPy)   │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                     3. AI SEGMENTATION                      │
│            `modules/background_remover.py`                  │
│   • U2-Net model session caching (ONNX Runtime)             │
│   • Alpha matte generation via `rembg`                      │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                    4. OUTPUT HANDLING                       │
│               In-Memory Bytes Stream                        │
│   • RGBA Transparent PNG encoding                           │
│   • Flattened RGB JPEG encoding (for solid backdrops)       │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. End-to-End Workflow Pipeline

The processing flow follows a linear 7-stage pipeline:

```mermaid
flowchart TD
    A["1. Image Upload<br/>(User uploads PNG/JPG/WEBP)"] --> B["2. Validation<br/>(Check MIME, Size &lt; 15MB, Integrity)"]
    B -->|Valid| C["3. Preprocessing<br/>(EXIF Orientation, Max Dimension Resize)"]
    B -->|Invalid| ERR["Display User-Friendly Error"]
    C --> D["4. AI Segmentation<br/>(U2-Net inference via rembg session)"]
    D --> E["5. Transparent PNG Generation<br/>(Alpha matte extracted to RGBA image)"]
    E --> F{"6. Background Option?"}
    F -->|Transparent| G["Keep RGBA Cutout"]
    F -->|Solid Color| H["Composite on Solid Color Canvas"]
    F -->|Custom Image| I["Resize Backdrop & Blend Foreground"]
    G --> J["7. Preview & Download<br/>(Interactive side-by-side & in-memory download)"]
    H --> J
    I --> J
```

### Detailed Pipeline Breakdown

#### Stage 1: Image Upload
- **Component:** Streamlit `st.file_uploader` in `app.py`.
- **Accepted Formats:** `image/jpeg`, `image/png`, `image/webp`.
- **Method:** Accepts binary data directly from user browser session.

#### Stage 2: Validation
- **Component:** `validate_image()` in `modules/image_processor.py`.
- **Validation Checks:**
  1. **Format verification:** Checks file extension and magic byte headers.
  2. **File size boundary:** Restricts input to $\le 15\text{ MB}$ to prevent out-of-memory errors.
  3. **Integrity check:** Uses `Image.verify()` from Pillow to catch corrupted payloads.

#### Stage 3: Preprocessing
- **Component:** `preprocess_image()` in `modules/image_processor.py`.
- **Operations:**
  1. Resolves mobile camera EXIF rotation tags using `ImageOps.exif_transpose`.
  2. Constrains ultra-high-resolution images (e.g. 4K/8K down to a max width/height of 1920px) to maintain sub-second to low-second inference times without visual fidelity loss.

#### Stage 4: AI Foreground/Background Segmentation
- **Component:** `remove_background()` in `modules/background_remover.py`.
- **Core Technology:** **U2-Net** (nested U-Structure designed for Salient Object Detection).
- **Execution Engine:** Pretrained ONNX Runtime weights loaded via `rembg.new_session("u2net")`.
- **Optimization:** Model session is cached via `@st.cache_resource` so weights are loaded into memory once and reused across requests.

#### Stage 5: Transparent PNG Generation
- **Component:** `modules/background_remover.py` + Pillow.
- **Result:** Extracts an RGBA PIL image where pixels identified as background receive an alpha value of `0` (100% transparent), while subject pixels retain full opacity `255` (with anti-aliased edge blending).

#### Stage 6: Optional Background Replacement
- **Component:** `apply_solid_background()` / `apply_custom_background()` in `modules/image_processor.py`.
- **Option A - Transparent:** Retains native RGBA output (best for design assets, e-commerce products).
- **Option B - Solid Color:** User selects a color using `st.color_picker`; a solid RGB canvas is generated and the foreground is pasted using the alpha channel as a mask.
- **Option C - Custom Image:** User uploads a secondary background image; it is resized to match foreground dimensions and composited underneath.

#### Stage 7: Preview & Download
- **Component:** `st.columns()` display + `st.download_button()` in `app.py`.
- **Features:**
  - Before-and-after side-by-side visual comparison.
  - Generates download streams directly in memory using `io.BytesIO`.
  - Download as `.png` for transparency or `.jpg` for color-backed images.

---

## 4. Component Responsibility Breakdown

| Component | File | Responsibilities |
| :--- | :--- | :--- |
| **User Interface (UI)** | `app.py` | Page layout, sidebar info, uploader widget, layout columns, color picker, download triggers. |
| **Image Processor** | `modules/image_processor.py` | Image validation, resizing, EXIF correction, background layering, color conversions. |
| **AI Inference** | `modules/background_remover.py` | ONNX session management, calling `rembg` U2-Net segmentation, alpha matting parameters. |
| **Dependencies** | `requirements.txt` | Version pinning for Streamlit, rembg, Pillow, NumPy, and ONNX Runtime. |
| **Documentation** | `README.md` & `ARCHITECTURE.md` | College project brief, theoretical principles, architecture diagrams, and run guides. |

---

## 5. College Minor Project Scope (3-Hour Plan)

To ensure this project fits comfortably within a 3-hour evaluation and development window:

1. **Hour 1: Setup & Core Segmentation Pipeline**
   - Install dependencies.
   - Implement `modules/background_remover.py` and test U2-Net inference on a sample image.
2. **Hour 2: Image Processing & Compositing**
   - Implement `modules/image_processor.py` (validation, EXIF auto-rotation, color canvas compositing).
   - Ensure clean alpha blending with Pillow.
3. **Hour 3: UI Polishing & Live Demo Prep**
   - Implement `app.py` with side-by-side comparison columns.
   - Add download buttons, project info sidebar, and test with multiple sample subjects (portraits, products, complex edges).

---

## 6. Technical Limitations & Future Extensions

- **Current Minor Project Scope:**
  - Optimized for single-image batch size 1.
  - CPU-based ONNX execution (GPU acceleration optional if CUDA is present).
- **Future Enhancements (Beyond Minor Project):**
  - Batch image processing via ZIP archive upload.
  - Interactive foreground/background hint strokes (GrabCut style refinement).
  - Video background removal using frame-by-frame alpha processing.
