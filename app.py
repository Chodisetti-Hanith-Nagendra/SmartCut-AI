"""
SmartCut AI – Intelligent Image Background Removal System
Frontend: Premium Two-Step Image Background Removal Experience
Supports automatic salient segmentation and user-guided group photo segmentation.
"""

import io
import re
import os
import base64
import streamlit as st
from PIL import Image, ImageDraw

from modules import (
    validate_image,
    preprocess_image,
    apply_solid_background,
    apply_custom_background,
    encode_image_to_bytes,
    remove_background,
    segment_subjects_grabcut,
    get_mobilesam_sessions,
    compute_mobilesam_embedding,
    segment_point_mobilesam,
    combine_point_masks,
    create_mask_overlay,
    sanitize_filename,
    SegmentationError,
    ImageValidationError,
    ImageProcessingError,
    MAX_FILE_SIZE_BYTES,
)
from streamlit_image_coordinates import streamlit_image_coordinates

# -----------------------------------------------------------------------------
# 1. Page Configuration & Custom CSS Styling (Palette: Navy, Teal, Lavender, Off-white, Slate)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="SmartCut AI – Background Remover",
    page_icon="✂️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Premium Color Palette CSS (Dark Navy, Teal, Subtle Lavender)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');
    
    :root {
        --deep-navy: #172A3A;
        --navy-rich: #0F1E2B;
        --teal: #65D6C0;
        --teal-dark: #128A73;
        --soft-lavender: #B9B5E8;
        --off-white: #F4F6F9;
        --slate-text: #526477;
        --card-border: rgba(185, 181, 232, 0.42);
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--deep-navy);
        background-color: var(--off-white);
    }
    
    .stApp {
        background: radial-gradient(circle at 18% 8%, rgba(101, 214, 192, 0.08) 0%, transparent 42%),
                    radial-gradient(circle at 85% 15%, rgba(185, 181, 232, 0.12) 0%, transparent 45%),
                    var(--off-white);
    }

    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 960px;
        margin: 0 auto;
    }

    /* Landing Page Hero Styling */
    .landing-hero {
        text-align: center;
        padding: 2.2rem 1rem 1.4rem 1rem;
    }
    .landing-brand {
        display: inline-flex;
        align-items: center;
        gap: 9px;
        font-size: 0.95rem;
        font-weight: 700;
        color: #FFFFFF;
        background: linear-gradient(135deg, var(--deep-navy) 0%, #223E54 100%);
        border: 1px solid rgba(101, 214, 192, 0.45);
        padding: 7px 20px;
        border-radius: 9999px;
        margin-bottom: 1.4rem;
        letter-spacing: 0.3px;
        box-shadow: 0 6px 18px rgba(23, 42, 58, 0.12);
    }
    .landing-title {
        font-size: 3.1rem;
        font-weight: 800;
        color: var(--deep-navy);
        line-height: 1.12;
        letter-spacing: -0.035em;
        margin: 0 0 0.75rem 0;
    }
    .landing-highlight {
        background: linear-gradient(135deg, #128A73 0%, #30B9A0 55%, #7F79D4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .landing-caption {
        font-size: 1.18rem;
        color: var(--slate-text);
        font-weight: 500;
        margin: 0 auto 2rem auto;
        letter-spacing: -0.01em;
    }

    /* Large Premium Drag-and-Drop Upload Area */
    [data-testid="stFileUploaderDropzone"] {
        background: #FFFFFF !important;
        border: 2px dashed rgba(185, 181, 232, 0.8) !important;
        border-radius: 20px !important;
        padding: 2.6rem 1.75rem !important;
        box-shadow: 0 10px 30px rgba(23, 42, 58, 0.05) !important;
        transition: all 0.25s ease !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--teal-dark) !important;
        background: linear-gradient(180deg, #FFFFFF 0%, rgba(101, 214, 192, 0.05) 100%) !important;
        box-shadow: 0 14px 36px rgba(101, 214, 192, 0.18) !important;
        transform: translateY(-2px);
    }

    /* Single Upload Spec Notice */
    .upload-single-spec {
        text-align: center;
        font-size: 0.84rem;
        color: var(--slate-text);
        margin-top: 10px;
        margin-bottom: 1.5rem;
        font-weight: 500;
        letter-spacing: 0.2px;
    }

    /* Image Info Pill */
    .image-info-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        background: #FFFFFF;
        border: 1px solid var(--card-border);
        border-radius: 12px;
        padding: 10px 18px;
        font-size: 0.84rem;
        color: var(--slate-text);
        margin-bottom: 1.25rem;
        box-shadow: 0 2px 8px rgba(23, 42, 58, 0.03);
    }
    .image-info-bar strong {
        color: var(--deep-navy);
    }

    /* Mode Selector Label */
    .mode-section-label {
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--slate-text);
        margin-bottom: 0.5rem;
    }

    /* Guided Mode Card */
    .guided-mode-card {
        background: #FFFFFF;
        border: 1px solid var(--card-border);
        border-radius: 14px;
        padding: 14px 18px;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(23, 42, 58, 0.03);
    }

    /* Selection Counter Badge */
    .selection-counter-badge {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: #FFFFFF;
        border: 1px solid var(--teal);
        border-radius: 9999px;
        padding: 6px 16px;
        font-size: 0.86rem;
        font-weight: 600;
        color: var(--deep-navy);
        box-shadow: 0 2px 8px rgba(101, 214, 192, 0.2);
        margin-bottom: 0.65rem;
    }

    /* Two-Column Previews */
    .preview-box, .checkerboard-box {
        border-radius: 16px;
        border: 1px solid var(--card-border);
        padding: 12px;
        min-height: 340px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        box-shadow: 0 4px 14px rgba(23, 42, 58, 0.04);
        transition: box-shadow 0.2s ease;
    }
    .preview-box {
        background-color: #FFFFFF;
    }
    .checkerboard-box {
        background-color: #FFFFFF;
        background-image:
            linear-gradient(45deg, #EEF2F6 25%, transparent 25%),
            linear-gradient(-45deg, #EEF2F6 25%, transparent 25%),
            linear-gradient(45deg, transparent 75%, #EEF2F6 75%),
            linear-gradient(-45deg, transparent 75%, #EEF2F6 75%);
        background-size: 16px 16px;
        background-position: 0 0, 0 8px, 8px -8px, -8px 0px;
    }
    .preview-box img, .checkerboard-box img {
        max-width: 100%;
        max-height: 400px;
        height: auto;
        border-radius: 10px;
        object-fit: contain;
    }

    /* Dialog Styling */
    .dialog-format-pill {
        display: inline-block;
        background: rgba(185, 181, 232, 0.22);
        color: var(--deep-navy);
        border: 1px solid rgba(185, 181, 232, 0.55);
        border-radius: 8px;
        padding: 4px 12px;
        font-size: 0.82rem;
        font-weight: 700;
        margin-bottom: 0.75rem;
    }
    .dialog-filename-preview {
        font-size: 0.82rem;
        color: var(--slate-text);
        margin: 0.25rem 0 0.9rem 0;
    }

    /* Button Styling */
    div.stButton > button[kind="primary"],
    div.stDownloadButton > button[kind="primary"] {
        background-color: var(--deep-navy) !important;
        border: 1px solid var(--deep-navy) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border-radius: 12px !important;
        padding: 0.7rem 1.4rem !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button[kind="primary"]:hover,
    div.stDownloadButton > button[kind="primary"]:hover {
        background-color: var(--teal) !important;
        border-color: var(--teal) !important;
        color: var(--deep-navy) !important;
        box-shadow: 0 6px 18px rgba(101, 214, 192, 0.35) !important;
        transform: translateY(-1px);
    }

    div.stButton > button:not([kind="primary"]),
    div.stDownloadButton > button:not([kind="primary"]) {
        border-radius: 12px !important;
        color: var(--deep-navy) !important;
        border: 1px solid var(--card-border) !important;
        background-color: #FFFFFF !important;
        font-weight: 600 !important;
        padding: 0.68rem 1.2rem !important;
        transition: all 0.2s ease !important;
    }
    div.stButton > button:not([kind="primary"]):hover,
    div.stDownloadButton > button:not([kind="primary"]):hover {
        border-color: var(--teal-dark) !important;
        color: var(--deep-navy) !important;
        background-color: #F8FAFC !important;
        box-shadow: 0 4px 12px rgba(101, 214, 192, 0.18) !important;
        transform: translateY(-1px);
    }

    /* Hide Streamlit default dropzone instruction (200MB per file) so 15MB limit is singular */
    [data-testid="stFileUploaderDropzoneInstructions"] {
        display: none !important;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# 2. Session State Initialization
# -----------------------------------------------------------------------------
def init_session_state():
    """Initializes persistent application session variables."""
    if "current_page" not in st.session_state:
        st.session_state.current_page = "landing"  # "landing" or "editor"
    if "current_file_id" not in st.session_state:
        st.session_state.current_file_id = None
    if "original_image" not in st.session_state:
        st.session_state.original_image = None
    if "segmented_rgba" not in st.session_state:
        st.session_state.segmented_rgba = None
    if "file_metadata" not in st.session_state:
        st.session_state.file_metadata = {}
    if "solid_color" not in st.session_state:
        st.session_state.solid_color = "#FFFFFF"
    if "alpha_matting" not in st.session_state:
        st.session_state.alpha_matting = False
    if "seg_mode" not in st.session_state:
        st.session_state.seg_mode = "automatic"
    if "editor_view" not in st.session_state:
        st.session_state.editor_view = "selection"  # "selection" or "studio"
    if "selected_masks" not in st.session_state:
        st.session_state.selected_masks = []
    if "mobilesam_embedding" not in st.session_state:
        st.session_state.mobilesam_embedding = None
    if "mobilesam_scale" not in st.session_state:
        st.session_state.mobilesam_scale = None
    if "last_click_id" not in st.session_state:
        st.session_state.last_click_id = None
    if "manual_preview_cutout" not in st.session_state:
        st.session_state.manual_preview_cutout = None

init_session_state()


def reset_to_landing():
    """Clears uploaded image data and navigates back to landing screen."""
    st.session_state.current_page = "landing"
    st.session_state.editor_view = "selection"
    st.session_state.current_file_id = None
    st.session_state.original_image = None
    st.session_state.segmented_rgba = None
    st.session_state.file_metadata = {}
    st.session_state.solid_color = "#FFFFFF"
    st.session_state.alpha_matting = False
    st.session_state.seg_mode = "automatic"
    st.session_state.selected_masks = []
    st.session_state.mobilesam_embedding = None
    st.session_state.mobilesam_scale = None
    st.session_state.last_click_id = None
    st.session_state.manual_preview_cutout = None
    st.rerun()


def render_image_preview(image: Image.Image, is_transparent: bool = False, caption: str = ""):
    """Renders a PIL image in a balanced, responsive container."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64_str = base64.b64encode(buf.getvalue()).decode()
    box_class = "checkerboard-box" if is_transparent else "preview-box"
    html_markup = f"""
    <div class="{box_class}">
        <img src="data:image/png;base64,{b64_str}" alt="{caption}"/>
    </div>
    """
    st.markdown(html_markup, unsafe_allow_html=True)
    if caption:
        st.markdown(
            f"<p style='text-align: center; color: #526477; font-size: 0.82rem; margin-top: 6px;'>{caption}</p>",
            unsafe_allow_html=True
        )





# -----------------------------------------------------------------------------
# 3. Custom Download Modal Dialog (Task 3)
# -----------------------------------------------------------------------------
@st.dialog("Save your image")
def download_modal(image_to_export: Image.Image, export_format: str):
    """
    Unified download dialog triggered upon clicking Download PNG or Download JPEG.
    Sanitizes custom filename, prevents duplicate extensions, preserves PNG transparency,
    and properly flattens JPEG onto a white background.
    """
    file_id = st.session_state.get("current_file_id", "default")
    default_stem = sanitize_filename(
        st.session_state.file_metadata.get("name", "smartcut").rsplit(".", 1)[0]
    )
    ext = "png" if export_format == "PNG" else "jpg"
    mime = "image/png" if export_format == "PNG" else "image/jpeg"
    input_key = f"dl_filename_{export_format}_{file_id}"

    st.markdown(f"<span class='dialog-format-pill'>Format: {export_format}</span>", unsafe_allow_html=True)
    user_filename = st.text_input(
        "File name:",
        value=default_stem,
        key=input_key,
        placeholder="e.g. portrait_cutout"
    )

    # Strip any repeated image extensions and sanitize
    clean_stem = sanitize_filename(user_filename, fallback="")
    while clean_stem and re.search(r"\.(png|jpe?g|webp|bmp|gif)$", clean_stem, flags=re.IGNORECASE):
        clean_stem = sanitize_filename(clean_stem, fallback="")

    final_filename = f"{clean_stem}.{ext}" if clean_stem else ""
    if final_filename:
        st.markdown(
            f"<p class='dialog-filename-preview'>Saving as: <strong>{final_filename}</strong></p>",
            unsafe_allow_html=True
        )

    col_confirm, col_cancel = st.columns(2)
    with col_confirm:
        if not clean_stem:
            st.error("Filename cannot be empty.")
        else:
            try:
                if export_format == "PNG":
                    file_bytes = encode_image_to_bytes(image_to_export, format="PNG")
                else:
                    file_bytes = encode_image_to_bytes(image_to_export, format="JPEG", quality=95)

                st.download_button(
                    label=f"Confirm Download ({export_format})",
                    data=file_bytes,
                    file_name=final_filename,
                    mime=mime,
                    key=f"confirm_dl_{export_format}_{final_filename}",
                    type="primary",
                    use_container_width=True
                )
            except Exception as exc:
                st.error(f"Encoding failed: {exc}")

    with col_cancel:
        if st.button("Cancel", use_container_width=True):
            st.rerun()


# =============================================================================
# SCREEN 1: LANDING PAGE
# =============================================================================
if st.session_state.current_page == "landing":
    st.markdown(
        """
        <div class="landing-hero">
            <div class="landing-brand">✂️ SmartCut AI</div>
            <h1 class="landing-title">
                Perfect Cuts.<br/>
                <span class="landing-highlight">Effortless Creativity.</span>
            </h1>
            <p class="landing-caption">Remove backgrounds. Keep what matters.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # Clean Drag-and-Drop Upload Section
    uploaded_file = st.file_uploader(
        "Upload image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed"
    )

    # Display formats and size limit ONLY ONCE on landing page
    st.markdown(
        "<p class='upload-single-spec'>PNG, JPG, JPEG, WEBP | Maximum 15 MB</p>",
        unsafe_allow_html=True
    )

    if uploaded_file is not None:
        file_id = f"{uploaded_file.name}_{uploaded_file.size}"
        is_valid, validation_msg = validate_image(uploaded_file, max_size_bytes=MAX_FILE_SIZE_BYTES)
        if not is_valid:
            st.error(f"Upload error: {validation_msg}")
        else:
            try:
                preprocessed = preprocess_image(uploaded_file)
                st.session_state.current_file_id = file_id
                st.session_state.editor_view = "selection"
                st.session_state.original_image = preprocessed
                st.session_state.segmented_rgba = None
                st.session_state.selected_masks = []
                st.session_state.mobilesam_embedding = None
                st.session_state.mobilesam_scale = None
                st.session_state.last_click_id = None
                st.session_state.manual_preview_cutout = None
                st.session_state.file_metadata = {
                    "name": uploaded_file.name,
                    "size_mb": uploaded_file.size / (1024 * 1024),
                    "width": preprocessed.width,
                    "height": preprocessed.height
                }
                # Transition to Screen 2: Editor
                st.session_state.current_page = "editor"
                st.rerun()
            except (ImageValidationError, ImageProcessingError, Exception) as exc:
                st.error(f"Image preprocessing error: {exc}")


# =============================================================================
# SCREEN 2: IMAGE EDITOR
# =============================================================================
elif st.session_state.current_page == "editor":
    # Editor Navigation Header
    nav_col1, nav_col2 = st.columns([1, 4])
    with nav_col1:
        if st.button("← Upload New", use_container_width=True):
            reset_to_landing()
    with nav_col2:
        st.markdown(
            "<div style='text-align: right; padding-top: 6px; font-weight: 700; color: #172A3A;'>"
            "✂️ SmartCut AI Editor"
            "</div>",
            unsafe_allow_html=True
        )

    # Uploaded Image Info Bar
    meta = st.session_state.file_metadata
    st.markdown(
        f"""
        <div class="image-info-bar">
            <span>File: <strong>{meta.get('name', 'image')}</strong></span>
            <span>Dimensions: <strong>{meta.get('width', 0)} × {meta.get('height', 0)} px</strong></span>
            <span>Size: <strong>{meta.get('size_mb', 0):.2f} MB</strong></span>
        </div>
        """,
        unsafe_allow_html=True
    )

    # -------------------------------------------------------------------------
    # STATE A: Image uploaded, selection/removal in progress
    # -------------------------------------------------------------------------
    if st.session_state.editor_view == "selection" or st.session_state.segmented_rgba is None:
        # Side-by-side clickable mode selection cards
        st.markdown("<div class='mode-section-label'>Selection Mode</div>", unsafe_allow_html=True)
        mode_col1, mode_col2 = st.columns(2, gap="medium")
        with mode_col1:
            if st.button(
                "⚡ Automatic",
                key="mode_card_automatic",
                type="primary" if st.session_state.seg_mode == "automatic" else "secondary",
                use_container_width=True
            ):
                if st.session_state.seg_mode != "automatic":
                    st.session_state.seg_mode = "automatic"
                    st.rerun()
        with mode_col2:
            if st.button(
                "🖱️ Manual",
                key="mode_card_manual",
                type="primary" if st.session_state.seg_mode == "manual" else "secondary",
                use_container_width=True
            ):
                if st.session_state.seg_mode != "manual":
                    st.session_state.seg_mode = "manual"
                    st.rerun()

        st.markdown("<div style='margin-bottom: 0.75rem;'></div>", unsafe_allow_html=True)

        orig_w = st.session_state.original_image.width
        orig_h = st.session_state.original_image.height

        # OPTION 1: Automatic Mode
        if st.session_state.seg_mode == "automatic":
            prev_col1, prev_col2, prev_col3 = st.columns([1, 2, 1])
            with prev_col2:
                render_image_preview(
                    st.session_state.original_image,
                    is_transparent=False,
                    caption=f"{orig_w} × {orig_h} px"
                )

            with st.expander("⚙️ Edge Refinement", expanded=False):
                alpha_matting = st.checkbox(
                    "Fine edge matting",
                    value=st.session_state.alpha_matting,
                    help="Applies fine boundary matting for hair and intricate edges."
                )
                st.session_state.alpha_matting = alpha_matting

            act_col1, act_col2, act_col3 = st.columns([1, 2, 1])
            with act_col2:
                if st.button("✂️ Remove Background", type="primary", use_container_width=True):
                    with st.spinner("Removing background..."):
                        try:
                            cutout_rgba = remove_background(
                                st.session_state.original_image,
                                alpha_matting=st.session_state.alpha_matting
                            )
                            st.session_state.segmented_rgba = cutout_rgba
                            st.session_state.editor_view = "studio"
                            st.rerun()
                        except SegmentationError as seg_err:
                            st.error(f"Segmentation failed: {seg_err}")
                        except Exception as exc:
                            st.error(f"An unexpected error occurred: {exc}")

        # OPTION 2: Manual Selection Mode
        else:
            # Lazy initialization of MobileSAM embedding on first entry to manual mode
            if st.session_state.mobilesam_embedding is None:
                with st.spinner("Preparing interactive canvas..."):
                    try:
                        emb, sc = compute_mobilesam_embedding(st.session_state.original_image)
                        st.session_state.mobilesam_embedding = emb
                        st.session_state.mobilesam_scale = sc
                    except Exception as exc:
                        st.error(f"Failed to prepare subject selection: {exc}")

            num_selected = len(st.session_state.selected_masks)

            # Selection Counter Badge & Helper text
            count_col, help_col = st.columns([1, 2])
            with count_col:
                if num_selected > 0:
                    st.markdown(
                        f"""
                        <div class="selection-counter-badge">
                            👥 Selected: <strong>{num_selected} {'person' if num_selected == 1 else 'people'}</strong>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        """
                        <div style="font-size: 0.86rem; color: #526477; padding: 6px 0;">
                            <em>Click any subject below to highlight them.</em>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

            with help_col:
                st.markdown(
                    "<div style='text-align: right; font-size: 0.82rem; color: #526477; padding-top: 6px;'>"
                    "Click additional subjects to include them."
                    "</div>",
                    unsafe_allow_html=True
                )

            # Prepare display image (with colored silhouette overlays if masks exist)
            if num_selected > 0:
                display_image = create_mask_overlay(
                    st.session_state.original_image,
                    st.session_state.selected_masks
                )
            else:
                display_image = st.session_state.original_image

            disp_w = min(orig_w, 760)

            # Ensure display_image is RGB before JPEG encoding in streamlit_image_coordinates
            if display_image.mode == "RGBA":
                background = Image.new("RGB", display_image.size, (255, 255, 255))
                background.paste(display_image, mask=display_image.getchannel("A"))
                display_image = background
            elif display_image.mode != "RGB":
                display_image = display_image.convert("RGB")

            # Interactive Image Coordinates Canvas
            canvas_col1, canvas_col2, canvas_col3 = st.columns([0.02, 0.96, 0.02])
            with canvas_col2:
                click_value = streamlit_image_coordinates(
                    display_image,
                    width=disp_w,
                    image_format="JPEG",
                    jpeg_quality=90,
                    key=f"person_canvas_{num_selected}"
                )

            # Process Click
            if click_value is not None:
                click_x_val = click_value["x"]
                click_y_val = click_value["y"]
                click_key = f"{click_x_val}_{click_y_val}"

                if click_key != st.session_state.get("last_click_id"):
                    st.session_state["last_click_id"] = click_key

                    rendered_w = click_value.get("width", disp_w)
                    rendered_h = click_value.get("height", int(round(orig_h * (disp_w / orig_w))))
                    scale_x = orig_w / float(rendered_w)
                    scale_y = orig_h / float(rendered_h)
                    orig_click_x = click_x_val * scale_x
                    orig_click_y = click_y_val * scale_y

                    # Check if click point is already inside any existing mask (avoid duplicate)
                    already_in_mask = False
                    cy_int = int(round(orig_click_y))
                    cx_int = int(round(orig_click_x))
                    if 0 <= cy_int < orig_h and 0 <= cx_int < orig_w:
                        for existing_m in st.session_state.selected_masks:
                            if existing_m[cy_int, cx_int]:
                                already_in_mask = True
                                break

                    if already_in_mask:
                        st.toast("This person is already selected.", icon="ℹ️")
                    elif st.session_state.mobilesam_embedding is not None:
                        with st.spinner("Isolating person silhouette..."):
                            try:
                                new_mask = segment_point_mobilesam(
                                    st.session_state.mobilesam_embedding,
                                    (orig_w, orig_h),
                                    (orig_click_x, orig_click_y),
                                    st.session_state.mobilesam_scale,
                                    image=st.session_state.original_image
                                )
                                if new_mask is not None:
                                    st.session_state.selected_masks.append(new_mask)
                                    st.rerun()
                                else:
                                    st.toast("Click on a person to select them.", icon="ℹ️")
                            except Exception as exc:
                                st.error(f"Segmentation failed: {exc}")

            # Clean Action Buttons: Clear, (Back to Studio if previous cutout exists), and Apply Selection
            st.markdown("<div style='margin-top: 0.8rem;'></div>", unsafe_allow_html=True)
            if st.session_state.segmented_rgba is not None:
                act_col1, act_col2, act_col3 = st.columns([1, 1, 2])
                with act_col1:
                    if st.button("🔄 Clear Selection", use_container_width=True):
                        st.session_state.selected_masks = []
                        st.session_state.last_click_id = None
                        st.rerun()
                with act_col2:
                    if st.button("← Back to Studio", use_container_width=True, help="Return to Background Studio with current cutout"):
                        st.session_state.editor_view = "studio"
                        st.session_state.last_click_id = None
                        st.rerun()
                with act_col3:
                    if st.button("✂️ Apply Selection", type="primary", use_container_width=True):
                        if len(st.session_state.selected_masks) == 0:
                            st.warning("Please click on at least one person to select them first.")
                        else:
                            with st.spinner("Generating clean transparent cutout..."):
                                try:
                                    cutout = combine_point_masks(
                                        st.session_state.original_image,
                                        st.session_state.selected_masks
                                    )
                                    st.session_state.segmented_rgba = cutout
                                    st.session_state.editor_view = "studio"
                                    st.session_state.last_click_id = None
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Failed to apply selection: {exc}")
            else:
                act_col1, act_col2 = st.columns([1, 2])
                with act_col1:
                    if st.button("🔄 Clear Selection", use_container_width=True):
                        st.session_state.selected_masks = []
                        st.session_state.last_click_id = None
                        st.rerun()
                with act_col2:
                    if st.button("✂️ Apply Selection", type="primary", use_container_width=True):
                        if len(st.session_state.selected_masks) == 0:
                            st.warning("Please click on at least one person to select them first.")
                        else:
                            with st.spinner("Generating clean transparent cutout..."):
                                try:
                                    cutout = combine_point_masks(
                                        st.session_state.original_image,
                                        st.session_state.selected_masks
                                    )
                                    st.session_state.segmented_rgba = cutout
                                    st.session_state.editor_view = "studio"
                                    st.session_state.last_click_id = None
                                    st.rerun()
                                except Exception as exc:
                                    st.error(f"Failed to apply selection: {exc}")

    # -------------------------------------------------------------------------
    # STATE B: Cutout ready, interactive studio & download options
    # -------------------------------------------------------------------------
    else:
        studio_head1, studio_head2 = st.columns([2.5, 1.5])
        with studio_head1:
            st.markdown("<h3 style='margin-top: 0; color: #172A3A; margin-bottom: 0;'>Result & Background Studio</h3>", unsafe_allow_html=True)
        with studio_head2:
            if st.button("✏️ Edit Selection", use_container_width=True, help="Return to manual selection to add more people or adjust selection"):
                st.session_state.seg_mode = "manual"
                st.session_state.editor_view = "selection"
                st.session_state.last_click_id = None
                st.rerun()

        # Background Options Selector
        bg_mode = st.radio(
            "Select background style:",
            options=["Transparent", "Solid color", "Custom background image"],
            horizontal=True
        )

        current_composite = st.session_state.segmented_rgba
        is_custom_missing = False

        # Option 1: Solid Color
        if bg_mode == "Solid color":
            color_col1, color_col2 = st.columns([1, 3])
            with color_col1:
                chosen_hex = st.color_picker(
                    "Pick color:",
                    value=st.session_state.solid_color
                )
                st.session_state.solid_color = chosen_hex
            with color_col2:
                st.markdown("<p style='font-size: 0.82rem; color: #526477; margin-top: 6px; margin-bottom: 4px;'>Presets:</p>", unsafe_allow_html=True)
                p1, p2, p3, p4, p5 = st.columns(5)
                if p1.button("⚪ White", use_container_width=True):
                    st.session_state.solid_color = "#FFFFFF"
                    st.rerun()
                if p2.button("⚫ Black", use_container_width=True):
                    st.session_state.solid_color = "#000000"
                    st.rerun()
                if p3.button("🔵 Blue", use_container_width=True):
                    st.session_state.solid_color = "#2563EB"
                    st.rerun()
                if p4.button("🟢 Green", use_container_width=True):
                    st.session_state.solid_color = "#10B981"
                    st.rerun()
                if p5.button("🔘 Gray", use_container_width=True):
                    st.session_state.solid_color = "#F1F5F9"
                    st.rerun()

            try:
                current_composite = apply_solid_background(
                    st.session_state.segmented_rgba,
                    hex_color=st.session_state.solid_color
                )
            except ImageProcessingError as err:
                st.error(f"Compositing error: {err}")

        # Option 2: Custom Background Image
        elif bg_mode == "Custom background image":
            bg_col1, bg_col2 = st.columns([2, 1])
            with bg_col1:
                custom_bg_file = st.file_uploader(
                    "Upload custom background image:",
                    type=["png", "jpg", "jpeg", "webp"],
                    key="custom_bg_uploader"
                )
            with bg_col2:
                fit_mode = st.selectbox(
                    "Fitting mode:",
                    options=["cover", "stretch"],
                    format_func=lambda x: "Crop to Fit (Cover)" if x == "cover" else "Fill Frame (Stretch)",
                    help="'cover' maintains backdrop aspect ratio and fills the frame; 'stretch' forces dimensions."
                )

            if custom_bg_file is not None:
                is_valid_bg, bg_msg = validate_image(custom_bg_file, max_size_bytes=MAX_FILE_SIZE_BYTES)
                if not is_valid_bg:
                    st.error(f"Custom background error: {bg_msg}")
                else:
                    try:
                        bg_pil = Image.open(custom_bg_file)
                        current_composite = apply_custom_background(
                            st.session_state.segmented_rgba,
                            background_image=bg_pil,
                            fit_mode=fit_mode
                        )
                    except Exception as err:
                        st.error(f"Failed to apply custom background: {err}")
            else:
                is_custom_missing = True
                st.info("ℹ️ Upload a background image above to preview custom backdrop compositing.")

        # Clean Two-Column Previews
        view_col1, view_col2 = st.columns(2)

        with view_col1:
            st.markdown("<p style='font-weight: 600; color: #172A3A; margin-bottom: 6px;'>Original Image</p>", unsafe_allow_html=True)
            render_image_preview(
                st.session_state.original_image,
                is_transparent=False,
                caption=f"{st.session_state.original_image.width} × {st.session_state.original_image.height} px"
            )

        with view_col2:
            st.markdown(f"<p style='font-weight: 600; color: #172A3A; margin-bottom: 6px;'>Processed Cutout ({bg_mode})</p>", unsafe_allow_html=True)
            is_transparent_display = (bg_mode == "Transparent") or is_custom_missing
            display_caption = "Transparent Cutout (Awaiting backdrop image)" if is_custom_missing else f"{current_composite.width} × {current_composite.height} px"
            render_image_preview(
                current_composite,
                is_transparent=is_transparent_display,
                caption=display_caption
            )

        # ---------------------------------------------------------------------
        # Downloads Section (Task 3: Direct popup on clicking Download PNG/JPEG)
        # ---------------------------------------------------------------------
        st.markdown("<hr style='margin: 1.5rem 0 1rem 0; border: none; border-top: 1px solid rgba(185, 181, 232, 0.35);'/>", unsafe_allow_html=True)

        dl_col1, dl_col2 = st.columns(2)

        with dl_col1:
            if st.button("📥 Download PNG", type="primary", use_container_width=True, help="Lossless PNG format with full transparency preserved."):
                download_modal(current_composite, export_format="PNG")

        with dl_col2:
            if st.button("📥 Download JPEG", use_container_width=True, help="High-quality 95% JPEG format."):
                download_modal(current_composite, export_format="JPEG")
