"""
AI & User-Guided Background Removal Module
Manages session initialization and inference using:
1. Pretrained U2-Net deep learning segmentation architecture via rembg (Automatic mode).
2. MobileSAM ONNX interactive point-prompt segmentation (CPU execution for group photos).
3. Classical user-guided GrabCut segmentation (OpenCV).
Provides edge-aware mask refinement to solidify foreground details,
preserve original image colors/sharpness, and eliminate halos/artifacts.
"""

import os
import logging
import urllib.request
from pathlib import Path
from typing import Any, Optional, List, Tuple
import cv2
import numpy as np
import scipy.ndimage as ndi
from PIL import Image
import onnxruntime as ort
import rembg
import pymatting

logger = logging.getLogger(__name__)

# Module-level cache for model sessions to prevent reloading weights on every call
_SESSION_CACHE: dict[str, Any] = {}
# Bounded cache for subject ROI embeddings to speed up repeated clicks & Edit Selection
_ROI_EMBEDDING_CACHE: dict[Tuple[Any, ...], np.ndarray] = {}

# MobileSAM local model configuration
MOBILESAM_CACHE_DIR = Path.home() / ".smartcut" / "models" / "mobilesam"
ENCODER_MODEL_NAME = "mobile_sam_image_encoder.onnx"
DECODER_MODEL_NAME = "sam_mask_decoder_multi.onnx"
ENCODER_URL = "https://huggingface.co/Acly/MobileSAM/resolve/main/mobile_sam_image_encoder.onnx"
DECODER_URL = "https://huggingface.co/Acly/MobileSAM/resolve/main/sam_mask_decoder_multi.onnx"


class SegmentationError(Exception):
    """Raised when background removal model initialization or inference fails."""
    pass


def ensure_mobilesam_models() -> Tuple[Path, Path]:
    """
    Verifies that the MobileSAM ONNX encoder and multi-mask decoder exist locally.
    Downloads them automatically from Hugging Face if missing.

    Returns:
        Tuple[Path, Path]: (encoder_path, decoder_path)
    """
    MOBILESAM_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    enc_path = MOBILESAM_CACHE_DIR / ENCODER_MODEL_NAME
    dec_path = MOBILESAM_CACHE_DIR / DECODER_MODEL_NAME

    if not enc_path.exists() or enc_path.stat().st_size < 1_000_000:
        logger.info("Downloading MobileSAM encoder to %s...", enc_path)
        urllib.request.urlretrieve(ENCODER_URL, enc_path)

    if not dec_path.exists() or dec_path.stat().st_size < 1_000_000:
        logger.info("Downloading MobileSAM mask decoder to %s...", dec_path)
        urllib.request.urlretrieve(DECODER_URL, dec_path)

    return enc_path, dec_path


def get_mobilesam_sessions() -> Tuple[Any, Any]:
    """
    Initializes and caches ONNX Runtime inference sessions for MobileSAM encoder and decoder.
    Runs 100% on CPU without requiring PyTorch or torchvision.

    Returns:
        Tuple[ort.InferenceSession, ort.InferenceSession]: (encoder_session, decoder_session)

    Raises:
        SegmentationError: If session initialization fails.
    """
    if "mobilesam_encoder" in _SESSION_CACHE and "mobilesam_decoder" in _SESSION_CACHE:
        return _SESSION_CACHE["mobilesam_encoder"], _SESSION_CACHE["mobilesam_decoder"]

    try:
        enc_path, dec_path = ensure_mobilesam_models()
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = min(8, os.cpu_count() or 4)
        sess_options.inter_op_num_threads = 1

        enc_sess = ort.InferenceSession(
            str(enc_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"]
        )
        dec_sess = ort.InferenceSession(
            str(dec_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"]
        )

        _SESSION_CACHE["mobilesam_encoder"] = enc_sess
        _SESSION_CACHE["mobilesam_decoder"] = dec_sess
        return enc_sess, dec_sess
    except Exception as exc:
        logger.error("Failed to initialize MobileSAM sessions: %s", exc)
        raise SegmentationError(f"Failed to initialize MobileSAM session: {exc}") from exc


def compute_mobilesam_embedding(image: Image.Image) -> Tuple[np.ndarray, float]:
    """
    Precomputes the TinyViT image embedding for an input image using MobileSAM encoder.
    The embedding is computed once per uploaded photograph and reused across all subsequent clicks.

    Args:
        image (Image.Image): Input PIL Image.

    Returns:
        Tuple[np.ndarray, float]: (image_embedding [1, 256, 64, 64], scale_factor)

    Raises:
        SegmentationError: If image is invalid or encoder inference fails.
    """
    if not isinstance(image, Image.Image):
        raise SegmentationError(f"Expected PIL Image, got {type(image).__name__}")

    try:
        enc_sess, _ = get_mobilesam_sessions()
        orig_w, orig_h = image.size
        scale = 1024.0 / max(orig_w, orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))

        resized = image.convert("RGB").resize((new_w, new_h), Image.Resampling.BILINEAR)
        img_np = np.array(resized, dtype=np.float32)

        embedding = enc_sess.run(None, {"input_image": img_np})[0]
        return embedding, scale
    except Exception as exc:
        logger.error("MobileSAM embedding computation failed: %s", exc)
        raise SegmentationError(f"Failed to compute image embedding: {exc}") from exc


def _refine_mobilesam_roi(
    image: Image.Image,
    full_mask: np.ndarray,
    click_coord: Tuple[float, float]
) -> np.ndarray:
    """
    Controlled dual-scale ROI refinement for MobileSAM person segmentation.
    When a subject occupies a smaller region of a high-resolution image, running
    the same MobileSAM ONNX encoder/decoder on a padded subject-centered ROI
    recovers thin arms, wrists, hands, and shoes lost at coarse full-image scale.
    Validates IoU and area bounds against full_mask before fusing to prevent
    adjacent-person or background bleed.
    """
    orig_w, orig_h = image.size
    ys, xs = np.where(full_mask)
    if len(ys) == 0:
        return full_mask

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    bw, bh = x2 - x1 + 1, y2 - y1 + 1

    full_scale = 1024.0 / max(orig_w, orig_h)
    # Wider horizontal padding proportional to subject height ensures outstretched arms/hands fit in ROI
    pad_x = max(80, int(round(bh * 0.14)), int(round(bw * 0.22)))
    pad_y = max(48, int(round(bh * 0.08)))
    rx1 = max(0, x1 - pad_x)
    ry1 = max(0, y1 - pad_y)
    rx2 = min(orig_w, x2 + pad_x)
    ry2 = min(orig_h, y2 + pad_y)

    roi_w, roi_h = rx2 - rx1, ry2 - ry1
    roi_scale = 1024.0 / max(roi_w, roi_h)

    # Skip ROI pass if full-image spatial scale is already close to ROI scale
    if roi_scale <= full_scale * 1.15:
        return full_mask

    enc_sess, dec_sess = get_mobilesam_sessions()
    cache_key = (id(image), image.size, rx1, ry1, rx2, ry2)
    if cache_key in _ROI_EMBEDDING_CACHE:
        roi_emb = _ROI_EMBEDDING_CACHE[cache_key]
    else:
        roi_img = image.crop((rx1, ry1, rx2, ry2))
        new_w = max(1, int(round(roi_w * roi_scale)))
        new_h = max(1, int(round(roi_h * roi_scale)))
        resized = roi_img.convert("RGB").resize((new_w, new_h), Image.Resampling.BILINEAR)
        roi_emb = enc_sess.run(None, {"input_image": np.array(resized, dtype=np.float32)})[0]
        if len(_ROI_EMBEDDING_CACHE) >= 12:
            _ROI_EMBEDDING_CACHE.pop(next(iter(_ROI_EMBEDDING_CACHE)))
        _ROI_EMBEDDING_CACHE[cache_key] = roi_emb

    # Prompt with original click plus 1 safe mid/lower-body anchor (avoids top head overlap)
    cx, cy = click_coord
    pts = [[(float(cx) - rx1) * roi_scale, (float(cy) - ry1) * roi_scale]]
    labels = [1.0]

    eroded = cv2.erode(full_mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    if np.any(eroded):
        eys, exs = np.where(eroded)
        y_mid = int(np.percentile(eys, 65))
        band_xs = exs[np.abs(eys - y_mid) <= 10]
        if len(band_xs) > 0:
            ax, ay = float(np.median(band_xs)), float(y_mid)
            if abs(ax - cx) + abs(ay - cy) > 40:
                pts.append([(ax - rx1) * roi_scale, (ay - ry1) * roi_scale])
                labels.append(1.0)

    def _decode_roi(prompt_pts: list, prompt_lbls: list) -> Optional[np.ndarray]:
        out = dec_sess.run(None, {
            "image_embeddings": roi_emb,
            "point_coords": np.array([prompt_pts], dtype=np.float32),
            "point_labels": np.array([prompt_lbls], dtype=np.float32),
            "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
            "has_mask_input": np.array([0.0], dtype=np.float32),
            "orig_im_size": np.array([roi_h, roi_w], dtype=np.float32),
        })
        masks, ious = out[0][0], out[1][0]
        full_roi_mask = full_mask[ry1:ry2, rx1:rx2]
        full_area = int(np.sum(full_roi_mask))
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        best_c = None
        best_s = -1.0
        for i in [3, 2, 1, 0]:
            cand_bin = cv2.morphologyEx((masks[i] > 0.0).astype(np.uint8), cv2.MORPH_CLOSE, close_kernel).astype(bool)
            area = int(np.sum(cand_bin))
            if area == 0:
                continue
            inter = int(np.sum(cand_bin & full_roi_mask))
            union = int(np.sum(cand_bin | full_roi_mask))
            iou_vs_full = inter / max(1, union)
            area_ratio = area / max(1, full_area)
            if 0.85 <= area_ratio <= 1.22 and iou_vs_full >= 0.82 and float(ious[i]) >= 0.80:
                score = iou_vs_full + 0.1 * float(ious[i]) + (0.02 if i == 3 else 0.0)
                if score > best_s:
                    best_s = score
                    best_c = cand_bin
        return best_c

    best_cand = _decode_roi(pts, labels)
    if best_cand is None:
        return full_mask

    # Fast 2nd decoder-only pass (~80ms, cached roi_emb) if ROI recovered an extended arm tip
    full_roi_mask = full_mask[ry1:ry2, rx1:rx2]
    b_ys, b_xs = np.where(best_cand)
    f_ys, f_xs = np.where(full_roi_mask)
    if len(b_xs) > 0 and len(f_xs) > 0:
        ext_left = int(f_xs.min()) - int(b_xs.min())
        ext_right = int(b_xs.max()) - int(f_xs.max())
        if max(ext_left, ext_right) >= 16:
            eroded_limb = cv2.erode(best_cand.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            lys, lxs = np.where(eroded_limb)
            upper = (lys >= int(b_ys.min()) + 0.15 * bh) & (lys <= int(b_ys.min()) + 0.60 * bh)
            if np.any(upper):
                uys, uxs = lys[upper], lxs[upper]
                tip_idx = int(np.argmin(uxs)) if ext_left >= ext_right else int(np.argmax(uxs))
                tx, ty = float(uxs[tip_idx]), float(uys[tip_idx])
                cand_2 = _decode_roi(
                    pts + [[tx * roi_scale, ty * roi_scale]],
                    labels + [1.0]
                )
                if cand_2 is not None:
                    best_cand = best_cand | cand_2

    refined_full = full_mask.copy()
    # Keep high-confidence ROI mask and only preserve full_mask pixels directly connected to it
    dilated_best = cv2.dilate(best_cand.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    refined_full[ry1:ry2, rx1:rx2] = best_cand | (full_roi_mask & dilated_best)
    return refined_full


def segment_point_mobilesam(
    embedding: np.ndarray,
    orig_size: Tuple[int, int],
    click_coord: Tuple[float, float],
    scale: float,
    max_area_ratio: float = 0.45,
    image: Optional[Image.Image] = None
) -> Optional[np.ndarray]:
    """
    Runs point-prompt mask decoding with MobileSAM to segment an entire person silhouette.
    Takes the precomputed image embedding and a single coordinate click, and infers
    the full body silhouette within ~100 ms on CPU. When `image` is provided, applies
    controlled dual-scale ROI refinement on high-resolution photos to recover thin
    arms, wrists, hands, and shoes without adjacent-person bleed.

    Args:
        embedding (np.ndarray): Precomputed TinyViT image embedding [1, 256, 64, 64].
        orig_size (Tuple[int, int]): (orig_width, orig_height).
        click_coord (Tuple[float, float]): (click_x, click_y) in original image resolution.
        scale (float): Scale factor used when embedding was computed.
        max_area_ratio (float): Maximum allowed area ratio before rejecting as background (default 0.45).
        image (Optional[Image.Image]): Original PIL Image for optional high-res ROI refinement.

    Returns:
        Optional[np.ndarray]: Boolean numpy mask of shape (orig_height, orig_width),
                              or None if click was on background or outside valid bounds.

    Raises:
        SegmentationError: If point prompt inference fails.
    """
    try:
        _, dec_sess = get_mobilesam_sessions()
        orig_w, orig_h = orig_size
        click_x, click_y = click_coord

        if click_x < 0 or click_x >= orig_w or click_y < 0 or click_y >= orig_h:
            return None

        pt_x = float(click_x) * scale
        pt_y = float(click_y) * scale

        inputs = {
            "image_embeddings": embedding,
            "point_coords": np.array([[[pt_x, pt_y]]], dtype=np.float32),
            "point_labels": np.array([[1.0]], dtype=np.float32),
            "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
            "has_mask_input": np.array([0.0], dtype=np.float32),
            "orig_im_size": np.array([orig_h, orig_w], dtype=np.float32)
        }

        out = dec_sess.run(None, inputs)
        masks = out[0][0]  # shape (4, orig_h, orig_w)
        ious = out[1][0]   # shape (4,)
        total_pixels = orig_w * orig_h

        # Morphological closing kernel (7x7 ellipse) bridges neckline gaps and contrast seams
        # between skin and clothing without artificially expanding outer boundaries
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

        cand_map = {}
        for i in [3, 2, 1, 0]:
            raw_bin = (masks[i] > 0.0)
            # Seal sub-pixel interpolation gaps across neck and garment transitions
            bin_m = cv2.morphologyEx(raw_bin.astype(np.uint8), cv2.MORPH_CLOSE, close_kernel).astype(bool)
            area = int(np.sum(bin_m))
            ratio = area / total_pixels
            # Must contain clicked point, have non-trivial size, and not cover full background
            if bin_m[int(click_y), int(click_x)] and ratio <= max_area_ratio and area > 50:
                cand_map[i] = (area, ratio, float(ious[i]), bin_m)

        if not cand_map:
            return None

        selected_mask = None
        # Disambiguate between individual person (Candidate 3) and sub-parts/bleed:
        # Candidate 3 represents the complete person (head + torso + legs).
        # Candidate 2 is a part/instance. It only replaces Candidate 3 if Candidate 3
        # clearly collapsed/bled into background or merged adjacent people:
        # 1. Candidate 3 IoU drops significantly below Candidate 2 (IoU collapse > 0.08)
        # 2. Or Candidate 3 area exploded (> 2.05x Candidate 2) AND Candidate 3 IoU dropped (> 0.03)
        #    AND Candidate 2 already covers the full entity extent (not a sub-garment missing head/legs).
        if 2 in cand_map and 3 in cand_map:
            a2, _, iou2, m2 = cand_map[2]
            a3, _, iou3, m3 = cand_map[3]

            y2, _ = np.where(m2)
            y3, _ = np.where(m3)
            top_diff = (int(np.min(y2)) - int(np.min(y3))) if (len(y2) > 0 and len(y3) > 0) else 0

            c3_bled = (iou3 < iou2 - 0.08) or (a3 > 2.05 * a2 and iou3 < iou2 - 0.03 and top_diff < 15)
            selected_mask = cand_map[2][3] if c3_bled else cand_map[3][3]
        else:
            for pref in [3, 2, 1, 0]:
                if pref in cand_map:
                    selected_mask = cand_map[pref][3]
                    break

        if selected_mask is None:
            return None

        if image is not None:
            selected_mask = _refine_mobilesam_roi(image, selected_mask, click_coord)

        return selected_mask

    except Exception as exc:
        logger.error("MobileSAM point decoding error: %s", exc)
        raise SegmentationError(f"Point-prompt segmentation failed: {exc}") from exc


def _build_mobilesam_alpha(combined_mask: np.ndarray) -> Image.Image:
    """
    Dedicated alpha-mask builder for MobileSAM manual selections.
    Keeps manual segmentation independent of U2-Net's global speckle threshold
    so legitimate thin hands, fingers, and limbs are never deleted, while
    preserving real background loops (arm-body gaps) and crisp anti-aliased edges.
    """
    mask_bool = combined_mask.astype(bool)

    # 1. Remove only tiny isolated 1-16px noise specks; never drop hands/fingers
    labeled, num_features = ndi.label(mask_bool)
    if num_features > 1:
        sizes = ndi.sum(mask_bool, labeled, range(1, num_features + 1))
        keep_labels = [i + 1 for i, s in enumerate(sizes) if s > 16]
        if keep_labels:
            mask_bool = np.isin(labeled, keep_labels)

    # 2. Fill only tiny internal pinholes (<= 200 px) so real arm-body loops stay open
    holes = ndi.binary_fill_holes(mask_bool) ^ mask_bool
    if np.any(holes):
        labeled_holes, num_holes = ndi.label(holes)
        if num_holes > 0:
            hole_sizes = ndi.sum(holes, labeled_holes, range(1, num_holes + 1))
            fill_labels = [i + 1 for i, s in enumerate(hole_sizes) if s <= 200]
            if fill_labels:
                mask_bool = mask_bool | np.isin(labeled_holes, fill_labels)

    # 3. Crisp 0.45px boundary anti-aliasing without eroding thin limbs or interior
    mask_f = mask_bool.astype(np.float32)
    smooth = ndi.gaussian_filter(mask_f, sigma=0.45)
    interior_core = cv2.erode(mask_bool.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    alpha_f = np.where(interior_core, 1.0, smooth)
    alpha_f = np.where(alpha_f < 0.04, 0.0, alpha_f)
    alpha_uint8 = (np.clip(alpha_f, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(alpha_uint8, mode="L")


def combine_point_masks(
    image: Image.Image,
    masks: List[np.ndarray]
) -> Image.Image:
    """
    Combines individual person masks into a single foreground cutout:
    1. Computes logical union of all selected binary masks.
    2. Builds a MobileSAM-specific anti-aliased alpha mask without U2-Net's global
       speckle threshold so thin limbs, hands, and fingers are preserved intact.
    3. Preserves original foreground RGB color data and sharpness 100% via putalpha().

    Args:
        image (Image.Image): Original input PIL Image.
        masks (List[np.ndarray]): List of boolean masks of shape (H, W).

    Returns:
        Image.Image: RGBA image with selected persons opaque and background transparent.

    Raises:
        SegmentationError: If image is invalid or mask list is empty.
    """
    if not isinstance(image, Image.Image):
        raise SegmentationError(f"Expected PIL Image, got {type(image).__name__}")

    if not masks:
        raise SegmentationError("At least one person mask must be provided to combine.")

    try:
        orig_w, orig_h = image.size
        combined_mask = np.zeros((orig_h, orig_w), dtype=bool)
        for m in masks:
            combined_mask = combined_mask | m

        alpha_mask = _build_mobilesam_alpha(combined_mask)

        # Preserve original RGB bit-exact without premultiplication or blur
        result = image.convert("RGB").copy()
        result.putalpha(alpha_mask)
        return result

    except Exception as exc:
        logger.error("Failed to combine point masks: %s", exc)
        raise SegmentationError(f"Failed to combine subject masks: {exc}") from exc


def create_mask_overlay(
    image: Image.Image,
    masks: List[np.ndarray]
) -> Image.Image:
    """
    Renders semi-transparent silhouette overlays with distinct colors and 2px borders
    for each selected person on the photograph.

    Color palette:
      1: Teal (#65D6C0)
      2: Lavender (#B9B5E8)
      3: Amber (#FFB088)
      4: Sky (#88CCEE)

    Args:
        image (Image.Image): Base input PIL Image.
        masks (List[np.ndarray]): List of boolean masks of shape (H, W).

    Returns:
        Image.Image: RGBA image with colored silhouette overlays.
    """
    overlay_np = np.array(image.convert("RGBA"))

    fill_palette = [
        (101, 214, 192, 110),  # Teal tint
        (185, 181, 232, 120),  # Lavender tint
        (255, 176, 136, 110),  # Amber tint
        (136, 204, 238, 110),  # Sky tint
    ]
    border_palette = [
        (18, 138, 115, 240),   # Darker teal border
        (100, 95, 175, 240),   # Darker lavender border
        (210, 115, 30, 240),   # Darker amber border
        (35, 120, 200, 240),   # Darker sky border
    ]

    for idx, mask in enumerate(masks):
        fill_c = fill_palette[idx % len(fill_palette)]
        border_c = border_palette[idx % len(border_palette)]

        ys, xs = np.where(mask > 0)
        if len(ys) == 0:
            continue

        y1, y2 = max(0, int(ys.min()) - 2), min(overlay_np.shape[0], int(ys.max()) + 3)
        x1, x2 = max(0, int(xs.min()) - 2), min(overlay_np.shape[1], int(xs.max()) + 3)
        sub_mask = mask[y1:y2, x1:x2] > 0
        sub_ov = overlay_np[y1:y2, x1:x2]

        tint_rgb = np.array(fill_c[:3], dtype=np.float32)
        alpha = fill_c[3] / 255.0
        sub_ov[sub_mask, :3] = (sub_ov[sub_mask, :3] * (1.0 - alpha) + tint_rgb * alpha).astype(np.uint8)

        # 2px contour border on tight ROI slice
        contours, _ = cv2.findContours(sub_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(sub_ov, contours, -1, border_c, thickness=2)

    return Image.fromarray(overlay_np, mode="RGBA")


def get_segmentation_session(model_name: str = "u2net") -> Any:
    """
    Initializes and caches a rembg OnnxRuntime inference session.
    Using session caching avoids reloading model weights on every request.

    Args:
        model_name (str): Name of the pretrained model (default: 'u2net').

    Returns:
        Any: Cached rembg BaseSession instance.

    Raises:
        SegmentationError: If the session fails to initialize.
    """
    if model_name in _SESSION_CACHE:
        return _SESSION_CACHE[model_name]

    try:
        logger.info("Initializing rembg session for model: %s", model_name)
        session = rembg.new_session(model_name)
        _SESSION_CACHE[model_name] = session
        return session
    except Exception as exc:
        logger.error("Failed to initialize session for '%s': %s", model_name, exc)
        raise SegmentationError(
            f"Failed to initialize U2-Net session for '{model_name}': {exc}"
        ) from exc


def fast_guided_filter(
    guide_rgb: np.ndarray,
    mask: np.ndarray,
    radius: int = 2,
    eps: float = 1e-3
) -> np.ndarray:
    """
    Fast edge-preserving Guided Filter using integral box filters.
    Transfers edge alignments from RGB guide to alpha mask in O(1) time per pixel.
    Preserves fine hair strands, fingers, and sharp fabric borders while smoothing
    flat regions without global blur or halo artifacts.

    Args:
        guide_rgb (np.ndarray): Guide image (H, W, 3) or (H, W) uint8 or float32.
        mask (np.ndarray): Input alpha mask (H, W) float32 in [0, 1].
        radius (int): Local window radius (default: 2, corresponds to 5x5 box).
        eps (float): Regularization parameter penalizing large variance (default: 1e-3).

    Returns:
        np.ndarray: Refined edge-aligned alpha mask (H, W) float32 in [0, 1].
    """
    if guide_rgb.ndim == 3:
        guide = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    else:
        guide = guide_rgb.astype(np.float32) / 255.0

    mask_f = mask.astype(np.float32)
    ksize = (2 * radius + 1, 2 * radius + 1)

    mean_I = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(mask_f, cv2.CV_32F, ksize)
    mean_Ip = cv2.boxFilter(guide * mask_f, cv2.CV_32F, ksize)
    cov_Ip = mean_Ip - mean_I * mean_p

    mean_II = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    var_I = mean_II - mean_I * mean_I

    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I

    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)

    q = mean_a * guide + mean_b
    return np.clip(q, 0.0, 1.0)


def decontaminate_edge_colors(
    image: Image.Image,
    alpha: Image.Image,
    core_threshold: float = 0.92,
    edge_threshold: float = 0.05
) -> Image.Image:
    """
    Eliminates color fringing and white/black halos along subject boundaries.
    Unmixes background color from semi-transparent edge pixels using multi-level
    foreground estimation while preserving 100% bit-exact original image RGB values
    on all confident foreground interior pixels (alpha >= core_threshold).

    Args:
        image (Image.Image): Input PIL Image (RGB or RGBA).
        alpha (Image.Image): Refined alpha mask in 'L' mode.
        core_threshold (float): Alpha threshold above which original RGB is preserved bit-exact (default: 0.92).
        edge_threshold (float): Minimum alpha threshold for edge decontamination (default: 0.05).

    Returns:
        Image.Image: Color-decontaminated RGB PIL Image.
    """
    base_rgb = image.convert("RGB")
    img_np = np.asarray(base_rgb)
    alpha_np = np.asarray(alpha.convert("L"))

    core_val = int(core_threshold * 255)
    edge_val = int(edge_threshold * 255)

    # Check if there are any semi-transparent edge pixels
    has_edge_pixels = np.any((alpha_np > edge_val) & (alpha_np < core_val))
    if not has_edge_pixels:
        return base_rgb

    try:
        img_f = img_np.astype(np.float64) / 255.0
        alpha_f = alpha_np.astype(np.float64) / 255.0

        fg_f = pymatting.estimate_foreground_ml(img_f, alpha_f)
        fg_np = np.clip(fg_f * 255.0, 0.0, 255.0).round().astype(np.uint8)

        # Guarantee 100% bit-exact preservation of original RGB details on core foreground
        core_mask = alpha_np >= core_val
        fg_np[core_mask] = img_np[core_mask]

        return Image.fromarray(fg_np, mode="RGB")
    except Exception as exc:
        logger.warning("Foreground color decontamination fell back to original RGB: %s", exc)
        return base_rgb


def refine_alpha_mask(
    raw_mask: Image.Image,
    guide_image: Optional[Image.Image] = None
) -> Image.Image:
    """
    Performs boundary-specific edge refinement on raw segmentation masks:
    1. Selectively fills internal shadow voids and low-confidence pockets in
       clothing/hair without filling genuine background openings (e.g. arm-body loops).
    2. Filters out isolated speckle noise and artifacts in the background.
    3. Aligns mask boundaries with RGB image features using an edge-preserving
       Guided Filter when guide_image is provided, preserving thin hair strands and
       finger contours without excessive feathering or blurring.

    Args:
        raw_mask (Image.Image): Grayscale mask predicted by U2-Net, MobileSAM, or GrabCut.
        guide_image (Optional[Image.Image]): Original RGB photograph used as edge guide.

    Returns:
        Image.Image: Refined single-channel 'L' mode alpha mask.
    """
    mask_np = np.asarray(raw_mask.convert("L"))
    mask_f = mask_np.astype(np.float32) / 255.0

    # 1. Filter out isolated speckle noise in background first
    labeled, num_features = ndi.label(mask_f > 0.08)
    if num_features > 0:
        sizes = ndi.sum(mask_f > 0.08, labeled, range(1, num_features + 1))
        min_size = max(40, int(0.0008 * mask_np.size))
        keep_labels = set(np.where(sizes >= min_size)[0] + 1)
        valid_mask = np.isin(labeled, list(keep_labels))
        mask_f = mask_f * valid_mask

    # 2. Size-aware selective hole filling for core foreground (prevents translucent clothes and
    #    hollow body parts while preserving real background loops like arm-body gaps and leg gaps)
    core = mask_f > 0.65
    holes = ndi.binary_fill_holes(core) ^ core
    if np.any(holes):
        labeled_holes, num_holes = ndi.label(holes)
        if num_holes > 0:
            hole_sizes = ndi.sum(holes, labeled_holes, range(1, num_holes + 1))
            max_fill_area = min(1500, max(400, int(0.005 * mask_np.size)))
            fill_labels = [i + 1 for i, s in enumerate(hole_sizes) if s <= max_fill_area]
            if fill_labels:
                small_holes = np.isin(labeled_holes, fill_labels)
                core_filled = core | small_holes
            else:
                core_filled = core
        else:
            core_filled = core
    else:
        core_filled = core

    # 3. Boundary refinement: Guided filtering when guide_image is available, else Gaussian fallback
    if guide_image is not None:
        guide_np = np.asarray(guide_image.convert("RGB"))
        if guide_np.shape[:2] != mask_np.shape[:2]:
            guide_np = cv2.resize(
                guide_np,
                (mask_np.shape[1], mask_np.shape[0]),
                interpolation=cv2.INTER_LINEAR
            )
        aligned_mask = fast_guided_filter(guide_np, mask_f, radius=2, eps=1e-3)
        # Suppress tiny background noise (< 0.02)
        final_alpha = np.where(aligned_mask < 0.02, 0.0, aligned_mask)
        # Guarantee confident interior is 100% solid
        final_alpha = np.maximum(final_alpha, core_filled.astype(np.float32))
    else:
        smooth_mask = ndi.gaussian_filter(mask_f, sigma=0.7)
        low_thresh = 0.05
        high_thresh = 0.85
        stretched = np.clip((smooth_mask - low_thresh) / (high_thresh - low_thresh), 0.0, 1.0)
        final_alpha = np.maximum(stretched, core_filled.astype(np.float32))

    final_uint8 = (np.clip(final_alpha, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(final_uint8, mode="L")


def remove_background(
    image: Image.Image,
    session: Optional[Any] = None,
    alpha_matting: bool = False,
    **kwargs: Any
) -> Image.Image:
    """
    Executes automatic foreground segmentation via U2-Net and generates an RGBA image
    with transparent background.
    Preserves original foreground RGB color data and sharpness 100% on the subject interior
    while eliminating halo and background color bleed on edge pixels.

    Args:
        image (Image.Image): Input PIL Image.
        session (Optional[Any]): Cached rembg session for fast inference.
                                 If None, default cached U2-Net session is used.
        alpha_matting (bool): Flag to apply fine edge boundary matting for intricate hair/fur.
        **kwargs: Additional parameters forwarded to segmentation prediction.

    Returns:
        Image.Image: Segmented PIL Image in RGBA mode with transparency.

    Raises:
        SegmentationError: If input is invalid or inference fails.
    """
    if not isinstance(image, Image.Image):
        raise SegmentationError(
            f"Expected PIL Image instance, got {type(image).__name__}"
        )

    if session is None:
        session = get_segmentation_session("u2net")

    try:
        base_rgb = image.convert("RGB")

        if alpha_matting:
            erode_size = kwargs.pop("alpha_matting_erode_size", 4)
            output = rembg.remove(
                image,
                session=session,
                alpha_matting=True,
                alpha_matting_erode_size=erode_size,
                **kwargs
            )
            if output.mode != "RGBA":
                output = output.convert("RGBA")

            alpha = output.split()[3]
            refined_alpha = refine_alpha_mask(alpha, guide_image=base_rgb)
            decon_rgb = decontaminate_edge_colors(base_rgb, refined_alpha)

            result = decon_rgb.copy()
            result.putalpha(refined_alpha)
            return result
        else:
            masks = session.predict(image, **kwargs)
            raw_mask = masks[0]
            refined_alpha = refine_alpha_mask(raw_mask, guide_image=base_rgb)
            decon_rgb = decontaminate_edge_colors(base_rgb, refined_alpha)

            result = decon_rgb.copy()
            result.putalpha(refined_alpha)
            return result

    except Exception as exc:
        logger.error("Background removal inference error: %s", exc)
        raise SegmentationError(f"Background removal failed: {exc}") from exc


def segment_subjects_grabcut(
    image: Image.Image,
    subject_boxes: List[Tuple[int, int, int, int]],
    bg_margins: Tuple[int, int, int, int] = (10, 10, 10, 10),
    iter_count: int = 5
) -> Image.Image:
    """
    Executes user-guided interactive segmentation using classical OpenCV GrabCut.
    Specifically designed for group photographs and multi-subject isolation where
    automatic salient object detection models may only isolate a single prominent individual.

    Args:
        image (Image.Image): Input PIL Image.
        subject_boxes (List[Tuple[int, int, int, int]]): Bounding boxes (x1, y1, x2, y2)
                                                         marking foreground subjects to preserve.
        bg_margins (Tuple[int, int, int, int]): Pixels along outer boundaries (top, bottom, left, right)
                                                marked as definite background.
        iter_count (int): Number of GrabCut graph cut optimization iterations (default: 5).

    Returns:
        Image.Image: RGBA PIL image with isolated subjects and transparent background.

    Raises:
        SegmentationError: If input is invalid or GrabCut execution fails.
    """
    if not isinstance(image, Image.Image):
        raise SegmentationError(f"Expected PIL Image, got {type(image).__name__}")

    if not subject_boxes:
        raise SegmentationError("At least one subject bounding region must be specified.")

    try:
        img_rgb = image.convert("RGB")
        img_np = np.array(img_rgb)
        h, w = img_np.shape[:2]

        # Initialize mask with Probable Background
        mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)

        # Apply outer definite background margins
        top_m, btm_m, left_m, right_m = bg_margins
        if top_m > 0:
            mask[:min(h, top_m), :] = cv2.GC_BGD
        if btm_m > 0:
            mask[max(0, h - btm_m):, :] = cv2.GC_BGD
        if left_m > 0:
            mask[:, :min(w, left_m)] = cv2.GC_BGD
        if right_m > 0:
            mask[:, max(0, w - right_m):] = cv2.GC_BGD

        # Mark all subject regions as Probable Foreground
        for (x1, y1, x2, y2) in subject_boxes:
            x1_c, x2_c = max(0, min(w, x1)), max(0, min(w, x2))
            y1_c, y2_c = max(0, min(h, y1)), max(0, min(h, y2))
            if x2_c > x1_c and y2_c > y1_c:
                mask[y1_c:y2_c, x1_c:x2_c] = cv2.GC_PR_FGD

        bgd_model = np.zeros((1, 65), np.float64)
        fgd_model = np.zeros((1, 65), np.float64)

        cv2.grabCut(img_np, mask, None, bgd_model, fgd_model, iter_count, cv2.GC_INIT_WITH_MASK)

        # Foreground pixels are GC_FGD (1) or GC_PR_FGD (3)
        fg_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)

        # Morphological closing to seal internal gaps
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)

        raw_mask_pil = Image.fromarray(fg_mask, mode="L")
        refined_alpha = refine_alpha_mask(raw_mask_pil, guide_image=img_rgb)
        decon_rgb = decontaminate_edge_colors(img_rgb, refined_alpha)

        result = decon_rgb.copy()
        result.putalpha(refined_alpha)
        return result

    except Exception as exc:
        logger.error("GrabCut user-guided segmentation failed: %s", exc)
        raise SegmentationError(f"User-guided segmentation failed: {exc}") from exc
