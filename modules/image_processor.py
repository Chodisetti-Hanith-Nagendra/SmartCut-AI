"""
Image Processing Module
Handles input validation, format conversions, EXIF orientation correction,
dimension constraints, backdrop compositing (solid color and custom backdrops),
and in-memory byte stream encoding (PNG & JPEG).
"""

import io
import os
import re
import logging
from pathlib import Path
from typing import Any, Tuple, Union
from PIL import Image, ImageOps, ImageColor, UnidentifiedImageError

logger = logging.getLogger(__name__)

# Constants
MAX_FILE_SIZE_BYTES: int = 15 * 1024 * 1024  # 15 MB
SUPPORTED_FORMATS = {"PNG", "JPEG", "JPG", "WEBP"}
DEFAULT_MAX_DIMENSION: int = 1920


class ImageValidationError(Exception):
    """Raised when an uploaded file fails validation checks."""
    pass


class ImageProcessingError(Exception):
    """Raised when image manipulation, compositing, or encoding fails."""
    pass


def _extract_file_bytes_and_size(file_input: Any) -> Tuple[io.BytesIO, int]:
    """
    Normalizes diverse file input types (bytes, BytesIO, Path, Streamlit UploadedFile)
    into a seekable BytesIO stream and its total byte size.

    Args:
        file_input: Raw file input.

    Returns:
        Tuple[io.BytesIO, int]: (seekable_stream, file_size_in_bytes)
    """
    if isinstance(file_input, bytes):
        return io.BytesIO(file_input), len(file_input)

    if isinstance(file_input, (str, Path)):
        path = Path(file_input)
        if not path.is_file():
            raise ImageValidationError(f"File not found: {file_input}")
        data = path.read_bytes()
        return io.BytesIO(data), len(data)

    if hasattr(file_input, "read"):
        # Handles Streamlit UploadedFile and io.BytesIO
        current_pos = file_input.tell() if hasattr(file_input, "tell") else 0
        data = file_input.read()
        if hasattr(file_input, "seek"):
            file_input.seek(current_pos)
        return io.BytesIO(data), len(data)

    raise ImageValidationError(f"Unsupported file input type: {type(file_input).__name__}")


def validate_image(
    file_input: Any,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES
) -> Tuple[bool, str]:
    """
    Validates file size, MIME format, and integrity to prevent corrupted payloads.

    Supported formats: PNG, JPG, JPEG, WEBP.
    File size ceiling: 15 MB.

    Args:
        file_input: File bytes, file-like object, or file path.
        max_size_bytes (int): Maximum allowable file size in bytes (default 15MB).

    Returns:
        Tuple[bool, str]: (is_valid, status_or_error_message)
    """
    try:
        stream, file_size = _extract_file_bytes_and_size(file_input)
    except Exception as exc:
        return False, f"Invalid input source: {exc}"

    # 1. File size boundary check
    if file_size == 0:
        return False, "Uploaded file is empty (0 bytes)."

    if file_size > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        actual_mb = file_size / (1024 * 1024)
        return False, f"File size ({actual_mb:.2f} MB) exceeds maximum limit of {max_mb:.0f} MB."

    # 2. Format & corruption verification
    try:
        stream.seek(0)
        with Image.open(stream) as img:
            img_format = (img.format or "").upper()
            if img_format not in SUPPORTED_FORMATS:
                return (
                    False,
                    f"Unsupported format '{img_format}'. Allowed formats: PNG, JPG, JPEG, WEBP."
                )
            # Verify internal image structure integrity
            img.verify()
    except UnidentifiedImageError:
        return False, "File is not a valid or recognizable image."
    except Exception as exc:
        return False, f"Image file is corrupted or unreadable: {exc}"

    return True, "Image is valid."


def preprocess_image(
    file_input_or_image: Any,
    max_dimension: int = DEFAULT_MAX_DIMENSION
) -> Image.Image:
    """
    Loads, normalizes, and preprocesses an image for segmentation:
    1. Resolves mobile camera EXIF rotation tags.
    2. Converts color mode (preserves transparency if present, else RGB).
    3. Proportionally downscales images exceeding `max_dimension` to optimize memory & inference latency.

    Args:
        file_input_or_image: PIL Image, bytes, file path, or file-like object.
        max_dimension (int): Maximum allowable width or height (default: 1920px).

    Returns:
        Image.Image: Preprocessed PIL Image (RGB or RGBA).

    Raises:
        ImageProcessingError: If loading or preprocessing fails.
    """
    try:
        if isinstance(file_input_or_image, Image.Image):
            image = file_input_or_image.copy()
        else:
            stream, _ = _extract_file_bytes_and_size(file_input_or_image)
            stream.seek(0)
            image = Image.open(stream)
            image.load()

        # 1. Correct EXIF orientation (common in smartphone captures)
        image = ImageOps.exif_transpose(image)

        # 2. Normalize color space
        if image.mode in ("RGBA", "LA") or (
            image.mode == "P" and "transparency" in image.info
        ):
            image = image.convert("RGBA")
        else:
            image = image.convert("RGB")

        # 3. Proportional downscaling if exceeding max_dimension
        width, height = image.size
        max_current = max(width, height)
        if max_current > max_dimension:
            scale = max_dimension / max_current
            new_width = max(1, int(round(width * scale)))
            new_height = max(1, int(round(height * scale)))
            logger.info(
                "Downscaling image proportionally from (%d, %d) to (%d, %d)",
                width, height, new_width, new_height
            )
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        return image

    except Exception as exc:
        logger.error("Preprocessing error: %s", exc)
        raise ImageProcessingError(f"Failed to preprocess image: {exc}") from exc


def apply_solid_background(
    foreground_rgba: Image.Image,
    hex_color: str = "#FFFFFF"
) -> Image.Image:
    """
    Composites a transparent foreground onto a solid-colored backdrop canvas.
    Preserves anti-aliased edge alpha blending and returns a clean RGB composite.

    Args:
        foreground_rgba (Image.Image): Segmented foreground image in RGBA mode.
        hex_color (str): Hex color code (e.g. '#FFFFFF', '#000000', '#3B82F6').

    Returns:
        Image.Image: Composited RGB image.

    Raises:
        ImageProcessingError: If compositing or color parsing fails.
    """
    if not isinstance(foreground_rgba, Image.Image):
        raise ImageProcessingError("Foreground must be a valid PIL Image.")

    try:
        rgb_color = ImageColor.getrgb(hex_color)
    except ValueError as exc:
        raise ImageProcessingError(f"Invalid color specification '{hex_color}': {exc}") from exc

    try:
        fg = foreground_rgba if foreground_rgba.mode == "RGBA" else foreground_rgba.convert("RGBA")
        # Create solid RGBA canvas matching foreground dimensions
        canvas = Image.new("RGBA", fg.size, rgb_color + (255,))
        # High-precision alpha composite
        composite = Image.alpha_composite(canvas, fg)
        return composite.convert("RGB")
    except Exception as exc:
        raise ImageProcessingError(f"Failed to apply solid background: {exc}") from exc


def apply_custom_background(
    foreground_rgba: Image.Image,
    background_image: Image.Image,
    fit_mode: str = "cover"
) -> Image.Image:
    """
    Resizes background image to match foreground dimensions and blends foreground over it.
    Preserves foreground transparency without distortion.

    Args:
        foreground_rgba (Image.Image): Segmented foreground in RGBA mode.
        background_image (Image.Image): Custom background image.
        fit_mode (str): 'cover' (crops background proportionally) or 'stretch' (direct resize).

    Returns:
        Image.Image: Composited RGB image.

    Raises:
        ImageProcessingError: If inputs are invalid or blending fails.
    """
    if not isinstance(foreground_rgba, Image.Image) or not isinstance(background_image, Image.Image):
        raise ImageProcessingError("Both foreground and background must be PIL Images.")

    try:
        fg = foreground_rgba if foreground_rgba.mode == "RGBA" else foreground_rgba.convert("RGBA")
        bg = background_image.convert("RGB")

        # Resize background to match foreground frame
        if fit_mode == "stretch":
            bg_fitted = bg.resize(fg.size, Image.Resampling.LANCZOS)
        else:
            # Default 'cover': maintains aspect ratio and crops center to fill foreground frame
            bg_fitted = ImageOps.fit(bg, fg.size, method=Image.Resampling.LANCZOS)

        bg_rgba = bg_fitted.convert("RGBA")
        composite = Image.alpha_composite(bg_rgba, fg)
        return composite.convert("RGB")
    except Exception as exc:
        raise ImageProcessingError(f"Failed to apply custom background: {exc}") from exc


def encode_image_to_bytes(
    image: Image.Image,
    format: str = "PNG",
    quality: int = 95
) -> bytes:
    """
    Encodes a PIL image into downloadable in-memory bytes.

    - PNG format: Preserves full RGBA transparency.
    - JPEG format: Flattens transparency onto white canvas to avoid black artifacts.

    Args:
        image (Image.Image): PIL Image to encode.
        format (str): 'PNG' or 'JPEG' (case-insensitive).
        quality (int): Compression quality for JPEG (1-100, default: 95).

    Returns:
        bytes: Binary image payload suitable for download buttons or file streaming.

    Raises:
        ImageProcessingError: If format is unsupported or encoding fails.
    """
    if not isinstance(image, Image.Image):
        raise ImageProcessingError("Expected a PIL Image instance for encoding.")

    fmt = format.upper()
    buffer = io.BytesIO()

    try:
        if fmt in ("JPEG", "JPG"):
            # Ensure no transparent pixels when saving JPEG
            if image.mode in ("RGBA", "LA") or (
                image.mode == "P" and "transparency" in image.info
            ):
                rgba = image.convert("RGBA")
                white_canvas = Image.new("RGB", rgba.size, (255, 255, 255))
                white_canvas.paste(rgba, mask=rgba.split()[3])
                export_img = white_canvas
            else:
                export_img = image.convert("RGB")

            export_img.save(buffer, format="JPEG", quality=quality, optimize=True)

        elif fmt == "PNG":
            image.save(buffer, format="PNG", optimize=True)

        else:
            raise ImageProcessingError(f"Unsupported output format: '{format}'. Choose 'PNG' or 'JPEG'.")

        return buffer.getvalue()

    except Exception as exc:
        raise ImageProcessingError(f"Failed to encode image to {fmt}: {exc}") from exc


def sanitize_filename(filename: Any, fallback: str = "smartcut") -> str:
    """
    Sanitizes a user-specified or upload filename by:
    1. Extracting the base filename stem and stripping path traversals.
    2. Stripping standard image extensions (.png, .jpg, .jpeg, .webp, .bmp, .gif).
    3. Removing filesystem-illegal characters (< > : " / \\ | ? * and control chars).
    4. Trimming whitespace and trailing dots.
    5. Falling back to `fallback` if the result is empty.

    Args:
        filename: Raw input filename or stem.
        fallback (str): Fallback filename stem if input is empty or invalid (default 'smartcut').

    Returns:
        str: Clean sanitized filename stem suitable for safe saving/downloading.
    """
    if not filename:
        return fallback

    base = os.path.basename(str(filename)).strip()
    if not base:
        return fallback

    # Strip image extension if present
    base = re.sub(r"\.(png|jpe?g|webp|bmp|gif)$", "", base, flags=re.IGNORECASE)

    # Remove illegal characters
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", base).strip()
    cleaned = cleaned.rstrip(". ")

    return cleaned if cleaned else fallback
