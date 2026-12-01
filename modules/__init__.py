"""
SmartCut AI - Modules Package
Provides image preprocessing, validation, AI & user-guided segmentation,
compositing, and output encoding routines.
"""

from .background_remover import (
    get_segmentation_session,
    remove_background,
    refine_alpha_mask,
    fast_guided_filter,
    decontaminate_edge_colors,
    segment_subjects_grabcut,
    get_mobilesam_sessions,
    compute_mobilesam_embedding,
    segment_point_mobilesam,
    combine_point_masks,
    create_mask_overlay,
    SegmentationError,
)
from .image_processor import (
    validate_image,
    preprocess_image,
    apply_solid_background,
    apply_custom_background,
    encode_image_to_bytes,
    sanitize_filename,
    ImageValidationError,
    ImageProcessingError,
    MAX_FILE_SIZE_BYTES,
    SUPPORTED_FORMATS,
)

__all__ = [
    "get_segmentation_session",
    "remove_background",
    "refine_alpha_mask",
    "fast_guided_filter",
    "decontaminate_edge_colors",
    "segment_subjects_grabcut",
    "get_mobilesam_sessions",
    "compute_mobilesam_embedding",
    "segment_point_mobilesam",
    "combine_point_masks",
    "create_mask_overlay",
    "SegmentationError",
    "validate_image",
    "preprocess_image",
    "apply_solid_background",
    "apply_custom_background",
    "encode_image_to_bytes",
    "sanitize_filename",
    "ImageValidationError",
    "ImageProcessingError",
    "MAX_FILE_SIZE_BYTES",
    "SUPPORTED_FORMATS",
]
