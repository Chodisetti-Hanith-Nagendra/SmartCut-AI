"""
SmartCut AI - Backend Unit & Integration Tests
Validates image validation, preprocessing, U2-Net deep learning inference,
transparency handling, background replacement (color & image), and byte encoding.
"""

import io
import unittest
import numpy as np
from PIL import Image, ImageDraw

from modules.background_remover import (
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
from modules.image_processor import (
    validate_image,
    preprocess_image,
    apply_solid_background,
    apply_custom_background,
    encode_image_to_bytes,
    sanitize_filename,
    ImageValidationError,
    ImageProcessingError,
)


class TestImageValidation(unittest.TestCase):
    """Tests file size, format checks, and corruption detection."""

    def _create_synthetic_image_bytes(self, format: str = "PNG", size=(100, 100), color="red") -> bytes:
        img = Image.new("RGB", size, color=color)
        buf = io.BytesIO()
        img.save(buf, format=format)
        return buf.getvalue()

    def test_valid_png_format(self):
        data = self._create_synthetic_image_bytes("PNG")
        is_valid, msg = validate_image(data)
        self.assertTrue(is_valid, f"Expected PNG to be valid, got: {msg}")

    def test_valid_jpeg_format(self):
        data = self._create_synthetic_image_bytes("JPEG")
        is_valid, msg = validate_image(data)
        self.assertTrue(is_valid, f"Expected JPEG to be valid, got: {msg}")

    def test_valid_webp_format(self):
        data = self._create_synthetic_image_bytes("WEBP")
        is_valid, msg = validate_image(data)
        self.assertTrue(is_valid, f"Expected WEBP to be valid, got: {msg}")

    def test_unsupported_format(self):
        # BMP is not in the allowed list (PNG, JPG, JPEG, WEBP)
        data = self._create_synthetic_image_bytes("BMP")
        is_valid, msg = validate_image(data)
        self.assertFalse(is_valid)
        self.assertIn("Unsupported format", msg)

    def test_corrupted_image_bytes(self):
        corrupt_data = b"\x89PNG\r\n\x1a\nCorruptedDataHere1234567890"
        is_valid, msg = validate_image(corrupt_data)
        self.assertFalse(is_valid)
        self.assertTrue("corrupted" in msg.lower() or "not a valid" in msg.lower())

    def test_empty_file_bytes(self):
        is_valid, msg = validate_image(b"")
        self.assertFalse(is_valid)
        self.assertIn("empty", msg.lower())

    def test_file_size_limit_exceeded(self):
        # Create a small image but set max_size to a very small threshold
        data = self._create_synthetic_image_bytes("PNG", size=(500, 500))
        is_valid, msg = validate_image(data, max_size_bytes=len(data) // 2)
        self.assertFalse(is_valid)
        self.assertIn("exceeds maximum limit", msg)


class TestImagePreprocessing(unittest.TestCase):
    """Tests proportional resizing, color space conversions, and EXIF handling."""

    def test_proportional_downscaling_large_image(self):
        # Create image exceeding 1920px max dimension
        large_img = Image.new("RGB", (3840, 2160), color="blue")
        preprocessed = preprocess_image(large_img, max_dimension=1920)
        self.assertEqual(preprocessed.width, 1920)
        self.assertEqual(preprocessed.height, 1080)

    def test_image_within_bounds_retains_dimensions(self):
        normal_img = Image.new("RGB", (800, 600), color="green")
        preprocessed = preprocess_image(normal_img, max_dimension=1920)
        self.assertEqual(preprocessed.size, (800, 600))

    def test_color_mode_normalization(self):
        # Grayscale 'L' mode should normalize to 'RGB'
        gray_img = Image.new("L", (100, 100), color=128)
        preprocessed = preprocess_image(gray_img)
        self.assertEqual(preprocessed.mode, "RGB")

        # RGBA mode should retain 'RGBA'
        rgba_img = Image.new("RGBA", (100, 100), color=(255, 0, 0, 128))
        preprocessed = preprocess_image(rgba_img)
        self.assertEqual(preprocessed.mode, "RGBA")


class TestAIBackgroundRemoval(unittest.TestCase):
    """Tests actual U2-Net deep learning segmentation inference and transparency."""

    @classmethod
    def setUpClass(cls):
        # Create a high-contrast synthetic test image (white canvas with red circle subject)
        cls.test_image = Image.new("RGB", (300, 300), color="white")
        draw = ImageDraw.Draw(cls.test_image)
        # Draw prominent circle subject in the center
        draw.ellipse([60, 60, 240, 240], fill="red", outline="darkred")

    def test_session_caching(self):
        s1 = get_segmentation_session("u2net")
        s2 = get_segmentation_session("u2net")
        self.assertIs(s1, s2, "Expected session instance to be cached and identical.")

    def test_u2net_actual_inference_and_transparency(self):
        output = remove_background(self.test_image)

        # 1. Output must be PIL Image
        self.assertIsInstance(output, Image.Image)

        # 2. Dimensions must be preserved
        self.assertEqual(output.size, (300, 300))

        # 3. Mode must strictly be RGBA
        self.assertEqual(output.mode, "RGBA")

        # 4. Verify alpha matte transparency
        alpha = output.split()[3]
        alpha_arr = np.array(alpha)

        # The image must contain both transparent areas (<50) and opaque subject areas (>200)
        min_alpha = int(np.min(alpha_arr))
        max_alpha = int(np.max(alpha_arr))

        self.assertLess(min_alpha, 50, f"Expected transparent background pixels, got min alpha: {min_alpha}")
        self.assertGreater(max_alpha, 200, f"Expected opaque foreground pixels, got max alpha: {max_alpha}")

    def test_invalid_input_raises_segmentation_error(self):
        with self.assertRaises(SegmentationError):
            remove_background("not-a-valid-image-object")  # type: ignore


class TestGuidedGrabCutSegmentation(unittest.TestCase):
    """Tests user-guided OpenCV GrabCut segmentation for multi-subject and group photos."""

    def setUp(self):
        # Create synthetic 2-subject image (e.g. 2 people on contrasting background)
        self.img = Image.new("RGB", (600, 400), (220, 230, 240))
        draw = ImageDraw.Draw(self.img)
        # Person 1 (left)
        draw.ellipse([80, 50, 180, 160], fill=(220, 180, 150))
        draw.polygon([(50, 400), (50, 180), (80, 160), (180, 160), (210, 180), (210, 400)], fill=(30, 60, 120))
        # Person 2 (right)
        draw.ellipse([420, 60, 520, 170], fill=(210, 175, 145))
        draw.polygon([(390, 400), (390, 190), (420, 170), (520, 170), (550, 190), (550, 400)], fill=(120, 30, 40))

        self.boxes = [(40, 40, 220, 400), (380, 50, 560, 400)]

    def test_grabcut_multi_subject_segmentation(self):
        output = segment_subjects_grabcut(self.img, self.boxes)

        self.assertIsInstance(output, Image.Image)
        self.assertEqual(output.mode, "RGBA")
        self.assertEqual(output.size, (600, 400))

        arr = np.array(output)
        # Person 1 center should be solid foreground
        self.assertEqual(arr[250, 130, 3], 255)
        # Person 2 center should be solid foreground
        self.assertEqual(arr[250, 470, 3], 255)
        # Background space between both people should be transparent
        self.assertEqual(arr[250, 300, 3], 0)

    def test_grabcut_invalid_inputs_raise_error(self):
        with self.assertRaises(SegmentationError):
            segment_subjects_grabcut("not-an-image", self.boxes)  # type: ignore

        with self.assertRaises(SegmentationError):
            segment_subjects_grabcut(self.img, [])


class TestBackgroundReplacement(unittest.TestCase):
    """Tests compositing on solid colors and custom backdrop images."""

    def setUp(self):
        # Create synthetic RGBA foreground: central circle is opaque, corners transparent
        self.fg = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
        draw = ImageDraw.Draw(self.fg)
        draw.rectangle([50, 50, 150, 150], fill=(255, 0, 0, 255))

    def test_solid_color_background_replacement(self):
        # Replace background with solid yellow (#FFFF00)
        composite = apply_solid_background(self.fg, hex_color="#FFFF00")

        self.assertIsInstance(composite, Image.Image)
        self.assertEqual(composite.mode, "RGB")
        self.assertEqual(composite.size, (200, 200))

        # Top-left corner (0, 0) was transparent -> should now be Yellow (255, 255, 0)
        corner_pixel = composite.getpixel((10, 10))
        self.assertEqual(corner_pixel, (255, 255, 0))

        # Center pixel (100, 100) was red -> should remain Red (255, 0, 0)
        center_pixel = composite.getpixel((100, 100))
        self.assertEqual(center_pixel, (255, 0, 0))

    def test_solid_color_invalid_spec_raises_error(self):
        with self.assertRaises(ImageProcessingError):
            apply_solid_background(self.fg, hex_color="not-a-valid-hex")

    def test_custom_image_background_replacement(self):
        # Create blue background image of different dimensions (400x300)
        bg_image = Image.new("RGB", (400, 300), color=(0, 0, 255))
        composite = apply_custom_background(self.fg, bg_image, fit_mode="cover")

        self.assertIsInstance(composite, Image.Image)
        self.assertEqual(composite.mode, "RGB")
        # Must match foreground dimensions
        self.assertEqual(composite.size, (200, 200))

        # Corner should be Blue from background
        corner_pixel = composite.getpixel((10, 10))
        self.assertEqual(corner_pixel, (0, 0, 255))

        # Center should be Red from foreground
        center_pixel = composite.getpixel((100, 100))
        self.assertEqual(center_pixel, (255, 0, 0))


class TestOutputEncoding(unittest.TestCase):
    """Tests in-memory encoding to downloadable bytes for PNG and JPEG formats."""

    def test_transparent_png_encoding(self):
        rgba = Image.new("RGBA", (100, 100), (255, 0, 0, 128))
        raw_bytes = encode_image_to_bytes(rgba, format="PNG")

        self.assertIsInstance(raw_bytes, bytes)
        self.assertGreater(len(raw_bytes), 0)
        # Check standard PNG header signature
        self.assertTrue(raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"))

        # Verify decoded image preserves RGBA
        reloaded = Image.open(io.BytesIO(raw_bytes))
        self.assertEqual(reloaded.mode, "RGBA")
        self.assertEqual(reloaded.size, (100, 100))

    def test_jpeg_encoding(self):
        rgb = Image.new("RGB", (100, 100), (0, 128, 255))
        raw_bytes = encode_image_to_bytes(rgb, format="JPEG", quality=90)

        self.assertIsInstance(raw_bytes, bytes)
        self.assertGreater(len(raw_bytes), 0)
        # Check standard JPEG Start of Image (SOI) marker
        self.assertTrue(raw_bytes.startswith(b"\xff\xd8"))

        reloaded = Image.open(io.BytesIO(raw_bytes))
        self.assertEqual(reloaded.mode, "RGB")

    def test_unsupported_format_raises_error(self):
        img = Image.new("RGB", (50, 50), "white")
        with self.assertRaises(ImageProcessingError):
            encode_image_to_bytes(img, format="TIFF")

    def test_sanitize_filename_all_cases(self):
        # Path traversal
        self.assertEqual(sanitize_filename("../../etc/passwd.png"), "passwd")
        # Illegal characters stripped
        self.assertEqual(sanitize_filename('a<b:c>d*e?f"g|h.jpg'), "abcdefgh")
        # Extensions stripped
        self.assertEqual(sanitize_filename("photo.jpeg"), "photo")
        self.assertEqual(sanitize_filename("graphic.WEBP"), "graphic")
        # Multiple dots preserved in stem
        self.assertEqual(sanitize_filename("report.v1.final.png"), "report.v1.final")
        # Empty and whitespace fallback
        self.assertEqual(sanitize_filename(""), "smartcut")
        self.assertEqual(sanitize_filename("   "), "smartcut")
        self.assertEqual(sanitize_filename(None), "smartcut")
        self.assertEqual(sanitize_filename("???///"), "smartcut")
        # Custom fallback
        self.assertEqual(sanitize_filename("", fallback="cutout"), "cutout")

    def test_jpeg_flattening_white_background(self):
        # Create an RGBA image where left half is red and right half is fully transparent
        rgba = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
        draw = ImageDraw.Draw(rgba)
        draw.rectangle([0, 0, 50, 100], fill=(255, 0, 0, 255))

        jpeg_bytes = encode_image_to_bytes(rgba, format="JPEG", quality=95)
        reloaded = Image.open(io.BytesIO(jpeg_bytes))

        self.assertEqual(reloaded.mode, "RGB")
        self.assertEqual(reloaded.size, (100, 100))

        arr = np.array(reloaded)
        # Left half should remain Red (~255, ~0, ~0)
        self.assertGreater(arr[50, 25, 0], 230)
        self.assertLess(arr[50, 25, 1], 25)
        self.assertLess(arr[50, 25, 2], 25)

        # Right half (which was transparent) must be pure White (~255, ~255, ~255), not black
        self.assertGreater(arr[50, 75, 0], 240)
        self.assertGreater(arr[50, 75, 1], 240)
        self.assertGreater(arr[50, 75, 2], 240)


class TestMobileSAMPointSegmentation(unittest.TestCase):
    """Tests MobileSAM ONNX CPU interactive point-prompt multi-person segmentation."""

    @classmethod
    def setUpClass(cls):
        # Create synthetic 2-person group photograph on high-contrast backdrop
        cls.img_w, cls.img_h = 600, 400
        cls.test_image = Image.new("RGB", (cls.img_w, cls.img_h), color=(220, 230, 240))
        draw = ImageDraw.Draw(cls.test_image)

        # Person 1 (left): head, shirt, pants
        draw.ellipse([120, 50, 180, 110], fill=(220, 180, 150))
        draw.rectangle([100, 110, 200, 240], fill=(30, 60, 120))
        draw.rectangle([110, 240, 190, 360], fill=(20, 20, 30))

        # Person 2 (right): head, shirt, pants
        draw.ellipse([420, 60, 480, 120], fill=(215, 175, 140))
        draw.rectangle([400, 120, 500, 250], fill=(180, 40, 50))
        draw.rectangle([410, 250, 490, 370], fill=(40, 40, 50))

        # Precompute embedding once for class
        cls.embedding, cls.scale = compute_mobilesam_embedding(cls.test_image)

    def test_session_caching(self):
        enc1, dec1 = get_mobilesam_sessions()
        enc2, dec2 = get_mobilesam_sessions()
        self.assertIs(enc1, enc2)
        self.assertIs(dec1, dec2)

    def test_embedding_shape_and_validation(self):
        self.assertEqual(self.embedding.shape, (1, 256, 64, 64))
        self.assertGreater(self.scale, 0.0)

        with self.assertRaises(SegmentationError):
            compute_mobilesam_embedding("not-a-valid-image")  # type: ignore

    def test_single_person_point_click(self):
        # Click on Person 1 shirt at (150, 180)
        mask1 = segment_point_mobilesam(
            self.embedding,
            (self.img_w, self.img_h),
            (150, 180),
            self.scale
        )
        self.assertIsNotNone(mask1)
        self.assertEqual(mask1.shape, (self.img_h, self.img_w))
        # Must cover Person 1 body parts
        self.assertTrue(mask1[80, 150], "Expected head to be covered")
        self.assertTrue(mask1[180, 150], "Expected shirt to be covered")
        self.assertTrue(mask1[300, 150], "Expected pants to be covered")
        # Must NOT cover Person 2
        self.assertFalse(mask1[180, 450], "Person 1 mask should not cover Person 2")

    def test_multi_person_clicks_and_mask_union(self):
        # Click on Person 1 at (150, 180)
        mask1 = segment_point_mobilesam(self.embedding, (self.img_w, self.img_h), (150, 180), self.scale)
        # Click on Person 2 at (450, 300)
        mask2 = segment_point_mobilesam(self.embedding, (self.img_w, self.img_h), (450, 300), self.scale)

        self.assertIsNotNone(mask1)
        self.assertIsNotNone(mask2)

        # Combine both masks
        cutout = combine_point_masks(self.test_image, [mask1, mask2])

        self.assertIsInstance(cutout, Image.Image)
        self.assertEqual(cutout.mode, "RGBA")
        self.assertEqual(cutout.size, (self.img_w, self.img_h))

        cutout_arr = np.array(cutout)
        # Person 1 center should be 100% opaque
        self.assertEqual(cutout_arr[180, 150, 3], 255)
        # Person 2 center should be 100% opaque
        self.assertEqual(cutout_arr[180, 450, 3], 255)
        # Background space between persons should be transparent
        self.assertEqual(cutout_arr[200, 300, 3], 0)

        # Original RGB channels must be preserved bit-exact
        self.assertEqual(tuple(cutout_arr[180, 150, :3]), (30, 60, 120))
        self.assertEqual(tuple(cutout_arr[180, 450, :3]), (180, 40, 50))

    def test_background_click_rejection(self):
        # Click on empty background space (300, 200)
        mask_bg = segment_point_mobilesam(self.embedding, (self.img_w, self.img_h), (300, 200), self.scale)
        self.assertIsNone(mask_bg, "Expected empty background click to be rejected and return None")

        # Click outside image bounds
        mask_out = segment_point_mobilesam(self.embedding, (self.img_w, self.img_h), (-10, -10), self.scale)
        self.assertIsNone(mask_out, "Expected out-of-bounds click to return None")

    def test_create_mask_overlay(self):
        mask1 = segment_point_mobilesam(self.embedding, (self.img_w, self.img_h), (150, 180), self.scale)
        overlay = create_mask_overlay(self.test_image, [mask1])

        self.assertIsInstance(overlay, Image.Image)
        self.assertEqual(overlay.mode, "RGBA")
        self.assertEqual(overlay.size, (self.img_w, self.img_h))

    def test_edit_selection_workflow(self):
        """
        Tests the Edit Selection workflow:
        1. Select 2 people and click Apply.
        2. Verify cutout has 2 people and 3rd is transparent.
        3. Enter Edit Selection: verify masks persist and duplicate clicks are prevented.
        4. Select 3rd person: verify 3rd mask is appended.
        5. Re-apply selection: verify all 3 people appear in final cutout.
        6. Test Clear Selection: verify masks are emptied while original image remains intact.
        """
        img_w, img_h = 900, 400
        img3 = Image.new("RGB", (img_w, img_h), color=(220, 230, 240))
        draw = ImageDraw.Draw(img3)

        # Person 1 (left, blue)
        draw.ellipse([120, 50, 180, 110], fill=(220, 180, 150))
        draw.rectangle([100, 110, 200, 240], fill=(30, 60, 120))
        draw.rectangle([110, 240, 190, 360], fill=(20, 20, 30))

        # Person 2 (center, red)
        draw.ellipse([420, 60, 480, 120], fill=(215, 175, 140))
        draw.rectangle([400, 120, 500, 250], fill=(180, 40, 50))
        draw.rectangle([410, 250, 490, 370], fill=(40, 40, 50))

        # Person 3 (right, green)
        draw.ellipse([720, 50, 780, 110], fill=(220, 180, 150))
        draw.rectangle([700, 110, 800, 240], fill=(40, 140, 50))
        draw.rectangle([710, 240, 790, 360], fill=(30, 30, 40))

        emb, scale = compute_mobilesam_embedding(img3)

        # 1. Select 2 people
        m1 = segment_point_mobilesam(emb, (img_w, img_h), (150, 180), scale)
        m2 = segment_point_mobilesam(emb, (img_w, img_h), (450, 180), scale)
        self.assertIsNotNone(m1)
        self.assertIsNotNone(m2)

        selected_masks = [m1, m2]
        self.assertEqual(len(selected_masks), 2)

        # Apply initial selection
        cutout_2 = combine_point_masks(img3, selected_masks)
        arr2 = np.array(cutout_2)
        self.assertEqual(arr2[180, 150, 3], 255, "Person 1 should be opaque")
        self.assertEqual(arr2[180, 450, 3], 255, "Person 2 should be opaque")
        self.assertEqual(arr2[180, 750, 3], 0, "Person 3 should be transparent before edit")

        # 2. Simulate Edit Selection: masks persist
        self.assertEqual(len(selected_masks), 2)

        # Duplicate click prevention on Person 1
        dup_click_x, dup_click_y = 150, 180
        is_duplicate = any(m[dup_click_y, dup_click_x] for m in selected_masks)
        self.assertTrue(is_duplicate, "Click on Person 1 should be detected as duplicate")

        # 3. Select 3rd person
        m3_click_x, m3_click_y = 750, 180
        is_m3_dup = any(m[m3_click_y, m3_click_x] for m in selected_masks)
        self.assertFalse(is_m3_dup, "Person 3 should not be detected as duplicate")

        m3 = segment_point_mobilesam(emb, (img_w, img_h), (m3_click_x, m3_click_y), scale)
        self.assertIsNotNone(m3)
        selected_masks.append(m3)
        self.assertEqual(len(selected_masks), 3)

        # 4. Apply selection again with all 3 people
        cutout_3 = combine_point_masks(img3, selected_masks)
        arr3 = np.array(cutout_3)
        self.assertEqual(arr3[180, 150, 3], 255, "Person 1 should remain opaque")
        self.assertEqual(arr3[180, 450, 3], 255, "Person 2 should remain opaque")
        self.assertEqual(arr3[180, 750, 3], 255, "Person 3 should now be opaque")
        self.assertEqual(arr3[180, 300, 3], 0, "Background between P1 and P2 should be transparent")
        self.assertEqual(arr3[180, 600, 3], 0, "Background between P2 and P3 should be transparent")

        # Verify bit-exact RGB preservation
        self.assertEqual(tuple(arr3[180, 150, :3]), (30, 60, 120))
        self.assertEqual(tuple(arr3[180, 450, :3]), (180, 40, 50))
        self.assertEqual(tuple(arr3[180, 750, :3]), (40, 140, 50))

        # 5. Return to Edit Selection again: masks persist
        self.assertEqual(len(selected_masks), 3)

        # 6. Test Clear Selection
        selected_masks.clear()
        self.assertEqual(len(selected_masks), 0)
        # Original image must be untouched
        self.assertEqual(img3.size, (900, 400))
        self.assertEqual(img3.getpixel((150, 180)), (30, 60, 120))

    def test_face_torso_and_pants_clicks(self):
        """Tests that clicking on face, torso, or pants of a person segments their body."""
        # Click on head (face region) at (150, 80)
        mask_face = segment_point_mobilesam(self.embedding, (self.img_w, self.img_h), (150, 80), self.scale)
        self.assertIsNotNone(mask_face)
        self.assertTrue(mask_face[80, 150], "Head click must cover face")
        self.assertTrue(mask_face[180, 150], "Head click must cover torso")

        # Click on torso (shirt) at (150, 180)
        mask_torso = segment_point_mobilesam(self.embedding, (self.img_w, self.img_h), (150, 180), self.scale)
        self.assertIsNotNone(mask_torso)
        self.assertTrue(mask_torso[180, 150], "Torso click must cover torso")
        self.assertTrue(mask_torso[300, 150], "Torso click must cover pants")

        # Click on pants at (150, 300)
        mask_pants = segment_point_mobilesam(self.embedding, (self.img_w, self.img_h), (150, 300), self.scale)
        self.assertIsNotNone(mask_pants)
        self.assertTrue(mask_pants[300, 150], "Pants click must cover pants")
        self.assertTrue(mask_pants[180, 150], "Pants click must cover torso")

    def test_closely_standing_people_no_cross_bleeding(self):
        """Tests that two closely standing people are segmented independently without merging."""
        img_w, img_h = 500, 400
        close_img = Image.new("RGB", (img_w, img_h), color=(230, 230, 230))
        draw = ImageDraw.Draw(close_img)

        # Person A (left): x=120..210
        draw.ellipse([135, 50, 195, 110], fill=(220, 180, 150))
        draw.rectangle([120, 110, 210, 260], fill=(30, 60, 120))
        draw.rectangle([130, 260, 200, 380], fill=(20, 20, 30))

        # Person B (right, closely adjacent): x=225..315
        draw.ellipse([240, 50, 300, 110], fill=(215, 175, 140))
        draw.rectangle([225, 110, 315, 260], fill=(180, 40, 50))
        draw.rectangle([235, 260, 305, 380], fill=(40, 40, 50))

        emb_close, sc_close = compute_mobilesam_embedding(close_img)

        # Click Person A
        mask_a = segment_point_mobilesam(emb_close, (img_w, img_h), (170, 180), sc_close)
        self.assertIsNotNone(mask_a)
        self.assertTrue(mask_a[180, 170], "Person A should be selected")
        self.assertFalse(mask_a[180, 270], "Person A mask must not bleed into Person B")

        # Click Person B
        mask_b = segment_point_mobilesam(emb_close, (img_w, img_h), (270, 180), sc_close)
        self.assertIsNotNone(mask_b)
        self.assertTrue(mask_b[180, 270], "Person B should be selected")
        self.assertFalse(mask_b[180, 170], "Person B mask must not bleed into Person A")

    def test_head_and_body_preservation_group_sample(self):
        """Verifies that clicks on neck, shirt, and pants preserve complete heads without cropping."""
        img_w, img_h = 700, 480
        group_img = Image.new("RGB", (img_w, img_h), color=(230, 235, 242))
        draw = ImageDraw.Draw(group_img)
        # Person 1: head y in [60, 130], shirt y in [130, 290], pants y in [290, 440]
        draw.ellipse([140, 60, 210, 130], fill=(225, 185, 150))
        draw.rectangle([115, 130, 235, 290], fill=(28, 58, 118))
        draw.rectangle([125, 290, 225, 440], fill=(22, 22, 28))
        # Person 2: head y in [70, 140], shirt y in [140, 300], pants y in [300, 450]
        draw.ellipse([480, 70, 550, 140], fill=(220, 180, 145))
        draw.rectangle([455, 140, 575, 300], fill=(185, 45, 55))
        draw.rectangle([465, 300, 565, 450], fill=(45, 45, 55))

        # Ground truth head ellipse
        head_img = Image.new("L", (img_w, img_h), 0)
        ImageDraw.Draw(head_img).ellipse([140, 60, 210, 130], fill=255)
        p1_head_gt = np.array(head_img) > 128
        p1_head_total = np.sum(p1_head_gt)

        emb, sc = compute_mobilesam_embedding(group_img)

        # 1. Collar/Neck click at (175, 130)
        mask_collar = segment_point_mobilesam(emb, (img_w, img_h), (175, 130), sc)
        self.assertIsNotNone(mask_collar)
        cutout_collar = combine_point_masks(group_img, [mask_collar])
        alpha_collar = np.array(cutout_collar.split()[3]) > 128
        head_cov_collar = np.sum(alpha_collar & p1_head_gt) / p1_head_total
        self.assertGreater(head_cov_collar, 0.90, f"Expected collar click head coverage > 90%, got {head_cov_collar*100:.1f}%")

        # 2. Torso/Shirt click at (175, 210)
        mask_shirt = segment_point_mobilesam(emb, (img_w, img_h), (175, 210), sc)
        self.assertIsNotNone(mask_shirt)
        cutout_shirt = combine_point_masks(group_img, [mask_shirt])
        alpha_shirt = np.array(cutout_shirt.split()[3]) > 128
        head_cov_shirt = np.sum(alpha_shirt & p1_head_gt) / p1_head_total
        self.assertGreater(head_cov_shirt, 0.85, f"Expected shirt click head coverage > 85%, got {head_cov_shirt*100:.1f}%")

        # 3. Pants click at (175, 360)
        mask_pants = segment_point_mobilesam(emb, (img_w, img_h), (175, 360), sc)
        self.assertIsNotNone(mask_pants)
        cutout_pants = combine_point_masks(group_img, [mask_pants])
        alpha_pants = np.array(cutout_pants.split()[3]) > 128
        head_cov_pants = np.sum(alpha_pants & p1_head_gt) / p1_head_total
        self.assertGreater(head_cov_pants, 0.90, f"Expected pants click head coverage > 90%, got {head_cov_pants*100:.1f}%")

    def test_combine_point_masks_preserves_thin_limbs_and_rgb(self):
        """
        Verifies that MobileSAM mask combination on high-res (1440x1920) images
        does not delete small detached hand/finger components via U2-Net's global
        speckle threshold, preserves arm-body loops, and keeps interior RGB bit-exact.
        """
        w, h = 1440, 1920
        np.random.seed(7)
        rgb_np = np.random.randint(20, 235, (h, w, 3), dtype=np.uint8)
        img = Image.fromarray(rgb_np, mode="RGB")

        mask = np.zeros((h, w), dtype=bool)
        mask[700:1700, 500:850] = True      # Main body
        mask[1000:1150, 750:800] = False    # Arm-body background loop
        mask[1140:1165, 480:483] = True     # Detached 75px hand/finger sliver

        cutout = combine_point_masks(img, [mask])
        alpha = np.array(cutout.split()[3])
        out_rgb = np.array(cutout.convert("RGB"))

        # Detached 75px hand/finger sliver must NOT be deleted
        self.assertGreater(int(alpha[1152, 481]), 200, "Detached thin limb/hand component must be preserved")
        # Arm-body background loop must remain transparent
        self.assertEqual(int(alpha[1075, 775]), 0, "Arm-body background loop must stay transparent")
        # Interior RGB must be 100% bit-exact
        self.assertTrue(np.array_equal(out_rgb[900:950, 600:650], rgb_np[900:950, 600:650]))


class TestPerformanceAndCaching(unittest.TestCase):
    """Tests session caching, latency, and memory efficiency."""

    def test_u2net_session_caching_speedup(self):
        s1 = get_segmentation_session("u2net")
        s2 = get_segmentation_session("u2net")
        self.assertIs(s1, s2)

    def test_mobilesam_sessions_caching_speedup(self):
        enc1, dec1 = get_mobilesam_sessions()
        enc2, dec2 = get_mobilesam_sessions()
        self.assertIs(enc1, enc2)
        self.assertIs(dec1, dec2)

    def test_embedding_computation_and_point_decoding_latency(self):
        import time
        img = Image.new("RGB", (600, 400), (220, 230, 240))
        draw = ImageDraw.Draw(img)
        draw.ellipse([250, 60, 350, 160], fill=(220, 180, 150))
        draw.rectangle([230, 160, 370, 350], fill=(30, 60, 120))

        # Time embedding computation
        t0 = time.perf_counter()
        emb, scale = compute_mobilesam_embedding(img)
        emb_time = time.perf_counter() - t0

        # Embedding on CPU should take < 3.0s
        self.assertLess(emb_time, 3.0, f"Embedding computation took {emb_time:.3f}s")

        # Time point decoding
        t0 = time.perf_counter()
        mask = segment_point_mobilesam(emb, (600, 400), (300, 200), scale)
        decode_time = time.perf_counter() - t0

        # Point decoding should be responsive (< 350ms on CPU)
        self.assertLess(decode_time, 0.35, f"Point decoding took {decode_time:.3f}s")
        self.assertIsNotNone(mask)



class TestCutoutQualityAndDecontamination(unittest.TestCase):
    """
    Phase 4 Quality Tests:
    Validates hair preservation, edge decontamination, halo elimination,
    selective hole filling, and bit-exact interior RGB preservation.
    """

    def test_edge_color_decontamination_eliminates_halo(self):
        """
        Tests that decontaminating edge colors eliminates white halos when compositing
        a dark foreground from a white backdrop onto a dark canvas.
        """
        # Create dark subject (20, 25, 40) on pure white background (255, 255, 255)
        img_np = np.full((100, 100, 3), 255, dtype=np.uint8)
        img_np[:, :50] = [20, 25, 40]

        # Transition alpha mask: left is opaque, right is transparent, x=48..52 is semi-transparent
        alpha_np = np.zeros((100, 100), dtype=np.uint8)
        alpha_np[:, :48] = 255
        alpha_np[:, 48] = 200
        alpha_np[:, 49] = 130
        alpha_np[:, 50] = 70
        alpha_np[:, 51] = 25
        alpha_np[:, 52:] = 0

        img_pil = Image.fromarray(img_np, mode="RGB")
        alpha_pil = Image.fromarray(alpha_np, mode="L")

        decon_pil = decontaminate_edge_colors(img_pil, alpha_pil)
        decon_np = np.array(decon_pil)

        # Composite both onto pure black background (0, 0, 0)
        # Without decontamination: at x=50, original RGB is [255, 255, 255], alpha is 70/255 -> bright halo
        alpha_f = alpha_np[:, 50].astype(float) / 255.0
        orig_comp = img_np[:, 50].astype(float) * alpha_f[:, None]
        orig_brightness = float(np.mean(orig_comp))

        decon_comp = decon_np[:, 50].astype(float) * alpha_f[:, None]
        decon_brightness = float(np.mean(decon_comp))

        # Original composite has severe white halo (brightness ~ 70)
        self.assertGreater(orig_brightness, 50.0)
        # Decontaminated composite has natural dark transition matching subject base color
        self.assertLess(decon_brightness, 25.0, f"Expected halo brightness < 25.0, got {decon_brightness:.2f}")

    def test_interior_rgb_bit_exact_preservation(self):
        """
        Tests that foreground pixels with alpha >= core_threshold are 100% bit-exact identical
        to the original image, guaranteeing zero sharpness loss or interior color distortion.
        """
        np.random.seed(42)
        # Create a textured image
        img_np = np.random.randint(0, 256, (120, 120, 3), dtype=np.uint8)
        img_pil = Image.fromarray(img_np, mode="RGB")

        # Alpha with core interior, transition, and background
        alpha_np = np.zeros((120, 120), dtype=np.uint8)
        alpha_np[20:100, 20:100] = 255
        alpha_np[15:20, 15:105] = 128
        alpha_np[100:105, 15:105] = 128
        alpha_pil = Image.fromarray(alpha_np, mode="L")

        decon_pil = decontaminate_edge_colors(img_pil, alpha_pil, core_threshold=0.92)
        decon_np = np.array(decon_pil)

        # Check all core pixels (alpha >= 235)
        core_mask = alpha_np >= int(0.92 * 255)
        max_diff = int(np.max(np.abs(decon_np[core_mask].astype(int) - img_np[core_mask].astype(int))))
        self.assertEqual(max_diff, 0, f"Expected bit-exact interior RGB preservation, but max diff was {max_diff}")

    def test_hair_strand_and_finger_boundary_preservation(self):
        """
        Tests that thin 1-pixel structures (hair strands, fingers) retain high alpha
        and do not get erased by excessive Gaussian smoothing or thresholding.
        """
        # Create image with a 1px wide hair strand
        img = np.full((100, 100, 3), 245, dtype=np.uint8) # light background
        img[:, 50] = [30, 25, 20] # 1px dark hair strand
        img_pil = Image.fromarray(img, mode="RGB")

        # Predicted mask with weak response on fine hair
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[:, 50] = 120 # weak detection
        mask_pil = Image.fromarray(mask, mode="L")

        refined_pil = refine_alpha_mask(mask_pil, guide_image=img_pil)
        refined_np = np.array(refined_pil)

        # Hair strand pixel alpha must be preserved
        hair_alpha = refined_np[50, 50]
        # Background pixel 4px away must be clean 0
        bg_alpha = refined_np[50, 54]

        self.assertGreater(hair_alpha, 80, f"Hair strand alpha was eroded to {hair_alpha}")
        self.assertEqual(bg_alpha, 0, f"Expected background alpha to be 0, got {bg_alpha}")

    def test_selective_hole_filling_preserves_arm_loops(self):
        """
        Tests that large background openings (arm loops, leg gaps) are preserved as transparent,
        while small shadow voids inside clothing are solidified.
        """
        # Create mask for a person posing with arm on hip (creating an arm-body loop of 40x40 = 1600 px)
        # and a small shadow void of 8x8 = 64 px inside the torso
        mask = np.zeros((200, 200), dtype=np.uint8)
        mask[30:170, 30:170] = 255 # Body
        mask[70:120, 80:120] = 0   # Arm-body background opening (50x40 = 2000 px)
        mask[40:48, 40:48] = 0     # Internal shadow void (8x8 = 64 px)

        mask_pil = Image.fromarray(mask, mode="L")
        refined_pil = refine_alpha_mask(mask_pil)
        refined_np = np.array(refined_pil)

        # Small shadow void inside body must be filled solid (255)
        self.assertEqual(refined_np[44, 44], 255, "Small internal shadow void should be filled")
        # Arm-body background loop must NOT be filled (must remain 0)
        self.assertEqual(refined_np[95, 100], 0, "Large background arm-body loop must remain transparent")

    def test_fast_guided_filter_invariance_and_range(self):
        """
        Tests that fast_guided_filter maintains strict [0.0, 1.0] bounds
        and handles uniform inputs correctly.
        """
        guide = np.full((50, 50, 3), 128, dtype=np.uint8)
        mask = np.full((50, 50), 0.5, dtype=np.float32)

        filtered = fast_guided_filter(guide, mask, radius=2, eps=1e-3)
        self.assertEqual(filtered.shape, (50, 50))
        self.assertTrue(np.all((filtered >= 0.0) & (filtered <= 1.0)))
        self.assertAlmostEqual(float(np.mean(filtered)), 0.5, places=2)

    def test_custom_background_compositing_no_color_fringing(self):
        """
        Tests that compositing a decontaminated cutout onto a custom backdrop image
        results in clean edges without old background color bleed.
        """
        # Create a dark circle subject on white background
        orig_img = Image.new("RGB", (200, 200), (255, 255, 255))
        draw = ImageDraw.Draw(orig_img)
        draw.ellipse([50, 50, 150, 150], fill=(30, 40, 50))

        # Circular mask
        mask = np.zeros((200, 200), dtype=bool)
        y, x = np.ogrid[:200, :200]
        mask[(x - 100)**2 + (y - 100)**2 <= 48**2] = True

        cutout = combine_point_masks(orig_img, [mask])
        self.assertEqual(cutout.mode, "RGBA")

        # Apply dark blue custom background
        custom_bg = Image.new("RGB", (200, 200), (10, 20, 60))
        composite = apply_custom_background(cutout, custom_bg)

        self.assertEqual(composite.mode, "RGB")
        self.assertEqual(composite.size, (200, 200))

        # The composite at subject center should be dark navy
        center = composite.getpixel((100, 100))
        self.assertEqual(center, (30, 40, 50))

        # The composite at background corner should be dark blue
        corner = composite.getpixel((10, 10))
        self.assertEqual(corner, (10, 20, 60))


if __name__ == "__main__":
    unittest.main(verbosity=2)
