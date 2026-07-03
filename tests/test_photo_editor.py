"""
Tests: Photo Editor (tools/photo_editor.py)
"""

import os
import json
import time
import unittest
import tempfile
from PIL import Image

from tools.photo_editor import PhotoEditor, PhotoEditResult


class TestPhotoEditorInit(unittest.TestCase):
    def setUp(self):
        self.editor = PhotoEditor()

    def test_initialization(self):
        self.assertIsNotNone(self.editor)
        self.assertIn("capabilities", self.editor.get_status())
        self.assertIn("directories", self.editor.get_status())

    def test_get_status(self):
        status = self.editor.get_status()
        self.assertIn("capabilities", status)
        self.assertIn("directories", status)
        self.assertIn("online", status)

    def test_directories_exist(self):
        for d in [self.editor.PHOTOS_DIR, self.editor.EDITED_DIR,
                   self.editor.ORIGINALS_DIR, self.editor.MASKS_DIR]:
            self.assertTrue(os.path.exists(d))


class TestPhotoEditorIO(unittest.TestCase):
    def setUp(self):
        self.editor = PhotoEditor()
        self.temp_dir = tempfile.mkdtemp()

    def _create_test_image(self, mode="RGB", size=(100, 80)):
        img = Image.new(mode, size, (255, 0, 0))
        path = os.path.join(self.temp_dir, "test.png")
        img.save(path)
        return path

    def test_save_and_load_png(self):
        img = Image.new("RGB", (50, 50), (128, 128, 128))
        path = os.path.join(self.temp_dir, "save_test.png")
        self.assertTrue(self.editor.save_image(img, path))
        self.assertTrue(os.path.exists(path))
        loaded = self.editor.load_image(path)
        self.assertIsNotNone(loaded)

    def test_load_nonexistent(self):
        loaded = self.editor.load_image("/nonexistent/image.png")
        self.assertIsNone(loaded)

    def test_load_valid_image(self):
        path = self._create_test_image()
        loaded = self.editor.load_image(path)
        self.assertIsNotNone(loaded)

    def test_image_to_base64(self):
        img = Image.new("RGB", (10, 10), (0, 255, 0))
        b64 = self.editor.image_to_base64(img)
        self.assertTrue(len(b64) > 0)

    def test_base64_to_image(self):
        img = Image.new("RGBA", (20, 20), (255, 0, 0, 255))
        b64 = self.editor.image_to_base64(img)
        restored = self.editor.base64_to_image(b64)
        self.assertIsNotNone(restored)

    def test_max_dimension_resize(self):
        large = Image.new("RGB", (3000, 2000), (0, 0, 255))
        path = os.path.join(self.temp_dir, "large.png")
        large.save(path)
        loaded = self.editor.load_image(path)
        w, h = loaded.size
        self.assertLessEqual(max(w, h), 4096)


class TestPhotoEditorOperations(unittest.TestCase):
    def setUp(self):
        self.editor = PhotoEditor()
        self.temp_dir = tempfile.mkdtemp()

    def _create_test_image(self, mode="RGB"):
        img = Image.new(mode, (100, 80), (200, 150, 100))
        path = os.path.join(self.temp_dir, "test.png")
        img.save(path)
        return path

    def _create_mask_image(self):
        mask = Image.new("L", (100, 80), 0)
        draw = __import__("PIL").ImageDraw.Draw(mask)
        draw.rectangle([20, 20, 60, 60], fill=255)
        path = os.path.join(self.temp_dir, "mask.png")
        mask.save(path)
        return path

    def test_enhance_quality(self):
        path = self._create_test_image()
        result = self.editor.enhance_quality(path)
        self.assertTrue(result.success)
        self.assertEqual(result.operation, "enhance")
        self.assertIsNotNone(result.output_path)
        self.assertTrue(os.path.exists(result.output_path))
        self.assertGreater(result.duration, 0)

    def test_enhance_quality_invalid_path(self):
        result = self.editor.enhance_quality("/invalid/path.jpg")
        self.assertFalse(result.success)

    def test_remove_object_with_mask(self):
        path = self._create_test_image()
        mask_path = self._create_mask_image()
        result = self.editor.remove_object(path, mask_path=mask_path)
        self.assertTrue(result.success)
        self.assertEqual(result.operation, "remove_object")

    def test_remove_object_no_mask(self):
        path = self._create_test_image()
        result = self.editor.remove_object(path)
        self.assertFalse(result.success)

    def test_remove_object_with_points(self):
        path = self._create_test_image()
        result = self.editor.remove_object(path, points=[(30, 30), (50, 50)])
        self.assertTrue(result.success)

    def test_remove_watermark_with_manual_region(self):
        path = self._create_test_image()
        result = self.editor.remove_watermark(path)
        self.assertEqual(result.operation, "remove_watermark")

    def test_remove_text(self):
        path = self._create_test_image()
        result = self.editor.remove_text(path)
        self.assertEqual(result.operation, "remove_text")

    def test_remove_text_with_regions(self):
        path = self._create_test_image()
        result = self.editor.remove_text(path, regions=[{"bbox": [10, 10, 40, 30]}])
        self.assertTrue(result.success)

    def test_create_manual_mask(self):
        from PIL import Image
        img = Image.new("RGB", (100, 80), (255, 255, 255))
        mask = self.editor.create_manual_mask(img, [(30, 30), (50, 50)], brush_size=15)
        self.assertIsNotNone(mask)
        self.assertEqual(mask.size, (100, 80))

    def test_detect_nsfw(self):
        path = self._create_test_image()
        result = self.editor.detect_nsfw(path)
        self.assertTrue(result.success)
        self.assertEqual(result.operation, "detect_nsfw")
        self.assertIn("nsfw", result.metadata)
        self.assertIn("confidence", result.metadata)

    def test_remove_background(self):
        path = self._create_test_image()
        result = self.editor.remove_background(path)
        self.assertTrue(result.success)
        self.assertEqual(result.operation, "remove_background")

    def test_batch_process(self):
        paths = [self._create_test_image() for _ in range(3)]
        results = self.editor.batch_process(paths, "enhance")
        self.assertEqual(len(results), 3)
        for r in results:
            self.assertTrue(r.success)

    def test_result_to_dict(self):
        result = PhotoEditResult(True, output_path="/tmp/test.png", operation="test", message="ok", duration=1.0)
        d = result.to_dict()
        self.assertEqual(d["success"], True)
        self.assertEqual(d["operation"], "test")
        self.assertEqual(d["message"], "ok")
        self.assertEqual(d["duration"], 1.0)


    def test_result_to_dict(self):
        result = PhotoEditResult(True, output_path="/tmp/test.png", operation="test", message="ok", duration=1.0)
        d = result.to_dict()
        self.assertEqual(d["success"], True)
        self.assertEqual(d["operation"], "test")
        self.assertEqual(d["message"], "ok")
        self.assertEqual(d["duration"], 1.0)


if __name__ == "__main__":
    unittest.main()
