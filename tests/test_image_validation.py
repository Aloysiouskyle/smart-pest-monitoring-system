"""Tests for safe validation of uploaded pest-detection images."""

from io import BytesIO
import unittest

from PIL import Image

from image_validation import open_validated_photo


def encoded_image(image_format="PNG", size=(32, 24)):
    buffer = BytesIO()
    Image.new("RGB", size, (80, 120, 40)).save(buffer, format=image_format)
    return buffer.getvalue()


class UploadedPhotoValidationTests(unittest.TestCase):
    def test_valid_png_is_returned_as_rgb(self):
        image = open_validated_photo(encoded_image())
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (32, 24))

    def test_valid_jpeg_and_webp_are_accepted(self):
        for image_format in ("JPEG", "WEBP"):
            with self.subTest(image_format=image_format):
                image = open_validated_photo(encoded_image(image_format))
                self.assertEqual(image.mode, "RGB")

    def test_empty_and_non_image_bytes_are_rejected(self):
        for payload in (b"", b"not an image"):
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    open_validated_photo(payload)

    def test_unsupported_image_format_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "JPEG, PNG or WebP"):
            open_validated_photo(encoded_image("BMP"))

    def test_byte_limit_is_checked_before_decoding(self):
        payload = encoded_image()
        with self.assertRaisesRegex(ValueError, "upload limit"):
            open_validated_photo(payload, max_bytes=len(payload) - 1)

    def test_pixel_limit_rejects_large_dimensions(self):
        with self.assertRaisesRegex(ValueError, "pixel limit"):
            open_validated_photo(encoded_image(size=(20, 20)), max_pixels=399)

    def test_truncated_image_is_rejected(self):
        payload = encoded_image()[:-12]
        with self.assertRaisesRegex(ValueError, "valid, complete image"):
            open_validated_photo(payload)


if __name__ == "__main__":
    unittest.main()
