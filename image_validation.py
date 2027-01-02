"""Validate uploaded image files before decoding them for pest detection."""

from io import BytesIO

from PIL import Image, UnidentifiedImageError


MAX_PHOTO_BYTES = 10 * 1024 * 1024
MAX_PHOTO_PIXELS = 20_000_000
SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}


def open_validated_photo(
    photo: bytes,
    *,
    max_bytes: int = MAX_PHOTO_BYTES,
    max_pixels: int = MAX_PHOTO_PIXELS,
) -> Image.Image:
    """Return an RGB image after enforcing upload size, format and pixel limits.

    The image is verified before it is decoded. This keeps malformed or oversized
    uploads from reaching the inference model.
    """
    if not isinstance(photo, bytes) or not photo:
        raise ValueError("The uploaded file is empty or invalid")

    if len(photo) > max_bytes:
        raise ValueError(f"The image exceeds the {max_bytes // (1024 * 1024)} MB upload limit")

    try:
        with Image.open(BytesIO(photo)) as image:
            image_format = image.format
            width, height = image.size
            if image_format not in SUPPORTED_FORMATS:
                raise ValueError("Use a JPEG, PNG or WebP image")
            if width <= 0 or height <= 0 or width * height > max_pixels:
                raise ValueError("The image dimensions exceed the supported pixel limit")
            image.verify()

        with Image.open(BytesIO(photo)) as image:
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("The uploaded file is not a valid, complete image") from error
