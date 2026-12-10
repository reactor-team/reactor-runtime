"""Decode and check the portrait a talking avatar renders.

The portrait arrives as an upload in ``set_avatar``, or as a file in the
model's folder named by ``default_portrait``. It is decoded with Pillow, HEIC
included through ``pillow-heif``, turned upright by its EXIF orientation, and
handed to the model as RGB. Both come with the ``reactor-runtime[avatar]``
extra.
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener

MAX_PIXELS = 50_000_000
"""The largest portrait decoded, in pixels: 50 megapixels."""

register_heif_opener()


class PortraitError(ValueError):
    """A portrait the class cannot use.

    Attributes:
        code: The stable code a client branches on: ``unsupported_media``,
            ``undecodable_image``, or ``image_too_large``.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def decode_portrait(data: bytes, mime_type: str = "image/*") -> npt.NDArray[np.uint8]:
    """Decode a portrait to ``(height, width, 3)`` uint8 RGB, upright.

    Args:
        data: The image's bytes: JPEG, PNG, WebP, HEIC, or any other format
            Pillow reads.
        mime_type: The type the sender declared; anything but ``image/...``
            is refused before decoding.

    Raises:
        PortraitError: ``unsupported_media`` when the declared type is not an
            image, ``undecodable_image`` when the bytes do not decode, and
            ``image_too_large`` above :data:`MAX_PIXELS`.
    """
    if not mime_type.startswith("image/"):
        raise PortraitError("unsupported_media", f"{mime_type} is not an image type")
    try:
        with warnings.catch_warnings():
            # Pillow warns before it refuses; the size is checked below instead.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
                if width * height > MAX_PIXELS:
                    raise PortraitError(
                        "image_too_large",
                        f"the portrait is {width}x{height}, over {MAX_PIXELS // 1_000_000} "
                        "megapixels",
                    )
                upright = ImageOps.exif_transpose(image)
                return np.asarray(upright.convert("RGB"), dtype=np.uint8).copy()
    except PortraitError:
        raise
    except Image.DecompressionBombError as error:
        raise PortraitError(
            "image_too_large", "the portrait is over Pillow's limit on decoded pixels"
        ) from error
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise PortraitError("undecodable_image", "the file is not a decodable image") from error


def load_portrait(path: Path) -> npt.NDArray[np.uint8]:
    """Read and decode a portrait file, as :func:`decode_portrait` does.

    Raises:
        OSError: The file cannot be read.
        PortraitError: The file is not a usable portrait.
    """
    return decode_portrait(path.read_bytes())
