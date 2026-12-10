"""Decoding and checking the portrait a talking avatar renders."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image
from pillow_heif import from_pillow

from reactor_runtime.apps.avatar import portrait
from reactor_runtime.apps.avatar.portrait import PortraitError, decode_portrait


def encoded(image: Image.Image, format: str, **params: object) -> bytes:
    out = io.BytesIO()
    image.save(out, format=format, **params)
    return out.getvalue()


def picture(width: int, height: int) -> Image.Image:
    data = np.zeros((height, width, 3), dtype=np.uint8)
    data[0, 0] = (255, 0, 0)
    return Image.fromarray(data)


@pytest.mark.parametrize("format", ["PNG", "JPEG", "WEBP"])
def test_a_portrait_decodes_to_rgb(format: str) -> None:
    decoded = decode_portrait(encoded(picture(6, 4), format), "image/x")

    assert decoded.shape == (4, 6, 3)
    assert decoded.dtype == np.uint8


def test_a_heic_portrait_decodes() -> None:
    out = io.BytesIO()
    from_pillow(picture(16, 8)).save(out, format="HEIF")

    assert decode_portrait(out.getvalue(), "image/heic").shape == (8, 16, 3)


def test_a_portrait_is_turned_upright_by_its_exif_orientation() -> None:
    image = picture(6, 4)
    exif = image.getexif()
    exif[0x0112] = 6  # rotated 90 degrees clockwise when shown
    data = encoded(image, "JPEG", exif=exif)

    assert decode_portrait(data, "image/jpeg").shape == (6, 4, 3)


def test_a_grayscale_or_transparent_portrait_comes_out_rgb() -> None:
    gray = Image.new("L", (3, 2), 128)
    rgba = Image.new("RGBA", (3, 2), (1, 2, 3, 4))

    assert decode_portrait(encoded(gray, "PNG")).shape == (2, 3, 3)
    assert decode_portrait(encoded(rgba, "PNG"))[0, 0].tolist() == [1, 2, 3]


def test_a_type_that_is_not_an_image_is_refused_unread() -> None:
    with pytest.raises(PortraitError) as refused:
        decode_portrait(b"whatever", "application/pdf")
    assert refused.value.code == "unsupported_media"


@pytest.mark.parametrize("data", [b"", b"not an image", encoded(picture(6, 4), "PNG")[:40]])
def test_bytes_that_do_not_decode_are_refused(data: bytes) -> None:
    with pytest.raises(PortraitError) as refused:
        decode_portrait(data, "image/png")
    assert refused.value.code == "undecodable_image"


def test_a_portrait_over_the_pixel_limit_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(portrait, "MAX_PIXELS", 20)

    with pytest.raises(PortraitError) as refused:
        decode_portrait(encoded(picture(6, 4), "PNG"), "image/png")
    assert refused.value.code == "image_too_large"


def test_a_portrait_over_pillows_pixel_limit_is_too_large(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 10)

    with pytest.raises(PortraitError) as refused:
        decode_portrait(encoded(picture(40, 40), "PNG"))

    assert refused.value.code == "image_too_large"
