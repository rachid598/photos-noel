import hashlib

import numpy as np
import pytest
from PIL import Image

from photostudio.core.imageio import (ImageLoadError, image_size, is_supported, load_image, make_thumbnail,
                                      read_datetime)


def _exif(orientation=1, gps=True, date="2026:11:30 10:00:00"):
    ex = Image.Exif()
    ex[0x0112] = orientation
    ex[0x010F] = "Fabricant test"
    ex.get_ifd(0x8769)[0x9003] = date
    if gps:
        ex.get_ifd(0x8825)[2] = (48.0, 51.0, 0.0)
    return ex.tobytes()


def _marked_image(w=60, h=40):
    a = np.zeros((h, w, 3), np.uint8)
    a[:10, :10] = (255, 0, 0)  # marqueur rouge en haut à gauche
    return a


@pytest.mark.parametrize("orientation,expected_size,red_corner", [
    (1, (60, 40), "tl"), (3, (60, 40), "br"), (6, (40, 60), "tr"), (8, (40, 60), "bl"),
    (2, (60, 40), "tr"), (5, (40, 60), "tl"),
])
def test_exif_orientation_applied(tmp_path, orientation, expected_size, red_corner):
    p = tmp_path / f"orient_{orientation}.jpg"
    Image.fromarray(_marked_image()).save(p, "JPEG", quality=95, exif=_exif(orientation))
    img = load_image(p)
    assert img.original_size == expected_size
    assert image_size(p) == expected_size
    r = img.rgb[..., 0] - img.rgb[..., 1]
    h, w = r.shape
    corners = {"tl": r[:5, :5], "tr": r[:5, w - 5:], "bl": r[h - 5:, :5], "br": r[h - 5:, w - 5:]}
    assert corners[red_corner].mean() > 0.5, corners


def test_formats_roundtrip(tmp_path):
    arr = (np.random.default_rng(0).random((30, 40, 3)) * 255).astype(np.uint8)
    for fmt, ext in (("PNG", ".png"), ("TIFF", ".tif"), ("WEBP", ".webp"), ("JPEG", ".jpg"), ("BMP", ".bmp")):
        p = tmp_path / f"img{ext}"
        Image.fromarray(arr).save(p, fmt, **({"lossless": True} if fmt == "WEBP" else {}))
        assert is_supported(p)
        img = load_image(p)
        assert img.rgb.shape == (30, 40, 3)
        assert img.rgb.dtype == np.float32
        assert np.isfinite(img.rgb).all()


def test_16bit_png_keeps_precision(tmp_path):
    import cv2

    ramp = np.tile(np.linspace(0, 65535, 256, dtype=np.uint16), (8, 1))
    bgr = np.dstack([ramp, ramp, ramp])
    p = tmp_path / "16bits.png"
    ok, buf = cv2.imencode(".png", bgr)
    p.write_bytes(buf.tobytes())
    img = load_image(p)
    assert len(np.unique(img.rgb[0, :, 0])) == 256  # pas de réduction à 8 bits


def test_rgba_grayscale_cmyk(tmp_path):
    rgba = np.zeros((20, 20, 4), np.uint8)
    rgba[..., 3] = 128
    Image.fromarray(rgba, "RGBA").save(tmp_path / "a.png")
    assert load_image(tmp_path / "a.png").alpha is not None
    Image.new("L", (20, 10), 100).save(tmp_path / "g.png")
    assert load_image(tmp_path / "g.png").rgb.shape == (10, 20, 3)
    Image.new("CMYK", (20, 10), (0, 255, 255, 0)).save(tmp_path / "c.jpg")
    c = load_image(tmp_path / "c.jpg").rgb
    assert c[..., 0].mean() > c[..., 1].mean()


@pytest.mark.parametrize("content", [b"", b"not an image", b"\xff\xd8\xff\xe0" + b"\x00" * 50])
def test_corrupted_files_raise_clean_error(tmp_path, content):
    p = tmp_path / "corrompu.jpg"
    p.write_bytes(content)
    with pytest.raises(ImageLoadError):
        load_image(p)


def test_truncated_jpeg(tmp_path):
    arr = (np.random.default_rng(1).random((200, 200, 3)) * 255).astype(np.uint8)
    p = tmp_path / "tronque.jpg"
    Image.fromarray(arr).save(p, "JPEG")
    data = p.read_bytes()
    p.write_bytes(data[: len(data) // 3])
    with pytest.raises(ImageLoadError):
        load_image(p)


def test_missing_file(tmp_path):
    with pytest.raises(ImageLoadError):
        load_image(tmp_path / "absent.jpg")


def test_accented_paths_and_thumbnail(tmp_path):
    d = tmp_path / "Élèves – CM2 « été » ñ ü 日本"
    d.mkdir()
    p = d / "Zoé Ågren-Lefèvre.jpg"
    Image.fromarray(_marked_image(300, 200)).save(p, "JPEG", exif=_exif(1))
    assert load_image(p).original_size == (300, 200)
    t = make_thumbnail(p, 64)
    assert max(t.size) == 64
    assert read_datetime(p) == "2026:11:30 10:00:00"


def test_reduced_load_for_previews(tmp_path):
    p = tmp_path / "grand.jpg"
    Image.fromarray((np.random.default_rng(2).random((1200, 1600, 3)) * 255).astype(np.uint8)).save(p)
    img = load_image(p, max_size=400)
    assert max(img.rgb.shape[:2]) <= 400


def test_loading_never_modifies_original(tmp_path):
    p = tmp_path / "original.jpg"
    Image.fromarray(_marked_image()).save(p, "JPEG", exif=_exif(6))
    before = hashlib.sha256(p.read_bytes()).hexdigest()
    mtime = p.stat().st_mtime_ns
    load_image(p)
    make_thumbnail(p)
    assert hashlib.sha256(p.read_bytes()).hexdigest() == before
    assert p.stat().st_mtime_ns == mtime
