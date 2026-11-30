import numpy as np

from photostudio.core import color


def test_srgb_roundtrip():
    x = np.linspace(0, 1, 1001, dtype=np.float32)
    assert np.abs(color.linear_to_srgb(color.srgb_to_linear(x)) - x).max() < 1e-5


def test_srgb_reference_values():
    # 18 % de gris linéaire ≈ 46 % en sRGB
    assert abs(float(color.linear_to_srgb(np.array([0.18]))[0]) - 0.4614) < 2e-3
    assert float(color.srgb_to_linear(np.array([1.0]))[0]) == 1.0


def test_oklab_roundtrip_and_neutral_axis():
    rgb = np.random.default_rng(0).random((32, 32, 3)).astype(np.float32)
    back = color.oklab_to_linear(color.linear_to_oklab(rgb))
    assert np.abs(back - rgb).max() < 1e-4
    gray = np.full((4, 4, 3), 0.5, np.float32)
    lab = color.linear_to_oklab(gray)
    assert np.abs(lab[..., 1:]).max() < 1e-4  # le gris est neutre


def test_luminance_and_max3():
    rgb = np.random.default_rng(1).random((10, 12, 3)).astype(np.float32)
    assert np.allclose(color.luminance(rgb), rgb @ color.LUMA, atol=1e-5)
    assert np.allclose(color.max3(rgb), rgb.max(axis=2))


def test_white_balance_gains_preserve_luminance():
    for d in (-1, -0.3, 0.4, 1):
        g = color.kelvin_to_rgb_gains(d)
        assert abs(float(g @ color.LUMA) - 1) < 1e-5
        t = color.tint_to_rgb_gains(d)
        assert abs(float(t @ color.LUMA) - 1) < 1e-5
    warm = color.kelvin_to_rgb_gains(0.5)
    assert warm[0] > warm[2]


def test_skin_likelihood_covers_all_skin_tones():
    from photostudio.testing.synthetic import SKIN_TONES

    for name, c in SKIN_TONES.items():
        px = color.srgb_to_linear(np.array(c, np.float32)[None, None] / 255.0)
        assert color.skin_likelihood(px)[0, 0] > 0.3, name
    for c in [(40, 170, 60), (40, 60, 200), (128, 128, 128)]:
        px = color.srgb_to_linear(np.array(c, np.float32)[None, None] / 255.0)
        assert color.skin_likelihood(px)[0, 0] < 0.2, c
