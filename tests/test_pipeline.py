import numpy as np
import pytest

from photostudio.core.analysis import analyze
from photostudio.core.color import linear_to_oklab, luminance, srgb_to_linear
from photostudio.core.pipeline import Adjustments, SessionStats, develop, finish, resolve_params
from photostudio.core.tone import build_tone_lut, monotone_curve
from photostudio.presets.builtin import BUILTIN_PRESETS
from photostudio.presets.model import PresetParams
from photostudio.testing.synthetic import SKIN_TONES, make_portrait


def run(lin, alpha=None, pp=None, intensity=1.0, adj=None, session=None):
    an = analyze(lin, alpha)
    d = resolve_params(pp or PresetParams(), an, intensity, session, adj)
    return finish(develop(lin, d), d), d, an


def test_curves_are_monotone():
    for c in (-1, -0.5, 0, 0.5, 1):
        for m in (-1, 0, 1):
            lut = build_tone_lut(c, m, 0.03, 0.95, 0.3)
            assert np.all(np.diff(lut) >= -1e-6)
    lut = monotone_curve([0, 0.5, 1], [0, 0.5, 1])
    assert np.allclose(lut, np.linspace(0, 1, len(lut)), atol=1e-4)


@pytest.mark.parametrize("preset", BUILTIN_PRESETS, ids=lambda p: p.id)
def test_every_preset_produces_valid_image(portrait, preset):
    lin, alpha = portrait
    out, _, _ = run(lin, alpha, preset.params)
    assert out.shape == lin.shape and out.dtype == np.float32
    assert np.isfinite(out).all()
    assert out.min() >= 0


def test_underexposed_is_brightened_overexposed_is_darkened():
    img, a = make_portrait(500, 625, exposure=0.35, background="grey", seed=1)
    lin = srgb_to_linear(img / 255.0)
    out, d, _ = run(lin, a)
    assert d.exposure_ev > 0.5
    assert luminance(out).mean() > luminance(lin).mean() * 1.6
    img, a = make_portrait(500, 625, exposure=1.0, background="grey", seed=1)
    bright = np.clip(srgb_to_linear(img / 255.0) * 2.2, 0, 1)
    out, d, _ = run(bright, a)
    assert d.exposure_ev < 0
    assert luminance(out).mean() < luminance(bright).mean()


def test_color_cast_is_reduced_but_not_overcorrected():
    img, a = make_portrait(500, 625, background="grey", shirt=(128, 128, 128), cast=(1.15, 1.0, 0.8))
    lin = srgb_to_linear(img / 255.0)
    out, d, an = run(lin, a)
    grey_region = (slice(10, 60), slice(10, 60))  # fond gris neutre d'origine
    before = lin[grey_region].reshape(-1, 3).mean(0)
    after = out[grey_region].reshape(-1, 3).mean(0)
    cast_before = abs(np.log(before[0] / before[2]))
    cast_after = abs(np.log(after[0] / after[2]))
    assert cast_after < cast_before * 0.75
    # un pull coloré seul ne doit pas déclencher une correction
    img, a = make_portrait(500, 625, background="grey", shirt=(40, 60, 160))
    an2 = analyze(srgb_to_linear(img / 255.0), a)
    assert abs(an2.wb_log_gains[0]) < 0.05 and abs(an2.wb_log_gains[1]) < 0.05


def test_intensity_zero_is_almost_identity(portrait):
    lin, alpha = portrait
    lin = np.clip(lin, 0, 0.7)
    out, _, _ = run(lin, alpha, intensity=0.0)
    assert np.abs(out - lin).mean() < 0.01


@pytest.mark.parametrize("skin", list(SKIN_TONES))
def test_skin_tones_are_not_artificially_lightened(skin):
    """Une photo correctement exposée ne doit pas voir la peau éclaircie, quelle que soit la carnation."""
    img, a = make_portrait(500, 625, skin=skin, background="grey", seed=2)
    lin = srgb_to_linear(img / 255.0)
    out, _, _ = run(lin, a)
    face = (slice(int(625 * 0.36), int(625 * 0.46)), slice(int(500 * 0.42), int(500 * 0.52)))
    ratio = luminance(out[face]).mean() / luminance(lin[face]).mean()
    assert 0.7 < ratio < 1.45, ratio
    # teinte de la peau conservée (pas de virage)
    h0 = np.degrees(np.arctan2(*linear_to_oklab(lin[face]).reshape(-1, 3).mean(0)[[2, 1]]))
    h1 = np.degrees(np.arctan2(*linear_to_oklab(out[face]).reshape(-1, 3).mean(0)[[2, 1]]))
    assert abs(h1 - h0) < 12


def test_saturation_is_capped():
    lin = np.zeros((40, 40, 3), np.float32)
    lin[..., 0] = 0.9
    lin[..., 1] = 0.02
    lin[..., 2] = 0.02
    pp = PresetParams(saturation=1.0, vibrance=1.0, max_chroma=0.2)
    out, _, _ = run(lin, None, pp)
    c = np.hypot(*np.moveaxis(linear_to_oklab(out)[..., 1:], -1, 0))
    assert c.max() <= 0.2 + 1e-3


def test_black_and_white_look_is_neutral(portrait):
    lin, alpha = portrait
    bw = next(p for p in BUILTIN_PRESETS if p.id == "noir-et-blanc")
    out, _, _ = run(lin, alpha, bw.params)
    lab = linear_to_oklab(out)
    assert np.abs(lab[..., 1:]).mean() < 0.01


def test_no_halo_from_sharpening():
    lin = np.full((200, 200, 3), 0.1, np.float32)
    lin[:, 100:] = 0.6
    pp = PresetParams(sharpen=1.5, microcontrast=1.0, denoise=0, chroma_denoise=0, contrast=0,
                      target_contrast=0, auto_exposure=0, auto_wb=0, shadows=0, highlights=0, auto_levels=0)
    out, _, _ = run(lin, None, pp)
    L = luminance(out)
    # dépassement limité de part et d'autre du bord
    assert L[:, 90:100].min() > L[:, :50].mean() * 0.8
    assert L[:, 100:110].max() < L[:, 150:].mean() * 1.15


def test_session_harmonization_reduces_spread():
    rng = np.random.default_rng(5)
    ans, lins = [], []
    for i in range(8):
        img, a = make_portrait(300, 375, exposure=float(rng.uniform(0.5, 1.1)), background="grey", seed=i)
        lin = srgb_to_linear(img / 255.0)
        lins.append((lin, a))
        ans.append(analyze(lin, a))
    session = SessionStats.from_analyses(ans)
    pp = PresetParams(harmonize=0.0)
    pph = PresetParams(harmonize=0.8)
    ev_free = [resolve_params(pp, an, 1.0, session).exposure_ev for an in ans]
    ev_h = [resolve_params(pph, an, 1.0, session).exposure_ev for an in ans]
    assert np.std(ev_h) < np.std(ev_free)


def test_manual_adjustments_are_applied(portrait):
    lin, alpha = portrait
    base, _, _ = run(lin, alpha)
    brighter, d, _ = run(lin, alpha, adj=Adjustments(exposure=0.7))
    assert luminance(brighter).mean() > luminance(base).mean() * 1.2
    warmer, _, _ = run(lin, alpha, adj=Adjustments(temperature=0.8))
    assert (warmer[..., 0] / (warmer[..., 2] + 1e-4)).mean() > (base[..., 0] / (base[..., 2] + 1e-4)).mean()


def test_noise_reduction_reduces_noise():
    rng = np.random.default_rng(0)
    lin = np.full((256, 256, 3), 0.2, np.float32) + rng.normal(0, 0.03, (256, 256, 3)).astype(np.float32)
    lin = np.clip(lin, 0, 1)
    pp = PresetParams(denoise=1.0, chroma_denoise=1.0, sharpen=0, microcontrast=0)
    out, _, _ = run(lin, None, pp)
    lab_in, lab_out = linear_to_oklab(lin), linear_to_oklab(out)
    assert lab_out[..., 1].std() < lab_in[..., 1].std() * 0.7


@pytest.mark.parametrize("exposure", [0.5, 1.0])
def test_exposure_correction_is_independent_of_skin_tone(exposure):
    """Équité : à éclairage identique, la correction d'exposition est la même
    quelle que soit la carnation de l'enfant."""
    evs = []
    for skin in SKIN_TONES:
        img, a = make_portrait(500, 625, skin=skin, background="grey", seed=2, exposure=exposure)
        an = analyze(srgb_to_linear(img / 255.0), a)
        evs.append(resolve_params(PresetParams(), an).exposure_ev)
    assert max(evs) - min(evs) < 0.1, evs
