import numpy as np

from photostudio.core.color import linear_to_oklab, srgb_to_linear
from photostudio.core.pipeline import DevelopParams, finish
from photostudio.core.style_ref import apply_style, style_signature
from photostudio.presets.model import PresetParams
from photostudio.testing.synthetic import make_portrait


def _lin(**kw):
    img, a = make_portrait(400, 500, background="grey", **kw)
    return srgb_to_linear(img), a


def test_signature_is_small_json():
    lin, _ = _lin()
    sig = style_signature(lin)
    assert set(sig) == {"version", "L_pct", "zones_ab", "chroma_med"}
    import json

    assert len(json.dumps(sig)) < 1000  # l'image de référence n'est pas conservée


def test_same_image_reference_is_near_identity():
    lin, _ = _lin()
    out = apply_style(lin, style_signature(lin), 1.0)
    assert np.abs(out - lin).mean() < 0.01


def test_style_moves_toward_reference_but_preserves_skin_hue():
    lin, a = _lin(skin="mate")
    warm = np.clip(lin * np.array([1.25, 1.0, 0.75], np.float32), 0, 1)  # référence très chaude
    out = apply_style(lin, style_signature(warm), 1.0)
    lab0, lab1, labw = linear_to_oklab(lin), linear_to_oklab(out), linear_to_oklab(warm)
    bg = (slice(5, 60), slice(5, 60))
    assert labw[bg][..., 2].mean() > lab1[bg][..., 2].mean() > lab0[bg][..., 2].mean()  # fond réchauffé, borné
    face = (slice(190, 230), slice(185, 215))
    h0 = np.degrees(np.arctan2(lab0[face][..., 2].mean(), lab0[face][..., 1].mean()))
    h1 = np.degrees(np.arctan2(lab1[face][..., 2].mean(), lab1[face][..., 1].mean()))
    assert abs(h1 - h0) < 8


def test_style_is_bounded_and_geometry_free():
    lin, _ = _lin()
    extreme = {"version": 1, "L_pct": [0.9] * 9, "zones_ab": [[0.2, 0.2]] * 3, "chroma_med": 1.0}
    out = apply_style(lin, extreme, 1.0)
    lab0, lab1 = linear_to_oklab(lin), linear_to_oklab(out)
    assert np.abs(lab1[..., 1:] - lab0[..., 1:]).max() < 0.15
    # aucune opération géométrique : les contours restent aux mêmes positions
    g0 = np.abs(np.diff(lab0[..., 0], axis=1)).argmax(axis=1)
    g1 = np.abs(np.diff(lab1[..., 0], axis=1)).argmax(axis=1)
    assert (g0 == g1).mean() > 0.9


def test_preset_with_reference_look_roundtrip_and_render():
    lin, a = _lin()
    sig = style_signature(lin * np.array([1.1, 1.0, 0.9], np.float32))
    pp = PresetParams.from_dict({"look": "reference", "style_ref": sig, "look_strength": 0.8})
    assert PresetParams.from_dict(pp.to_dict()).style_ref == sig
    d = DevelopParams(look="reference", look_strength=0.8, style_ref=sig)
    out = finish(lin, d)
    assert out.shape == lin.shape and np.isfinite(out).all()
