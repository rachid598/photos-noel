import numpy as np
import pytest

from photostudio.core.color import srgb_to_linear
from photostudio.matting import chroma
from photostudio.matting.engine import (MattingSettings, Stroke, adjust_edges, apply_strokes, combine_hybrid,
                                        compute_alpha, resolve_method)
from photostudio.testing.synthetic import make_portrait

from .conftest import iou, requires_modnet


def _lin(**kw):
    img, gt = make_portrait(600, 750, **kw)
    return srgb_to_linear(img / 255.0), gt


@pytest.mark.parametrize("kw", [
    dict(),
    dict(background="blue", shirt=(150, 40, 40)),
    dict(uneven=0.45),
    dict(curly=True, skin="tres_foncee", hair=(20, 15, 10)),
    dict(glasses=True),
    dict(shadow=True, uneven=0.3),
    dict(two_people=True, shirt=(150, 40, 40)),
], ids=["vert", "bleu", "fond_inegal", "boucles_peau_foncee", "lunettes", "ombre", "groupe"])
def test_chroma_key_quality(kw):
    lin, gt = _lin(**kw)
    a = compute_alpha(lin, MattingSettings(mode="chroma")).alpha
    assert iou(a, gt) > 0.97
    assert np.abs(a - gt).mean() < 0.02


def test_screen_detection():
    lin, _ = _lin()
    assert chroma.detect_screen(lin).kind == "green"
    lin, _ = _lin(background="blue", shirt=(150, 40, 40))
    assert chroma.detect_screen(lin).kind == "blue"
    lin, _ = _lin(background="office")
    assert chroma.detect_screen(lin).kind is None
    assert chroma.screen_from_color((0.2, 0.7, 0.3)) == "green"
    assert chroma.screen_from_color((0.1, 0.3, 0.8)) == "blue"


def test_fine_hair_is_partially_kept():
    img, gt = make_portrait(1200, 1500)
    lin = srgb_to_linear(img / 255.0)
    a = compute_alpha(lin, MattingSettings(mode="chroma")).alpha
    strands = (gt > 0.05) & (gt < 0.72)
    strands[int(gt.shape[0] * 0.4):] = False
    assert a[strands].mean() > 0.35 * gt[strands].mean()


def test_dark_green_clothes_are_protected():
    lin, gt = _lin(shirt=(20, 60, 30))
    a = compute_alpha(lin, MattingSettings(mode="chroma", protect_clothes=True)).alpha
    b = compute_alpha(lin, MattingSettings(mode="chroma", protect_clothes=False)).alpha
    assert iou(a, gt) > iou(b, gt) + 0.2


def test_despill_removes_green_on_edges_keeps_green_clothes():
    lin, gt = _lin()
    a = compute_alpha(lin, MattingSettings(mode="chroma")).alpha
    edge = (a > 0.1) & (a < 0.9)
    out = chroma.despill(lin, a, "green")
    g_excess_before = (lin[..., 1] - np.maximum(lin[..., 0], lin[..., 2]))[edge].mean()
    g_excess_after = (out[..., 1] - np.maximum(out[..., 0], out[..., 2]))[edge].mean()
    assert g_excess_after < g_excess_before * 0.5
    patch = np.zeros((50, 50, 3), np.float32)
    patch[...] = (0.02, 0.35, 0.03)  # pull vert franc, au cœur du sujet
    kept = chroma.despill(patch, np.ones((50, 50), np.float32), "green")
    assert kept[..., 1].mean() > 0.3


def test_strokes_keep_and_erase():
    a = np.zeros((100, 100), np.float32)
    keep = Stroke("keep", [[0.2, 0.5], [0.8, 0.5]], radius=0.05, hardness=1.0)
    out = apply_strokes(a, [keep])
    assert out[50, 50] > 0.95 and out[10, 10] == 0
    erase = Stroke("erase", [[0.5, 0.5]], radius=0.1, hardness=1.0)
    out2 = apply_strokes(out, [erase])
    assert out2[50, 50] < 0.05 and out2[50, 25] > 0.9


def test_edge_adjust_and_feather():
    a = np.zeros((200, 200), np.float32)
    a[50:150, 50:150] = 1
    grown = adjust_edges(a, 1.0, 0.0)
    shrunk = adjust_edges(a, -1.0, 0.0)
    assert grown.sum() > a.sum() > shrunk.sum()
    soft = adjust_edges(a, 0.0, 1.0)
    assert ((soft > 0.05) & (soft < 0.95)).sum() > ((a > 0.05) & (a < 0.95)).sum()


def test_hybrid_combination_protects_core_and_removes_far_objects():
    ai = np.zeros((300, 300), np.float32)
    ai[100:300, 100:200] = 1
    ch = ai.copy()
    ch[150:250, 120:180] = 0  # vêtement de la couleur du fond
    ch[10:60, 10:60] = 1  # objet lointain (pied de lumière)
    out = combine_hybrid(ch, ai)
    assert out[200, 150] > 0.9
    assert out[30, 30] < 0.1


def test_method_resolution():
    green = chroma.ScreenInfo("green", 0.9)
    none = chroma.ScreenInfo(None, 0.1)
    assert resolve_method(MattingSettings(mode="auto"), green, True) == "hybrid"
    assert resolve_method(MattingSettings(mode="auto"), green, False) == "chroma"
    assert resolve_method(MattingSettings(mode="auto"), none, True) == "ai"
    assert resolve_method(MattingSettings(mode="auto"), none, False) == "none"
    assert resolve_method(MattingSettings(mode="none"), green, True) == "none"


@requires_modnet
@pytest.mark.parametrize("kw", [dict(background="office"), dict(), dict(skin="tres_foncee", curly=True)],
                         ids=["fond_ordinaire", "fond_vert", "boucles"])
def test_ai_and_hybrid_matting(kw):
    lin, gt = _lin(**kw)
    r = compute_alpha(lin, MattingSettings(mode="auto"))
    assert r.method in ("ai", "hybrid")
    assert iou(r.alpha, gt) > (0.93 if r.method == "ai" else 0.97)
