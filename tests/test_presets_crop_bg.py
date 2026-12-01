import json

import numpy as np
import pytest

from photostudio.background.compose import BackgroundSettings, composite
from photostudio.background.library import BUILTIN_BACKGROUNDS, BackgroundLibrary, render_background
from photostudio.crop.framing import CropAdjust, CropSettings, compute_crop, print_pixel_size
from photostudio.presets.builtin import BUILTIN_PRESETS, PresetManager
from photostudio.presets.model import Preset, PresetParams

# ---------------------------------------------------------------- presets


def test_builtin_presets_complete():
    ids = {p.id for p in BUILTIN_PRESETS}
    assert len(BUILTIN_PRESETS) >= 10
    for needed in ("classique", "naturel", "lumineux", "chaleureux", "premium", "noir-et-blanc", "vintage",
                   "noel", "auto", "personnalise"):
        assert needed in ids


def test_preset_json_roundtrip(tmp_path):
    p = Preset("test", "Mon style « été »", "desc", PresetParams(contrast=0.3, look="vintage"))
    f = tmp_path / "style.json"
    p.save(f)
    data = json.loads(f.read_text(encoding="utf-8"))
    assert data["format"] == "photostudio-ecole-preset"
    q = Preset.load(f)
    assert q.name == p.name and q.params.contrast == pytest.approx(0.3) and q.params.look == "vintage"


def test_preset_invalid_files(tmp_path):
    f = tmp_path / "x.json"
    f.write_text("{pas du json", encoding="utf-8")
    with pytest.raises(ValueError):
        Preset.load(f)
    f.write_text(json.dumps({"format": "autre"}), encoding="utf-8")
    with pytest.raises(ValueError):
        Preset.load(f)
    # clés inconnues et valeurs invalides ignorées
    pp = PresetParams.from_dict({"contrast": "abc", "inconnu": 3, "look": "fluo", "sharpen": 0.2})
    assert pp.contrast == PresetParams().contrast and pp.look == "none" and pp.sharpen == 0.2


def test_preset_manager(tmp_path):
    m = PresetManager(tmp_path / "presets")
    base = m.get("classique")
    saved = m.save_user(base.copy(name="Ma classe"))
    assert saved.id != "classique" and not saved.builtin
    assert any(p.id == saved.id for p in m.all())
    out = tmp_path / "export.json"
    m.export_file(saved.id, out)
    imported = m.import_file(out)
    assert imported.id != saved.id  # identifiant unique
    m.delete_user(imported.id)
    m2 = PresetManager(tmp_path / "presets")
    assert {p.id for p in m2.all()} >= {saved.id}
    assert m.get("inexistant").id == "classique"

# ---------------------------------------------------------------- cadrage


def face(x, y, w, h):
    return [x, y, w, h, 0.9]


@pytest.mark.parametrize("mode", ["face", "bust", "wide"])
@pytest.mark.parametrize("ratio", ["2:3", "3:4", "4:5", "1:1", "10x15", "13x18", "15x20"])
def test_crop_ratio_and_head_kept(mode, ratio):
    W, H = 3000, 4000
    f = face(0.42, 0.25, 0.16, 0.12)
    r = compute_crop(W, H, [f], CropSettings(mode=mode, ratio=ratio, headroom=0.08))
    assert 0 <= r.x and 0 <= r.y and r.x + r.w <= W + 1 and r.y + r.h <= H + 1
    from photostudio.crop.framing import RATIOS

    target = RATIOS[ratio][1]
    assert r.w / r.h == pytest.approx(target, rel=0.02)
    head_top = (0.25 - 0.55 * 0.12) * H
    assert r.y <= head_top + 1  # la tête n'est pas coupée
    fx0, fx1 = 0.42 * W, (0.42 + 0.16) * W
    assert r.x <= fx0 and r.x + r.w >= fx1


def test_crop_consistent_across_batch():
    """Même taille de visage → même cadrage relatif (portraits alignés)."""
    s = CropSettings(mode="bust", ratio="4:5")
    a = compute_crop(3000, 4000, [face(0.40, 0.25, 0.16, 0.12)], s)
    b = compute_crop(3000, 4000, [face(0.45, 0.28, 0.16, 0.12)], s)
    assert a.h == pytest.approx(b.h, rel=1e-3)
    eye_a = (0.25 * 4000 - a.y) / a.h
    eye_b = (0.28 * 4000 - b.y) / b.h
    assert eye_a == pytest.approx(eye_b, abs=1e-3)


def test_group_photo_keeps_everyone():
    W, H = 4000, 3000
    faces = [face(0.08, 0.3, 0.07, 0.09), face(0.45, 0.32, 0.07, 0.09), face(0.85, 0.28, 0.07, 0.09)]
    r = compute_crop(W, H, faces, CropSettings(mode="face", ratio="4:5"))
    assert "group" in r.flags
    for f in faces:
        assert r.x <= f[0] * W + 1 and r.x + r.w >= (f[0] + f[2]) * W - 1


def test_head_at_top_edge_is_flagged_not_cut():
    r = compute_crop(3000, 4000, [face(0.42, 0.01, 0.16, 0.12)], CropSettings(mode="bust", ratio="4:5"))
    assert r.y == 0
    assert "head_cut" in r.flags


def test_no_face_and_original():
    r = compute_crop(3000, 4000, [], CropSettings(mode="bust", ratio="1:1"))
    assert "no_face" in r.flags and r.w == pytest.approx(r.h)
    r = compute_crop(3000, 4000, [], CropSettings(mode="original", ratio="original"))
    assert (r.x, r.y, r.w, r.h) == (0, 0, 3000, 4000)


def test_manual_crop_adjust_is_clamped():
    r = compute_crop(3000, 4000, [face(0.42, 0.25, 0.16, 0.12)], CropSettings(),
                     adjust=CropAdjust(dx=5.0, dy=-5.0, scale=10))
    assert r.x >= 0 and r.y >= 0 and r.x + r.w <= 3000 + 1 and r.y + r.h <= 4000 + 1


def test_print_sizes():
    assert print_pixel_size("10x15", 300) == (1181, 1772)
    assert print_pixel_size("15x20", 300) == (1772, 2362)
    assert print_pixel_size("10x15", 300, landscape=True) == (1772, 1181)
    assert print_pixel_size("4:5", 300) is None

# ---------------------------------------------------------------- fonds


@pytest.mark.parametrize("spec", [b for b in BUILTIN_BACKGROUNDS if b.kind not in ("original", "transparent")],
                         ids=lambda b: b.id)
def test_backgrounds_render(spec):
    a = render_background(spec, 120, 150)
    b = render_background(spec, 120, 150)
    assert a.shape == (150, 120, 3) and np.isfinite(a).all() and a.min() >= 0
    assert np.array_equal(a, b)  # déterministe


def test_background_zoom_offset_and_custom(tmp_path):
    from PIL import Image

    spec = next(b for b in BUILTIN_BACKGROUNDS if b.id == "studio-bleu")
    z = render_background(spec, 100, 100, zoom=2.0, offset=(0.5, -0.5))
    assert z.shape == (100, 100, 3)
    src = tmp_path / "fond été.png"
    Image.new("RGB", (64, 48), (10, 200, 30)).save(src)
    lib = BackgroundLibrary(tmp_path / "lib")
    custom = lib.import_image(src)
    assert any(b.id == custom.id for b in lib.all())
    img = render_background(custom, 50, 80)
    assert img.shape == (80, 50, 3) and img[..., 1].mean() > img[..., 0].mean()
    lib.remove(custom.id)
    assert not any(b.id == custom.id for b in lib.all())
    assert src.exists()  # l'original importé n'est pas touché


def test_composite_respects_alpha():
    subj = np.full((50, 50, 3), 0.5, np.float32)
    bg = np.zeros((50, 50, 3), np.float32)
    bg[..., 2] = 0.8
    a = np.zeros((50, 50), np.float32)
    a[10:40, 10:40] = 1
    out = composite(subj, a, bg, BackgroundSettings(harmonize=0, light_wrap=0, shadow=0))
    assert np.allclose(out[25, 25], 0.5, atol=1e-4)
    assert np.allclose(out[2, 2], bg[2, 2], atol=1e-4)
    out2 = composite(subj, a, bg, BackgroundSettings(shadow=1.0, harmonize=0, light_wrap=0))
    assert out2[42, 42, 2] < out[42, 42, 2]  # ombre douce sur le fond


@pytest.mark.parametrize("ratio", ["original", "10x15", "13x18", "15x20", "4:5"])
def test_scene_mode_keeps_landscape_decor_and_head(ratio):
    """Décor réel photographié en paysage : le cadre reste en paysage, centré
    sur l'enfant, et ne coupe jamais la tête."""
    W, H = 3000, 2000
    f = face(0.60, 0.20, 0.07, 0.11)
    r = compute_crop(W, H, [f], CropSettings(mode="scene", ratio=ratio))
    assert r.w >= r.h  # orientation paysage conservée
    assert r.h == pytest.approx(H, rel=0.01)  # plan large : toute la hauteur du décor
    assert r.y <= (0.20 - 0.55 * 0.11) * H + 1  # tête dans le cadre
    cx = r.x + r.w / 2
    assert abs(cx - min(max((0.60 + 0.035) * W, r.w / 2), W - r.w / 2)) < 2  # centré sur l'enfant


def test_default_settings_keep_real_decor():
    from photostudio.render import RenderSettings

    s = RenderSettings()
    assert s.background.background_id == "original" and s.crop.mode == "scene"
