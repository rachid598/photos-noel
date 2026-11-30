"""Le détourage défaillant doit être signalé (catégorie « À vérifier »)."""
import numpy as np
from PIL import Image

from photostudio.batch.tasks import task_finalize, task_prepare
from photostudio.render import RenderSettings
from photostudio.testing.synthetic import make_portrait

from .conftest import requires_modnet


def _finalize(tmp_path, **kw):
    img, _ = make_portrait(700, 875, **kw)
    p = tmp_path / "x.jpg"
    Image.fromarray(img).save(p, quality=93)
    s = RenderSettings()
    s.background.background_id = "studio-gris"
    prep = task_prepare("x", str(p), str(tmp_path / "c"), s.to_dict(), {})["prepared"]
    return task_finalize("x", str(p), str(tmp_path / "c"), s.to_dict(), prep, {}), prep


def test_green_clothes_removed_with_background_is_flagged(tmp_path):
    res, _ = _finalize(tmp_path, shirt=(60, 170, 75))  # pull exactement de la couleur du fond
    codes = {i["code"] for i in res["issues"]}
    assert "detourage" in codes and res["review"]


def test_good_green_screen_portrait_is_not_flagged_for_matting(tmp_path):
    res, _ = _finalize(tmp_path, shirt=(150, 40, 40))
    assert "detourage" not in {i["code"] for i in res["issues"]}


@requires_modnet
def test_reliability_indicators_are_recorded(tmp_path):
    _, prep = _finalize(tmp_path, shirt=(150, 40, 40))
    assert prep["method"] == "hybrid"
    assert prep["matte_disagreement"] >= 0 and prep["chroma_ai_disagreement"] is not None


def test_reliability_thresholds_flag_uncertain_mattes():
    from photostudio.qc import checks
    from photostudio.render import Prepared

    base = dict(analysis={}, faces=[], screen="green", screen_confidence=1, width=10, height=10, method="hybrid")
    ok = Prepared(**base, matte_disagreement=0.005, matte_mush=0.01, chroma_ai_disagreement=0.01)
    assert checks.check_matte_reliability(ok) == []
    for bad in (dict(matte_disagreement=0.05), dict(matte_mush=0.08), dict(chroma_ai_disagreement=0.1)):
        p = Prepared(**base, **{**dict(matte_disagreement=0.0, matte_mush=0.0, chroma_ai_disagreement=0.0), **bad})
        assert checks.check_matte_reliability(p), bad
    assert np.isfinite(checks.DISAGREEMENT_THRESHOLD)
