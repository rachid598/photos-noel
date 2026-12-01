"""Test d'intégration de l'interface (Qt hors écran)."""
import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

try:
    from PySide6.QtCore import QEventLoop
    from PySide6.QtWidgets import QApplication
except Exception as exc:  # pragma: no cover - bibliothèques système Qt absentes
    pytest.skip(f"Qt indisponible : {exc}", allow_module_level=True)

pytestmark = pytest.mark.gui


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _wait(app, sec, cond):
    t = time.time()
    while time.time() - t < sec:
        app.processEvents(QEventLoop.AllEvents, 50)
        if cond():
            return True
        time.sleep(0.02)
    return False


def test_main_window_full_workflow(app, photo_dir, tmp_path):
    from photostudio.export.exporter import ExportSettings
    from photostudio.ui.main_window import MainWindow
    from photostudio.ui.viewer import ImageViewer

    w = MainWindow()
    w.show()
    w._import([str(photo_dir)], False)
    assert len(w.project.photos) == 5
    assert _wait(app, 60, lambda: w.viewer.after is not None), "aperçu non affiché"
    # changement de style et de fond : l'aperçu se met à jour sans bloquer
    w.panel.preset_combo.setCurrentIndex(w.panel.preset_combo.findData("noir-et-blanc"))
    w.panel.select_background("noel-sapin")
    assert w.project.settings.background.background_id == "noel-sapin"
    w.process()
    assert w.batch.running
    assert _wait(app, 300, lambda: not w.batch.running), "traitement trop long"
    assert all(p.status == "done" for p in w.project.photos)
    # masque et mode avancé
    w.adv_btn.setChecked(True)
    w.set_view_mode(ImageViewer.MODE_MASK)
    assert _wait(app, 60, lambda: w.viewer.mask is not None)
    # retouche au pinceau
    w._on_stroke("erase", [[0.05, 0.05], [0.1, 0.1]], 0.02)
    assert len(w._current_item().get_edits().strokes) == 1
    w.toggle_theme()
    w.toggle_theme()
    # export
    es = ExportSettings(output_dir=str(tmp_path / "sortie"))
    w.batch.export(w._snapshots(), w._settings_copy(), es)
    assert _wait(app, 300, lambda: not w.batch.running)
    assert len(list((tmp_path / "sortie").iterdir())) == 5
    w.close()
    w.deleteLater()
    app.processEvents()


def test_demo_photos_button(app, tmp_path):
    from photostudio.demo import demo_credits
    from photostudio.ui.main_window import MainWindow

    assert len(demo_credits()) >= 4
    assert all(c["licence"] == "Public domain" for c in demo_credits())
    w = MainWindow()
    w.load_demo()
    assert len(w.project.photos) >= 4
    names = {p.name for p in w.project.photos}
    assert any("fond_vert" in n for n in names)
    w.close()
    w.deleteLater()
    app.processEvents()


def test_christmas_photo_backgrounds_available(app):
    from photostudio.background.library import photo_backgrounds, render_background

    bgs = photo_backgrounds()
    assert len(bgs) >= 5 and all(b.category == "Noël (photos)" for b in bgs)
    img = render_background(bgs[0], 200, 250)
    assert img.shape == (250, 200, 3)


def test_session_type_switch(app):
    from photostudio.ui.main_window import MainWindow

    w = MainWindow()
    p = w.panel
    assert p.session_type.currentData() == "decor"
    assert p.bg_list.isHidden() and w.project.settings.crop.mode == "scene"
    p.session_type.setCurrentIndex(p.session_type.findData("replace"))
    assert w.project.settings.background.background_id != "original"
    assert w.project.settings.crop.mode == "bust" and not p.bg_list.isHidden()
    p.session_type.setCurrentIndex(p.session_type.findData("decor"))
    assert w.project.settings.background.background_id == "original"
    w.close()
    w.deleteLater()
    app.processEvents()
