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
