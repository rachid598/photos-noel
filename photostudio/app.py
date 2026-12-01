"""Point d'entrée de l'application graphique."""
from __future__ import annotations

import logging
import multiprocessing
import os
import sys


def _setup_logging() -> None:
    """Journal local minimal : aucun nom de fichier ni donnée personnelle n'est
    journalisé au niveau INFO ; le journal reste sur l'ordinateur."""
    from .utils.paths import user_data_dir

    level = logging.DEBUG if os.environ.get("PHOTOSTUDIO_DEBUG") == "1" else logging.WARNING
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    try:
        log_path = user_data_dir() / "journal.txt"
        if log_path.exists() and log_path.stat().st_size > 2_000_000:
            log_path.unlink()
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    except Exception:
        pass
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s : %(message)s", handlers=handlers)


def self_test() -> int:
    """Vérification sans interface d'une version compilée : traite un portrait
    synthétique de bout en bout (lecture, détourage, retouche, export)."""
    import tempfile
    import time
    from pathlib import Path

    from . import __version__
    from .export.exporter import ExportSettings, encode_image
    from .matting import ai
    from .matting.models import find_model
    from .render import RenderSettings, prepare, render
    from .testing.synthetic import make_portrait, save_jpeg

    # Garde réseau : toute tentative de connexion fait échouer l'auto-test.
    import socket

    attempts: list[str] = []

    def _deny(*args, **_kw):
        attempts.append(repr(args[1:] if len(args) > 1 else args))
        raise OSError("réseau interdit pendant l'auto-test")

    socket.socket.connect = _deny  # type: ignore[assignment]
    socket.socket.connect_ex = _deny  # type: ignore[assignment]
    socket.create_connection = _deny  # type: ignore[assignment]
    socket.getaddrinfo = _deny  # type: ignore[assignment]
    t0 = time.time()
    d = Path(tempfile.mkdtemp(prefix="photostudio-selftest-"))
    os.environ.setdefault("PHOTOSTUDIO_HOME", str(d / "home"))
    img, _ = make_portrait(900, 1125)
    src = d / "élève été.jpg"
    save_jpeg(src, img)
    s = RenderSettings()
    s.background.background_id = "noel-lumieres"
    p = prepare(src, d / "cache", "test", s)
    r = render(src, p, s)
    data, _ = encode_image(r.rgb, r.alpha, ExportSettings())
    ok = len(data) > 10000 and r.rgb.size > 0
    print(f"PhotoStudio École {__version__} — auto-test {'OK' if ok else 'ÉCHEC'}")
    print(f"  modèle MODNet : {'présent' if ai.is_available() else 'ABSENT'} ; YuNet : "
          f"{'présent' if find_model('yunet') else 'ABSENT'}")
    print(f"  méthode de détourage : {p.method} ; visages : {len(p.faces)} ; durée : {time.time() - t0:.1f} s")
    if os.environ.get("PHOTOSTUDIO_SELFTEST_GUI") == "1":
        from PySide6.QtWidgets import QApplication

        from .ui.main_window import MainWindow

        app = QApplication.instance() or QApplication([])
        w = MainWindow()
        w.close()
        w.deleteLater()
        app.processEvents()
        print("  interface : OK")
    code = 0 if ok else 1
    if attempts:
        print(f"  ÉCHEC : {len(attempts)} tentative(s) de connexion réseau détectée(s)")
        code = 1
    else:
        print("  réseau : aucune tentative de connexion")
    # Auto-test terminé : sortie immédiate, sans dépendre de l'ordre de
    # destruction des objets Qt/ONNX à la fin de l'interpréteur.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    argv = list(sys.argv if argv is None else argv)
    if "--self-test" in argv:
        return self_test()
    if "--version" in argv:
        from . import __version__

        print(__version__)
        return 0
    # Garanties hors ligne : aucune télémétrie / aucun accès réseau implicite
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
    _setup_logging()
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(argv)
    app.setApplicationName("PhotoStudio École")
    app.setOrganizationName("PhotoStudioEcole")
    from .ui.icons import app_icon
    from .ui.main_window import MainWindow

    app.setWindowIcon(app_icon())
    project = next((a for a in argv[1:] if a.lower().endswith(".psproj")), None)
    win = MainWindow(project)
    win.show()
    code = app.exec()
    # Le projet est déjà sauvegardé et les tâches arrêtées (closeEvent) : sortie
    # directe, sans dépendre de l'ordre de destruction des objets Qt et ONNX
    # (évite des plantages à la fermeture observés sous Windows et macOS).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    raise SystemExit(main())
