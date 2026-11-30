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


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    argv = list(sys.argv if argv is None else argv)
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
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
