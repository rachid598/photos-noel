"""Configuration commune des tests.

- Toutes les images de test sont SYNTHÉTIQUES (aucune photo réelle).
- Le réseau est bloqué pendant toute la session de tests : l'application doit
  fonctionner entièrement hors ligne.
"""
from __future__ import annotations

import os
import socket
from pathlib import Path

import numpy as np
import pytest

from photostudio.core.color import srgb_to_linear
from photostudio.testing.synthetic import make_portrait, save_jpeg


class NetworkBlocked(RuntimeError):
    pass


@pytest.fixture(autouse=True, scope="session")
def no_network():
    """Toute tentative de connexion réseau fait échouer le test."""
    orig_connect = socket.socket.connect
    orig_create = socket.create_connection

    def guard(*_a, **_k):
        raise NetworkBlocked("Accès réseau interdit pendant les tests (fonctionnement hors ligne).")

    socket.socket.connect = guard  # type: ignore[assignment]
    socket.create_connection = guard  # type: ignore[assignment]
    yield
    socket.socket.connect = orig_connect  # type: ignore[assignment]
    socket.create_connection = orig_create  # type: ignore[assignment]


@pytest.fixture(autouse=True)
def isolated_home(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("PHOTOSTUDIO_HOME", str(home))
    return home


@pytest.fixture
def portrait():
    img, alpha = make_portrait(600, 750, seed=3)
    return srgb_to_linear(img / 255.0), alpha


@pytest.fixture
def photo_dir(tmp_path) -> Path:
    """Dossier au nom accentué contenant quelques portraits JPEG synthétiques."""
    d = tmp_path / "Photos école été – classe CE2"
    d.mkdir()
    skins = ["tres_claire", "claire", "mate", "foncee", "tres_foncee"]
    for i in range(5):
        img, _ = make_portrait(500, 625, skin=skins[i], seed=i, exposure=0.7 + 0.12 * i)
        save_jpeg(d / f"élève n°{i} – Zoé.jpg", img)
    return d


def has_model(key: str) -> bool:
    from photostudio.matting.models import find_model

    return find_model(key) is not None


requires_modnet = pytest.mark.skipif(not has_model("modnet"), reason="modèle MODNet non installé")
requires_yunet = pytest.mark.skipif(not has_model("yunet"), reason="modèle YuNet non installé")


def iou(a: np.ndarray, b: np.ndarray) -> float:
    A, B = a > 0.5, b > 0.5
    return float((A & B).sum() / max(1, (A | B).sum()))


def _ensure_env():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


_ensure_env()


def pytest_sessionfinish(session, exitstatus):
    """Ferme proprement les fenêtres Qt éventuelles avant la fin de l'interpréteur."""
    try:
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            for w in app.topLevelWidgets():
                w.close()
                w.deleteLater()
            app.processEvents()
    except Exception:
        pass
    _STATUS["exit"] = int(exitstatus)


_STATUS: dict = {}


def pytest_unconfigure(config):
    """Sous Windows (CI), la destruction tardive de Qt peut faire échouer le
    processus après des tests réussis : on termine avec le vrai statut, une
    fois le résumé affiché."""
    if os.environ.get("CI") and os.name == "nt" and "exit" in _STATUS:
        import sys

        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(_STATUS["exit"])
