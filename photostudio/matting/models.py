"""Registre des modèles ONNX locaux (chemins, sommes de contrôle, licences).

Les modèles sont recherchés, dans l'ordre :
  1. variable d'environnement PHOTOSTUDIO_MODELS_DIR ;
  2. dossier ``models`` embarqué avec l'application (PyInstaller) ;
  3. dossier ``models`` à la racine du dépôt (développement) ;
  4. dossier de données utilisateur (installation manuelle explicite).
Aucun téléchargement automatique n'est effectué par l'application.
"""
from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelInfo:
    key: str
    filename: str
    sha256: str
    url: str
    license: str
    source: str
    size_mb: float


MODELS = {
    "modnet": ModelInfo(
        key="modnet",
        filename="modnet.onnx",
        sha256="07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9",
        url="https://huggingface.co/Xenova/modnet/resolve/main/onnx/model.onnx",
        license="Apache-2.0",
        source="MODNet (ZHKKKe/MODNet), export ONNX Xenova/modnet",
        size_mb=24.7,
    ),
    "yunet": ModelInfo(
        key="yunet",
        filename="face_detection_yunet_2023mar.onnx",
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        url="https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        license="MIT",
        source="YuNet (opencv/opencv_zoo)",
        size_mb=0.2,
    ),
}


def candidate_dirs() -> list[Path]:
    dirs: list[Path] = []
    env = os.environ.get("PHOTOSTUDIO_MODELS_DIR")
    if env:
        dirs.append(Path(env))
    base = getattr(sys, "_MEIPASS", None)
    if base:
        dirs.append(Path(base) / "models")
    dirs.append(Path(__file__).resolve().parents[2] / "models")
    try:
        from ..utils.paths import user_data_dir

        dirs.append(user_data_dir() / "models")
    except Exception:
        pass
    return dirs


_cache: dict[str, Path | None] = {}


def find_model(key: str) -> Path | None:
    cached = _cache.get(key)
    if cached is not None and cached.exists():
        return cached
    info = MODELS[key]
    for d in candidate_dirs():
        p = d / info.filename
        if p.is_file() and p.stat().st_size > 1000:
            _cache[key] = p
            return p
    _cache[key] = None
    return None


def reset_cache() -> None:
    _cache.clear()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def install_model_from_file(key: str, src: Path) -> Path:
    """Installation explicite d'un modèle depuis un fichier local (vérifié par SHA-256)."""
    from ..utils.paths import user_data_dir

    info = MODELS[key]
    digest = sha256_file(Path(src))
    if digest != info.sha256:
        raise ValueError("Le fichier choisi ne correspond pas au modèle attendu (somme de contrôle différente).")
    dst_dir = user_data_dir() / "models"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / info.filename
    dst.write_bytes(Path(src).read_bytes())
    reset_cache()
    return dst
