"""Emplacements locaux de l'application (données, cache, projets)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP_NAME = "PhotoStudio École"
APP_DIRNAME = "PhotoStudioEcole"


def _base(kind: str) -> Path:
    override = os.environ.get("PHOTOSTUDIO_HOME")
    if override:
        return Path(override) / kind
    home = Path.home()
    if sys.platform == "win32":
        root = Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
        return root / APP_DIRNAME / kind
    if sys.platform == "darwin":
        if kind == "cache":
            return home / "Library" / "Caches" / APP_DIRNAME
        return home / "Library" / "Application Support" / APP_DIRNAME / kind
    if kind == "cache":
        return Path(os.environ.get("XDG_CACHE_HOME") or (home / ".cache")) / APP_DIRNAME
    return Path(os.environ.get("XDG_DATA_HOME") or (home / ".local" / "share")) / APP_DIRNAME / kind


def user_data_dir() -> Path:
    p = _base("data")
    p.mkdir(parents=True, exist_ok=True)
    return p


def cache_dir() -> Path:
    p = _base("cache")
    p.mkdir(parents=True, exist_ok=True)
    return p


def presets_dir() -> Path:
    p = user_data_dir() / "presets"
    p.mkdir(parents=True, exist_ok=True)
    return p


def backgrounds_dir() -> Path:
    p = user_data_dir() / "fonds"
    p.mkdir(parents=True, exist_ok=True)
    return p


def projects_dir() -> Path:
    p = user_data_dir() / "projets"
    p.mkdir(parents=True, exist_ok=True)
    return p


def settings_path() -> Path:
    return user_data_dir() / "parametres.json"


def resource_path(*parts: str) -> Path:
    base = getattr(sys, "_MEIPASS", None)
    root = Path(base) / "photostudio" if base else Path(__file__).resolve().parents[1]
    return root.joinpath("resources", *parts)
