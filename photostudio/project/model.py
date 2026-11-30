"""Projet : liste des photos, réglages du lot, état de traitement.

Le projet est un simple fichier JSON (sauvegarde automatique) ; les données
dérivées (miniatures, mattes, prévisualisations) sont stockées dans le cache
local de l'utilisateur et peuvent être supprimées à tout moment.
Les fichiers originaux ne sont référencés qu'en lecture.
"""
from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from ..core.imageio import is_supported, read_datetime
from ..export.exporter import ExportSettings
from ..render import PhotoEdits, Prepared, RenderSettings
from ..utils.paths import cache_dir, projects_dir

PROJECT_FORMAT = "photostudio-ecole-projet"
PROJECT_VERSION = 1

STATUS_LABELS = {
    "new": "Non traitée",
    "queued": "En attente",
    "running": "En cours",
    "done": "Traitée",
    "error": "Erreur",
}


@dataclass
class PhotoItem:
    id: str
    path: str
    name: str
    mtime: float = 0.0
    size: int = 0
    taken: str | None = None
    status: str = "new"
    error: str | None = None
    prepared: dict | None = None  # Prepared.to_dict()
    prep_key: str | None = None  # empreinte des réglages ayant servi à la préparation
    issues: list = field(default_factory=list)  # list[Issue.to_dict()]
    review: bool = False  # « À vérifier »
    validated: bool = False  # vérifiée manuellement par l'utilisateur
    edits: dict = field(default_factory=dict)  # PhotoEdits.to_dict()
    exported: str | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "PhotoItem":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    def get_prepared(self) -> Prepared | None:
        return Prepared.from_dict(self.prepared) if self.prepared else None

    def get_edits(self) -> PhotoEdits:
        return PhotoEdits.from_dict(self.edits)

    def set_edits(self, e: PhotoEdits) -> None:
        self.edits = e.to_dict()


@dataclass
class Project:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    name: str = "Nouveau projet"
    path: str | None = None
    photos: list[PhotoItem] = field(default_factory=list)
    preset_id: str = "classique"
    settings: RenderSettings = field(default_factory=RenderSettings)
    export: ExportSettings = field(default_factory=ExportSettings)
    created: float = field(default_factory=time.time)
    modified: float = field(default_factory=time.time)

    # --- chemins
    @property
    def cache(self) -> Path:
        p = cache_dir() / "projets" / self.id
        p.mkdir(parents=True, exist_ok=True)
        return p

    def default_path(self) -> Path:
        return projects_dir() / f"{self.id}.psproj"

    # --- photos
    def add_files(self, paths, recursive: bool = False) -> int:
        known = {os.path.normcase(os.path.abspath(p.path)) for p in self.photos}
        added = 0
        for p in iter_images(paths, recursive):
            key = os.path.normcase(os.path.abspath(p))
            if key in known:
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            self.photos.append(PhotoItem(id=uuid.uuid4().hex[:12], path=str(p.resolve()), name=p.name,
                                         mtime=st.st_mtime, size=st.st_size, taken=read_datetime(p)))
            known.add(key)
            added += 1
        self.touch()
        return added

    def remove(self, ids: set[str]) -> None:
        """Retire des photos du projet (les fichiers originaux ne sont pas touchés)."""
        self.photos = [p for p in self.photos if p.id not in ids]
        self.touch()

    def by_id(self, pid: str) -> PhotoItem | None:
        for p in self.photos:
            if p.id == pid:
                return p
        return None

    def touch(self) -> None:
        self.modified = time.time()

    # --- persistance
    def to_dict(self) -> dict:
        return {
            "format": PROJECT_FORMAT,
            "version": PROJECT_VERSION,
            "id": self.id,
            "name": self.name,
            "preset_id": self.preset_id,
            "settings": self.settings.to_dict(),
            "export": self.export.to_dict(),
            "created": self.created,
            "modified": self.modified,
            "photos": [p.to_dict() for p in self.photos],
        }

    @classmethod
    def from_dict(cls, d: dict, path: str | None = None) -> "Project":
        if d.get("format") != PROJECT_FORMAT:
            raise ValueError("Ce fichier n'est pas un projet PhotoStudio École.")
        pr = cls(id=d.get("id") or uuid.uuid4().hex[:12], name=d.get("name", "Projet"), path=path,
                 preset_id=d.get("preset_id", "classique"),
                 settings=RenderSettings.from_dict(d.get("settings", {})),
                 export=ExportSettings.from_dict(d.get("export")),
                 created=d.get("created", time.time()), modified=d.get("modified", time.time()))
        pr.photos = [PhotoItem.from_dict(p) for p in d.get("photos", [])]
        for p in pr.photos:  # un traitement interrompu reprend proprement
            if p.status in ("queued", "running"):
                p.status = "new" if not p.prepared else "done"
        return pr

    def save(self, path: str | Path | None = None) -> Path:
        path = Path(path or self.path or self.default_path())
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(self.to_dict(), ensure_ascii=False, indent=1)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(data, encoding="utf-8")
        os.replace(tmp, path)
        self.path = str(path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Project":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(d, str(path))

    def clear_cache(self) -> None:
        shutil.rmtree(self.cache, ignore_errors=True)
        for p in self.photos:
            p.prepared = None
            p.prep_key = None
            if p.status == "done":
                p.status = "new"


def iter_images(paths, recursive: bool = False):
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            it = p.rglob("*") if recursive else p.iterdir()
            for f in sorted(it, key=lambda x: str(x).lower()):
                if f.is_file() and is_supported(f) and not f.name.startswith("."):
                    yield f
        elif p.is_file() and is_supported(p):
            yield p


def clear_all_temporary_data() -> int:
    """Supprime toutes les données temporaires (miniatures, mattes, aperçus)."""
    root = cache_dir()
    total = 0
    for f in root.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    return total
