"""Presets photographiques : objectifs adaptatifs sérialisables en JSON.

Un preset ne contient pas des valeurs appliquées aveuglément : il définit des
*objectifs* (contraste visé, force de la balance des blancs, etc.) que le
moteur adapte à chaque photographie à partir de son analyse.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

PRESET_FORMAT = "photostudio-ecole-preset"
PRESET_VERSION = 1

LOOKS = {
    "none": "Aucun",
    "bw": "Noir et blanc",
    "vintage": "Vintage doux",
    "warm": "Chaleureux",
    "festive": "Festif",
    "premium": "Studio premium",
    "bright": "Lumineux",
    "reference": "D'après une photo de référence",
}


@dataclass
class PresetParams:
    # Exposition
    auto_exposure: float = 0.9  # 0..1 force de la correction automatique
    exposure_bias: float = 0.0  # IL ajoutés
    # Balance des blancs
    auto_wb: float = 0.9  # v1.1 : estimation fiabilisée, appliquée plus franchement
    warmth: float = 0.0  # -1..1
    tint: float = 0.0  # -1..1
    # Tonalité
    target_contrast: float = 2.0  # écart-type visé de log2(L)
    contrast: float = 0.12  # -1..1 base
    shadows: float = 0.25  # 0..1
    highlights: float = 0.35  # 0..1
    midtones: float = 0.0  # -1..1
    auto_levels: float = 0.6  # 0..1
    fade: float = 0.0  # 0..1
    # Couleur
    vibrance: float = 0.12  # -1..1
    saturation: float = 0.0  # -1..1
    skin_protect: float = 0.85  # 0..1
    max_chroma: float = 0.21  # limite Oklab (anti-saturation)
    # Détails
    denoise: float = 0.4
    chroma_denoise: float = 0.6
    sharpen: float = 0.55
    microcontrast: float = 0.15
    # Effets
    vignette: float = 0.0
    look: str = "none"
    look_strength: float = 1.0
    # signature statistique d'une photo de référence (look = "reference")
    style_ref: dict = field(default_factory=dict)
    # Harmonisation de séance (0 = chaque photo indépendante, 1 = identiques)
    harmonize: float = 0.6

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "PresetParams":
        out = cls()
        names = {f.name: f.type for f in fields(cls)}
        for k, v in (d or {}).items():
            if k not in names:
                continue
            if k == "style_ref":
                out.style_ref = dict(v) if isinstance(v, dict) else {}
                continue
            if k == "look":
                out.look = v if v in LOOKS else "none"
            else:
                try:
                    setattr(out, k, float(v))
                except (TypeError, ValueError):
                    pass
        return out


@dataclass
class Preset:
    id: str
    name: str
    description: str = ""
    params: PresetParams = field(default_factory=PresetParams)
    builtin: bool = False

    def to_json_dict(self) -> dict:
        return {
            "format": PRESET_FORMAT,
            "version": PRESET_VERSION,
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "params": self.params.to_dict(),
        }

    @classmethod
    def from_json_dict(cls, d: dict) -> "Preset":
        if not isinstance(d, dict) or d.get("format") != PRESET_FORMAT:
            raise ValueError("Ce fichier n'est pas un preset PhotoStudio École.")
        name = str(d.get("name") or "Preset importé")[:80]
        pid = str(d.get("id") or slugify(name))
        return cls(id=slugify(pid), name=name, description=str(d.get("description", ""))[:400],
                   params=PresetParams.from_dict(d.get("params", {})))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Preset":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Fichier JSON invalide : {exc}") from exc
        return cls.from_json_dict(data)

    def copy(self, **changes) -> "Preset":
        p = Preset(self.id, self.name, self.description, PresetParams.from_dict(self.params.to_dict()), False)
        for k, v in changes.items():
            setattr(p, k, v)
        return p


def slugify(text: str) -> str:
    t = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    t = re.sub(r"[^a-zA-Z0-9]+", "-", t).strip("-").lower()
    return t or "preset"
