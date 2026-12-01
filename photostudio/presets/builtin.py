"""Les presets intégrés et la gestion des presets utilisateur."""
from __future__ import annotations

import logging
from pathlib import Path

from .model import Preset, PresetParams, slugify

log = logging.getLogger(__name__)


def _p(**kw) -> PresetParams:
    return PresetParams.from_dict(kw)


BUILTIN_PRESETS: list[Preset] = [
    Preset("classique", "Portrait scolaire classique",
           "Rendu propre et fidèle, contraste modéré, couleurs naturelles. Idéal par défaut.",
           _p(contrast=0.15, shadows=0.25, highlights=0.35, vibrance=0.12, sharpen=0.6,
              microcontrast=0.15, warmth=0.03), builtin=True),
    Preset("naturel", "Naturel",
           "Corrections minimales : exposition et couleurs justes, sans effet visible.",
           _p(contrast=0.05, shadows=0.15, highlights=0.3, vibrance=0.05, sharpen=0.45,
              microcontrast=0.05, auto_wb=0.85, target_contrast=2.1), builtin=True),
    Preset("lumineux", "Lumineux et moderne",
           "Image claire et aérée, ombres légères, couleurs fraîches.",
           _p(exposure_bias=0.25, contrast=0.05, shadows=0.4, highlights=0.45, midtones=0.18,
              vibrance=0.15, warmth=-0.03, sharpen=0.55, microcontrast=0.1, look="bright",
              look_strength=0.8), builtin=True),
    Preset("chaleureux", "Chaleureux",
           "Tons dorés et doux, ambiance accueillante.",
           _p(warmth=0.25, contrast=0.1, shadows=0.3, highlights=0.35, vibrance=0.1,
              saturation=0.02, sharpen=0.5, look="warm", look_strength=0.8), builtin=True),
    Preset("premium", "Studio premium",
           "Rendu studio profond : noirs denses, modelé marqué, léger vignettage.",
           _p(contrast=0.25, target_contrast=2.2, shadows=0.15, highlights=0.45, vibrance=0.08,
              saturation=-0.03, sharpen=0.7, microcontrast=0.3, vignette=0.25, look="premium",
              look_strength=1.0), builtin=True),
    Preset("noir-et-blanc", "Noir et blanc",
           "Noir et blanc classique, gris riches, filtre rouge léger flatteur pour la peau.",
           _p(contrast=0.25, shadows=0.2, highlights=0.4, sharpen=0.65, microcontrast=0.25,
              look="bw", look_strength=1.0, vignette=0.15), builtin=True),
    Preset("vintage", "Vintage doux",
           "Couleurs adoucies, noirs relevés, virage chaud/froid discret.",
           _p(contrast=0.0, shadows=0.3, highlights=0.4, fade=0.6, vibrance=-0.1,
              saturation=-0.12, warmth=0.12, sharpen=0.4, look="vintage", look_strength=1.0,
              vignette=0.2), builtin=True),
    Preset("noel", "Festif et Noël",
           "Ambiance chaleureuse et lumineuse, rouges et verts profonds sans excès.",
           _p(warmth=0.15, contrast=0.18, shadows=0.3, highlights=0.4, vibrance=0.18,
              sharpen=0.55, microcontrast=0.15, look="festive", look_strength=1.0,
              vignette=0.18), builtin=True),
    Preset("auto", "Correction automatique uniquement",
           "Exposition et balance des blancs automatiques, rien d'autre.",
           _p(contrast=0.0, shadows=0.15, highlights=0.3, vibrance=0.0, sharpen=0.35,
              microcontrast=0.0, denoise=0.3, chroma_denoise=0.5, auto_levels=0.4,
              target_contrast=0.0), builtin=True),
    Preset("personnalise", "Personnalisé",
           "Point de départ modifiable : ajustez les réglages en mode avancé.",
           _p(), builtin=True),
]

DEFAULT_PRESET_ID = "classique"


class PresetManager:
    """Presets intégrés + presets utilisateur stockés en JSON."""

    def __init__(self, user_dir: Path):
        self.user_dir = Path(user_dir)
        self.user_dir.mkdir(parents=True, exist_ok=True)
        self._user: dict[str, Preset] = {}
        self.reload()

    def reload(self) -> None:
        self._user.clear()
        for f in sorted(self.user_dir.glob("*.json")):
            try:
                p = Preset.load(f)
                self._user[p.id] = p
            except Exception as exc:
                log.warning("Preset ignoré (%s) : %s", f.name, exc)

    def all(self) -> list[Preset]:
        return list(BUILTIN_PRESETS) + list(self._user.values())

    def get(self, preset_id: str) -> Preset:
        for p in self.all():
            if p.id == preset_id:
                return p
        return next(p for p in BUILTIN_PRESETS if p.id == DEFAULT_PRESET_ID)

    def _unique_id(self, base: str) -> str:
        ids = {p.id for p in self.all()}
        pid, i = base, 2
        while pid in ids:
            pid = f"{base}-{i}"
            i += 1
        return pid

    def save_user(self, preset: Preset) -> Preset:
        if preset.builtin or any(b.id == preset.id for b in BUILTIN_PRESETS):
            preset = preset.copy(id=self._unique_id(slugify(preset.name)))
        preset.builtin = False
        preset.save(self.user_dir / f"{preset.id}.json")
        self._user[preset.id] = preset
        return preset

    def delete_user(self, preset_id: str) -> None:
        if preset_id in self._user:
            (self.user_dir / f"{preset_id}.json").unlink(missing_ok=True)
            del self._user[preset_id]

    def import_file(self, path: str | Path) -> Preset:
        p = Preset.load(path)
        p.id = self._unique_id(p.id)
        return self.save_user(p)

    def export_file(self, preset_id: str, path: str | Path) -> None:
        self.get(preset_id).save(path)
