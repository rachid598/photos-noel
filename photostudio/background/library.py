"""Bibliothèque d'arrière-plans générés procéduralement (aucune ressource
externe : droits de redistribution garantis) + fonds personnalisés importés.

Tous les fonds sont rendus en RGB linéaire float32 à la taille demandée,
de façon déterministe (même graine = même fond).
"""
from __future__ import annotations

import hashlib
import shutil
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ..core.color import srgb_to_linear
from ..core.filters import gaussian, resize

CATEGORIES = ["Unis", "Dégradés", "Studio texturé", "Scolaires", "Noël", "Noël (photos)", "Festifs", "Personnalisés"]


@dataclass
class BackgroundSpec:
    id: str
    name: str
    category: str
    kind: str  # solid, radial, linear, texture, bokeh, snow, confetti, chalkboard, sky, image, original, transparent
    colors: list = field(default_factory=list)  # couleurs sRGB 0..255
    params: dict = field(default_factory=dict)
    path: str | None = None  # fonds personnalisés

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "category": self.category, "kind": self.kind,
                "colors": self.colors, "params": self.params, "path": self.path}


def _c(hex_: str) -> tuple[int, int, int]:
    hex_ = hex_.lstrip("#")
    return tuple(int(hex_[i:i + 2], 16) for i in (0, 2, 4))


BUILTIN_BACKGROUNDS: list[BackgroundSpec] = [
    BackgroundSpec("original", "Fond d'origine", "Unis", "original"),
    BackgroundSpec("transparent", "Transparent (PNG)", "Unis", "transparent"),
    BackgroundSpec("blanc", "Blanc", "Unis", "solid", [_c("#f6f6f4")]),
    BackgroundSpec("gris-clair", "Gris clair", "Unis", "solid", [_c("#c9cacb")]),
    BackgroundSpec("gris-fonce", "Gris foncé", "Unis", "solid", [_c("#4a4c50")]),
    BackgroundSpec("noir", "Noir", "Unis", "solid", [_c("#141414")]),
    BackgroundSpec("beige", "Beige", "Unis", "solid", [_c("#e3d5bf")]),
    BackgroundSpec("bleu-studio", "Bleu studio", "Unis", "solid", [_c("#3e5c82")]),
    BackgroundSpec("studio-gris", "Studio gris", "Dégradés", "radial", [_c("#b9bcc0"), _c("#5d6166")]),
    BackgroundSpec("studio-bleu", "Studio bleu", "Dégradés", "radial", [_c("#7d9cc4"), _c("#2a3f5f")]),
    BackgroundSpec("studio-creme", "Studio crème", "Dégradés", "radial", [_c("#f3eadb"), _c("#c7b394")]),
    BackgroundSpec("studio-chocolat", "Studio chocolat", "Dégradés", "radial", [_c("#8a6a52"), _c("#33241b")]),
    BackgroundSpec("degrade-ciel", "Dégradé ciel", "Dégradés", "linear", [_c("#e9f2fb"), _c("#8db5df")]),
    BackgroundSpec("degrade-rose", "Dégradé pastel", "Dégradés", "linear", [_c("#fbeef3"), _c("#c8b8e6")]),
    BackgroundSpec("toile-grise", "Toile grise", "Studio texturé", "texture", [_c("#9fa3a8"), _c("#55595f")], {"seed": 11}),
    BackgroundSpec("toile-bleue", "Toile bleue", "Studio texturé", "texture", [_c("#6f8db3"), _c("#263a56")], {"seed": 12}),
    BackgroundSpec("toile-brune", "Toile brune", "Studio texturé", "texture", [_c("#8d7458"), _c("#2f251c")], {"seed": 13}),
    BackgroundSpec("toile-verte", "Toile vert sauge", "Studio texturé", "texture", [_c("#8fa38d"), _c("#3b4a3c")], {"seed": 14}),
    BackgroundSpec("tableau", "Tableau d'école", "Scolaires", "chalkboard", [_c("#2f4a3c"), _c("#1d2f26")], {"seed": 21}),
    BackgroundSpec("ciel-ete", "Ciel d'été", "Scolaires", "sky", [_c("#a9cdf0"), _c("#e8f3fc")], {"seed": 22}),
    BackgroundSpec("nature-bokeh", "Jardin flou", "Scolaires", "bokeh", [_c("#5f7f45"), _c("#25391d")],
                   {"seed": 23, "lights": ["#d9e8a0", "#b5d06e", "#f3f0c0"], "count": 70, "size": 0.09}),
    BackgroundSpec("pastel-ecole", "Pastel arc-en-ciel", "Scolaires", "linear", [_c("#fde8d7"), _c("#d7e9f7")]),
    BackgroundSpec("noel-lumieres", "Lumières de Noël", "Noël", "bokeh", [_c("#6b1a1f"), _c("#2a080b")],
                   {"seed": 31, "lights": ["#ffd27a", "#ffb347", "#fff1c1"], "count": 90, "size": 0.06}),
    BackgroundSpec("noel-sapin", "Sapin et guirlandes", "Noël", "bokeh", [_c("#1f4a32"), _c("#0b1d13")],
                   {"seed": 32, "lights": ["#ffd27a", "#ff5a4f", "#fff1c1", "#ffd27a"], "count": 110, "size": 0.05}),
    BackgroundSpec("noel-neige", "Nuit enneigée", "Noël", "snow", [_c("#3b5878"), _c("#101c2c")], {"seed": 33}),
    BackgroundSpec("noel-velours", "Velours rouge", "Noël", "texture", [_c("#9c1f2b"), _c("#3d070d")],
                   {"seed": 34, "sparkle": True}),
    BackgroundSpec("fete-confettis", "Confettis", "Festifs", "confetti", [_c("#fbf6ee"), _c("#efe4d2")], {"seed": 41}),
    BackgroundSpec("fete-or", "Or scintillant", "Festifs", "bokeh", [_c("#8a6a2e"), _c("#2c1f0b")],
                   {"seed": 42, "lights": ["#ffe7a3", "#ffd36b", "#fff5d6"], "count": 120, "size": 0.05}),
    BackgroundSpec("fete-multicolore", "Bokeh multicolore", "Festifs", "bokeh", [_c("#2c2f4a"), _c("#0f1020")],
                   {"seed": 43, "lights": ["#ff7eb6", "#7ee0ff", "#ffe07e", "#a98bff", "#7effa8"], "count": 90, "size": 0.06}),
]


def _lin(rgb255) -> np.ndarray:
    return srgb_to_linear(np.array(rgb255, np.float32) / 255.0)


def _radial(w, h, c0, c1, cx=0.5, cy=0.4, spread=0.85):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    s = max(w, h)
    d = np.sqrt(((xx - cx * w) / s) ** 2 + ((yy - cy * h) / s) ** 2) / spread
    t = np.clip(d, 0, 1) ** 1.4
    return _lin(c0)[None, None] * (1 - t[..., None]) + _lin(c1)[None, None] * t[..., None]


def _linear(w, h, c0, c1):
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    t = np.broadcast_to(t, (h, w, 1))
    return _lin(c0)[None, None] * (1 - t) + _lin(c1)[None, None] * t


def _noise(w, h, rng, octaves=5, base=4):
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = base * (2 ** o)
        g = rng.random((n + 1, int(n * w / h) + 1)).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.55
    out /= tot
    return (out - out.mean()) / (out.std() + 1e-6)


def _bokeh(img, rng, colors, count, size, w, h, soft=0.25):
    """Disques de lumière floue (bokeh). Chaque disque est flouté localement."""
    layer = np.zeros_like(img)
    s = max(w, h)
    for i in range(int(count)):
        r = max(2, int(s * size * rng.uniform(0.4, 1.2)))
        x, y = int(rng.uniform(-0.05, 1.05) * w), int(rng.uniform(-0.05, 1.0) * h)
        col = _lin(_c(colors[i % len(colors)])) * rng.uniform(0.25, 0.9)
        pad = int(r * (1 + soft * 3)) + 2
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w, x + pad), min(h, y + pad)
        if x1 <= x0 or y1 <= y0:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.circle(m, (x - x0, y - y0), r, 1.0, -1, cv2.LINE_AA)
        m = gaussian(m, r * soft)
        layer[y0:y1, x0:x1] += m[..., None] * col[None, None]
    return img + layer * 0.6


def render_spec(spec: BackgroundSpec, w: int, h: int) -> np.ndarray:
    """Rend un fond intégré. Rendu à taille réduite puis agrandi (lisse par nature)."""
    rw, rh = w, h
    scale = 1.0
    limit = 900 if spec.kind in ("bokeh", "snow", "confetti", "radial", "linear", "sky") else 1600
    if max(w, h) > limit and spec.kind not in ("solid",):
        scale = limit / max(w, h)
        rw, rh = max(1, int(w * scale)), max(1, int(h * scale))
    seed = int(spec.params.get("seed", 1))
    rng = np.random.default_rng(seed)
    c = spec.colors
    k = spec.kind
    if k == "solid":
        img = np.broadcast_to(_lin(c[0])[None, None], (h, w, 3)).astype(np.float32).copy()
        return img
    if k == "radial":
        img = _radial(rw, rh, c[0], c[1])
    elif k == "linear":
        img = _linear(rw, rh, c[0], c[1])
    elif k == "texture":
        img = _radial(rw, rh, c[0], c[1], spread=0.95)
        n = _noise(rw, rh, rng, octaves=6, base=3)
        fine = _noise(rw, rh, rng, octaves=2, base=60)
        img = img * np.exp(0.18 * n + 0.03 * fine)[..., None]
        if spec.params.get("sparkle"):
            sp = (rng.random((rh, rw)) > 0.9993).astype(np.float32)
            sp = gaussian(sp, 1.2) * 6
            img = img + sp[..., None] * _lin((255, 220, 170))[None, None]
    elif k == "chalkboard":
        img = _radial(rw, rh, c[0], c[1], spread=1.0)
        n = _noise(rw, rh, rng, octaves=6, base=5)
        img = img * np.exp(0.10 * n)[..., None]
        # traces de craie effacée
        smear = np.clip(_noise(rw, rh, rng, octaves=4, base=2), 0, None)
        smear = gaussian(smear, max(rw, rh) * 0.01) * 0.06
        img = img + smear[..., None] * _lin((220, 230, 225))[None, None]
        # cadre en bois en bas (léger)
    elif k == "sky":
        img = _linear(rw, rh, c[0], c[1])
        cl = np.clip(_noise(rw, rh, rng, octaves=5, base=3) * 0.6 - 0.2, 0, 1)
        cl = gaussian(cl, max(rw, rh) * 0.01)
        img = img * (1 - cl[..., None] * 0.6) + cl[..., None] * 0.6 * _lin((250, 250, 252))[None, None]
    elif k == "bokeh":
        img = _radial(rw, rh, c[0], c[1], spread=0.9)
        img = _bokeh(img, rng, spec.params.get("lights", ["#ffffff"]), spec.params.get("count", 60),
                     spec.params.get("size", 0.06), rw, rh)
    elif k == "snow":
        img = _linear(rw, rh, c[0], c[1])
        img = _bokeh(img, rng, ["#dfe9f5", "#ffffff"], 140, 0.012, rw, rh, soft=0.6)
        img = _bokeh(img, rng, ["#ffe2a8"], 25, 0.05, rw, rh, soft=0.35)
    elif k == "confetti":
        img = _radial(rw, rh, c[0], c[1], spread=1.0)
        cols = ["#e94f64", "#f2b134", "#4fb0c6", "#7ac36a", "#a36ee0"]
        s = max(rw, rh)
        for i in range(220):
            x, y = rng.uniform(0, rw), rng.uniform(0, rh)
            ln, wd = s * rng.uniform(0.008, 0.02), s * rng.uniform(0.003, 0.007)
            ang = rng.uniform(0, 180)
            box = cv2.boxPoints(((x, y), (ln, wd), ang)).astype(np.int32)
            col = tuple(float(v) for v in _lin(_c(cols[i % len(cols)])))
            cv2.fillPoly(img, [box], col, cv2.LINE_AA)
        img = gaussian(img, max(1.0, s * 0.0015))
    else:
        img = np.full((rh, rw, 3), 0.5, np.float32)
    img = img.astype(np.float32)
    if scale < 1.0:
        img = resize(img, w, h)
    return np.clip(img, 0, None)


_IMG_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_LOCK = threading.RLock()


def _load_custom(path: str) -> np.ndarray:
    with _LOCK:
        return _load_custom_locked(path)


def _load_custom_locked(path: str) -> np.ndarray:
    if path in _IMG_CACHE:
        _IMG_CACHE.move_to_end(path)
        return _IMG_CACHE[path]
    from ..core.imageio import load_image

    img = load_image(path, max_size=4000).rgb
    _IMG_CACHE[path] = img
    while len(_IMG_CACHE) > 3:
        _IMG_CACHE.popitem(last=False)
    return img


def cover_crop(img: np.ndarray, w: int, h: int, zoom: float = 1.0, offset=(0.0, 0.0)) -> np.ndarray:
    """Recadre/agrandit un fond pour couvrir w×h, avec zoom (≥1) et décalage (-1..1)."""
    ih, iw = img.shape[:2]
    s = max(w / iw, h / ih) * max(1.0, zoom)
    cw, ch = w / s, h / s
    ox = (iw - cw) / 2 * (1 + float(np.clip(offset[0], -1, 1)))
    oy = (ih - ch) / 2 * (1 + float(np.clip(offset[1], -1, 1)))
    M = np.array([[s, 0, -ox * s], [0, s, -oy * s]], np.float32)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA,
                          borderMode=cv2.BORDER_REFLECT)


_BG_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()


def render_background(spec: BackgroundSpec, w: int, h: int, zoom: float = 1.0,
                      offset=(0.0, 0.0)) -> np.ndarray:
    key = repr((spec.to_dict(), w, h, round(zoom, 3), round(offset[0], 3), round(offset[1], 3)))
    with _LOCK:
        hit = _BG_CACHE.get(key)
        if hit is not None:
            _BG_CACHE.move_to_end(key)
            return hit
    out = _render_background(spec, w, h, zoom, offset)
    if w * h > 4_000_000:  # export pleine résolution : pas de cache (mémoire)
        return out
    out.setflags(write=False)  # partagé entre threads : lecture seule
    with _LOCK:
        _BG_CACHE[key] = out
        # limite mémoire du cache (les fonds pleine résolution sont volumineux)
        while len(_BG_CACHE) > 1 and sum(v.nbytes for v in _BG_CACHE.values()) > 300_000_000:
            _BG_CACHE.popitem(last=False)
    return out


def _render_background(spec: BackgroundSpec, w: int, h: int, zoom: float = 1.0,
                       offset=(0.0, 0.0)) -> np.ndarray:
    if spec.kind == "image" and spec.path:
        return cover_crop(_load_custom(spec.path), w, h, zoom, offset)
    if zoom > 1.001 or abs(offset[0]) > 1e-3 or abs(offset[1]) > 1e-3:
        big = render_spec(spec, int(w * zoom) + 2, int(h * zoom) + 2)
        return cover_crop(big, w, h, 1.0, offset)
    return render_spec(spec, w, h)


def photo_backgrounds() -> list[BackgroundSpec]:
    """Fonds photographiques embarqués (licences libres, crédits dans CREDITS.json)."""
    import json

    from ..utils.paths import resource_path

    d = resource_path("backgrounds")
    try:
        credits = json.loads((d / "CREDITS.json").read_text(encoding="utf-8"))["fonds"]
    except Exception:
        return []
    out = []
    for c in credits:
        f = d / c["fichier"]
        if f.exists():
            out.append(BackgroundSpec(c["id"], c["nom"], c.get("categorie", "Noël (photos)"), "image", path=str(f)))
    return out


class BackgroundLibrary:
    def __init__(self, custom_dir: Path):
        self.custom_dir = Path(custom_dir)
        self.custom_dir.mkdir(parents=True, exist_ok=True)

    def custom(self) -> list[BackgroundSpec]:
        from ..core.imageio import is_supported

        out = []
        for f in sorted(self.custom_dir.iterdir()):
            if f.is_file() and is_supported(f):
                out.append(BackgroundSpec(f"perso-{f.stem}", f.stem, "Personnalisés", "image", path=str(f)))
        return out

    def all(self) -> list[BackgroundSpec]:
        return list(BUILTIN_BACKGROUNDS) + photo_backgrounds() + self.custom()

    def get(self, bg_id: str) -> BackgroundSpec:
        for b in self.all():
            if b.id == bg_id:
                return b
        return BUILTIN_BACKGROUNDS[0]

    def import_image(self, src: str | Path) -> BackgroundSpec:
        """Copie un fond personnalisé dans la bibliothèque (l'original n'est pas modifié)."""
        src = Path(src)
        from ..core.imageio import load_image

        load_image(src, max_size=256)  # vérifie que l'image est lisible
        digest = hashlib.sha1(src.read_bytes()).hexdigest()[:6]
        dst = self.custom_dir / f"{src.stem}-{digest}{src.suffix.lower()}"
        if not dst.exists():
            shutil.copy2(src, dst)
        return BackgroundSpec(f"perso-{dst.stem}", dst.stem, "Personnalisés", "image", path=str(dst))

    def remove(self, bg_id: str) -> None:
        for b in self.custom():
            if b.id == bg_id and b.path:
                Path(b.path).unlink(missing_ok=True)
