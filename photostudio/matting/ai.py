"""Détourage par IA locale (portrait matting) via ONNX Runtime.

Modèle par défaut : MODNet (Ke et al., AAAI 2022), licence Apache-2.0,
export ONNX publié par Xenova (Apache-2.0). Le modèle est embarqué dans
l'application ; aucun téléchargement n'a lieu pendant l'utilisation.
"""
from __future__ import annotations

import logging
import os
import threading

import cv2
import numpy as np

from ..core.color import linear_to_srgb
from .models import find_model

log = logging.getLogger(__name__)

_SESSIONS: dict[str, object] = {}
_LOCK = threading.Lock()


def default_threads() -> int:
    env = os.environ.get("PHOTOSTUDIO_ORT_THREADS")
    if env and env.isdigit():
        return max(1, int(env))
    return max(1, min(4, (os.cpu_count() or 2)))


def _session(model_path: str, threads: int | None = None):
    import onnxruntime as ort

    key = f"{model_path}:{threads}"
    with _LOCK:
        sess = _SESSIONS.get(key)
        if sess is None:
            so = ort.SessionOptions()
            so.intra_op_num_threads = threads or default_threads()
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.log_severity_level = 3
            providers = ["CPUExecutionProvider"]
            if os.environ.get("PHOTOSTUDIO_USE_GPU") == "1":
                avail = ort.get_available_providers()
                for p in ("DmlExecutionProvider", "CoreMLExecutionProvider", "CUDAExecutionProvider"):
                    if p in avail:
                        providers.insert(0, p)
            sess = ort.InferenceSession(model_path, sess_options=so, providers=providers)
            _SESSIONS[key] = sess
        return sess


def is_available() -> bool:
    return find_model("modnet") is not None


def modnet_matte(rgb_lin: np.ndarray, ref_size: int = 512, threads: int | None = None) -> np.ndarray:
    """Retourne la matte MODNet (float32 0..1) à la résolution d'inférence.

    Lève ``RuntimeError`` si le modèle n'est pas installé.
    """
    path = find_model("modnet")
    if path is None:
        raise RuntimeError("Le modèle de détourage IA (MODNet) n'est pas installé.")
    sess = _session(str(path), threads)
    h, w = rgb_lin.shape[:2]
    # Règle de redimensionnement de MODNet : petit côté ≈ ref_size, multiples de 32
    if max(h, w) < ref_size or min(h, w) > ref_size:
        if w >= h:
            rh = ref_size
            rw = int(w / h * ref_size)
        else:
            rw = ref_size
            rh = int(h / w * ref_size)
    else:
        rh, rw = h, w
    rh = max(32, rh - rh % 32)
    rw = max(32, rw - rw % 32)
    small = cv2.resize(rgb_lin, (rw, rh), interpolation=cv2.INTER_AREA)
    x = linear_to_srgb(small)
    x = (x - 0.5) / 0.5
    x = np.transpose(x, (2, 0, 1))[None].astype(np.float32)
    inp = sess.get_inputs()[0].name
    out = sess.run(None, {inp: x})[0]
    return np.clip(out[0, 0], 0, 1).astype(np.float32)


def disagreement(a: np.ndarray, b: np.ndarray, thr: float = 0.3) -> float:
    """Part de pixels où deux mattes diffèrent fortement, rapportée à la surface du sujet."""
    fg = max(1, int(((a + b) > 1.0).sum()))
    return float((np.abs(a - b) > thr).sum() / fg)


def mush_ratio(m: np.ndarray) -> float:
    """Zones semi-transparentes épaisses (≠ contours fins ou cheveux) : signe d'indécision."""
    fg = max(1, int((m > 0.5).sum()))
    k = max(3, int(max(m.shape) * 0.02)) | 1
    mid = ((m > 0.15) & (m < 0.85)).astype(np.uint8)
    opened = cv2.morphologyEx(mid, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return float(opened.sum() / fg)


def modnet_matte_tta(rgb_lin: np.ndarray, threads: int | None = None) -> tuple[np.ndarray, dict]:
    """MODNet sur l'image et sur son miroir : la moyenne est plus précise
    (banc d'essai P3M : IoU 0,977 → 0,980) et le désaccord entre les deux
    passes est fortement corrélé à l'erreur réelle (r = 0,91) : il sert au
    contrôle qualité."""
    m1 = modnet_matte(rgb_lin, threads=threads)
    m2 = modnet_matte(np.ascontiguousarray(rgb_lin[:, ::-1]), threads=threads)[:, ::-1]
    m = ((m1 + m2) * 0.5).astype(np.float32)
    return m, {"matte_disagreement": disagreement(m1, m2), "matte_mush": mush_ratio(m)}


def birefnet_matte(rgb_lin: np.ndarray, model_path: str, size: int = 1024, threads: int | None = None) -> np.ndarray:
    """Matte BiRefNet (ZhengPeng7/BiRefNet, MIT) à 1024×1024 — utilisé pour le
    banc d'essai comparatif ; non embarqué par défaut (modèle de 224 à 973 Mo)."""
    sess = _session(str(model_path), threads)
    small = cv2.resize(rgb_lin, (size, size), interpolation=cv2.INTER_AREA)
    x = linear_to_srgb(small)
    x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    x = np.transpose(x, (2, 0, 1))[None].astype(np.float32)
    out = sess.run(None, {sess.get_inputs()[0].name: x})[0][0, 0]
    if out.min() < 0 or out.max() > 1:  # logits -> probabilité
        out = 1.0 / (1.0 + np.exp(-out))
    return np.clip(out, 0, 1).astype(np.float32)
