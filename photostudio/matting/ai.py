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
