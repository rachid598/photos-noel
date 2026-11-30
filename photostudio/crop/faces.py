"""Détection locale de visages, UNIQUEMENT pour le cadrage.

Aucune reconnaissance faciale, aucune identification, aucun descripteur
biométrique n'est calculé ni stocké : seules les positions des visages
(rectangles normalisés) sont utilisées puis conservées dans le projet.
"""
from __future__ import annotations

import logging
import threading

import cv2
import numpy as np

from ..core.color import linear_to_srgb
from ..core.filters import resize_max
from ..matting.models import find_model

log = logging.getLogger(__name__)
_local = threading.local()
DETECT_SIZE = 640


def _detector(w: int, h: int):
    path = find_model("yunet")
    if path is None:
        return None
    det = getattr(_local, "det", None)
    if det is None:
        det = cv2.FaceDetectorYN.create(str(path), "", (w, h), score_threshold=0.7, nms_threshold=0.3, top_k=50)
        _local.det = det
    det.setInputSize((w, h))
    return det


def detect_faces(rgb_lin: np.ndarray, min_rel_size: float = 0.03) -> list[list[float]]:
    """Retourne une liste [x, y, w, h, score] normalisée (0..1), triée par taille décroissante."""
    small = resize_max(rgb_lin, DETECT_SIZE)
    h, w = small.shape[:2]
    bgr = (np.clip(linear_to_srgb(small), 0, 1)[..., ::-1] * 255).astype(np.uint8)
    bgr = np.ascontiguousarray(bgr)
    faces: list[list[float]] = []
    det = None
    try:
        det = _detector(w, h)
    except Exception as exc:  # modèle invalide : on ne bloque pas le traitement
        log.warning("Détecteur de visages indisponible : %s", exc)
    if det is not None:
        _, res = det.detect(bgr)
        if res is not None:
            for r in res:
                x, y, fw, fh, score = float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[-1])
                faces.append([x / w, y / h, fw / w, fh / h, score])
    else:
        faces = _haar_fallback(bgr)
    faces = [f for f in faces if f[3] >= min_rel_size]
    faces.sort(key=lambda f: f[2] * f[3], reverse=True)
    # écarte les visages minuscules face au principal (reflets, affiches)
    if faces:
        main = faces[0][2] * faces[0][3]
        faces = [f for f in faces if f[2] * f[3] > main * 0.12]
    return faces


def _haar_fallback(bgr: np.ndarray) -> list[list[float]]:
    try:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"  # type: ignore[attr-defined]
        casc = cv2.CascadeClassifier(path)
        if casc.empty():
            return []
    except Exception:
        return []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    out = []
    for (x, y, fw, fh) in casc.detectMultiScale(gray, 1.1, 5, minSize=(24, 24)):
        out.append([x / w, y / h, fw / w, fh / h, 0.8])
    return out
