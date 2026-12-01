"""Travaux en arrière-plan : prévisualisation et traitement par lots.
L'interface n'est jamais bloquée : tous les calculs ont lieu hors du thread Qt."""
from __future__ import annotations

import logging
import os
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QImage

from ..batch.runner import BatchRunner, Job
from ..batch.tasks import plan_export_paths, prep_key, task_export, task_finalize, task_prepare
from ..core.analysis import Analysis
from ..core.imageio import ImageLoadError
from ..core.pipeline import SessionStats
from ..export.exporter import ExportSettings, check_output_dir, to_uint8
from ..export.sheets import contact_sheets, print_sheet, save_pdf
from ..render import PREVIEW_SIZE, PhotoEdits, Prepared, RenderSettings, StageCache, prepare, render
from ..utils.system import recommended_workers

log = logging.getLogger(__name__)


def to_qimage(rgb_lin: np.ndarray) -> QImage:
    u8 = np.ascontiguousarray(to_uint8(rgb_lin))
    h, w = u8.shape[:2]
    return QImage(u8.data, w, h, u8.strides[0], QImage.Format_RGB888).copy()


def mask_qimage(alpha: np.ndarray) -> QImage:
    a = np.clip(alpha, 0, 1)
    h, w = a.shape
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., 0] = 239
    rgba[..., 1] = 68
    rgba[..., 2] = 68
    rgba[..., 3] = ((1 - a) * 255).astype(np.uint8)
    rgba = np.ascontiguousarray(rgba)
    return QImage(rgba.data, w, h, rgba.strides[0], QImage.Format_RGBA8888).copy()


@dataclass
class PreviewRequest:
    gen: int
    pid: str
    path: str
    prepared: dict | None
    prepared_key: str | None
    edits: dict
    settings: dict
    uncropped: bool
    cache_dir: str
    want_mask: bool


class PreviewService(QObject):
    ready = Signal(int, str, object, object, object, object)  # gen, pid, after, before, mask, info
    failed = Signal(int, str, str)
    prepared = Signal(str, dict, str)  # pid, prepared, prep_key

    def __init__(self):
        super().__init__()
        self._cv = threading.Condition()
        self._req: PreviewRequest | None = None
        self._stop = False
        self.cache = StageCache()
        self._t = threading.Thread(target=self._loop, name="apercu", daemon=True)
        self._t.start()

    def request(self, req: PreviewRequest) -> None:
        with self._cv:
            self._req = req
            self._cv.notify()

    def invalidate(self) -> None:
        with self._cv:
            self.cache = StageCache()

    def stop(self, timeout: float = 5.0) -> None:
        """Arrête le service et attend la fin du calcul en cours (fermeture propre :
        aucun signal ne doit être émis vers des objets Qt déjà détruits)."""
        with self._cv:
            self._stop = True
            self._req = None
            self._cv.notify()
        if self._t.is_alive() and threading.current_thread() is not self._t:
            self._t.join(timeout)

    def _loop(self):
        while True:
            with self._cv:
                while self._req is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                req, self._req = self._req, None
                cache = self.cache
            try:
                self._run(req, cache)
            except ImageLoadError as exc:
                self.failed.emit(req.gen, req.pid, str(exc))
            except Exception as exc:  # pragma: no cover - affichage d'erreur
                log.error("Erreur d'aperçu : %s\n%s", exc, traceback.format_exc())
                self.failed.emit(req.gen, req.pid, f"Erreur pendant l'aperçu : {exc}")

    def _run(self, req: PreviewRequest, cache: StageCache):
        settings = RenderSettings.from_dict(req.settings)
        edits = PhotoEdits.from_dict(req.edits)
        prep_d = req.prepared
        from ..batch.tasks import prep_key as pk

        key = pk(settings, edits, req.path, os.path.getmtime(req.path))
        if prep_d is None or req.prepared_key != key:
            p = prepare(req.path, req.cache_dir, req.pid, settings, edits)
            prep_d = p.to_dict()
            self.prepared.emit(req.pid, prep_d, key)
        with self._cv:
            if self._req is not None and self._req.pid != req.pid:
                return  # une autre photo a été demandée entre-temps
        prep = Prepared.from_dict(prep_d)
        res = render(req.path, prep, settings, edits, max_size=PREVIEW_SIZE, cache=cache,
                     with_before=True, apply_crop=not req.uncropped)
        after = to_qimage(res.rgb)
        before = to_qimage(res.before) if res.before is not None else None
        mask = mask_qimage(res.alpha) if (req.want_mask and res.alpha is not None) else None
        info = {"method": res.method, "crop_flags": res.crop.flags,
                "size": (prep.width, prep.height), "screen": prep.screen}
        self.ready.emit(req.gen, req.pid, after, before, mask, info)

    def sample_color(self, path: str, x: float, y: float) -> tuple[float, float, float] | None:
        from ..core.imageio import open_pil

        im = open_pil(path, max_size=800).convert("RGB")
        a = np.asarray(im, np.float32) / 255.0
        h, w = a.shape[:2]
        cx, cy = int(x * (w - 1)), int(y * (h - 1))
        patch = a[max(0, cy - 3):cy + 4, max(0, cx - 3):cx + 4]
        if patch.size == 0:
            return None
        return tuple(float(v) for v in patch.reshape(-1, 3).mean(axis=0))


class BatchController(QObject):
    phaseStarted = Signal(str, int)  # phase, total
    photoStarted = Signal(str)
    photoDone = Signal(str, str, object, str)  # phase, pid, result, erreur
    progress = Signal(str, int, int, object)  # phase, done, total, eta
    sessionReady = Signal(dict)
    finished = Signal(str, bool)  # résumé, annulé
    pausedChanged = Signal(bool)

    def __init__(self, workers: int = 2):
        super().__init__()
        self.workers = workers
        self.runner: BatchRunner | None = None
        self._thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def pause(self):
        if self.runner:
            self.runner.pause()
            self.pausedChanged.emit(True)

    def resume(self):
        if self.runner:
            self.runner.resume()
            self.pausedChanged.emit(False)

    def cancel(self):
        if self.runner:
            self.runner.cancel()

    def _start(self, target, *args):
        if self.running:
            return False
        self.runner = BatchRunner(self.workers)
        self._thread = threading.Thread(target=self._guard, args=(target, *args), daemon=True, name="lot")
        self._thread.start()
        return True

    def _guard(self, target, *args):
        try:
            target(*args)
        except Exception as exc:  # pragma: no cover
            log.error("Erreur du traitement par lots : %s\n%s", exc, traceback.format_exc())
            self.finished.emit(f"Erreur inattendue : {exc}", True)

    # ------------------------------------------------------------ traitement
    def process(self, items: list[dict], settings: RenderSettings, cache_dir: str, only_ids: set | None = None):
        """items : instantanés {id, path, mtime, prepared, prep_key, edits}."""
        return self._start(self._process, items, settings, cache_dir, only_ids)

    def _process(self, items, settings: RenderSettings, cache_dir, only_ids):
        runner = self.runner
        sd = settings.to_dict()
        targets = [it for it in items if only_ids is None or it["id"] in only_ids]
        to_prep = []
        keys = {}
        for it in targets:
            k = prep_key(settings, PhotoEdits.from_dict(it["edits"]), it["path"], it["mtime"])
            keys[it["id"]] = k
            if it["prepared"] is None or it["prep_key"] != k:
                to_prep.append(it)
        prepared = {it["id"]: it["prepared"] for it in items if it["prepared"]}
        errors = 0
        if to_prep:
            self.phaseStarted.emit("prepare", len(to_prep))
            jobs = [Job(it["id"], task_prepare, (it["id"], it["path"], cache_dir, sd, it["edits"])) for it in to_prep]

            def on_res(jid, res, err, pg):
                nonlocal errors
                if err is None:
                    prepared[jid] = res["prepared"]
                    res = {**res, "prep_key": keys[jid]}
                else:
                    errors += 1
                    prepared.pop(jid, None)
                self.photoDone.emit("prepare", jid, res, _err_text(err))
                self.progress.emit("prepare", pg.done, pg.total, pg.eta_seconds)

            runner.run(jobs, on_start=self.photoStarted.emit, on_result=on_res)
        if runner.cancelled:
            self.finished.emit("Traitement annulé.", True)
            return
        # Harmonisation de séance
        ans = [Analysis.from_dict(p["analysis"]) for p in prepared.values() if p]
        session = SessionStats.from_analyses(ans)
        self.sessionReady.emit(session.to_dict())
        settings.session = session
        sd = settings.to_dict()
        fin = [it for it in targets if it["id"] in prepared]
        self.phaseStarted.emit("finalize", len(fin))
        review = 0

        def on_fin(jid, res, err, pg):
            nonlocal review, errors
            if err is None and res.get("review"):
                review += 1
            if err is not None:
                errors += 1
            self.photoDone.emit("finalize", jid, res, _err_text(err))
            self.progress.emit("finalize", pg.done, pg.total, pg.eta_seconds)

        jobs = [Job(it["id"], task_finalize, (it["id"], it["path"], cache_dir, sd, prepared[it["id"]], it["edits"]))
                for it in fin]
        runner.run(jobs, on_start=self.photoStarted.emit, on_result=on_fin)
        if runner.cancelled:
            self.finished.emit("Traitement annulé.", True)
            return
        msg = f"Traitement terminé : {len(fin)} photo(s)."
        if review:
            msg += f" {review} à vérifier."
        if errors:
            msg += f" {errors} erreur(s)."
        self.finished.emit(msg, False)

    # ---------------------------------------------------------------- export
    def export(self, items: list[dict], settings: RenderSettings, es: ExportSettings):
        return self._start(self._export, items, settings, es)

    def _export(self, items, settings: RenderSettings, es: ExportSettings):
        out_dir = check_output_dir(es.output_dir, [it["path"] for it in items])
        ready = [it for it in items if it["prepared"]]

        class _It:  # adaptateur pour plan_export_paths
            def __init__(self, d):
                self.id, self.path = d["id"], d["path"]

        paths = plan_export_paths([_It(d) for d in ready], es, out_dir)
        sources = {os.path.normcase(os.path.abspath(it["path"])) for it in items}
        sd = settings.to_dict()
        ed = es.to_dict()
        # l'export pleine résolution est gourmand : parallélisme limité par la mémoire libre
        mp = max((it["prepared"]["width"] * it["prepared"]["height"] / 1e6 for it in ready), default=12.0)
        self.runner.workers = max(1, min(self.workers, recommended_workers(mp, export=True)))
        jobs = [Job(it["id"], task_export, (it["id"], it["path"], sd, it["prepared"], it["edits"], ed,
                                            str(paths[it["id"]]), sources)) for it in ready]
        self.phaseStarted.emit("export", len(jobs))
        errors = 0

        def on_res(jid, res, err, pg):
            nonlocal errors
            if err is not None:
                errors += 1
            self.photoDone.emit("export", jid, res, _err_text(err))
            self.progress.emit("export", pg.done, pg.total, pg.eta_seconds)

        self.runner.run(jobs, on_start=self.photoStarted.emit, on_result=on_res)
        if self.runner.cancelled:
            self.finished.emit("Exportation annulée.", True)
            return
        n = len(jobs) - errors
        msg = f"{n} photo(s) exportée(s) dans « {out_dir} »."
        if errors:
            msg += f" {errors} erreur(s)."
        self.finished.emit(msg, False)

    # --------------------------------------------------------------- planches
    def sheets(self, items: list[dict], settings: RenderSettings, kind: str, layout: str, out_file: str,
               title: str = ""):
        return self._start(self._sheets, items, settings, kind, layout, out_file, title)

    def _sheets(self, items, settings, kind, layout, out_file, title):
        ready = [it for it in items if it["prepared"]]
        size = 700 if kind == "contact" else 2600
        results: dict[str, Image.Image] = {}
        self.phaseStarted.emit("sheets", len(ready))

        def job(it):
            res = render(it["path"], Prepared.from_dict(it["prepared"]), settings,
                         PhotoEdits.from_dict(it["edits"]), max_size=size)
            return Image.fromarray(to_uint8(res.rgb))

        def on_res(jid, res, err, pg):
            if err is None:
                results[jid] = res
            self.photoDone.emit("sheets", jid, None, _err_text(err))
            self.progress.emit("sheets", pg.done, pg.total, pg.eta_seconds)

        self.runner.run([Job(it["id"], job, (it,)) for it in ready], on_start=self.photoStarted.emit,
                        on_result=on_res)
        if self.runner.cancelled:
            self.finished.emit("Création des planches annulée.", True)
            return
        order = [it for it in ready if it["id"] in results]
        if kind == "contact":
            pages = contact_sheets([(Path(it["path"]).name, results[it["id"]]) for it in order], title)
            save_pdf(pages, out_file, 150)
        else:
            pages = [print_sheet(results[it["id"]], layout) for it in order]
            save_pdf(pages, out_file, 300)
        self.finished.emit(f"Planches enregistrées : {out_file}", False)


def _err_text(err) -> str:
    if err is None:
        return ""
    if isinstance(err, ImageLoadError):
        return str(err)
    if isinstance(err, MemoryError):
        return "Mémoire insuffisante pour cette photo (réduisez le nombre de traitements simultanés)."
    return f"{err.__class__.__name__} : {err}"
