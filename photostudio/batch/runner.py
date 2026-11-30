"""File d'attente de traitement par lots, indépendante de l'interface.

- parallélisation contrôlée (threads : NumPy, OpenCV et ONNX Runtime
  libèrent le GIL pendant les calculs lourds) ;
- pause / reprise / annulation ;
- progression globale et par photo, estimation du temps restant ;
- une erreur sur une photo n'interrompt jamais le lot.
"""
from __future__ import annotations

import logging
import threading
import time
import traceback
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, Callable

import cv2

log = logging.getLogger(__name__)


@dataclass
class Job:
    id: str
    fn: Callable[..., Any]
    args: tuple = ()


@dataclass
class Progress:
    done: int
    total: int
    errors: int
    eta_seconds: float | None
    elapsed: float


class BatchRunner:
    def __init__(self, workers: int = 2):
        self.workers = max(1, int(workers))
        self._pause = threading.Event()
        self._cancel = threading.Event()

    # --- contrôle (appelable depuis n'importe quel thread)
    def pause(self) -> None:
        self._pause.set()

    def resume(self) -> None:
        self._pause.clear()

    def cancel(self) -> None:
        self._cancel.set()
        self._pause.clear()

    @property
    def paused(self) -> bool:
        return self._pause.is_set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def run(self, jobs: list[Job],
            on_start: Callable[[str], None] | None = None,
            on_result: Callable[[str, Any, Exception | None, Progress], None] | None = None) -> Progress:
        """Exécute les tâches (bloquant). Les rappels sont appelés depuis ce thread."""
        total = len(jobs)
        pending = deque(jobs)
        running: dict[Future, tuple[str, float]] = {}
        durations: deque = deque(maxlen=30)
        done = errors = 0
        t0 = time.monotonic()
        cv2.setNumThreads(max(1, 4 // self.workers))

        def progress() -> Progress:
            eta = None
            if durations:
                avg = sum(durations) / len(durations)
                remaining = total - done
                eta = avg * remaining / max(1, min(self.workers, remaining or 1))
            return Progress(done, total, errors, eta, time.monotonic() - t0)

        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="photostudio") as ex:
            while pending or running:
                if self._cancel.is_set():
                    pending.clear()
                while pending and not self._pause.is_set() and not self._cancel.is_set() \
                        and len(running) < self.workers:
                    job = pending.popleft()
                    if on_start:
                        on_start(job.id)
                    fut = ex.submit(job.fn, *job.args)
                    running[fut] = (job.id, time.monotonic())
                if not running:
                    if self._pause.is_set():
                        time.sleep(0.1)
                        continue
                    break
                finished, _ = wait(list(running), timeout=0.2, return_when=FIRST_COMPLETED)
                for fut in finished:
                    jid, ts = running.pop(fut)
                    durations.append(time.monotonic() - ts)
                    err = None
                    res = None
                    try:
                        res = fut.result()
                    except Exception as exc:  # erreur isolée : on continue
                        err = exc
                        errors += 1
                        log.warning("Échec de la tâche %s : %s", jid, exc)
                        log.debug("%s", traceback.format_exc())
                    done += 1
                    if on_result:
                        on_result(jid, res, err, progress())
        return progress()
