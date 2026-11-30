#!/usr/bin/env python3
"""Benchmark reproductible : vitesse et mémoire du traitement sur CPU.

    python scripts/benchmark.py --photos 20 --megapixels 12 --workers 1 2 4

Génère des portraits SYNTHÉTIQUES (graine fixe), puis mesure pour chaque
nombre de traitements simultanés : préparation (analyse + détourage IA),
finalisation (aperçu + contrôle qualité) et export pleine résolution.
Résultats : tableau Markdown + fichier JSON dans ./benchmark_results.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def rss_bytes() -> int:
    """Mémoire résidente actuelle du processus."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
                                                     ctypes.byref(pmc), pmc.cb)
            return int(pmc.WorkingSetSize)
        if sys.platform == "darwin":
            import resource

            return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return 0


class PeakSampler:
    def __init__(self):
        self.peak = 0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, rss_bytes())
            time.sleep(0.05)

    def __enter__(self):
        self.peak = rss_bytes()
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=int, default=12)
    ap.add_argument("--megapixels", type=float, default=12.0)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--background", default="studio-gris")
    ap.add_argument("--out", default=str(ROOT / "benchmark_results"))
    args = ap.parse_args()

    os.environ.setdefault("PHOTOSTUDIO_HOME", tempfile.mkdtemp(prefix="ps-bench-home-"))
    from photostudio import __version__
    from photostudio.batch.runner import BatchRunner, Job
    from photostudio.batch.tasks import plan_export_paths, session_from_items, task_export, task_finalize, task_prepare
    from photostudio.export.exporter import ExportSettings, check_output_dir
    from photostudio.matting import ai
    from photostudio.project.model import Project
    from photostudio.testing.synthetic import make_portrait, save_jpeg

    work = Path(tempfile.mkdtemp(prefix="ps-bench-"))
    src = work / "photos"
    src.mkdir()
    w = int((args.megapixels * 1e6 * 0.8) ** 0.5)
    h = int(w / 0.8)
    print(f"Génération de {args.photos} portraits synthétiques {w}×{h} ({w * h / 1e6:.1f} Mpx)…")
    skins = ["tres_claire", "claire", "mate", "foncee", "tres_foncee"]
    for i in range(args.photos):
        img, _ = make_portrait(w, h, skin=skins[i % 5], seed=i, exposure=0.6 + 0.08 * (i % 6),
                               curly=i % 3 == 0, glasses=i % 4 == 0)
        save_jpeg(src / f"portrait_{i:03d}.jpg", img)

    results = {"version": __version__, "platform": platform.platform(), "python": platform.python_version(),
               "cpu_count": os.cpu_count(), "processor": platform.processor() or platform.machine(),
               "ai_model": ai.is_available(), "photos": args.photos, "megapixels": round(w * h / 1e6, 2),
               "runs": []}
    for nw in args.workers:
        pr = Project(name="bench")
        pr.add_files([src])
        s = pr.settings
        s.background.background_id = args.background
        run = {"workers": nw}
        with PeakSampler() as ps:
            t0 = time.perf_counter()
            res = {}
            BatchRunner(nw).run([Job(p.id, task_prepare, (p.id, p.path, str(pr.cache), s.to_dict(), p.edits))
                                 for p in pr.photos], on_result=lambda j, r, e, g: res.__setitem__(j, r))
            for p in pr.photos:
                p.prepared = res[p.id]["prepared"]
            run["prepare_s"] = time.perf_counter() - t0
            s.session = session_from_items(pr.photos)
            t0 = time.perf_counter()
            BatchRunner(nw).run([Job(p.id, task_finalize, (p.id, p.path, str(pr.cache), s.to_dict(), p.prepared,
                                                          p.edits)) for p in pr.photos])
            run["finalize_s"] = time.perf_counter() - t0
            es = ExportSettings(output_dir=str(work / f"export_{nw}"))
            out = check_output_dir(es.output_dir, [p.path for p in pr.photos])
            paths = plan_export_paths(pr.photos, es, out)
            t0 = time.perf_counter()
            BatchRunner(nw).run([Job(p.id, task_export, (p.id, p.path, s.to_dict(), p.prepared, p.edits,
                                                        es.to_dict(), str(paths[p.id]), set()))
                                 for p in pr.photos])
            run["export_s"] = time.perf_counter() - t0
        run["peak_rss_mb"] = round(ps.peak / 1e6, 1)
        tot = run["prepare_s"] + run["finalize_s"] + run["export_s"]
        run["total_s"] = tot
        run["s_per_photo"] = tot / args.photos
        run["photos_per_hour"] = 3600 / run["s_per_photo"]
        results["runs"].append(run)
        print(f"  {nw} traitement(s) simultané(s) : {tot:.1f} s au total, {run['s_per_photo']:.2f} s/photo, "
              f"pic mémoire {run['peak_rss_mb']} Mo")

    outd = Path(args.out)
    outd.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    (outd / f"benchmark-{stamp}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = [f"# Benchmark PhotoStudio École {results['version']}", "",
             f"- Plateforme : {results['platform']} — Python {results['python']} — {results['cpu_count']} cœurs logiques",
             f"- Processeur : {results['processor']}",
             f"- Photos : {args.photos} × {results['megapixels']} Mpx (synthétiques, graine fixe)",
             f"- Détourage IA : {'oui (MODNet)' if results['ai_model'] else 'non (modèle absent)'}", "",
             "| Traitements simultanés | Préparation (s) | Finalisation (s) | Export (s) | s / photo | photos / heure | Pic mémoire (Mo) |",
             "|---|---|---|---|---|---|---|"]
    for r in results["runs"]:
        lines.append(f"| {r['workers']} | {r['prepare_s']:.1f} | {r['finalize_s']:.1f} | {r['export_s']:.1f} | "
                     f"{r['s_per_photo']:.2f} | {r['photos_per_hour']:.0f} | {r['peak_rss_mb']} |")
    md = "\n".join(lines) + "\n"
    (outd / f"benchmark-{stamp}.md").write_text(md, encoding="utf-8")
    print()
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
