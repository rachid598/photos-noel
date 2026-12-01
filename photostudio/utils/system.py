"""Informations système (mémoire disponible, nombre de cœurs) sans dépendance."""
from __future__ import annotations

import ctypes
import os
import sys


def available_memory() -> int:
    """Mémoire physique disponible en octets (estimation prudente)."""
    try:
        if sys.platform == "win32":
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))  # type: ignore[attr-defined]
            return int(st.ullAvailPhys)
        if sys.platform == "darwin":
            import subprocess

            out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=2).stdout
            page = 4096
            free = 0
            for line in out.splitlines():
                if "page size of" in line:
                    page = int(line.split("page size of")[1].split()[0])
                if line.startswith(("Pages free", "Pages inactive", "Pages speculative")):
                    free += int(line.split(":")[1].strip().rstrip("."))
            return free * page
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 4 * 1024 ** 3


def cpu_count() -> int:
    return max(1, os.cpu_count() or 1)


def recommended_workers(megapixels: float = 24.0, export: bool = False) -> int:
    """Nombre de traitements simultanés selon les cœurs et la mémoire libre."""
    cores = cpu_count()
    # mesuré (v1.1) : ≈ 55 octets par pixel au pic pour un export pleine
    # résolution (1,33 Go pour 24 Mpx), marge comprise : 60 o/px
    per_job = (megapixels * 1e6 * (60 if export else 12)) + 250e6
    by_mem = int(max(1, (available_memory() * 0.7) // per_job))
    return int(max(1, min(cores - 1 if cores > 2 else cores, by_mem, 6)))


def hard_exit(code: int) -> None:
    """Termine le processus immédiatement (après sauvegarde et arrêt des tâches).

    Sous Windows, ``os._exit`` déclenche encore le déchargement des DLL Qt, qui
    peut planter (violation d'accès) et transformer une sortie normale en
    erreur : on utilise ``TerminateProcess``, qui conserve le code de sortie.
    """
    import sys

    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    if sys.platform == "win32":
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        # Types explicites : sans eux, la pseudo-poignée 64 bits du processus est
        # tronquée à 32 bits et TerminateProcess échoue silencieusement.
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.GetCurrentProcess.argtypes = ()
        k32.TerminateProcess.restype = wintypes.BOOL
        k32.TerminateProcess.argtypes = (wintypes.HANDLE, wintypes.UINT)
        k32.TerminateProcess(k32.GetCurrentProcess(), int(code) & 0xFFFFFFFF)
    os._exit(int(code))
