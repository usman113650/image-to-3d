"""Keep the PC usable while a run goes: lower priority, fewer CPU threads, and a check on free memory.

The target PC has 6 cores / 12 threads and 16 GB of RAM, shared with the browser and whatever else the user
has open. A run that takes every core and most of the RAM makes Windows page to disk and the whole desktop
hangs, so the worker and every program it starts run below normal priority, numeric libraries use all but
`RESERVED_THREADS` hardware threads, and the shape model is dropped from RAM when too little is left.

  I23D_THREADS     threads for the heavy work (default: logical cores - RESERVED_THREADS, at least 1)
  I23D_PRIORITY    "low" (default) or "normal"
"""
from __future__ import annotations

import ctypes
import os
import sys

RESERVED_THREADS = 4  # left for the desktop, the browser and the app's own server
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def threads() -> int:
    env = os.environ.get("I23D_THREADS")
    if env and env.isdigit() and int(env) > 0:
        return int(env)
    return max(1, (os.cpu_count() or 2) - RESERVED_THREADS)


def low_priority() -> bool:
    return os.environ.get("I23D_PRIORITY", "low") != "normal"


def apply_to_this_process() -> None:
    """Call first thing in the worker, before numpy/torch load: lower priority and cap library threads."""
    n = str(threads())
    for v in _THREAD_VARS:
        os.environ.setdefault(v, n)
    if not low_priority():
        return
    try:
        if sys.platform == "win32":
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS)
        else:
            os.nice(5)
    except Exception:  # a priority we can't set is not worth failing a run over
        pass


def popen_kwargs() -> dict:
    """Extra subprocess arguments so child programs (the remesher, the glTF validator) also run below normal priority."""
    if sys.platform == "win32" and low_priority():
        return {"creationflags": BELOW_NORMAL_PRIORITY_CLASS}
    return {}


def set_torch_threads() -> None:
    try:
        import torch

        torch.set_num_threads(threads())
    except Exception:
        pass


def free_ram_gb() -> float | None:
    """Physical memory the system can still hand out, in GB (None if unknown)."""
    try:
        if sys.platform == "win32":
            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullAvailPhys / 2**30
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2**20
    except Exception:
        return None
    return None
