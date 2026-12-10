"""Machine check for image-to-3d. Standard library only, so it runs on a bare Python.

Prints the GPU, VRAM, RAM, disks and tools, then a list of what is missing.
Exit code 0 if nothing required is missing, 1 otherwise.
"""
from __future__ import annotations

import ctypes
import glob
import os
import platform
import shutil
import subprocess
import sys

MIN_VRAM_MB = 6000
MIN_FREE_C_GB = 40


def run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def ram_gb() -> float | None:
    if os.name != "nt":
        return None

    class MemStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    m = MemStatus()
    m.dwLength = ctypes.sizeof(MemStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullTotalPhys / 2**30


def find_blender() -> str | None:
    exe = shutil.which("blender")
    if exe:
        return exe
    hits = sorted(glob.glob(r"C:\Program Files\Blender Foundation\Blender*\blender.exe"))
    return hits[-1] if hits else None


def main() -> int:
    missing: list[str] = []
    print(f"OS:      {platform.platform()}")
    print(f"Python:  {sys.version.split()[0]} ({sys.executable})")

    gpu = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap",
               "--format=csv,noheader,nounits"])
    if gpu:
        name, vram, driver, cap = [x.strip() for x in gpu.splitlines()[0].split(",")]
        print(f"GPU:     {name}, {vram} MB, driver {driver}, compute {cap}")
        if int(vram) < MIN_VRAM_MB:
            missing.append(f"GPU has {vram} MB VRAM; at least {MIN_VRAM_MB} MB is needed")
    else:
        print("GPU:     no NVIDIA GPU found (nvidia-smi failed)")
        missing.append("NVIDIA GPU and driver")

    ram = ram_gb()
    print(f"RAM:     {ram:.1f} GB" if ram else "RAM:     unknown")

    for drive in ("C:\\", "D:\\"):
        if os.path.exists(drive):
            u = shutil.disk_usage(drive)
            print(f"Disk {drive}  {u.free / 2**30:.0f} GB free of {u.total / 2**30:.0f} GB")
            if drive == "C:\\" and u.free / 2**30 < MIN_FREE_C_GB:
                missing.append(f"at least {MIN_FREE_C_GB} GB free on C: for the env and model weights")

    tools = {"git": ["git", "--version"], "uv": ["uv", "--version"]}
    for tool, cmd in tools.items():
        v = run(cmd)
        print(f"{tool + ':':9}{v or 'not found'}")
        if not v:
            missing.append(tool)

    gv = os.environ.get("I23D_GLTF_VALIDATOR") or os.path.join(
        os.environ.get("I23D_TOOLS", r"C:\i23d\tools"), "gltf_validator", "gltf_validator.exe")
    print(f"glTF Validator: {gv if os.path.exists(gv) else 'not found'} "
          "(optional: without it the app uses its own .glb checks)")

    nv = run(["node", "--version"])  # since R4 the app doesn't run Node; tests compare with Khronos on it
    print(f"node:    {nv or 'not found'} (tests only; the app doesn't need it)")

    blender = find_blender()
    bv = run([blender, "--version"]) if blender else None
    # since R4 no stage runs Blender; tests and the A/B scripts use it to check our files (optional)
    print(f"Blender: {bv.splitlines()[0] if bv else 'not found'} (tests only; the app doesn't need it)")

    try:
        import torch  # noqa: PLC0415  (optional: only present inside the app env)
    except ImportError:
        print("PyTorch: not installed in this Python")
    else:
        print(f"PyTorch: {torch.__version__}, CUDA {torch.version.cuda}, "
              f"available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            x = torch.randn(1024, 1024, device="cuda")
            print(f"CUDA test: matmul ok, sum={float((x @ x).sum()):.1f}")
            print(f"Arch list: {torch.cuda.get_arch_list()}")
        else:
            missing.append("PyTorch with CUDA (cu126 build for Pascal)")

    print()
    if missing:
        print("Missing:")
        for m in missing:
            print(f"  - {m}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
