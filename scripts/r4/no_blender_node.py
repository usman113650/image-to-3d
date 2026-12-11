"""R4 acceptance: run a script with Blender and Node.js out of the app's reach.

  python scripts/r4/no_blender_node.py <log> <script.py> [args...]

Every PATH entry that holds blender.exe or node.exe is dropped and the variables that point at them
(I23D_BLENDER, BLENDER, I23D_NODE) are cleared. The folder no_blender_node/ goes on PYTHONPATH, so this process
and every Python it starts (the app's worker) load its sitecustomize.py: an audit hook that makes any attempt to
start a program called blender or node fail and writes it to <log>. Nothing on disk is renamed or removed.
"""
from __future__ import annotations

import os
import runpy
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BANNED = ("blender", "node")


def strip_env() -> list[str]:
    dropped, keep = [], []
    for p in os.environ.get("PATH", "").split(os.pathsep):
        if p and any((Path(p) / f"{b}.exe").exists() for b in BANNED):
            dropped.append(p)
        else:
            keep.append(p)
    os.environ["PATH"] = os.pathsep.join(keep)
    for v in ("I23D_BLENDER", "BLENDER", "I23D_NODE"):
        if os.environ.pop(v, None) is not None:
            dropped.append(f"${v}")
    return dropped


def main() -> None:
    log, script, args = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3:]
    dropped = strip_env()
    assert not [b for b in BANNED if shutil.which(b)], "Blender or Node still on PATH"
    guard = HERE / "no_blender_node"
    os.environ["I23D_GUARD_LOG"] = str(log)
    os.environ["PYTHONPATH"] = os.pathsep.join([str(guard), *filter(None, [os.environ.get("PYTHONPATH")])])
    sys.path.insert(0, str(guard))
    import sitecustomize  # noqa: F401,PLC0415  (this process: install the hook now)

    print(f"[no_blender_node] dropped: {dropped or 'nothing'}; guard log {log}", flush=True)
    sys.argv = [script, *args]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
