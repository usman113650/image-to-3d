"""Loaded by every Python started with this folder on PYTHONPATH (scripts/r4/no_blender_node.py sets it), so the
app's worker processes get the same guard: starting a program called blender or node fails and is logged to
$I23D_GUARD_LOG."""
import os
import sys
from pathlib import Path

_LOG = os.environ.get("I23D_GUARD_LOG", "no_blender_node.log")
_EVENTS = ("subprocess.Popen", "os.system", "os.spawn", "os.startfile", "os.exec", "os.posix_spawn")


def _hook(event, a):
    if event not in _EVENTS:
        return
    exe = str(a[0]) if a and a[0] else ""
    argv0 = ""
    if event == "subprocess.Popen" and len(a) > 1 and a[1]:
        cmd = (a[1] if isinstance(a[1], str) else str(list(a[1])[0])).strip()  # Windows: one command line
        argv0 = cmd[1:cmd.index('"', 1)] if cmd.startswith('"') else cmd.split()[0]
    names = [Path(x).stem.lower() for x in (exe, argv0) if x]
    if any(n == "node" or "blender" in n for n in names):
        with open(_LOG, "a", encoding="utf-8") as f:
            f.write(f"{os.getpid()} {event} {exe} {argv0}\n")
        raise RuntimeError(f"R4: the app tried to run {' '.join(names)}")


sys.addaudithook(_hook)
