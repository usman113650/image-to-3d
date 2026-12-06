"""Start Image to 3D in its own window (the Start menu and desktop icons run this with pythonw.exe).

Uses the engine and UI next to this file, so the installed app does not depend on which copy of the engine is
pip-installed in the venv (the dev checkout on D: keeps its own). Closing the window stops the app.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "engine"))
os.environ["PYTHONPATH"] = str(HERE / "engine") + os.pathsep + os.environ.get("PYTHONPATH", "")  # worker, tools
os.environ.setdefault("I23D_UI", str(HERE / "ui"))

log = Path(os.environ.get("LOCALAPPDATA", HERE)) / "Image to 3D" / "app.log"
log.parent.mkdir(parents=True, exist_ok=True)
sys.stdout = sys.stderr = open(log, "a", encoding="utf-8", buffering=1)  # pythonw has no console

# The shape worker is a spawn child, which re-runs this file as __mp_main__. Without the guard it started the app
# again, found it running, opened another window and exited 0 before doing any work.
if __name__ == "__main__":
    from i23d.cli import main

    sys.exit(main(["app", "--window"]))
