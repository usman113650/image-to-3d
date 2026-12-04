from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
REG = REPO / "datasets" / "regression"


def blob(path: Path, w: int = 600, h: int = 800, box=(150, 100, 450, 700), alpha: bool = True) -> Path:
    """A plain image with one rectangle 'object' (width 300, height 600)."""
    a = np.zeros((h, w, 4), np.uint8)
    a[..., :3] = 255
    x0, y0, x1, y1 = box
    a[y0:y1, x0:x1, :3] = (180, 60, 40)
    if alpha:
        a[y0:y1, x0:x1, 3] = 255
        Image.fromarray(a, "RGBA").save(path)
    else:
        Image.fromarray(a[..., :3], "RGB").save(path)
    return path


@pytest.fixture
def views(tmp_path) -> list[Path]:
    d = tmp_path / "in"
    d.mkdir()
    return [blob(d / "00_front.png"), blob(d / "01_right.png", box=(200, 100, 400, 700)),
            blob(d / "02_back.png"), blob(d / "03_left.png", box=(200, 100, 400, 700))]


@pytest.fixture
def blender():
    """The uv and bake stages run Blender. Tests that run the pipeline past retopo need it: Blender 4.5 on the
    PC, or a Python with `pip install bpy==4.5.*` named by I23D_BLENDER (the cloud sessions)."""
    from i23d.blender import find_blender

    exe = find_blender()
    if exe is None:
        pytest.skip("Blender not found (set I23D_BLENDER)")
    return exe


@pytest.fixture
def home(tmp_path, monkeypatch, blender):
    monkeypatch.setenv("I23D_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


@pytest.fixture(autouse=True)
def fake_autoremesher(tmp_path_factory, monkeypatch):
    """Point the retopo stage at a stand-in for AutoRemesher (tests run without the real program)."""
    import os
    import stat
    import sys

    d = tmp_path_factory.mktemp("tools")
    script = Path(__file__).with_name("fake_autoremesher.py")
    if os.name == "nt":
        exe = d / "autoremesher.cmd"
        exe.write_text(f'@"{sys.executable}" "{script}" %*\n')
    else:
        exe = d / "autoremesher"
        exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("I23D_AUTOREMESHER", str(exe))
    return exe
