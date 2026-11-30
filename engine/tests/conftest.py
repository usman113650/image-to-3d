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
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("I23D_HOME", str(tmp_path / "home"))
    return tmp_path / "home"
