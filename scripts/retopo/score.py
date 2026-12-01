"""Scoring for the remesher comparison. The code lives in the engine (`i23d.quality`), so the retopo stage
and this comparison measure the same way.

  python scripts/retopo/score.py quads.obj reference.ply
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "engine"))

from i23d.quality import *  # noqa: E402,F401,F403
from i23d.quality import score  # noqa: E402

if __name__ == "__main__":
    print(json.dumps(score(sys.argv[1], sys.argv[2]), indent=1))
