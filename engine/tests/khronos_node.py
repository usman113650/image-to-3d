"""The Khronos glTF Validator's JavaScript build, run with Node.js (tests only: the app runs the native
build, i23d.gltfcheck, or its own checks, i23d.glbcheck). The validator is vendored in khronos_js/.

Node is found at $I23D_NODE, else `node` on PATH, else the default Windows install.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from i23d import resources as R

HERE = Path(__file__).parent / "khronos_js"
DEFAULT = r"C:\Program Files\nodejs\node.exe"


def find_node() -> str | None:
    env = os.environ.get("I23D_NODE")
    if env:
        return env if Path(env).exists() else None
    return shutil.which("node") or (DEFAULT if Path(DEFAULT).exists() else None)


def validate(files: list[Path], out: Path, timeout: int = 600) -> dict:
    """{str(file): {errors, warnings, infos, hints, messages}}. Raises RuntimeError if Node is missing or fails."""
    node = find_node()
    if node is None:
        raise RuntimeError("Node.js isn't installed (or I23D_NODE points nowhere)")
    p = subprocess.run([node, str(HERE / "validate.js"), str(out), *map(str, files)], capture_output=True,
                       text=True, timeout=timeout, **R.popen_kwargs())
    if p.returncode != 0 or not out.exists():
        raise RuntimeError(f"the glTF validator failed: {(p.stderr or p.stdout).strip()[-400:]}")
    return json.loads(out.read_text(encoding="utf-8"))
