"""The Khronos glTF Validator, native Windows build (KhronosGroup/glTF-Validator 2.0.0-dev.3.10, Apache-2.0), run
on .glb files. No Node.js: the release is one program, gltf_validator.exe.

It is found at $I23D_GLTF_VALIDATOR, else under C:\\i23d\\tools\\gltf_validator (or $I23D_TOOLS/gltf_validator),
else on PATH. setup.ps1 downloads it. Without it the export stage uses the app's own checks (glbcheck.py).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import resources as R

TOOLS = Path(os.environ.get("I23D_TOOLS", r"C:\i23d\tools"))
TIMEOUT_S = 300


def find_validator() -> str | None:
    env = os.environ.get("I23D_GLTF_VALIDATOR")
    if env:
        return env if Path(env).exists() else None
    exe = TOOLS / "gltf_validator" / "gltf_validator.exe"
    return str(exe) if exe.exists() else shutil.which("gltf_validator")


def _one(exe: str, f: Path) -> dict:
    # -o: the report goes to stdout (else it lands next to the file); the exit code is 1 when there are errors
    p = subprocess.run([exe, "-o", str(f)], capture_output=True, text=True, encoding="utf-8",
                       timeout=TIMEOUT_S, **R.popen_kwargs())
    try:
        r = json.loads(p.stdout)
    except ValueError:
        raise RuntimeError(f"the glTF validator failed on {f.name}: {(p.stderr or p.stdout).strip()[-400:]}") \
            from None
    iss = r["issues"]
    return {"errors": iss["numErrors"], "warnings": iss["numWarnings"], "infos": iss["numInfos"],
            "hints": iss["numHints"], "version": r.get("validatorVersion"),
            "messages": [{k: m.get(k) for k in ("code", "severity", "message", "pointer")}
                         for m in iss["messages"][:50]]}


def validate(files: list[Path], out: Path | None = None) -> dict:
    """{str(file): {errors, warnings, infos, hints, version, messages}}, written to `out` as JSON if given.
    Raises RuntimeError if the validator isn't installed or fails."""
    exe = find_validator()
    if exe is None:
        raise RuntimeError("the Khronos glTF Validator isn't installed (C:\\i23d\\tools\\gltf_validator)")
    with ThreadPoolExecutor(max(1, min(len(files), R.threads()))) as pool:
        res = dict(zip(map(str, files), pool.map(lambda f: _one(exe, Path(f)), files)))
    if out is not None:
        Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res
