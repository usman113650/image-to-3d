"""Content-keyed stage results.

A stage's key is the SHA-256 of its id, version, params, the job fields it reads, and the keys of the
results it needs. Because each upstream key already covers everything upstream, changing one stage's
params re-runs only that stage and the ones after it.

Layout: <root>/<stage id>/<key[:24]>/ holding the stage's files and result.json. A result is written to a
temporary folder and renamed into place, so a crash never leaves a half-written entry that looks valid.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

from .stage import StageResult

KEY_LEN = 24


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def stage_key(stage_id: str, version: int, params: dict, job_inputs: dict, upstream: dict[str, str]) -> str:
    blob = canonical({"stage": stage_id, "version": version, "params": params,
                      "job": job_inputs, "upstream": upstream})
    return hashlib.sha256(blob.encode()).hexdigest()


_file_hashes: dict[tuple[str, int, int], str] = {}


def file_hash(path: Path) -> str:
    """SHA-256 of a file's bytes, remembered per (path, size, mtime) for this process."""
    st = path.stat()
    k = (str(path.resolve()), st.st_size, st.st_mtime_ns)
    if k not in _file_hashes:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        _file_hashes[k] = h.hexdigest()
    return _file_hashes[k]


class Cache:
    def __init__(self, root: Path):
        self.root = Path(root)

    def dir_for(self, stage_id: str, key: str) -> Path:
        return self.root / stage_id / key[:KEY_LEN]

    def load(self, stage_id: str, key: str) -> StageResult | None:
        d = self.dir_for(stage_id, key)
        f = d / "result.json"
        if not f.exists():
            return None
        try:
            stored = json.loads(f.read_text(encoding="utf-8"))
            if stored.get("key") != key:
                return None
            result = StageResult.from_json(stored["result"])
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if not all((d / name).exists() for name in result.files.values()):
            return None
        return result

    def new_temp_dir(self, stage_id: str) -> Path:
        d = self.root / stage_id / f".tmp-{uuid.uuid4().hex[:12]}"
        d.mkdir(parents=True)
        return d

    def commit(self, stage_id: str, key: str, tmp: Path, result: StageResult) -> Path:
        (tmp / "result.json").write_text(
            json.dumps({"stage": stage_id, "key": key, "result": result.to_json()}, indent=1) + "\n",
            encoding="utf-8")
        final = self.dir_for(stage_id, key)
        if final.exists():  # a stale or partial entry with the same key: replace it
            shutil.rmtree(final)
        os.replace(tmp, final)
        return final
