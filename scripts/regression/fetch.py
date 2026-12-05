"""Download the regression set's source files (CC0, Poly Haven) and verify them.

First run: asks the Poly Haven API for each asset's file list and writes every URL and md5 to
datasets/regression/sources.lock.json. Later runs only use the lock file, so the set stays frozen
even if Poly Haven changes an asset. Files go to datasets/regression/raw/ (not committed).

Stdlib only:  python scripts/regression/fetch.py
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "datasets" / os.environ.get("I23D_SET", "regression")  # I23D_SET=bulk for M10
SOURCES = ROOT / "sources.json"
LOCK = ROOT / "sources.lock.json"
RAW = ROOT / "raw"
API = "https://api.polyhaven.com"
UA = {"User-Agent": "i23d-regression-fetch/1.0"}


def get_json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, want_md5: str, tries: int = 4) -> None:
    if dest.exists() and md5(dest) == want_md5:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, tries + 1):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, tmp.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            got = md5(tmp)
            if got != want_md5:
                raise IOError(f"md5 mismatch for {url}: {got} != {want_md5}")
            tmp.replace(dest)
            return
        except Exception as e:  # network errors: retry with backoff
            if attempt == tries:
                raise
            print(f"  retry {attempt} after error: {e}")
            time.sleep(2 ** attempt)


def build_lock(src: dict, skip: set[str] = frozenset()) -> dict:
    lock = {"assets": {}}
    tex = src["texture_res"]
    for obj in src["objects"]:
        if obj["id"] in skip:
            continue
        pid = obj["polyhaven_id"]
        info = get_json(f"{API}/info/{pid}")
        files = get_json(f"{API}/files/{pid}")
        g = files["gltf"][tex]["gltf"]
        entries = {f"{pid}.gltf": {"url": g["url"], "md5": g["md5"], "size": g["size"]}}
        for rel, e in g.get("include", {}).items():
            entries[rel] = {"url": e["url"], "md5": e["md5"], "size": e["size"]}
        lock["assets"][obj["id"]] = {
            "polyhaven_id": pid,
            "name": info.get("name"),
            "authors": list(info.get("authors", {}).keys()),
            "files_hash": info.get("files_hash"),
            "dimensions_mm": info.get("dimensions"),
            "polycount": info.get("polycount"),
            "license": "CC0",
            "page": f"https://polyhaven.com/a/{pid}",
            "files": entries,
        }
    h = src["env_hdri"]
    info = get_json(f"{API}/info/{h['polyhaven_id']}")
    e = get_json(f"{API}/files/{h['polyhaven_id']}")["hdri"][h["res"]][h["format"]]
    lock["env_hdri"] = {
        "polyhaven_id": h["polyhaven_id"], "files_hash": info.get("files_hash"), "license": "CC0",
        "page": f"https://polyhaven.com/a/{h['polyhaven_id']}",
        "file": {"name": f"{h['polyhaven_id']}_{h['res']}.{h['format']}", "url": e["url"], "md5": e["md5"], "size": e["size"]},
    }
    return lock


def main() -> int:
    src = json.loads(SOURCES.read_text(encoding="utf-8"))
    lock = json.loads(LOCK.read_text(encoding="utf-8")) if LOCK.exists() else None
    if lock is None or any(o["id"] not in lock["assets"] for o in src["objects"]):
        print("Lock file missing or incomplete: asking the Poly Haven API and pinning md5s.")
        new = build_lock(src, set(lock["assets"]) if lock else set())
        if lock:  # objects already pinned stay pinned; objects no longer listed leave the lock
            new["assets"].update(lock["assets"])
            new["env_hdri"] = lock["env_hdri"]
        ids = [o["id"] for o in src["objects"]]
        new["assets"] = {i: new["assets"][i] for i in ids}
        lock = new
        LOCK.write_text(json.dumps(lock, indent=1) + "\n", encoding="utf-8")
    todo = sum(e["size"] for oid, a in lock["assets"].items() for rel, e in a["files"].items()
               if not (RAW / oid / rel).exists())
    limit = float(os.environ.get("I23D_MAX_DOWNLOAD_MB", "500"))
    print(f"To download: {todo / 1e6:.1f} MB")
    if todo / 1e6 > limit:
        print(f"Over {limit:.0f} MB: stopping. Ask first, then set I23D_MAX_DOWNLOAD_MB to go ahead.")
        return 2
    total = 0
    for oid, a in lock["assets"].items():
        print(f"{oid}: {a['polyhaven_id']}")
        for rel, e in a["files"].items():
            download(e["url"], RAW / oid / rel, e["md5"])
            total += e["size"]
    f = lock["env_hdri"]["file"]
    download(f["url"], RAW / "_env" / f["name"], f["md5"])
    total += f["size"]
    print(f"OK, {total / 1e6:.1f} MB verified in {RAW}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
