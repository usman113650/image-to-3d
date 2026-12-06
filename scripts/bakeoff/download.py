"""Download only the weight files the bake-off needs, to C:/i23d/models/<repo> (SSD). Resumes on failure.

  C:/i23d/venv/Scripts/python.exe scripts/bakeoff/download.py [set ...]      # sets: see SETS, default all

Each repo ships the same weights twice (.ckpt and .safetensors); we take only the safetensors files.
"""
from __future__ import annotations

import os
import sys
import time

from huggingface_hub import HfApi, hf_hub_download

MODELS = os.environ.get("I23D_MODELS", r"C:\i23d\models")

SETS = {
    "hy-mini": [("tencent/Hunyuan3D-2mini", ["hunyuan3d-dit-v2-mini-turbo/", "hunyuan3d-vae-v2-mini-turbo/"])],
    "hy-mv": [("tencent/Hunyuan3D-2mv", ["hunyuan3d-dit-v2-mv-turbo/"]),
              ("tencent/Hunyuan3D-2", ["hunyuan3d-vae-v2-0-turbo/"])],
    "triposg": [("VAST-AI/TripoSG", [""])],
    "sf3d": [("stabilityai/stable-fast-3d", [""])],
    # PLAN2 R2 texture bake-off: Hunyuan3D-Paint v2.0 turbo (~6.7 GB) and its de-light model (~4.3 GB)
    "hy-paint": [("tencent/Hunyuan3D-2", ["hunyuan3d-paint-v2-0-turbo/"])],
    "hy-delight": [("tencent/Hunyuan3D-2", ["hunyuan3d-delight-v2-0/"])],
}


def wanted(path: str, prefixes: list[str]) -> bool:
    if not any(path.startswith(p) for p in prefixes):
        return False
    if path.endswith(".ckpt") or path.endswith(".gif") or path.endswith(".png") or path.endswith(".mp4"):
        return False
    return True


def fetch(repo: str, prefixes: list[str]) -> None:
    files = [f for f in HfApi().list_repo_tree(repo, recursive=True)
             if getattr(f, "size", None) is not None and wanted(f.path, prefixes)]
    have = {f.path for f in files}
    # some folders ship one weight as both .bin and .safetensors: keep only the safetensors
    files = [f for f in files if not (f.path.endswith(".bin") and f.path[:-4] + ".safetensors" in have)]
    total = sum(f.size for f in files)
    print(f"{repo}: {len(files)} files, {total / 1e9:.2f} GB", flush=True)
    for f in files:
        for attempt in range(8):
            try:
                hf_hub_download(repo, f.path, local_dir=os.path.join(MODELS, repo))
                break
            except Exception as e:  # network drops are common here: back off and resume
                wait = min(600, 15 * 2 ** attempt)
                print(f"  {f.path}: {type(e).__name__}: {e}; retry in {wait}s", flush=True)
                time.sleep(wait)
        else:
            raise SystemExit(f"gave up on {repo}/{f.path}")
        print(f"  ok {f.path} ({f.size / 1e6:.0f} MB)", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or list(SETS):
        for repo, prefixes in SETS[name]:
            fetch(repo, prefixes)
    print("all done", flush=True)
