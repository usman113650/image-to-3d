# image-to-3d

A Windows desktop app that turns 1 to 4 images of an object into a production-ready 3D asset:
editable quad topology, polycount and texel density from the object's real size, clean UVs, baked
maps and PBR textures, exported as `.glb`, `.fbx` and `.obj`.

Everything runs locally on the user's GPU. There are no paid or online services.

Status: 0.2.0 (PLAN2 R0–R5 done; see [docs/release-notes.md](docs/release-notes.md)). The plan is
[docs/PLAN2.md](docs/PLAN2.md); the engine and CLI are in [docs/engine.md](docs/engine.md), the installer in
[docs/release.md](docs/release.md).

## Check a machine

```
python scripts/doctor.py
```

It prints the GPU, VRAM, RAM, disks and installed tools, and says what is missing. It uses the Python
standard library only, so it runs before anything else is installed.
