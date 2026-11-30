# image-to-3d

A Windows desktop app that turns 1 to 4 images of an object into a production-ready 3D asset:
editable quad topology, polycount and texel density from the object's real size, clean UVs, baked
maps and PBR textures, exported as `.glb`, `.fbx` and `.obj`.

Everything runs locally on the user's GPU. There are no paid or online services.

Status: engine skeleton (milestone M3). See [docs/PLAN.md](docs/PLAN.md) for the plan and
[docs/engine.md](docs/engine.md) for the engine and CLI.

## Check a machine

```
python scripts/doctor.py
```

It prints the GPU, VRAM, RAM, disks and installed tools, and says what is missing. It uses the Python
standard library only, so it runs before anything else is installed.
