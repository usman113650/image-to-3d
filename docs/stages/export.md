# Stage: export

**What.** Writes the asset as `.glb` (base colour, normal and ORM textures in one PBR material) and `.obj`
(+ `.mtl` with `map_Kd`, `map_Pr`, `map_Pm`, `map_Bump` and the PNGs next to it). `.fbx` (through Blender),
LODs, collision and glTF validation come in M7.

**Current number.** None yet. The M3 gate is a raw generated mesh exported to `.glb` from the CLI.
