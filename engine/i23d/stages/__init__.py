"""The pipeline's stages, in order (docs/PLAN.md section 4)."""
from .bake import Bake
from .collision import Collision
from .export import Export
from .generate import Generate
from .ingest import Ingest
from .lods import Lods
from .materials import Materials
from .prepare import Prepare
from .retopo import Retopo
from .scale import Scale
from .uv import UV

STAGES = [Ingest, Prepare, Generate, Scale, Retopo, UV, Bake, Materials, Lods, Collision, Export]
