"""The pipeline's stages, in order. LODs and collision come between materials and export in M7
(docs/PLAN.md section 4)."""
from .export import Export
from .generate import Generate
from .ingest import Ingest
from .prepare import Prepare
from .retopo import Retopo
from .scale import Scale
from .uv import UV
from .bake import Bake
from .materials import Materials

STAGES = [Ingest, Prepare, Generate, Scale, Retopo, UV, Bake, Materials, Export]
