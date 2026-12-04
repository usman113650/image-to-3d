"""The pipeline's stages, in order. Later milestones add repair, uv, bake, materials and lods
between scale and export (docs/PLAN.md section 4)."""
from .export import Export
from .generate import Generate
from .ingest import Ingest
from .prepare import Prepare
from .retopo import Retopo
from .scale import Scale
from .uv import UV
from .bake import Bake

STAGES = [Ingest, Prepare, Generate, Scale, Retopo, UV, Bake, Export]
