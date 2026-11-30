"""The pipeline's stages, in order. Later milestones add repair, retopo, uv, bake, materials and lods
between scale and export (docs/PLAN.md section 4)."""
from .export import Export
from .generate import Generate
from .ingest import Ingest
from .prepare import Prepare
from .scale import Scale

STAGES = [Ingest, Prepare, Generate, Scale, Export]
