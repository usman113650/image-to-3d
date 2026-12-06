# Stage: prepare

**What.** Cuts the object out of each view and centres it on a 1024 px transparent square, with the
object's longest side filling 85 % of it.

**Why.** It is the same preparation the M2 bake-off scored the models on (`scripts/bakeoff/common.py`). The
mask comes from the image's own transparency if it has some, otherwise from rembg (u2net) for photos. If
rembg is not installed, the background is keyed out by its border colour, which only works on plain
backgrounds, and a warning says so.
It warns when the object touches the image edge, because part of it may be cut off, or when it is tiny.

**Current number.** Smallest object coverage per asset in the regression table. The gate only checks that
something was found.

**Fallbacks (R1).** If the stage fails it runs again on its next rung: background keyed out by colour (border), then no cut-out (the whole image). A missed gate no longer stops the job; it becomes a quality flag in `quality.md`, with the next rung offered as a retry.
