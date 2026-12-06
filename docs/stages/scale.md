# Stage: scale

**What.** Sets the real size from plain words ("about 90 cm tall", "60 cm wide", "3 ft long", "5 ft 6 in"),
then stands the mesh on the floor (lowest point at y = 0) and centres it in x and z. Units are metres.

**Why.** Shape models work in their own normalised space. The polygon and texture budgets (M4, M5) follow the
real size. One measurement fixes a uniform scale. tall means y, wide means x, deep means z, and long or no
word means the longest side. A size given as "90 x 40 x 30" is rejected for now, because the order of the
sides is ambiguous.

**Current number.** The regression table reports the largest error of the three real dimensions. The hint
fixes one side, so the error on the other two comes from the generated proportions and the generator's axes.
On 2026-11-30 the mean was **8.5 %** with hy-mv on
method B, and 10.6 % with hy-mini on method A. The worst errors are on thin sides: the hammer comes out
about 6 mm too deep on a 24 mm depth (25 %), and the watering can's B depth is +18 %. Those errors come
from the generated proportions, not from scale. The other sides are mostly within 3–7 %.

**Fallbacks (R1).** If the stage fails it runs again on its next rung: keep the model's scale when the given size can't be used. A missed gate no longer stops the job; it becomes a quality flag in `quality.md`, with the next rung offered as a retry.
