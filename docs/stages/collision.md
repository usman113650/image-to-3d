# Stage: collision

**What.** A few convex pieces that together wrap the object, for physics in an engine. Made by CoACD
(approximate convex decomposition, MIT) on the quads, triangulated and simplified by halves (meshoptimizer)
to the smallest mesh with at least 4,000 triangles whose error stays within 0.5 % of the size (CoACD's time
grows with triangles: 430 s for the alarm clock's 14k; M10): up to 4 / 8 / 16 pieces for mobile / pc / hero, each with at
most 64 corners (PhysX allows 255). Exported as `asset_collision.<fmt>` with pieces named `UCX_asset_00`,
`_01`, ... (Unreal reads these as custom collision; other engines take them as convex mesh colliders).

**Why.** A concave object (bucket, chair) needs several convex pieces, or it is solid inside. CoACD's own
corner reduction shrinks the pieces, so a piece over the corner limit is simplified our way instead: the hull
of a spread-out subset with each face pushed out until every point is inside (`simplify_hull`).

**When.** It needs only the quads (R5), so it starts right after retopo and runs beside UV, bake, texture
and LODs (the pipeline starts every stage once its inputs are done; `I23D_OVERLAP=0` runs them one by one).
CoACD runs in a child process, polled every 0.2 s, so a cancel or another stage's failure stops it at once.

**Check.** `covered_pct`: surface points of the full quads mesh inside a piece or within 1 % of the diagonal of one
(gate ≥ 98 %). `excess_pct`: how much bigger the pieces are than the object (reported, no gate; for an open
mesh it is measured against the object's convex hull, so it can be negative). `max_hull_verts` ≤ 255.

**Current number** (2026-12-04, PC): all 10 cover 100 % of the surface; 2 (hammer) to 8 pieces. Excess
6 % (apple) to 45 % (armchair) on solid objects; 126–336 % on the bucket, school chair and watering can,
whose openings and gaps (inside of the handle, between chair legs) are filled by 8 pieces. More pieces
(`collision.max_hulls`, or platform hero) wrap those tighter.

**Fallbacks (R1).** If the stage fails it runs again on its next rung: one convex hull. CoACD runs in its own process and is stopped after `timeout_s` (300 s), which counts as a failure. A missed gate no longer stops the job; it becomes a quality flag in `quality.md`, with the next rung offered as a retry.
