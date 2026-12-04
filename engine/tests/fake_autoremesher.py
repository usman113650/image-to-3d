"""A stand-in for AutoRemesher's headless CLI, for tests without the real program.

  fake_autoremesher.py -i in.obj -o out.obj --target-quads N

Writes an all-quad cube-sphere fitted to the input's bounding box (the placeholder generator makes ellipsoids,
so it lies close to the input), with about N quads.
"""
import argparse
import math

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("-i", "--input")
ap.add_argument("-o", "--output")
ap.add_argument("--target-quads", type=int, default=1000)
ap.add_argument("--report")
a = ap.parse_args()

V = np.array([[float(x) for x in ln.split()[1:4]] for ln in open(a.input) if ln.startswith("v ")])
lo, hi = V.min(0), V.max(0)
c, r = (lo + hi) / 2, (hi - lo) / 2
n = max(2, 2 * round(math.sqrt(a.target_quads / 6) / 2))  # even, so the poles of each axis are vertices
verts, faces, idx = [], [], {}


def vid(p):
    k = tuple(np.round(p, 9))
    if k not in idx:
        idx[k] = len(verts)
        verts.append(p)
    return idx[k]


for ax in range(3):
    o = [i for i in range(3) if i != ax]
    for sgn in (-1, 1):
        for i in range(n):
            for j in range(n):
                def P(u, v):
                    p = np.zeros(3)
                    p[ax] = sgn
                    p[o[0]] = -1 + 2 * u / n
                    p[o[1]] = -1 + 2 * v / n
                    return p
                q = [P(i, j), P(i + 1, j), P(i + 1, j + 1), P(i, j + 1)]
                if (sgn > 0) == (ax == 1):
                    q = q[::-1]
                faces.append([vid(x) for x in q])
U = np.array(verts)
U = U / np.linalg.norm(U, axis=1, keepdims=True) * r + c
with open(a.output, "w") as f:
    f.writelines(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in U)
    f.writelines("f " + " ".join(str(i + 1) for i in q) + "\n" for q in faces)
