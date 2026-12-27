"""Search tree over bounding spheres, for scenes with many surfaces.

:meth:`~optiland.nonsequential.backends._intersect._Group.candidates` tests
every ray against the bounding sphere of every primitive. This tree finds the
same pairs without visiting the primitives that are far from a ray: each node
has a sphere around the spheres below it, and a ray that misses the node
skips all of them.

Only the search for candidate pairs changes. The exact intersection routines
still decide every hit, so a pair too many costs time and changes nothing.

Kramer Harrison, 2026
"""

from __future__ import annotations

import numpy as np
from numba import njit

# Margin on every node, relative to the ray and scene coordinates. It is above
# the slack of the flat test it replaces and the rounding of this module.
_NODE_PAD = 4e-6


class SphereTree:
    """Binary tree over the bounding spheres of one group of primitives.

    Nodes are stored depth first. A ray that misses node ``i`` continues at
    ``skip[i]``, one that hits it continues at ``i + 1``, so the traversal
    needs no stack.

    Attributes:
        centre: Node centres, shape (M, 3).
        radius: Node radii, including the margin that does not depend on the
            ray, shape (M,).
        skip: Index of the next node outside the subtree, shape (M,).
        leaf: Primitive index of a leaf, -1 for inner nodes, shape (M,).
    """

    def __init__(self, centres: np.ndarray, radii: np.ndarray, pad: float) -> None:
        """Build the tree.

        Args:
            centres: Sphere centres [mm], shape (K, 3).
            radii: Finite sphere radii [mm], shape (K,).
            pad: Relative margin for the rounding of a hit point.
        """
        self.pad = pad + _NODE_PAD
        size = 2 * len(radii) - 1
        self.centre = np.zeros((size, 3))
        self.radius = np.zeros(size)
        self.skip = np.zeros(size, dtype=np.int64)
        self.leaf = np.full(size, -1, dtype=np.int64)
        norms = np.sqrt((centres * centres).sum(axis=1))
        reach = radii + self.pad * norms

        # Each entry is (first node of the subtree, primitives in it).
        stack = [(0, np.arange(len(radii)))]
        while stack:
            node, members = stack.pop()
            self.skip[node] = node + 2 * members.size - 1
            points = centres[members]
            low, high = points.min(axis=0), points.max(axis=0)
            middle = 0.5 * (low + high)
            distance = np.sqrt(((points - middle) ** 2).sum(axis=1))
            self.centre[node] = middle
            self.radius[node] = (distance + reach[members]).max() * (1.0 + _NODE_PAD)
            if members.size == 1:
                self.leaf[node] = members[0]
                continue
            half = members.size // 2
            order = np.argpartition(points[:, np.argmax(high - low)], half)
            left, right = members[order[:half]], members[order[half:]]
            stack.append((node + 1, left))
            stack.append((node + 2 * left.size, right))

    def query(self, pos: np.ndarray, dirs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pairs of rays and primitives whose ray can reach the sphere.

        Args:
            pos: Ray origins, float64, shape (N, 3).
            dirs: Ray directions of any length, float64, shape (N, 3).

        Returns:
            ``(rays, primitives)``, two int64 index arrays, in ray order.
        """
        return _query(
            np.ascontiguousarray(pos),
            np.ascontiguousarray(dirs),
            self.centre,
            self.radius,
            self.skip,
            self.leaf,
            self.pad,
        )


@njit(cache=True, nogil=True)
def _query(pos, dirs, centre, radius, skip, leaf, pad):  # pragma: no cover
    """Traverse the tree with every ray; see :meth:`SphereTree.query`."""
    rows = np.empty(max(4 * len(pos), 64), dtype=np.int64)
    prims = np.empty(rows.size, dtype=np.int64)
    count = 0
    for i in range(len(pos)):
        x, y, z = pos[i, 0], pos[i, 1], pos[i, 2]
        dx, dy, dz = dirs[i, 0], dirs[i, 1], dirs[i, 2]
        inverse = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
        dx, dy, dz = dx * inverse, dy * inverse, dz * inverse
        margin = pad * np.sqrt(x * x + y * y + z * z)
        node = 0
        while node < len(skip):
            wx, wy, wz = centre[node, 0] - x, centre[node, 1] - y, centre[node, 2] - z
            along = max(wx * dx + wy * dy + wz * dz, 0.0)
            wx, wy, wz = wx - along * dx, wy - along * dy, wz - along * dz
            reach = radius[node] + margin
            if not wx * wx + wy * wy + wz * wz <= reach * reach:
                node = skip[node]
                continue
            if leaf[node] >= 0:
                if count == rows.size:
                    rows = np.concatenate((rows, np.empty_like(rows)))
                    prims = np.concatenate((prims, np.empty_like(prims)))
                rows[count] = i
                prims[count] = leaf[node]
                count += 1
            node += 1
    return rows[:count].copy(), prims[:count].copy()
