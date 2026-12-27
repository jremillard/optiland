"""Two-dimensional phase unwrapping.

The algorithm joins pixels in the order of their reliability (Herraez, Burton,
Lalor and Gdeisat, "Fast two-dimensional phase-unwrapping algorithm based on
sorting by reliability following a noncontinuous path," Appl. Opt. 41, 7437,
2002). The reliability of a pixel is high where the phase is locally linear.
Noisy pixels are joined last, so their errors do not spread over the map.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numba import njit

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

_PERIOD = 2 * np.pi


def _wrap(phase: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the phase in [-pi, pi], with the nearest multiple of 2 pi removed."""
    return phase - _PERIOD * np.round(phase / _PERIOD)


def _reliability(phase: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the inverse of the second differences of the wrapped phase.

    It is 0 for a pixel at the border or next to an invalid one.
    """
    result = np.zeros_like(phase)
    centre = phase[1:-1, 1:-1]
    total = np.zeros_like(centre)
    rows, columns = phase.shape
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        after = phase[1 + dy : rows - 1 + dy, 1 + dx : columns - 1 + dx]
        before = phase[1 - dy : rows - 1 - dy, 1 - dx : columns - 1 - dx]
        total += (_wrap(before - centre) - _wrap(centre - after)) ** 2
    # The offset keeps an exactly linear phase finite.
    inner = 1 / (np.sqrt(total) + 1e-12)
    result[1:-1, 1:-1] = np.where(np.isfinite(inner), inner, 0.0)
    return result


@njit(cache=True)
def _find(parent, offset, pixel):  # pragma: no cover
    """Return the root of the group of a pixel, and the pixel's offset to it.

    The offsets count periods. All pixels on the way get the root as parent.
    """
    root = pixel
    total = 0
    while parent[root] != root:
        total += offset[root]
        root = parent[root]
    node, rest = pixel, total
    while parent[node] != root and node != root:
        following, step = parent[node], offset[node]
        parent[node], offset[node] = root, rest
        rest -= step
        node = following
    return root, total


@njit(cache=True)
def _join(first, second, jumps, n_pixels):  # pragma: no cover
    """Join the pixels along the sorted edges.

    Args:
        first: The first pixel of each edge.
        second: The second pixel of each edge.
        jumps: The periods to add to the second pixel, so that it differs from
            the first by less than half a period.
        n_pixels: The number of pixels.

    Returns:
        The root of each pixel, and the periods to add to each pixel.
    """
    parent = np.arange(n_pixels)
    offset = np.zeros(n_pixels, dtype=np.int64)
    size = np.ones(n_pixels, dtype=np.int64)
    for i in range(len(first)):
        root_a, offset_a = _find(parent, offset, first[i])
        root_b, offset_b = _find(parent, offset, second[i])
        if root_a == root_b:
            continue
        shift = offset_a + jumps[i] - offset_b  # periods to add to group b
        if size[root_a] < size[root_b]:
            root_a, root_b, shift = root_b, root_a, -shift
        parent[root_b], offset[root_b] = root_a, shift
        size[root_a] += size[root_b]
    for pixel in range(n_pixels):
        parent[pixel], offset[pixel] = _find(parent, offset, pixel)
    return parent, offset


def unwrap_phase(phase: ArrayLike) -> NDArray[np.float64]:
    """Remove the jumps of 2 pi from a wrapped phase map.

    The result differs from the input by a multiple of 2 pi at each pixel. The
    phase must change by less than pi between neighbors; else no method can
    tell the true jump. Regions that are not connected have no known relation:
    each is unwrapped on its own, and its median is moved to within pi of 0.

    Args:
        phase: The wrapped phase in radians, of shape (rows, columns). NaN marks
            invalid pixels.

    Returns:
        The unwrapped phase in radians. Invalid pixels stay NaN.

    Raises:
        ValueError: If the phase is not a two-dimensional map.
    """
    phase = np.asarray(phase, dtype=float)
    if phase.ndim != 2:
        raise ValueError(f"phase must be a two-dimensional map, got {phase.ndim}D.")
    phase = np.where(np.isfinite(phase), phase, np.nan)
    if min(phase.shape) > 2:
        reliability = _reliability(phase).ravel()
    else:
        reliability = np.zeros(phase.size)

    index = np.arange(phase.size).reshape(phase.shape)
    first = np.concatenate([index[:, :-1].ravel(), index[:-1].ravel()])
    second = np.concatenate([index[:, 1:].ravel(), index[1:].ravel()])
    values = phase.ravel()
    difference = values[first] - values[second]
    valid = np.isfinite(difference)
    first, second = first[valid], second[valid]
    jumps = np.round(difference[valid] / _PERIOD).astype(np.int64)
    order = np.argsort(-(reliability[first] + reliability[second]), kind="stable")
    root, offset = _join(first[order], second[order], jumps[order], phase.size)

    result = values + _PERIOD * offset
    good = np.isfinite(result)
    for group in np.unique(root[good]):
        members = root == group
        periods = np.round(np.median(result[members]) / _PERIOD)
        result[members] -= _PERIOD * periods
    return result.reshape(phase.shape)
