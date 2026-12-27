"""Phase of an interferogram from phase-shifted frames.

Each frame is I_n = a + b cos(phase + shift_n), with an unknown background a and
modulation b at each pixel. For known shifts this is linear in a, b cos(phase) and
b sin(phase), so a least-squares fit gives the phase for any number of frames
(Greivenkamp, "Generalized data reduction for heterodyne interferometry," Opt.
Eng. 23, 350, 1984). Four frames with steps of 90 degrees are the usual
four-bucket algorithm.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

# Shifts whose design matrix is worse conditioned than this do not determine the
# phase, for example shifts that are all multiples of pi.
_MAX_CONDITION = 1e6


def phase_from_frames(
    frames: ArrayLike, shifts: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute the wrapped phase from frames with known phase shifts.

    Args:
        frames: The intensity frames, of shape (n, rows, columns), with n >= 3.
        shifts: The phase shift of each frame in radians.

    Returns:
        The wrapped phase in radians, in (-pi, pi], and the modulation b / a of
        the fringes. Pixels with a low modulation have an unreliable phase. The
        modulation is NaN where the background is zero.

    Raises:
        ValueError: If the shapes do not match, or if the shifts do not
            determine the phase.
    """
    frames = np.asarray(frames, dtype=float)
    shifts = np.asarray(shifts, dtype=float)
    if frames.ndim != 3 or shifts.shape != (len(frames),):
        raise ValueError(
            "frames must have the shape (n, rows, columns), with one shift per "
            f"frame. Got {frames.shape} frames and {shifts.shape} shifts."
        )
    # a + (b cos p) cos(s) - (b sin p) sin(s)
    design = np.stack([np.ones_like(shifts), np.cos(shifts), -np.sin(shifts)], axis=1)
    if len(shifts) < 3 or np.linalg.cond(design) > _MAX_CONDITION:
        raise ValueError(
            "The phase shifts do not determine the phase: at least three "
            "different shifts within one period are needed."
        )
    background, cosine, sine = np.tensordot(np.linalg.pinv(design), frames, axes=1)
    amplitude = np.hypot(cosine, sine)
    modulation = np.full_like(amplitude, np.nan)
    np.divide(amplitude, background, out=modulation, where=background != 0)
    return np.arctan2(sine, cosine), modulation
