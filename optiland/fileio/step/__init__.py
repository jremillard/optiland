"""STEP (ISO 10303-21) solid model export for Optiland.

The writer needs no CAD kernel: lens elements are bodies of revolution, whose
boundary representation follows directly from the prescription.
"""

from __future__ import annotations

from optiland.fileio.step.exporter import StepWriter, save_step_file

__all__ = ["StepWriter", "save_step_file"]
