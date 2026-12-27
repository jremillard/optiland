"""Gradients of a trace by tracing it a second time, batch by batch.

The ordinary gradient mode keeps the autograd graph of every ray until
``backward()``. All random numbers of a trace are functions of the seed and
the ray, so the graph need not be kept: the forward trace drops it after each
batch, and the backward pass repeats the trace one batch at a time, sends the
gradient of the detectors back through that batch and drops its graph. A
detector is a sum over the rays, so the parts add up to the gradient of the
whole trace.

Import this module only when PyTorch is installed.

Kramer Harrison, 2026
"""

from __future__ import annotations

import types
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import optiland.backend as be

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from optiland.nonsequential.detectors.base import BaseDetector
    from optiland.nonsequential.scene import NSQScene

# Nothing below these can hold a scene parameter.
_OPAQUE = (str, bytes, int, float, complex, np.ndarray, np.generic, type)
_OPAQUE += (types.ModuleType, types.BuiltinFunctionType)


@contextmanager
def constants_without_grad() -> Iterator[None]:
    """Stop ``be.array`` from marking new constants as requiring gradients.

    With ``be.grad_mode`` on, every array the trace creates is a leaf of the
    graph. Here a leaf must mean a parameter that existed before the trace.
    """
    previous = be.grad_mode.requires_grad
    be.grad_mode.disable()
    try:
        yield
    finally:
        be.grad_mode.requires_grad = previous


def _children(value: Any) -> Iterable[Any]:
    """The objects that ``value`` holds."""
    if isinstance(value, dict):
        return [*value.keys(), *value.values()]
    if isinstance(value, (list, tuple, set, frozenset)):
        return value
    if isinstance(value, types.MethodType):
        return (value.__self__, value.__func__)
    if isinstance(value, types.FunctionType):
        cells = (c.cell_contents for c in value.__closure__ or () if _is_filled(c))
        return [*cells, *(value.__defaults__ or ())]
    slots = [
        getattr(value, name)
        for cls in type(value).__mro__
        for name in np.atleast_1d(cls.__dict__.get("__slots__", []))
        if hasattr(value, name)
    ]
    return [*getattr(value, "__dict__", {}).values(), *slots]


def _is_filled(cell: types.CellType) -> bool:
    try:
        cell.cell_contents  # noqa: B018
    except ValueError:
        return False
    return True


def graph_leaves(tensors: Iterable[torch.Tensor]) -> dict[int, torch.Tensor]:
    """The leaf tensors that ``tensors`` were computed from.

    Args:
        tensors: Any tensors. A leaf among them counts as its own leaf.

    Returns:
        The leaves that require a gradient, by ``id``.
    """
    leaves: dict[int, torch.Tensor] = {}
    seen: set[Any] = set()
    stack = []
    for tensor in tensors:
        if tensor.grad_fn is not None:
            stack.append(tensor.grad_fn)
        elif tensor.requires_grad:
            leaves[id(tensor)] = tensor
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        leaf = getattr(node, "variable", None)
        if leaf is not None:
            leaves[id(leaf)] = leaf
        stack.extend(child for child, _ in node.next_functions if child is not None)
    return leaves


def scene_leaves(scene: NSQScene) -> dict[int, torch.Tensor]:
    """The leaf tensors that the scene's parameters depend on.

    Args:
        scene: Scene to search, including sources, detectors and materials.

    Returns:
        The leaves that require a gradient, by ``id``.
    """
    tensors: list[torch.Tensor] = []
    seen: dict[int, Any] = {}
    stack: list[Any] = [scene]
    while stack:
        value = stack.pop()
        if value is None or isinstance(value, _OPAQUE) or id(value) in seen:
            continue
        # Holding the object keeps its id from being reused.
        seen[id(value)] = value
        if isinstance(value, torch.Tensor):
            if value.requires_grad:
                tensors.append(value)
            continue
        stack.extend(_children(value))
    return graph_leaves(tensors)


@contextmanager
def preserved_state(objects: Iterable[Any]) -> Iterator[None]:
    """Let a trace write to copies of the objects' buffers, then restore them.

    Args:
        objects: Detectors and components that collect data during a trace.
    """
    states = [(obj, dict(vars(obj))) for obj in objects]
    for obj, state in states:
        for name, value in state.items():
            if isinstance(value, (np.ndarray, list)):
                setattr(obj, name, value.copy())
    try:
        yield
    finally:
        for obj, state in states:
            vars(obj).clear()
            vars(obj).update(state)


@dataclass
class ReplayRecord:
    """What the backward pass needs to repeat a trace.

    Attributes:
        scene: The traced scene.
        detectors: Detectors with a differentiable buffer.
        values: The buffers at the end of the forward trace, detached.
        leaves: The parameters, by ``id``.
        batches: Starts the same trace again. It yields after each batch.
    """

    scene: NSQScene
    detectors: list[BaseDetector]
    values: list[torch.Tensor]
    leaves: dict[int, torch.Tensor]
    batches: Callable[[], Iterator[None]]

    def attach(self) -> None:
        """Give the detectors buffers whose gradient comes from a replay."""
        outputs = _Replay.apply(self, *self.leaves.values())
        for detector, output in zip(self.detectors, outputs, strict=True):
            detector.differentiable_data = output

    def gradients(self, weights: tuple[torch.Tensor, ...]) -> list[torch.Tensor | None]:
        """Trace again and return the gradient of each leaf.

        Args:
            weights: Gradient of the loss with respect to each buffer.

        Returns:
            One gradient per leaf, or None where the light does not depend
            on it.

        Raises:
            RuntimeError: If a parameter was not found in the scene, or if
                the second trace differs from the first.
        """
        leaves = list(self.leaves.values())
        totals: list[torch.Tensor | None] = [None] * len(leaves)
        sums = [torch.zeros_like(value) for value in self.values]
        state = [*self.scene.detectors, *self.scene.surfaces]
        with preserved_state(state), constants_without_grad(), torch.enable_grad():
            for _ in self.batches():
                parts = [detector.differentiable_data for detector in self.detectors]
                for detector in self.detectors:
                    detector.reset()
                for total, part in zip(sums, parts, strict=True):
                    total += part.detach()
                for i, gradient in enumerate(self._pull_back(parts, weights, leaves)):
                    if gradient is not None:
                        total = totals[i]
                        totals[i] = gradient if total is None else total + gradient
        self._check_same_trace(sums)
        return totals

    def _pull_back(
        self,
        parts: list[torch.Tensor],
        weights: tuple[torch.Tensor, ...],
        leaves: list[torch.Tensor],
    ) -> Iterable[torch.Tensor | None]:
        """Gradient of one batch with respect to the leaves."""
        attached = [
            pair for pair in zip(parts, weights, strict=True) if pair[0].grad_fn
        ]
        if not attached:
            return []
        outputs, grad_outputs = zip(*attached, strict=True)
        missing = graph_leaves(outputs).keys() - self.leaves.keys()
        if missing:
            raise RuntimeError(
                "gradient_mode='replay' found a parameter that no object of the "
                "scene holds, so its gradient would be lost. Use "
                "gradient_mode='autograd' for this scene."
            )
        # Batches share the part of the graph upstream of the scene, for
        # example a parameter that was rescaled before it was passed in.
        return torch.autograd.grad(
            outputs, leaves, grad_outputs, retain_graph=True, allow_unused=True
        )

    def _check_same_trace(self, sums: list[torch.Tensor]) -> None:
        """Refuse gradients of a scene that is no longer the traced one."""
        for total, value in zip(sums, self.values, strict=True):
            tolerance = 1e3 * torch.finfo(value.dtype).eps * value.abs().sum()
            if (total - value).abs().sum() > tolerance:
                raise RuntimeError(
                    "The scene changed between trace() and backward(). "
                    "gradient_mode='replay' traces it again in backward(), so "
                    "call backward() before you change the scene or its "
                    "parameters."
                )


class _Replay(torch.autograd.Function):
    """Detector buffers as a function of the scene's leaf parameters."""

    @staticmethod
    def forward(ctx, record: ReplayRecord, *leaves: torch.Tensor):
        """Return the buffers of the forward trace."""
        ctx.record = record
        return tuple(value.clone() for value in record.values)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, *weights: torch.Tensor):
        """Repeat the trace; the record itself has no gradient."""
        return (None, *ctx.record.gradients(weights))
