"""Coupling functions g(x) for value coupling in the generalized HGF.

Value coupling lets a parent b shift the mean of a child a through

    P_a = t * (rho_a + sum_b alpha_{b,a} * g_{b,a}(mu_b))          (Weber et al., eq. 36/49)

The parent's update needs the first and second derivatives of g
(eqs. 50-51, a quadratic approximation of the variational energy), so every
coupling function carries g, g' and g''.

Add your own with ``CouplingFunction("name", g, dg, d2g)``. To use it with
batches of models, write g, g' and g'' so they also accept NumPy arrays, for
example with the helpers in ``ghgf.ops`` or with NumPy functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import ops

Scalar = Callable[[float], float]


@dataclass(frozen=True)
class CouplingFunction:
    """A differentiable coupling function with its first two derivatives."""

    name: str
    g: Scalar
    dg: Scalar
    d2g: Scalar

    @property
    def is_linear(self) -> bool:
        return self.name == "linear"

    def __call__(self, x: float) -> float:
        return self.g(x)

    def __repr__(self) -> str:
        return f"CouplingFunction({self.name!r})"


def _step_up(x, threshold: float = 0.0):
    """1 where x > threshold, else 0."""
    if isinstance(x, np.ndarray):
        return (x > threshold).astype(float)
    return 1.0 if x > threshold else 0.0


def _step_down(x, threshold: float = 0.0):
    """1 where x < threshold, else 0."""
    if isinstance(x, np.ndarray):
        return (x < threshold).astype(float)
    return 1.0 if x < threshold else 0.0


def linear() -> CouplingFunction:
    """g(x) = x — the classic HGF value coupling."""
    return CouplingFunction("linear", lambda x: x, lambda x: 1.0, lambda x: 0.0)


def relu() -> CouplingFunction:
    """g(x) = max(0, x); g'' is taken as 0 (paper, eqs. 25-30)."""
    return CouplingFunction("relu", lambda x: ops.maximum(x, 0.0), _step_up, lambda x: 0.0)


def saturation(nu: float = 0.0) -> CouplingFunction:
    """g(x) = min(0, x - nu): passes values below a ceiling nu (paper, eqs. 31-33)."""
    return CouplingFunction(
        f"saturation(nu={nu})",
        lambda x: ops.minimum(x - nu, 0.0),
        lambda x: _step_down(x, nu),
        lambda x: 0.0,
    )


def tanh() -> CouplingFunction:
    """g(x) = tanh(x)."""

    def dg(x):
        th = ops.tanh(x)
        return 1.0 - th * th

    def d2g(x):
        th = ops.tanh(x)
        return -2.0 * th * (1.0 - th * th)

    return CouplingFunction("tanh", ops.tanh, dg, d2g)


def sigmoid() -> CouplingFunction:
    """g(x) = 1 / (1 + exp(-x))."""

    def dg(x):
        s = ops.sigmoid(x)
        return s * (1.0 - s)

    def d2g(x):
        s = ops.sigmoid(x)
        return s * (1.0 - s) * (1.0 - 2.0 * s)

    return CouplingFunction("sigmoid", ops.sigmoid, dg, d2g)


def softplus() -> CouplingFunction:
    """g(x) = log(1 + exp(x)) — a smooth ReLU."""

    def g(x):
        if isinstance(x, np.ndarray):
            return np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))
        return ops.maximum(x, 0.0) + ops.log1p(ops.exp(-abs(x)))

    def d2g(x):
        s = ops.sigmoid(x)
        return s * (1.0 - s)

    return CouplingFunction("softplus", g, ops.sigmoid, d2g)


def square() -> CouplingFunction:
    """g(x) = x**2."""
    return CouplingFunction("square", lambda x: x * x, lambda x: 2.0 * x, lambda x: 2.0)
