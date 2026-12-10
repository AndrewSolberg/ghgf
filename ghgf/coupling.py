"""Coupling functions g(x) for value coupling in the generalized HGF.

Value coupling lets a parent b shift the mean of a child a through

    P_a = t * (rho_a + sum_b alpha_{b,a} * g_{b,a}(mu_b))          (Weber et al., eq. 36/49)

The parent's update needs the first and second derivatives of g
(eqs. 50-51, a quadratic approximation of the variational energy), so every
coupling function carries g, g' and g''.

Add your own with ``CouplingFunction("name", g, dg, d2g)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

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


def _sigmoid(x: float) -> float:
    # numerically stable logistic
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def linear() -> CouplingFunction:
    """g(x) = x — the classic HGF value coupling."""
    return CouplingFunction("linear", lambda x: x, lambda x: 1.0, lambda x: 0.0)


def relu() -> CouplingFunction:
    """g(x) = max(0, x); g'' is taken as 0 (paper, eqs. 25-30)."""
    return CouplingFunction(
        "relu", lambda x: max(0.0, x), lambda x: 1.0 if x > 0 else 0.0, lambda x: 0.0
    )


def saturation(nu: float = 0.0) -> CouplingFunction:
    """g(x) = min(0, x - nu): passes values below a ceiling nu (paper, eqs. 31-33)."""
    return CouplingFunction(
        f"saturation(nu={nu})",
        lambda x: min(0.0, x - nu),
        lambda x: 1.0 if x < nu else 0.0,
        lambda x: 0.0,
    )


def tanh() -> CouplingFunction:
    """g(x) = tanh(x)."""

    def dg(x: float) -> float:
        return 1.0 - math.tanh(x) ** 2

    def d2g(x: float) -> float:
        th = math.tanh(x)
        return -2.0 * th * (1.0 - th**2)

    return CouplingFunction("tanh", math.tanh, dg, d2g)


def sigmoid() -> CouplingFunction:
    """g(x) = 1 / (1 + exp(-x))."""

    def dg(x: float) -> float:
        s = _sigmoid(x)
        return s * (1.0 - s)

    def d2g(x: float) -> float:
        s = _sigmoid(x)
        return s * (1.0 - s) * (1.0 - 2.0 * s)

    return CouplingFunction("sigmoid", _sigmoid, dg, d2g)


def softplus() -> CouplingFunction:
    """g(x) = log(1 + exp(x)) — a smooth ReLU."""

    def g(x: float) -> float:
        return max(x, 0.0) + math.log1p(math.exp(-abs(x)))

    def d2g(x: float) -> float:
        s = _sigmoid(x)
        return s * (1.0 - s)

    return CouplingFunction("softplus", g, _sigmoid, d2g)


def square() -> CouplingFunction:
    """g(x) = x**2."""
    return CouplingFunction("square", lambda x: x * x, lambda x: 2.0 * x, lambda x: 2.0)
