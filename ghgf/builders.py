"""Ready-made templates for the two classic HGF architectures.

Both return an ordinary ``Network``, so you can keep adding nodes and
couplings to them, e.g. a noise parent on the input or a second child that
shares a volatility parent.

Per-level parameters take one value for all levels, or a list with one entry
per level. An entry may itself be an array, to run a batch of models:
``omega=[np.linspace(-6, -1, 50), -6.0]`` gives 50 models that differ in the
first level's omega. A parameter that belongs to a single level (such as kappa
in a 3-level binary HGF) can take the array directly: ``kappa=np.linspace(0.5, 2, 50)``.
"""

from __future__ import annotations

from typing import Sequence, Union

import numpy as np

from . import ops
from .nodes import BinaryInputNode, BinaryStateNode, ContinuousInputNode, ContinuousStateNode
from .network import Network

Param = Union[float, Sequence[float]]


def _per_level(value: Param, n: int, label: str) -> list:
    if isinstance(value, (int, float)) or (isinstance(value, np.ndarray) and value.ndim == 0):
        return [ops.as_param(value, label)] * n
    vals = list(value)
    if n == 1 and len(vals) != 1:  # one level: the whole array is that level's batch
        return [ops.as_param(value, label)]
    if len(vals) != n:
        example = ", ".join(["np.linspace(-6, -2, 50)"] + ["-6.0"] * (n - 1))
        raise ValueError(
            f"{label}: expected one value per level ({n}), got {len(vals)}. To run a batch of "
            f"models, pass a list with one entry per level; an entry can be an array, e.g. "
            f"{label}=[{example}]"
        )
    return [ops.as_param(v, label) for v in vals]


def continuous_hgf(
    n_levels: int = 2,
    mu: Param = 0.0,
    pi: Param = 1.0,
    omega: Param = -4.0,
    rho: Param = 0.0,
    kappa: Param = 1.0,
    eps_u: float = 0.0,
    input_name: str = "u",
    **network_kwargs,
) -> Network:
    """Continuous HGF: u <-value- x1 <-volatility- x2 <-volatility- ... x_n.

    mu, pi, omega, rho : one value for every level, or one per level (length n_levels)
    kappa              : volatility coupling strengths (length n_levels - 1)
    eps_u              : log-variance of the observation noise
    Any value may be an array, with one entry per model of a batch.
    """
    if n_levels < 1:
        raise ValueError("n_levels must be >= 1")
    mus, pis = _per_level(mu, n_levels, "mu"), _per_level(pi, n_levels, "pi")
    omegas, rhos = _per_level(omega, n_levels, "omega"), _per_level(rho, n_levels, "rho")
    kappas = _per_level(kappa, n_levels - 1, "kappa") if n_levels > 1 else []

    net = Network(**network_kwargs)
    u = net.add(ContinuousInputNode(input_name, eps=eps_u))
    xs = [
        net.add(ContinuousStateNode(f"x{i + 1}", mu=mus[i], pi=pis[i], omega=omegas[i], rho=rhos[i]))
        for i in range(n_levels)
    ]
    net.value_coupling(xs[0], u)
    for i in range(1, n_levels):
        net.volatility_coupling(xs[i], xs[i - 1], strength=kappas[i - 1])
    return net


def binary_hgf(
    n_levels: int = 3,
    mu: Param = 0.0,
    pi: Param = 1.0,
    omega: Param = -4.0,
    rho: Param = 0.0,
    kappa: Param = 1.0,
    alpha: float = 1.0,
    input_name: str = "u",
    **network_kwargs,
) -> Network:
    """Binary HGF: u <- x1 (Bernoulli) <-value- x2 <-volatility- x3 <- ... x_n.

    mu, pi, omega, rho : for the continuous levels x2..x_n (length n_levels - 1)
    kappa              : volatility couplings x3->x2, x4->x3, ... (length n_levels - 2)
    alpha              : value coupling x2 -> x1 (kappa_bin, eqs. 80-86)
    Any value may be an array, with one entry per model of a batch.
    """
    if n_levels < 2:
        raise ValueError("A binary HGF needs at least 2 levels")
    n_cont = n_levels - 1
    mus, pis = _per_level(mu, n_cont, "mu"), _per_level(pi, n_cont, "pi")
    omegas, rhos = _per_level(omega, n_cont, "omega"), _per_level(rho, n_cont, "rho")
    kappas = _per_level(kappa, n_cont - 1, "kappa") if n_cont > 1 else []

    net = Network(**network_kwargs)
    u = net.add(BinaryInputNode(input_name))
    x1 = net.add(BinaryStateNode("x1"))
    net.value_coupling(x1, u)
    xs = [
        net.add(ContinuousStateNode(f"x{i + 2}", mu=mus[i], pi=pis[i], omega=omegas[i], rho=rhos[i]))
        for i in range(n_cont)
    ]
    net.value_coupling(xs[0], x1, strength=alpha)
    for i in range(1, n_cont):
        net.volatility_coupling(xs[i], xs[i - 1], strength=kappas[i - 1])
    return net
