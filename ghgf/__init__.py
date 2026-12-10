"""ghgf — a modular generalized Hierarchical Gaussian Filter.

Follows Weber, Waade, Legrand, Mølgaard & Mathys (2026), "The generalized
Hierarchical Gaussian Filter" (arXiv:2305.10937).

Building blocks
---------------
Nodes      : ContinuousStateNode, ContinuousInputNode, BinaryStateNode, BinaryInputNode
Couplings  : Network.value_coupling(parent, child, strength=alpha, coupling=g)
             Network.volatility_coupling(parent, child, strength=kappa)
g(.)       : ghgf.coupling.linear / relu / tanh / sigmoid / softplus / saturation / square
Templates  : continuous_hgf(...), binary_hgf(...)
"""

__version__ = "0.1.0"

from . import coupling
from .builders import binary_hgf, continuous_hgf
from .coupling import CouplingFunction
from .network import Network, Trajectories
from .nodes import (
    BinaryInputNode,
    BinaryStateNode,
    ContinuousInputNode,
    ContinuousStateNode,
    Edge,
    Message,
    NegativePrecisionError,
    Node,
)

__all__ = [
    "Network", "Trajectories",
    "Node", "ContinuousStateNode", "ContinuousInputNode", "BinaryStateNode", "BinaryInputNode",
    "Edge", "Message", "NegativePrecisionError",
    "CouplingFunction", "coupling",
    "continuous_hgf", "binary_hgf",
]
