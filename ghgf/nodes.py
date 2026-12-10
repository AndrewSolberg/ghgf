"""Node types for the generalized Hierarchical Gaussian Filter (gHGF).

Implements the node-level computations of

    Weber, L. A., Waade, P. T., Legrand, N., Mølgaard, A. M., & Mathys, C. (2026).
    The generalized Hierarchical Gaussian Filter. arXiv:2305.10937 (v3).

Every node runs three steps per trial (paper, Section 3):

1. ``predict(t)``  - top-down. Compute mu_hat and pi_hat from the node's own
   previous posterior and its parents' previous posteriors (or predictions,
   for input/binary nodes).
2. ``update()``    - bottom-up. Combine the prediction errors (PEs) sent up
   by the children into a new posterior mu and pi.
3. ``value_message(edge)`` / ``volatility_message(edge)`` - after updating,
   send the PE to a parent as a ``Message(precision, mean)`` pair. The parent
   computes

       pi = pi_hat + sum(msg.precision)
       mu = mu_hat + sum(msg.mean) / pi

All update terms come from the paper (equation numbers in comments). Each
message is one child's contribution, so a node with any number of value and
volatility children works the same way.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

from .coupling import CouplingFunction, linear

LOG_2PI = math.log(2.0 * math.pi)
_EPS = 1e-12


class NegativePrecisionError(FloatingPointError):
    """A posterior precision became non-positive (or non-finite)."""

    def __init__(self, node: "Node", value: float):
        super().__init__(
            f"Node {node.name!r}: posterior precision became {value!r}. "
            "This usually means the parameters (omega, kappa, coupling) are "
            "outside a reasonable range for these data."
        )
        self.node = node
        self.value = value


@dataclass(frozen=True)
class Message:
    """One child's contribution to a parent's posterior.

    precision : added to the parent's precision
    mean      : added to the parent's mean, divided by the parent's posterior precision
    """

    precision: float
    mean: float


@dataclass
class Edge:
    """A directed coupling: ``parent`` -> ``child``.

    kind      : "value" or "volatility"
    strength  : alpha (value coupling) or kappa (volatility coupling)
    coupling  : g(.) for value coupling (ignored for volatility coupling)
    """

    parent: "Node"
    child: "Node"
    kind: str
    strength: float = 1.0
    coupling: CouplingFunction = None  # type: ignore[assignment]

    def __post_init__(self):
        if self.kind not in ("value", "volatility"):
            raise ValueError(f"Unknown coupling kind {self.kind!r}")
        if self.coupling is None:
            self.coupling = linear()

    def __repr__(self) -> str:
        sym = "alpha" if self.kind == "value" else "kappa"
        g = "" if self.coupling.is_linear or self.kind == "volatility" else f", g={self.coupling.name}"
        return f"{self.parent.name} -[{self.kind}, {sym}={self.strength:g}{g}]-> {self.child.name}"


def _volatility_message(kappa: float, gamma: float, Delta: float) -> Message:
    """Volatility PE -> parent posterior contribution (eqs. 44-45).

    pi  += 1/2 (k*gamma)^2 + (k*gamma)^2 * Delta - 1/2 k^2 * gamma * Delta
    mu  += 1/2 k * gamma * Delta / pi
    """
    kg = kappa * gamma
    return Message(
        precision=0.5 * kg * kg + kg * kg * Delta - 0.5 * kappa * kg * Delta,
        mean=0.5 * kg * Delta,
    )


# --------------------------------------------------------------------------- #
# Base class
# --------------------------------------------------------------------------- #
class Node:
    """Common wiring and bookkeeping for all gHGF nodes."""

    #: attributes recorded every trial by Network.fit
    TRACKED: tuple[str, ...] = ("mu", "pi", "mu_hat", "pi_hat")
    #: whether this node can act as a parent of another node
    CAN_BE_PARENT: bool = True
    is_input: bool = False

    def __init__(self, name: str):
        if not name or not isinstance(name, str):
            raise ValueError("Every node needs a non-empty string name")
        self.name = name
        self.value_parents: list[Edge] = []
        self.volatility_parents: list[Edge] = []
        self.value_children: list[Edge] = []
        self.volatility_children: list[Edge] = []
        self.observed = False  # did this node receive any PE this trial?
        self.t = 1.0
        self.mu = 0.0
        self.pi = 1.0
        self.mu_hat = 0.0
        self.pi_hat = 1.0

    # ---- wiring rules (override in subclasses) -------------------------------
    def check_value_parent(self, parent: "Node") -> None:
        raise TypeError(f"{type(self).__name__} cannot have value parents")

    def check_volatility_parent(self, parent: "Node") -> None:
        raise TypeError(f"{type(self).__name__} cannot have volatility parents")

    def check_value_child(self, child: "Node") -> None:
        """Hook for parents that restrict which children they accept."""

    def check_volatility_child(self, child: "Node") -> None:
        """Hook for parents that restrict which children they accept."""

    # ---- computations --------------------------------------------------------
    def predict(self, t: float) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def update(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def value_message(self, edge: Edge) -> Optional[Message]:
        return None

    def volatility_message(self, edge: Edge) -> Optional[Message]:
        return None

    def volatility_message_dependencies(self) -> list["Node"]:
        """Nodes that must be updated before this node can send its volatility PE."""
        return [self]

    def surprise(self) -> float:
        return 0.0

    def reset(self) -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def record(self) -> dict[str, float]:
        return {k: float(getattr(self, k)) for k in self.TRACKED}

    # ---- convenience ---------------------------------------------------------
    @property
    def parents(self) -> list["Node"]:
        return [e.parent for e in self.value_parents + self.volatility_parents]

    @property
    def children(self) -> list["Node"]:
        return [e.child for e in self.value_children + self.volatility_children]

    def _gather_and_update(self) -> None:
        """Generic Gaussian posterior update from all children's messages."""
        msgs = [e.child.value_message(e) for e in self.value_children]
        msgs += [e.child.volatility_message(e) for e in self.volatility_children]
        msgs = [m for m in msgs if m is not None]
        if not msgs:  # nothing observed below this node: posterior = prediction
            self.mu, self.pi, self.observed = self.mu_hat, self.pi_hat, False
            return
        pi = self.pi_hat + sum(m.precision for m in msgs)
        if not (pi > 0.0 and math.isfinite(pi)):
            raise NegativePrecisionError(self, pi)
        self.pi = pi
        self.mu = self.mu_hat + sum(m.mean for m in msgs) / pi
        self.observed = True

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


# --------------------------------------------------------------------------- #
# Continuous state node
# --------------------------------------------------------------------------- #
class ContinuousStateNode(Node):
    """Gaussian random-walk state x_a (eq. 8).

        x_a^(k) ~ N( lambda_a x_a^(k-1) + t (rho_a + sum_i alpha_i g_i(x_{b_i})),
                     t exp(omega_a + sum_j kappa_j x_{check a_j}) )

    Parameters
    ----------
    mu, pi         : initial posterior mean and precision (mu_0, pi_0)
    omega          : tonic volatility (log-variance of the random walk)
    rho            : tonic drift
    autoconnection : lambda_a in [0, 1]. 1 = random walk; < 1 = mean-reverting
                     towards the value parents' input; 0 = no memory.
    """

    TRACKED = ("mu", "pi", "mu_hat", "pi_hat", "vape", "vope", "gamma")

    def __init__(
        self,
        name: str,
        mu: float = 0.0,
        pi: float = 1.0,
        omega: float = -4.0,
        rho: float = 0.0,
        autoconnection: float = 1.0,
    ):
        super().__init__(name)
        if pi <= 0:
            raise ValueError("Initial precision pi must be > 0")
        self.mu0, self.pi0 = float(mu), float(pi)
        self.omega = float(omega)
        self.rho = float(rho)
        self.autoconnection = float(autoconnection)
        self.reset()

    def reset(self) -> None:
        self.mu, self.pi = self.mu0, self.pi0
        self.mu_prev, self.pi_prev = self.mu0, self.pi0
        self.mu_hat, self.pi_hat = self.mu0, self.pi0
        self.P = 0.0
        self.Omega = 0.0
        self.gamma = 0.0
        self.observed = False

    def check_value_parent(self, parent: Node) -> None:
        if not isinstance(parent, ContinuousStateNode):
            raise TypeError("Value parents of a continuous state node must be ContinuousStateNodes")

    def check_volatility_parent(self, parent: Node) -> None:
        if not isinstance(parent, ContinuousStateNode):
            raise TypeError("Volatility parents must be ContinuousStateNodes")

    # ---- prediction (eqs. 34-37, 43, 49) ------------------------------------
    def predict(self, t: float) -> None:
        self.t = t
        self.mu_prev, self.pi_prev = self.mu, self.pi
        # Parents were predicted earlier this trial, so their mu_prev holds the k-1 posterior.
        drive = self.rho + sum(e.strength * e.coupling.g(e.parent.mu_prev) for e in self.value_parents)
        self.P = t * drive                                                     # eq. 36 / 49
        log_vol = self.omega + sum(e.strength * e.parent.mu_prev for e in self.volatility_parents)
        self.Omega = t * math.exp(log_vol)                                     # eq. 37
        self.mu_hat = self.autoconnection * self.mu_prev + self.P              # eq. 34
        self.pi_hat = 1.0 / (1.0 / self.pi_prev + self.Omega)                  # eq. 35
        self.gamma = self.Omega * self.pi_hat                                  # eq. 43
        self.mu, self.pi, self.observed = self.mu_hat, self.pi_hat, False

    # ---- update ---------------------------------------------------------------
    def update(self) -> None:
        self._gather_and_update()

    # ---- prediction errors ----------------------------------------------------
    @property
    def vape(self) -> float:
        """Value prediction error delta_a = mu_a - mu_hat_a (eq. 41)."""
        return self.mu - self.mu_hat

    @property
    def vope(self) -> float:
        """Volatility prediction error Delta_a (eq. 42)."""
        d = self.mu - self.mu_hat
        return self.pi_hat / self.pi + self.pi_hat * d * d - 1.0

    def value_message(self, edge: Edge) -> Optional[Message]:
        """VAPE -> value parent b (eqs. 38-39; nonlinear form eqs. 50-51, 61-62).

        pi_b += pi_hat_a (a^2 g'(mu_b)^2 - a g''(mu_b) delta_a)
        mu_b += a g'(mu_b) pi_hat_a delta_a / pi_b

        a = t * alpha, the derivative of the predicted mean (eq. 36) with
        respect to the parent. For t = 1 this is the paper's alpha.
        g' and g'' are taken at the parent's previous posterior mean (eq. 57).
        """
        if not self.observed:
            return None
        delta = self.mu - self.mu_hat
        a = self.t * edge.strength
        x = edge.parent.mu_prev
        g1, g2 = edge.coupling.dg(x), edge.coupling.d2g(x)
        return Message(
            precision=self.pi_hat * (a * a * g1 * g1 - a * g2 * delta),
            mean=a * g1 * self.pi_hat * delta,
        )

    def volatility_message(self, edge: Edge) -> Optional[Message]:
        """VOPE -> volatility parent (eqs. 42-45)."""
        if not self.observed:
            return None
        return _volatility_message(edge.strength, self.gamma, self.vope)


# --------------------------------------------------------------------------- #
# Continuous input node
# --------------------------------------------------------------------------- #
class ContinuousInputNode(Node):
    """Gaussian observation u ~ N(sum_i alpha_i g_i(x_{p_i}), exp(eps + sum_j kappa_j x_{q_j})).

    eps : log-variance of the observation noise (pi_hat_u = 1/exp(eps), eq. 65).
          A volatility parent q of this node is a "noise parent" (eq. 66).
    """

    TRACKED = ("value", "mu_hat", "pi_hat", "vape", "surprise_value")
    CAN_BE_PARENT = False
    is_input = True

    def __init__(self, name: str, eps: float = 0.0):
        super().__init__(name)
        self.eps = float(eps)
        self.reset()

    def reset(self) -> None:
        self.value = float("nan")
        self.mu, self.pi = 0.0, math.exp(-self.eps)
        self.mu_hat, self.pi_hat = 0.0, math.exp(-self.eps)
        self.observed = False
        self.surprise_value = 0.0

    def check_value_parent(self, parent: Node) -> None:
        if not isinstance(parent, ContinuousStateNode):
            raise TypeError("Value parents of a continuous input must be ContinuousStateNodes")

    def check_volatility_parent(self, parent: Node) -> None:
        if not isinstance(parent, ContinuousStateNode):
            raise TypeError("Noise parents of a continuous input must be ContinuousStateNodes")

    def predict(self, t: float) -> None:
        self.t = t
        # eq. 64: the input's prediction is the value parent's *current* prediction
        self.mu_hat = sum(e.strength * e.coupling.g(e.parent.mu_hat) for e in self.value_parents)
        log_var = self.eps + sum(e.strength * e.parent.mu_prev for e in self.volatility_parents)
        self.pi_hat = math.exp(-log_var)                                      # eqs. 65-66
        self.value, self.observed = float("nan"), False
        self.mu, self.pi = self.mu_hat, self.pi_hat
        self.surprise_value = 0.0

    def observe(self, value) -> None:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            self.value, self.observed = float("nan"), False
            return
        self.value, self.observed = float(value), True

    def update(self) -> None:
        if self.observed:
            self.mu, self.pi = self.value, math.inf                            # eq. 67
            d = self.value - self.mu_hat
            self.surprise_value = 0.5 * (LOG_2PI - math.log(self.pi_hat) + self.pi_hat * d * d)  # eq. 71

    @property
    def vape(self) -> float:
        return self.value - self.mu_hat if self.observed else float("nan")    # eq. 68

    def surprise(self) -> float:
        return self.surprise_value if self.observed else 0.0

    def value_message(self, edge: Edge) -> Optional[Message]:
        """eqs. 69-70, generalized to alpha and g: pi_p += pi_hat_u, mu_p += pi_hat_u delta_u / pi_p."""
        if not self.observed:
            return None
        delta = self.value - self.mu_hat
        a = edge.strength
        x = edge.parent.mu_hat
        g1, g2 = edge.coupling.dg(x), edge.coupling.d2g(x)
        return Message(
            precision=self.pi_hat * (a * a * g1 * g1 - a * g2 * delta),
            mean=a * g1 * self.pi_hat * delta,
        )

    def volatility_message_dependencies(self) -> list[Node]:
        # The noise PE (eq. 72) needs the value parents' posteriors.
        return [self] + [e.parent for e in self.value_parents]

    def volatility_message(self, edge: Edge) -> Optional[Message]:
        """Noise PE -> noise parent q (eqs. 72-78), with gamma_u = 1.

        eps_u = pi_hat_u / pi_p + pi_hat_u (u - mu_p)^2 - 1
        Several value parents add their posterior variances, pushed through g.
        """
        if not self.observed:
            return None
        m, var = 0.0, 0.0
        for e in self.value_parents:
            p = e.parent
            m += e.strength * e.coupling.g(p.mu)
            var += (e.strength * e.coupling.dg(p.mu)) ** 2 / p.pi
        nope = self.pi_hat * (var + (self.value - m) ** 2) - 1.0
        return _volatility_message(edge.strength, 1.0, nope)


# --------------------------------------------------------------------------- #
# Binary state node + binary input node
# --------------------------------------------------------------------------- #
def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


class BinaryStateNode(Node):
    """Bernoulli state x_b ~ Bern(s(sum_i alpha_i g_i(x_{p_i}))) (eq. 15).

    The value-coupling strength alpha plays the role of kappa_bin in eqs. 80-86.
    Its single child is a BinaryInputNode, which observes x_b without noise.
    """

    TRACKED = ("mu", "mu_hat", "pi_hat", "vape")

    def __init__(self, name: str):
        super().__init__(name)
        self.reset()

    def reset(self) -> None:
        self.mu, self.pi = 0.5, 4.0
        self.mu_hat, self.pi_hat = 0.5, 4.0
        self.observed = False

    def check_value_parent(self, parent: Node) -> None:
        if not isinstance(parent, ContinuousStateNode):
            raise TypeError("Value parents of a binary state node must be ContinuousStateNodes")

    def check_value_child(self, child: Node) -> None:
        if not isinstance(child, BinaryInputNode):
            raise TypeError("A binary state node's value child must be a BinaryInputNode")
        if self.value_children:
            raise TypeError(f"Binary state node {self.name!r} already has an input child")

    def check_volatility_child(self, child: Node) -> None:
        raise TypeError("Binary state nodes cannot be volatility parents")

    def predict(self, t: float) -> None:
        self.t = t
        z = sum(e.strength * e.coupling.g(e.parent.mu_hat) for e in self.value_parents)
        self.mu_hat = _sigmoid(z)                                              # eq. 80
        w = self.mu_hat * (1.0 - self.mu_hat)
        self.pi_hat = 1.0 / w if w > 0 else math.inf                          # eq. 81
        self.mu, self.pi, self.observed = self.mu_hat, self.pi_hat, False

    def update(self) -> None:
        for e in self.value_children:
            child = e.child
            if child.observed:
                self.mu, self.pi = child.value, math.inf                       # eqs. 82-83
                self.observed = True
                return
        self.mu, self.pi, self.observed = self.mu_hat, self.pi_hat, False

    @property
    def vape(self) -> float:
        return self.mu - self.mu_hat                                           # eq. 84

    def value_message(self, edge: Edge) -> Optional[Message]:
        """eqs. 85-86, generalized to nonlinear g (2nd-order expansion of the Bernoulli log-likelihood):

        pi_p += a^2 g'^2 mu_hat (1 - mu_hat) - a g'' delta
        mu_p += a g' delta / pi_p
        """
        if not self.observed:
            return None
        delta = self.mu - self.mu_hat
        w = self.mu_hat * (1.0 - self.mu_hat)
        a = edge.strength
        x = edge.parent.mu_hat
        g1, g2 = edge.coupling.dg(x), edge.coupling.d2g(x)
        return Message(precision=a * a * g1 * g1 * w - a * g2 * delta, mean=a * g1 * delta)


class BinaryInputNode(Node):
    """Observed binary outcome u in {0, 1}, the noiseless child of a BinaryStateNode."""

    TRACKED = ("value", "mu_hat", "surprise_value")
    CAN_BE_PARENT = False
    is_input = True

    def __init__(self, name: str):
        super().__init__(name)
        self.reset()

    def reset(self) -> None:
        self.value = float("nan")
        self.mu_hat = 0.5
        self.mu, self.pi, self.pi_hat = 0.5, math.inf, math.inf
        self.observed = False
        self.surprise_value = 0.0

    def check_value_parent(self, parent: Node) -> None:
        if not isinstance(parent, BinaryStateNode):
            raise TypeError("A binary input's value parent must be a BinaryStateNode")
        if self.value_parents:
            raise TypeError(f"Binary input {self.name!r} already has a parent")

    def predict(self, t: float) -> None:
        self.t = t
        self.mu_hat = self.value_parents[0].parent.mu_hat if self.value_parents else 0.5
        self.value, self.observed, self.surprise_value = float("nan"), False, 0.0

    def observe(self, value) -> None:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            self.value, self.observed = float("nan"), False
            return
        if value not in (0, 1):
            raise ValueError(f"Binary input {self.name!r} received {value!r}; expected 0 or 1")
        self.value, self.observed = float(value), True

    def update(self) -> None:
        if self.observed:
            self.mu = self.value
            p = min(max(self.mu_hat, _EPS), 1.0 - _EPS)
            # eq. 79: Bernoulli surprise
            self.surprise_value = -math.log(p) if self.value == 1.0 else -math.log(1.0 - p)

    def surprise(self) -> float:
        return self.surprise_value if self.observed else 0.0
