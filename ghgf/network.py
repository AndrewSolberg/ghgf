"""Network container: wires gHGF nodes together and runs belief updating.

Scheduling (paper, Section 3, "update order"):

* Prediction runs **top-down**. A node predicts after all of its parents,
  because input and binary nodes use their parents' *current* predictions
  (eqs. 64, 80).
* Update runs **bottom-up**. A node updates once every child can send its
  prediction error. A state node can send after its own update. A continuous
  input's *noise* PE (eq. 72) also needs the posterior of its value parent.
  ``Node.volatility_message_dependencies`` declares these dependencies, and
  the order is found by topological sort.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Mapping, Optional, Sequence, Union

import numpy as np

from .coupling import CouplingFunction, linear
from .nodes import Edge, NegativePrecisionError, Node

NodeRef = Union[str, Node]


class Trajectories(dict):
    """``{node_name: {field: np.ndarray}}`` plus a per-trial ``surprise`` array."""

    surprise: np.ndarray

    def total_surprise(self) -> float:
        s = float(np.sum(self.surprise))
        return s if math.isfinite(s) else math.inf

    def __repr__(self) -> str:
        n = len(self.surprise) if hasattr(self, "surprise") else 0
        return f"Trajectories({n} trials, nodes={list(self.keys())})"


class Network:
    """A modular gHGF network.

    Example
    -------
    >>> from ghgf import Network, ContinuousInputNode, ContinuousStateNode
    >>> net = Network()
    >>> u  = net.add(ContinuousInputNode("u", eps=-2.0))
    >>> x1 = net.add(ContinuousStateNode("x1", omega=-3.0))
    >>> x2 = net.add(ContinuousStateNode("x2", omega=-4.0))
    >>> net.value_coupling(x1, u)
    >>> net.volatility_coupling(x2, x1, strength=1.0)
    >>> traj = net.fit({"u": data})

    on_negative_precision : "raise" (default) or "nan". With "nan", a node whose
        precision turns non-positive, or whose volatility overflows, gets a NaN
        belief and the total surprise becomes inf. This is useful inside an
        optimizer when fitting parameters.
    """

    def __init__(self, on_negative_precision: str = "raise"):
        if on_negative_precision not in ("raise", "nan"):
            raise ValueError("on_negative_precision must be 'raise' or 'nan'")
        self.on_negative_precision = on_negative_precision
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self._pred_order: Optional[list[Node]] = None
        self._upd_order: Optional[list[Node]] = None
        self.trajectories: Optional[Trajectories] = None

    # ------------------------------------------------------------------ build
    def add(self, node: Node) -> Node:
        if node.name in self.nodes:
            raise ValueError(f"A node named {node.name!r} already exists")
        self.nodes[node.name] = node
        self._invalidate()
        return node

    def add_nodes(self, *nodes: Node) -> list[Node]:
        return [self.add(n) for n in nodes]

    def __getitem__(self, name: str) -> Node:
        return self.nodes[name]

    def __contains__(self, name: str) -> bool:
        return name in self.nodes

    def _resolve(self, ref: NodeRef) -> Node:
        if isinstance(ref, Node):
            if self.nodes.get(ref.name) is not ref:
                raise ValueError(f"{ref!r} is not part of this network; call net.add() first")
            return ref
        return self.nodes[ref]

    def _connect(self, parent: NodeRef, child: NodeRef, kind: str, strength: float,
                 coupling: Optional[CouplingFunction]) -> Edge:
        p, c = self._resolve(parent), self._resolve(child)
        if p is c:
            raise ValueError("A node cannot be its own parent (use autoconnection instead)")
        if not p.CAN_BE_PARENT:
            raise TypeError(f"{p!r} cannot be a parent")
        if any(e.parent is p and e.child is c and e.kind == kind for e in self.edges):
            raise ValueError(f"{p.name} is already a {kind} parent of {c.name}")
        if kind == "value":
            c.check_value_parent(p)
            p.check_value_child(c)
        else:
            c.check_volatility_parent(p)
            p.check_volatility_child(c)
        edge = Edge(p, c, kind, float(strength), coupling or linear())
        if kind == "value":
            p.value_children.append(edge)
            c.value_parents.append(edge)
        else:
            p.volatility_children.append(edge)
            c.volatility_parents.append(edge)
        self.edges.append(edge)
        self._invalidate()
        try:  # surface cycles at build time, not at fit time
            self.prediction_order, self.update_order
        except ValueError:
            self._disconnect(edge)
            raise
        return edge

    def _disconnect(self, edge: Edge) -> None:
        if edge.kind == "value":
            edge.parent.value_children.remove(edge)
            edge.child.value_parents.remove(edge)
        else:
            edge.parent.volatility_children.remove(edge)
            edge.child.volatility_parents.remove(edge)
        self.edges.remove(edge)
        self._invalidate()

    def value_coupling(self, parent: NodeRef, child: NodeRef, strength: float = 1.0,
                       coupling: Optional[CouplingFunction] = None) -> Edge:
        """``parent`` predicts the *value* (or drift) of ``child`` through ``strength * g(parent)``."""
        return self._connect(parent, child, "value", strength, coupling)

    def volatility_coupling(self, parent: NodeRef, child: NodeRef, strength: float = 1.0) -> Edge:
        """``parent`` predicts the log-*volatility* of ``child`` (for an input node, its noise)."""
        return self._connect(parent, child, "volatility", strength, None)

    def _invalidate(self) -> None:
        self._pred_order = self._upd_order = None

    # ------------------------------------------------------------- scheduling
    @staticmethod
    def _toposort(nodes: Sequence[Node], deps: Mapping[Node, set]) -> list[Node]:
        """Kahn's algorithm with insertion order kept stable. deps[n] = nodes that must come before n."""
        remaining = {n: set(deps.get(n, ())) - {n} for n in nodes}
        order: list[Node] = []
        while remaining:
            ready = [n for n in nodes if n in remaining and not remaining[n]]
            if not ready:
                stuck = ", ".join(n.name for n in remaining)
                raise ValueError(f"Coupling graph has a cycle involving: {stuck}")
            for n in ready:
                order.append(n)
                del remaining[n]
            for d in remaining.values():
                d.difference_update(ready)
        return order

    @property
    def prediction_order(self) -> list[Node]:
        if self._pred_order is None:
            deps = {n: set(n.parents) for n in self.nodes.values()}
            self._pred_order = self._toposort(list(self.nodes.values()), deps)
        return self._pred_order

    @property
    def update_order(self) -> list[Node]:
        if self._upd_order is None:
            deps: dict[Node, set] = defaultdict(set)
            for n in self.nodes.values():
                for e in n.value_children:
                    deps[n].add(e.child)
                for e in n.volatility_children:
                    deps[n].update(e.child.volatility_message_dependencies())
            self._upd_order = self._toposort(list(self.nodes.values()), deps)
        return self._upd_order

    @property
    def input_nodes(self) -> list[Node]:
        return [n for n in self.nodes.values() if n.is_input]

    # -------------------------------------------------------------- inference
    def reset(self) -> None:
        for n in self.nodes.values():
            n.reset()

    def step(self, observations: Mapping[str, object], t: float = 1.0) -> float:
        """Process one trial. Returns the trial's total surprise.

        observations : {input_name: value}. Inputs left out (or given as None/NaN)
            count as missing: their branch keeps its predictions as posteriors.
        t            : time elapsed since the previous trial (> 0).
        """
        if not t > 0:
            raise ValueError("Time step t must be > 0")
        unknown = set(observations) - {n.name for n in self.input_nodes}
        if unknown:
            raise KeyError(f"Not input nodes: {sorted(unknown)}")

        nan = float("nan")
        for node in self.prediction_order:
            try:
                node.predict(t)
            except OverflowError:  # exp() of an extreme log-volatility
                if self.on_negative_precision == "raise":
                    raise
                node.mu_hat = node.pi_hat = node.mu = node.pi = nan
        for node in self.input_nodes:
            node.observe(observations.get(node.name))
        for node in self.update_order:
            try:
                node.update()
            except (NegativePrecisionError, OverflowError):
                if self.on_negative_precision == "raise":
                    raise
                node.mu = node.pi = nan
                node.observed = True
        return float(sum(n.surprise() for n in self.input_nodes))

    def fit(self, inputs: Union[Mapping[str, Iterable], Iterable], time_steps: Optional[Iterable] = None,
            reset: bool = True) -> Trajectories:
        """Run the filter over a whole sequence and record every node's trajectory.

        inputs     : {input_name: array of length T}, or a bare array if the
                     network has exactly one input node. NaN = missing.
        time_steps : array of length T of elapsed times (default: all 1).
        """
        ins = self.input_nodes
        if not ins:
            raise ValueError("The network has no input nodes")
        if not isinstance(inputs, Mapping):
            if len(ins) != 1:
                raise ValueError("Pass a dict {input_name: data} when there are several inputs")
            inputs = {ins[0].name: inputs}
        data = {k: np.asarray(v, dtype=float) for k, v in inputs.items()}
        lengths = {len(v) for v in data.values()}
        if len(lengths) != 1:
            raise ValueError(f"All input series must have equal length, got {lengths}")
        T = lengths.pop()
        ts = np.ones(T) if time_steps is None else np.asarray(time_steps, dtype=float)
        if len(ts) != T:
            raise ValueError("time_steps must have the same length as the inputs")

        if reset:
            self.reset()
        rec = {n.name: defaultdict(list) for n in self.nodes.values()}
        surprise = np.empty(T)
        for k in range(T):
            surprise[k] = self.step({name: float(series[k]) for name, series in data.items()}, t=float(ts[k]))
            for n in self.nodes.values():
                for field, val in n.record().items():
                    rec[n.name][field].append(val)

        traj = Trajectories({name: {f: np.asarray(v) for f, v in fields.items()} for name, fields in rec.items()})
        traj.surprise = surprise
        self.trajectories = traj
        return traj

    def surprise(self) -> float:
        """Total surprise (negative log-likelihood) of the last ``fit``."""
        if self.trajectories is None:
            raise RuntimeError("Call fit() first")
        return self.trajectories.total_surprise()

    # ---------------------------------------------------------------- display
    def summary(self) -> str:
        lines = [f"gHGF network: {len(self.nodes)} nodes, {len(self.edges)} couplings"]
        for n in self.nodes.values():
            params = {k: getattr(n, k) for k in ("omega", "rho", "autoconnection", "eps", "mu0", "pi0") if hasattr(n, k)}
            ps = ", ".join(f"{k}={v:g}" for k, v in params.items())
            lines.append(f"  {n!r:<38} {ps}")
        lines.append("couplings:")
        lines += [f"  {e!r}" for e in self.edges]
        lines.append("prediction order: " + " -> ".join(n.name for n in self.prediction_order))
        lines.append("update order:     " + " -> ".join(n.name for n in self.update_order))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"Network(nodes={list(self.nodes)}, edges={len(self.edges)})"
