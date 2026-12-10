"""Checks for the ghgf package.

Run from generalized_HGF/:   python test_ghgf.py      (or: pytest)

The classic-HGF references below are written separately from the package,
using the TAPAS formulation (Mathys et al. 2011/2014). That formulation has
the "r" term and the old VOPE. Weber et al. (2026) say the gHGF reduces to
it, so the trajectories must match to machine precision.
"""

from __future__ import annotations

import math

import numpy as np

from ghgf import (
    BinaryInputNode, BinaryStateNode, ContinuousInputNode, ContinuousStateNode,
    NegativePrecisionError, Network, binary_hgf, continuous_hgf, coupling,
)

RNG = np.random.default_rng(0)


# ----------------------------------------------------------------------------- references
def tapas_binary_3level(u, mu2, pi2, mu3, pi3, om2, om3, ka):
    s = lambda z: 1 / (1 + math.exp(-z))
    out = {"mu2": [], "pi2": [], "mu3": [], "pi3": [], "mu1hat": []}
    for uk in u:
        mu1hat = s(mu2)
        pi1hat = 1 / (mu1hat * (1 - mu1hat))
        delta1 = uk - mu1hat
        v2 = math.exp(ka * mu3 + om2)
        pi2hat = 1 / (1 / pi2 + v2)
        pi2_new = pi2hat + 1 / pi1hat
        mu2_new = mu2 + delta1 / pi2_new
        da2 = (1 / pi2_new + (mu2_new - mu2) ** 2) * pi2hat - 1
        pi3hat = 1 / (1 / pi3 + math.exp(om3))
        w2 = v2 * pi2hat
        r2 = (v2 - 1 / pi2) * pi2hat
        pi3_new = pi3hat + 0.5 * ka**2 * w2 * (w2 + r2 * da2)
        mu3_new = mu3 + 0.5 * ka * w2 / pi3_new * da2
        mu2, pi2, mu3, pi3 = mu2_new, pi2_new, mu3_new, pi3_new
        for k, v in zip(out, (mu2, pi2, mu3, pi3, mu1hat)):
            out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


def tapas_continuous_2level(u, mu1, pi1, mu2, pi2, om1, om2, ka, eps):
    piu = math.exp(-eps)
    out = {"mu1": [], "pi1": [], "mu2": [], "pi2": []}
    for uk in u:
        v1 = math.exp(ka * mu2 + om1)
        pi1hat = 1 / (1 / pi1 + v1)
        pi1_new = pi1hat + piu
        mu1_new = mu1 + piu / pi1_new * (uk - mu1)
        da1 = (1 / pi1_new + (mu1_new - mu1) ** 2) * pi1hat - 1
        pi2hat = 1 / (1 / pi2 + math.exp(om2))
        w1 = v1 * pi1hat
        r1 = (v1 - 1 / pi1) * pi1hat
        pi2_new = pi2hat + 0.5 * ka**2 * w1 * (w1 + r1 * da1)
        mu2_new = mu2 + 0.5 * ka * w1 / pi2_new * da1
        mu1, pi1, mu2, pi2 = mu1_new, pi1_new, mu2_new, pi2_new
        for k, v in zip(out, (mu1, pi1, mu2, pi2)):
            out[k].append(v)
    return {k: np.array(v) for k, v in out.items()}


# ----------------------------------------------------------------------------- tests
def test_binary_matches_classic_hgf():
    u = (RNG.random(300) < np.repeat([0.8, 0.2, 0.8, 0.5, 0.9, 0.1], 50)).astype(float)
    net = binary_hgf(3, mu=[0.0, 1.0], pi=[1.0, 1.0], omega=[-3.0, -6.0], kappa=1.2)
    tr = net.fit(u)
    ref = tapas_binary_3level(u, 0.0, 1.0, 1.0, 1.0, -3.0, -6.0, 1.2)
    np.testing.assert_allclose(tr["x2"]["mu"], ref["mu2"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(tr["x2"]["pi"], ref["pi2"], rtol=1e-10)
    np.testing.assert_allclose(tr["x3"]["mu"], ref["mu3"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(tr["x3"]["pi"], ref["pi3"], rtol=1e-10)
    np.testing.assert_allclose(tr["x1"]["mu_hat"], ref["mu1hat"], rtol=1e-10)
    expected = -np.sum(np.where(u == 1, np.log(ref["mu1hat"]), np.log(1 - ref["mu1hat"])))
    assert math.isclose(net.surprise(), expected, rel_tol=1e-10)


def test_continuous_matches_classic_hgf():
    x = np.cumsum(RNG.normal(0, np.repeat([0.1, 1.0, 0.1], 100)))
    u = x + RNG.normal(0, 0.3, x.size)
    net = continuous_hgf(2, mu=[u[0], 0.0], pi=[1.0, 1.0], omega=[-2.0, -5.0], kappa=1.0, eps_u=math.log(0.09))
    tr = net.fit(u)
    ref = tapas_continuous_2level(u, u[0], 1.0, 0.0, 1.0, -2.0, -5.0, 1.0, math.log(0.09))
    for lvl in (1, 2):
        np.testing.assert_allclose(tr[f"x{lvl}"]["mu"], ref[f"mu{lvl}"], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(tr[f"x{lvl}"]["pi"], ref[f"pi{lvl}"], rtol=1e-10)


def test_single_level_is_kalman_filter():
    u = RNG.normal(size=100).cumsum()
    q, r = math.exp(-1.0), math.exp(0.5)  # process / observation variance
    net = continuous_hgf(1, mu=0.0, pi=1.0, omega=-1.0, eps_u=0.5)
    tr = net.fit(u)
    m, p = 0.0, 1.0
    for k, uk in enumerate(u):
        P = p + q
        K = P / (P + r)
        m, p = m + K * (uk - m), (1 - K) * P
        assert math.isclose(tr["x1"]["mu"][k], m, rel_tol=1e-12, abs_tol=1e-12)
        assert math.isclose(1 / tr["x1"]["pi"][k], p, rel_tol=1e-12)


def test_time_steps_scale_volatility_and_drift():
    net = Network()
    net.add(ContinuousInputNode("u"))
    x = net.add(ContinuousStateNode("x", omega=-1.0, rho=0.5))
    net.value_coupling(x, "u")
    net.step({}, t=3.0)  # missing input -> only prediction
    assert math.isclose(x.mu_hat, 1.5)
    assert math.isclose(1 / x.pi_hat, 1.0 + 3.0 * math.exp(-1.0))


def test_missing_input_keeps_prediction():
    net = continuous_hgf(2)
    u = np.array([0.5, np.nan, np.nan, 0.2])
    tr = net.fit(u)
    for k in (1, 2):
        assert tr["x1"]["mu"][k] == tr["x1"]["mu_hat"][k]
        assert tr["x2"]["mu"][k] == tr["x2"]["mu_hat"][k]
        assert tr.surprise[k] == 0.0
    assert tr["x2"]["pi"][2] < tr["x2"]["pi"][1]  # uncertainty grows without data


def test_coupling_derivatives():
    for g in (coupling.linear(), coupling.tanh(), coupling.sigmoid(), coupling.softplus(), coupling.square()):
        for x in (-1.7, -0.2, 0.4, 2.1):
            h = 1e-5
            assert math.isclose(g.dg(x), (g.g(x + h) - g.g(x - h)) / (2 * h), rel_tol=1e-6, abs_tol=1e-8), g
            assert math.isclose(g.d2g(x), (g.dg(x + h) - g.dg(x - h)) / (2 * h), rel_tol=1e-5, abs_tol=1e-7), g


def test_nonlinear_update_is_newton_step():
    """With one continuous child, the parent update should equal one Newton step of the
    log joint around mu_b^(k-1) (paper, Appendix 6.1). Checked by finite differences."""
    for g in (coupling.tanh(), coupling.softplus(), coupling.square()):
        net = Network()
        net.add(ContinuousInputNode("u", eps=-2.0))
        a = net.add(ContinuousStateNode("a", mu=0.3, pi=2.0, omega=-1.0))
        b = net.add(ContinuousStateNode("b", mu=0.4, pi=3.0, omega=-2.0))
        net.value_coupling(a, "u")
        net.value_coupling(b, a, strength=0.7, coupling=g)
        net.step({"u": 1.3})
        mu_b_prev, mu_a_prev = b.mu_prev, a.mu_prev
        # log joint as a function of x_b (child posterior mean held fixed)
        f = lambda xb: (-0.5 * b.pi_hat * (xb - b.mu_hat) ** 2
                        - 0.5 * a.pi_hat * (a.mu - mu_a_prev - 0.7 * g.g(xb)) ** 2)
        h = 1e-4
        d1 = (f(mu_b_prev + h) - f(mu_b_prev - h)) / (2 * h)
        d2 = (f(mu_b_prev + h) - 2 * f(mu_b_prev) + f(mu_b_prev - h)) / h**2
        assert math.isclose(b.pi, -d2, rel_tol=1e-5), g
        assert math.isclose(b.mu, mu_b_prev - d1 / d2, rel_tol=1e-5), g


def test_linear_coupling_explicit_equals_default():
    u = RNG.normal(size=50)
    n1, n2 = continuous_hgf(2), Network()
    n2.add(ContinuousInputNode("u"))
    n2.add(ContinuousStateNode("x1"))
    n2.add(ContinuousStateNode("x2"))
    n2.value_coupling("x1", "u", coupling=coupling.linear())
    n2.volatility_coupling("x2", "x1")
    np.testing.assert_array_equal(n1.fit(u)["x2"]["mu"], n2.fit(u)["x2"]["mu"])


def test_noise_parent_update():
    """eqs. 72-78: pi_q = pi_hat_q + 1/2 kappa^2 (1 + eps_u)."""
    net = continuous_hgf(1, eps_u=0.0)
    q = net.add(ContinuousStateNode("noise", mu=0.0, pi=1.0, omega=-3.0))
    net.volatility_coupling(q, "u", strength=0.8)
    assert net.update_order.index(q) > net.update_order.index(net["x1"])
    net.step({"u": 2.0})
    x1, u = net["x1"], net["u"]
    nope = u.pi_hat / x1.pi + u.pi_hat * (2.0 - x1.mu) ** 2 - 1
    assert math.isclose(q.pi, q.pi_hat + 0.5 * 0.8**2 * (1 + nope), rel_tol=1e-12)
    assert math.isclose(q.mu, q.mu_hat + 0.5 * 0.8 * nope / q.pi, rel_tol=1e-12)


def test_shared_parent_sums_children():
    net = Network()
    for name in ("u1", "u2"):
        net.add(ContinuousInputNode(name))
    x1, x2 = net.add(ContinuousStateNode("x1")), net.add(ContinuousStateNode("x2"))
    vol = net.add(ContinuousStateNode("vol"))
    net.value_coupling(x1, "u1"); net.value_coupling(x2, "u2")
    net.volatility_coupling(vol, x1, 1.0); net.volatility_coupling(vol, x2, 0.5)
    net.step({"u1": 1.0, "u2": -2.0})
    m1 = x1.volatility_message(x1.volatility_parents[0])
    m2 = x2.volatility_message(x2.volatility_parents[0])
    assert math.isclose(vol.pi, vol.pi_hat + m1.precision + m2.precision)
    assert math.isclose(vol.mu, vol.mu_hat + (m1.mean + m2.mean) / vol.pi)


def test_wiring_rules():
    net = Network()
    u = net.add(ContinuousInputNode("u"))
    x = net.add(ContinuousStateNode("x"))
    b = net.add(BinaryStateNode("b"))
    net.add(BinaryInputNode("bu"))
    net.value_coupling(x, u)
    for bad in (lambda: net.value_coupling(u, x),            # inputs cannot be parents
                lambda: net.volatility_coupling(x, b),       # binary has no volatility parents
                lambda: net.value_coupling(b, u),            # binary only drives binary inputs
                lambda: net.value_coupling(x, x)):
        try:
            bad()
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError("expected wiring to be rejected")
    y = net.add(ContinuousStateNode("y"))
    net.value_coupling(x, y)
    try:
        net.volatility_coupling(y, x)  # cycle
    except ValueError:
        assert len(net.edges) == 2     # rolled back
    else:
        raise AssertionError("cycle not detected")


def test_negative_precision_policy():
    # strongly negative g'' * delta makes the precision update negative (eq. 50)
    def build(policy):
        net = Network(on_negative_precision=policy)
        net.add(ContinuousInputNode("u", eps=-6.0))
        a = net.add(ContinuousStateNode("a", pi=100.0, omega=-8.0))
        b = net.add(ContinuousStateNode("b", mu=0.0, pi=0.1))
        net.value_coupling(a, "u")
        net.value_coupling(b, a, strength=5.0, coupling=coupling.square())
        return net
    try:
        build("raise").step({"u": 50.0})
    except NegativePrecisionError:
        pass
    else:
        raise AssertionError("expected NegativePrecisionError")
    tr = build("nan").fit([50.0, 1.0])
    assert math.isnan(tr["b"]["mu"][0]) and build("nan").fit([50.0, 1.0]).total_surprise() == math.inf



def test_overflow_policy():
    """An exp() overflow from an extreme omega must follow on_negative_precision too."""
    data = np.cumsum(np.random.default_rng(0).normal(size=50))
    try:
        continuous_hgf(2, omega=[800.0, 800.0]).fit(data)
    except OverflowError:
        pass
    else:
        raise AssertionError("expected OverflowError with the 'raise' policy")
    net = continuous_hgf(2, omega=[800.0, 800.0], on_negative_precision="nan")
    assert net.fit(data).total_surprise() == math.inf


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"\nall {len(tests)} tests passed")
