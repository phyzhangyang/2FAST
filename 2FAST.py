#!/usr/bin/env python3
"""2FAST: a non-iterative action estimator for two-field quartic potentials.

This module implements the prescription in the associated 2FAST work.  It is
deliberately limited to

    V(h, s) = -a_h h^2/2 - a_s s^2/2
              + lambda_h h^4/4 + lambda_s s^4/4
              + lambda_hs h^2 s^2/4.

The public entry points distinguish the physical/metastability checks, the
empirically validated coefficient domain, and failures of the analytic profile
construction.  An action is returned only if all three stages pass.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from math import log, pi, sqrt
from typing import Any, Callable

import numpy as np
from numpy.polynomial import Polynomial, polynomial as poly


@dataclass(frozen=True)
class QuarticParameters:
    """Five independent coefficients of the two-field quartic potential."""

    a_h: float
    a_s: float
    lambda_h: float
    lambda_s: float
    lambda_hs: float


@dataclass(frozen=True)
class SSMParameters:
    """Inputs of the leading-thermal-mass Z2 singlet model used in the paper."""

    m_s: float
    lambda_s: float
    lambda_hs: float
    temperature: float
    v_0: float = 246.0
    m_h: float = 125.1
    g: float = 0.653
    g_prime: float = 0.358
    y_t: float = 0.995


@dataclass(frozen=True)
class FailedCondition:
    """One failed input, physics, validation-domain, or construction check."""

    code: str
    message: str
    value: float | None = None
    requirement: str | None = None
    stage: str = "construction"


@dataclass(frozen=True)
class ActionEstimate:
    """Result returned by the quartic estimator."""

    valid: bool
    action: float | None
    s3_over_t: float | None
    branch: str | None
    failures: tuple[FailedCondition, ...]
    shape: dict[str, float]
    coefficients: QuarticParameters | None
    source: str
    diagnostics: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class _ConstructionError(RuntimeError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        value: float | None = None,
        requirement: str | None = None,
    ) -> None:
        super().__init__(message)
        self.failure = FailedCondition(code, message, value, requirement)


@dataclass(frozen=True)
class _Potential:
    a_h: float
    a_s: float
    lambda_h: float
    lambda_s: float
    lambda_hs: float

    @property
    def v(self) -> float:
        return sqrt(self.a_h / self.lambda_h)

    @property
    def w(self) -> float:
        return sqrt(self.a_s / self.lambda_s)

    @property
    def v_false(self) -> float:
        return -(self.a_s**2) / (4.0 * self.lambda_s)

    def value(self, h: np.ndarray, s: np.ndarray) -> np.ndarray:
        return (
            -0.5 * self.a_h * h**2
            - 0.5 * self.a_s * s**2
            + 0.25 * self.lambda_h * h**4
            + 0.25 * self.lambda_s * s**4
            + 0.25 * self.lambda_hs * h**2 * s**2
        )

    def shifted(self, h: np.ndarray, s: np.ndarray) -> np.ndarray:
        return self.value(h, s) - self.v_false

    def gradient(self, h: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            h * (-self.a_h + self.lambda_h * h**2 + 0.5 * self.lambda_hs * s**2),
            s * (-self.a_s + self.lambda_s * s**2 + 0.5 * self.lambda_hs * h**2),
        )

    def hessian(
        self, h: np.ndarray, s: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            -self.a_h + 3.0 * self.lambda_h * h**2 + 0.5 * self.lambda_hs * s**2,
            self.lambda_hs * h * s,
            -self.a_s + 3.0 * self.lambda_s * s**2 + 0.5 * self.lambda_hs * h**2,
        )


def _finite_positive(name: str, value: float, failures: list[FailedCondition]) -> None:
    if not np.isfinite(value) or value <= 0.0:
        failures.append(
            FailedCondition(
                f"invalid_{name}",
                f"{name} must be a finite positive number",
                float(value),
                f"{name} > 0",
                "input",
            )
        )


def _shape_variables(parameters: QuarticParameters) -> dict[str, float]:
    gamma = sqrt(parameters.lambda_h / parameters.lambda_s)
    eta = parameters.lambda_hs / (
        2.0 * sqrt(parameters.lambda_h * parameters.lambda_s)
    ) - 1.0
    d = parameters.a_h / (gamma * parameters.a_s) - 1.0
    epsilon = d / eta if eta != 0.0 else np.nan
    return {"gamma": gamma, "eta": eta, "d": d, "epsilon": epsilon}


def _domain_values(shape):
    """Suppress coefficient conversion roundoff only when comparing empirical cuts."""
    def snap(x, cuts):
        return next((c for c in cuts if abs(x-c) < 2.e-14), x)

    return (
        snap(shape["gamma"], (.18, .35, 1.5, 2.)),
        snap(shape["eta"], (.04, .4, .7, .78, .8, 1., 2.5, 4.)),
        snap(shape["epsilon"], (.035, .39, .4, .79, .8, .95, .99995)),
        snap(shape["d"], (1.,)),
    )


def _validate_quartic(
    parameters: QuarticParameters,
) -> tuple[dict[str, float], str | None, list[FailedCondition]]:
    failures: list[FailedCondition] = []
    for name, value in asdict(parameters).items():
        _finite_positive(name, value, failures)
    if failures:
        return {}, None, failures

    shape = _shape_variables(parameters)
    gamma, eta, d, epsilon = (
        shape["gamma"],
        shape["eta"],
        shape["d"],
        shape["epsilon"],
    )

    if eta <= 0.0:
        failures.append(
            FailedCondition(
                "mixed_barrier",
                "The mixed coupling is too small to separate the two axis minima by a barrier",
                eta,
                "eta > 0",
                "physics",
            )
        )
    if d <= 0.0:
        failures.append(
            FailedCondition(
                "vacuum_ordering",
                "The vacuum (v, 0) is not deeper than the false vacuum (0, w)",
                d,
                "d > 0",
                "physics",
            )
        )
    if np.isfinite(epsilon) and epsilon >= 1.0:
        failures.append(
            FailedCondition(
                "false_vacuum_metastability",
                "The false vacuum (0, w) is unstable along the h direction",
                epsilon,
                "epsilon < 1",
                "physics",
            )
        )
    if np.isfinite(epsilon) and epsilon <= 0.0 and d > 0.0:
        failures.append(
            FailedCondition(
                "metastable_interval",
                "The parameters lie outside the metastable interval considered in the paper",
                epsilon,
                "epsilon > 0",
                "physics",
            )
        )
    if failures:
        return shape, None, failures

    gamma, eta, epsilon, d = _domain_values(shape)
    regular = .35 < gamma < 2.
    wall = eta >= .4 and epsilon < .4
    corner = eta > .7 and gamma > 1.5 and epsilon > .8
    if wall and ((eta >= 1 and d < 1) or (eta < 1 and regular)):
        return shape, "conic", []
    if regular and eta < .8 and not wall and not corner:
        return shape, "moment", []
    if ((regular and .8 <= eta < 4 and .4 <= epsilon <= .99995)
            or (regular and .7 < eta < .8 and corner and epsilon <= .99995)
            or (.18 < gamma <= .35 and .04 < eta < .78 and .035 < epsilon < .95)):
        return shape, "center", []

    def reject(code, message, value, requirement):
        failures.append(FailedCondition(code, message, value, requirement, "validation_domain"))

    if wall and eta >= 1:
        reject("validated_depth_domain", "The wall exceeds the tested depth range", d, "d < 1")
    elif gamma <= .35:
        if gamma <= .18:
            reject("validated_gradient_domain", "The gradient ratio is too small", gamma, "gamma > 0.18")
        if not .04 < eta < .78:
            reject("center_barrier_domain", "Barrier outside the low-gamma sample", eta, "0.04 < eta < 0.78")
        if not .035 < epsilon < .95:
            reject("center_bias_domain", "Bias outside the low-gamma sample", epsilon, "0.035 < epsilon < 0.95")
    else:
        if gamma >= 2.:
            reject("validated_gradient_domain", "The gradient ratio is too large", gamma, "gamma < 2")
        if eta >= 4.:
            reject("center_barrier_domain", "Barrier outside the center sample", eta, "eta < 4")
        if (eta >= .8 or corner) and epsilon > .99995:
            reject("center_bias_domain", "Bias outside the center sample", epsilon, "epsilon <= 0.99995")
    if not failures:
        reject("validated_branch_domain", "No tested coefficient range contains this point",
               epsilon, "membership in the conic, moment or independent-center domain")
    return shape, None, failures


def _dimensionless_potential(shape: dict[str, float]) -> _Potential:
    gamma, eta, d = shape["gamma"], shape["eta"], shape["d"]
    return _Potential(
        a_h=gamma * (1.0 + d),
        a_s=1.0,
        lambda_h=gamma**2,
        lambda_s=1.0,
        lambda_hs=2.0 * gamma * (1.0 + eta),
    )


def _conic_factor(shape: dict[str, float]) -> float:
    """Dimensionless factor included in the conic action."""

    gamma, eta, d, epsilon = (
        shape["gamma"],
        shape["eta"],
        shape["d"],
        shape["epsilon"],
    )
    z = log(1.0 + eta)
    u = log(gamma)
    coefficients = (
        0.013389821468,
        -0.026394789933,
        0.009184188394,
        -0.053437231088,
        0.035420492640,
        0.006098521408,
        -0.014737399934,
        0.020826290322,
        0.079706204961,
    )
    terms = (1.0, z, z**2, d, z * d, u, u**2, epsilon, epsilon**2)
    delta = sum(coefficient * term for coefficient, term in zip(coefficients, terms))
    return float(np.exp(-delta))


def _log_cosh(x: np.ndarray | float) -> np.ndarray:
    x_array = np.asarray(x, dtype=float)
    absolute = np.abs(x_array)
    return absolute + np.log1p(np.exp(-2.0 * absolute)) - log(2.0)


def _log_sinh_positive(x: float) -> float:
    if x <= 0.0:
        return -np.inf
    if x < 20.0:
        return log(np.sinh(x))
    return x + np.log1p(-np.exp(-2.0 * x)) - log(2.0)


def _b_from_alpha(alpha: float) -> float:
    if alpha < 350.0:
        return 2.0 * np.arcsinh(np.exp(alpha))
    return 2.0 * (alpha + log(2.0))


def _sin_cos_theta(f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = np.asarray(f, dtype=float)
    positive = f >= 0.0
    small = np.exp(-np.abs(f))
    denominator = np.sqrt(1.0 + small**2)
    sin_theta = np.where(positive, 1.0 / denominator, small / denominator)
    cos_theta = np.where(positive, small / denominator, 1.0 / denominator)
    return sin_theta, cos_theta


@lru_cache(maxsize=2)
def _gauss_rule(order: int):
    return np.polynomial.legendre.leggauss(order)


def _gauss_integral(
    function: Callable[[np.ndarray], np.ndarray],
    boundaries: list[float],
    order: int = 64,
) -> float:
    nodes, weights = _gauss_rule(order)
    clean = sorted({max(0.0, float(item)) for item in boundaries if np.isfinite(item)})
    clean = [item for i, item in enumerate(clean) if i == 0 or item > clean[i - 1]]
    total = 0.0
    for left, right in zip(clean[:-1], clean[1:], strict=True):
        if right <= left:
            continue
        radius = 0.5 * (right - left) * nodes + 0.5 * (right + left)
        values = np.asarray(function(radius), dtype=float)
        if np.any(~np.isfinite(values)):
            raise _ConstructionError(
                "nonfinite_integrand",
                "The final action integrand contains a non-finite value",
            )
        total += 0.5 * (right - left) * float(np.dot(weights, values))
    return total


def _normal_quantities(
    potential: _Potential,
    h: np.ndarray,
    s: np.ndarray,
    n_h: np.ndarray,
    n_s: np.ndarray,
    kappa: np.ndarray,
    ell_prime_sq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    grad_h, grad_s = potential.gradient(h, s)
    h_h, h_s, s_s = potential.hessian(h, s)
    v_n = n_h * grad_h + n_s * grad_s
    v_nn = n_h**2 * h_h + 2.0 * n_h * n_s * h_s + n_s**2 * s_s
    residual = v_n - kappa * ell_prime_sq
    restoring = v_nn + kappa**2 * ell_prime_sq
    return residual, restoring


def _conic_action(
    potential: _Potential, shape: dict[str, float]
) -> tuple[float, dict[str, float]]:
    v, w = potential.v, potential.w
    delta = potential.v_false - potential.value(np.asarray(v), np.asarray(0.0))
    f_sum = v**2 + w**2
    e_sum = potential.lambda_h * v**2 + potential.lambda_s * w**2
    c_sum = potential.lambda_h * v**4 + potential.lambda_s * w**4
    p_mix = potential.lambda_hs * v**2 * w**2

    coefficients = np.array(
        [
            2.0 * c_sum,
            2.0 * f_sum * e_sum - 2.0 * c_sum,
            p_mix
            - c_sum
            + 3.0 * f_sum * e_sum
            - 0.5 * potential.lambda_hs * f_sum**2,
            c_sum
            - p_mix
            + f_sum * e_sum
            - 0.5 * potential.lambda_hs * f_sum**2,
        ]
    )
    # Positive transverse masses imply a unique positive root and W_m > 0.
    # Retain both numerical guards in case of roundoff.
    roots = np.roots(coefficients)
    nonnegative = [
        float(root.real)
        for root in roots
        if abs(root.imag) <= 1.0e-8 * (1.0 + abs(root.real)) and root.real >= 0.0
    ]
    if len(nonnegative) != 1:
        raise _ConstructionError(
            "conic_root",
            "The midpoint normal-balance equation does not have a unique nonnegative real root",
            value=float(len(nonnegative)),
            requirement="exactly one real root with c >= 0",
        )
    c = nonnegative[0]
    w_mid = (c_sum * (2.0 * c**2 - 1.0) + p_mix) / (
        16.0 * (1.0 + c) ** 2
    )
    if w_mid <= 0.0 or not np.isfinite(w_mid):
        raise _ConstructionError(
            "conic_barrier",
            "The midpoint height of the auxiliary barrier is not positive",
            value=w_mid,
            requirement="W_m > 0",
        )

    h_mid = (v**2 + w**2) / 4.0
    length = sqrt(h_mid / (2.0 * w_mid))
    tension = (4.0 / 3.0) * sqrt(2.0 * w_mid * h_mid)
    radius = 2.0 * tension / delta
    alpha = float(_log_cosh(radius / length))

    def geometry(d_value: np.ndarray) -> tuple[np.ndarray, ...]:
        q = np.sqrt((2.0 + (c - 1.0) * d_value**2) / (1.0 + c))
        q_d = (c - 1.0) * d_value / ((1.0 + c) * q)
        q_dd = (c - 1.0) / ((1.0 + c) * q) - (
            (c - 1.0) ** 2 * d_value**2 / ((1.0 + c) ** 2 * q**3)
        )
        h_d = 0.5 * v * (q_d + 1.0)
        s_d = 0.5 * w * (q_d - 1.0)
        h_dd = 0.5 * v * q_dd
        s_dd = 0.5 * w * q_dd
        metric = h_d**2 + s_d**2
        root_metric = np.sqrt(metric)
        h = 0.5 * v * (q + d_value)
        s = 0.5 * w * (q - d_value)
        n_h = -s_d / root_metric
        n_s = h_d / root_metric
        kappa = (h_d * s_dd - s_d * h_dd) / metric**1.5
        return h, s, metric, n_h, n_s, kappa

    zero = np.asarray(0.0)
    h0, s0, metric0, *_ = geometry(zero)
    grad_h0, grad_s0 = potential.gradient(h0, s0)
    q0 = sqrt(2.0 / (1.0 + c))
    h_d0, s_d0 = 0.5 * v, -0.5 * w
    ubar_d = grad_h0 * h_d0 + grad_s0 * s_d0 + 0.75 * delta
    metric_d0 = (v**2 - w**2) * (c - 1.0) / (2.0 * (1.0 + c) * q0)
    beta = 0.5 * (float(ubar_d) / w_mid - metric_d0 / float(metric0))
    if abs(beta) >= 0.95:
        raise _ConstructionError(
            "conic_asymmetry",
            "The asymmetry parameter of the regularized conic wall is outside its allowed range",
            value=beta,
            requirement="|beta| < 0.95",
        )

    def integrand(radial: np.ndarray) -> np.ndarray:
        x = radial / length
        z = alpha - _log_cosh(x)
        f = z + beta * _log_cosh(z)
        d_value = np.tanh(f)
        z_prime = -np.tanh(x) / length
        f_prime = z_prime * (1.0 + beta * np.tanh(z))
        d_prime = (1.0 - d_value**2) * f_prime
        h, s, metric, n_h, n_s, kappa = geometry(d_value)
        ell_prime_sq = metric * d_prime**2
        residual, restoring = _normal_quantities(
            potential, h, s, n_h, n_s, kappa, ell_prime_sq
        )
        if np.any(restoring <= 0.0):
            raise _ConstructionError(
                "transverse_restoring_force",
                "The local normal correction encounters a nonpositive transverse restoring coefficient",
                value=float(np.min(restoring)),
                requirement="M_perp^2 > 0",
            )
        energy = (
            0.5 * ell_prime_sq
            + potential.shifted(h, s)
            - residual**2 / (2.0 * restoring)
        )
        return 4.0 * pi * radial**2 * energy

    tail = 24.0 * length / (1.0 - beta)
    boundaries = [
        0.0,
        max(0.0, radius - 8.0 * length),
        radius,
        radius + 8.0 * length,
        radius + tail,
    ]
    action = _conic_factor(shape) * _gauss_integral(integrand, boundaries)
    if not np.isfinite(action) or action <= 0.0:
        raise _ConstructionError(
            "nonpositive_action",
            "The conic branch did not produce a finite positive action",
            value=action,
            requirement="S_c > 0",
        )
    return action, {
        "c": c,
        "alpha": alpha,
        "beta": beta,
        "L_dimensionless": length,
        "R_dimensionless": radius,
    }


def _ellipse_geometry(
    potential: _Potential, theta: np.ndarray
) -> tuple[np.ndarray, ...]:
    v, w = potential.v, potential.w
    sin_theta, cos_theta = np.sin(theta), np.cos(theta)
    metric = v**2 * cos_theta**2 + w**2 * sin_theta**2
    root_metric = np.sqrt(metric)
    h, s = v * sin_theta, w * cos_theta
    t_h, t_s = v * cos_theta / root_metric, -w * sin_theta / root_metric
    n_h, n_s = w * sin_theta / root_metric, v * cos_theta / root_metric
    kappa = -v * w / metric**1.5
    return h, s, metric, t_h, t_s, n_h, n_s, kappa


def _moment_polynomials(t_value: complex) -> tuple[Polynomial, ...]:
    t = t_value
    p_poly = Polynomial([0.0, pi**2, 0.0, 1.0])
    q_poly = Polynomial([pi**2, 0.0, 3.0])
    b_poly = Polynomial([0.0, 1.0])
    m1 = t * p_poly / 24.0
    m2 = t * ((1.0 + t**2) * p_poly - 2.0 * t * q_poly) / 48.0
    m3 = t * (
        (3.0 + 2.0 * t**2 + 3.0 * t**4) * p_poly
        - 6.0 * t * (1.0 + t**2) * q_poly
        + 24.0 * t**2 * b_poly
    ) / 192.0
    m4 = t * (
        (15.0 + 9.0 * t**2 + 9.0 * t**4 + 15.0 * t**6) * p_poly
        - 2.0 * t * (15.0 + 14.0 * t**2 + 15.0 * t**4) * q_poly
        + 144.0 * t**2 * (1.0 + t**2) * b_poly
        - 48.0 * t**3
    ) / 1152.0
    return m1, m2, m3, m4


def _kw_polynomials(
    t_value: complex, g_coefficients: np.ndarray, u_coefficients: np.ndarray
) -> tuple[Polynomial, Polynomial]:
    moments = _moment_polynomials(t_value)
    c_t = t_value**-2
    g0, g1, g2 = g_coefficients
    kinetic = 0.5 * (
        g0 * moments[0]
        + (g1 - c_t * g0) * moments[1]
        + (g2 - c_t * g1) * moments[2]
        - c_t * g2 * moments[3]
    )
    potential = sum(
        (
            coefficient * moment
            for coefficient, moment in zip(u_coefficients, moments, strict=True)
        ),
        Polynomial([0.0]),
    )
    return kinetic, potential


def _polynomial_coefficients(poly: Polynomial, size: int = 4) -> np.ndarray:
    coefficients = np.zeros(size, dtype=complex)
    coefficients[: len(poly.coef)] = poly.coef
    return coefficients


def _moment_action(
    potential: _Potential,
    shape: dict[str, float],
    *,
    soft_weight_power: float = 1.5,
) -> tuple[float, dict[str, float]]:
    gamma, eta, epsilon = shape["gamma"], shape["eta"], shape["epsilon"]
    v, w = potential.v, potential.w
    delta = potential.v_false - potential.value(np.asarray(v), np.asarray(0.0))
    lambda_barrier = (
        potential.lambda_hs * v**2 * w**2
        - potential.lambda_h * v**4
        - potential.lambda_s * w**4
    ) / 4.0
    if lambda_barrier <= 0.0:
        raise _ConstructionError(
            "ellipse_barrier",
            "The auxiliary ellipse does not have a positive barrier",
            value=lambda_barrier,
            requirement="Lambda > 0",
        )

    def relaxed(theta_value: float) -> np.ndarray:
        theta = np.asarray(theta_value)
        h, s, metric, _, _, n_h, n_s, kappa = _ellipse_geometry(potential, theta)
        sin_theta, cos_theta = np.sin(theta), np.cos(theta)
        speed_sq = 2.0 * lambda_barrier * sin_theta**2 * cos_theta**2
        residual, restoring = _normal_quantities(
            potential, h, s, n_h, n_s, kappa, speed_sq
        )
        # F = V_n-kappa nu^2, hence zeta_nu = -F/M^2.
        if float(restoring) <= 0.0:
            raise _ConstructionError(
                "seed_restoring_force",
                "The auxiliary transverse restoring coefficient at the ellipse midpoint is not positive",
                value=float(restoring),
                requirement="D_nu > 0",
            )
        zeta = -residual / restoring
        return np.array([h + zeta * n_h, s + zeta * n_s], dtype=float)

    theta_mid = pi / 4.0
    step = 2.0e-4
    psi_m2 = relaxed(theta_mid - 2.0 * step)
    psi_m1 = relaxed(theta_mid - step)
    psi_0 = relaxed(theta_mid)
    psi_p1 = relaxed(theta_mid + step)
    psi_p2 = relaxed(theta_mid + 2.0 * step)
    psi_theta = (psi_m2 - 8.0 * psi_m1 + 8.0 * psi_p1 - psi_p2) / (
        12.0 * step
    )
    psi_theta_theta = (
        -psi_p2 + 16.0 * psi_p1 - 30.0 * psi_0 + 16.0 * psi_m1 - psi_m2
    ) / (12.0 * step**2)
    h0 = float(np.dot(psi_theta, psi_theta))
    h0_prime = float(2.0 * np.dot(psi_theta, psi_theta_theta))
    w0 = float(potential.shifted(psi_0[0], psi_0[1]) + delta / 2.0)
    grad_h, grad_s = potential.gradient(psi_0[0], psi_0[1])
    w0_prime = float(grad_h * psi_theta[0] + grad_s * psi_theta[1] + delta)
    if h0 <= 0.0 or w0 <= 0.0:
        raise _ConstructionError(
            "wall_seed",
            "The wall-limit seed of the variable-amplitude branch is not positive definite",
            value=min(h0, w0),
            requirement="H_0 > 0 and W_0 > 0",
        )

    length0_sq = h0 / (8.0 * w0)
    alpha0 = float(_log_cosh(8.0 * w0 / delta))
    beta0 = 0.25 * (w0_prime / w0 - h0_prime / h0)

    mass_h_false_sq = gamma * eta * (1.0 - epsilon)
    mass_s_false_sq = 2.0
    mass_s_true_sq = (1.0 + eta) * (1.0 + shape["d"]) - 1.0
    soft_g = potential.lambda_hs**2 / (4.0 * potential.lambda_s) - potential.lambda_h
    j2 = pi**2 / 12.0
    j4 = pi**2 / 18.0 - 1.0 / 3.0
    k2 = j2 - j4
    amplitude_soft_sq = 4.0 * mass_h_false_sq * j2 / (soft_g * j4)
    length_soft_sq = k2 / (3.0 * mass_h_false_sq * j2)
    weight = epsilon**soft_weight_power
    alpha_star = (1.0 - weight) * alpha0 + weight * log(
        sqrt(amplitude_soft_sq) / v
    )
    beta_star = (1.0 - weight) * beta0
    length_star_sq = (1.0 - weight) * length0_sq + weight * length_soft_sq
    if (
        not np.isfinite(alpha_star)
        or not np.isfinite(beta_star)
        or length_star_sq <= 0.0
    ):
        raise _ConstructionError(
            "moment_seed",
            "The initial parameters of the variable-amplitude branch are invalid",
        )

    g_b = 4.0 * h0 - 2.0 * (v**2 + w**2)
    g_coefficients = np.array([v**2, w**2 - v**2 + g_b, -g_b])
    k_star = (1.0 - beta_star) / sqrt(length_star_sq)
    e_star = (k_star**2 + mass_h_false_sq + mass_s_true_sq) / mass_s_false_sq
    q_star = 0.5 + e_star
    a_false = 0.5 * mass_h_false_sq * v**2
    c_true = -0.5 * mass_s_true_sq * w**2
    a2 = (
        -mass_h_false_sq * w**2 * e_star
        + 0.5 * mass_s_false_sq * w**2 * q_star**2
        - 0.5 * potential.lambda_hs * w**2 * v**2 * q_star
        + 0.25 * potential.lambda_h * v**4
    )
    u_coefficients = np.array(
        [
            a_false,
            a2,
            -c_true - 3.0 * a_false - 2.0 * a2 - 4.0 * delta,
            c_true + 2.0 * a_false + a2 + 3.0 * delta,
        ]
    )

    b_star = _b_from_alpha(alpha_star)
    t_star = float(np.tanh(b_star / 2.0))
    kinetic, integrated_potential = _kw_polynomials(
        t_star, g_coefficients, u_coefficients
    )
    complex_step = 1.0e-20
    kinetic_complex, potential_complex = _kw_polynomials(
        t_star + 1j * complex_step, g_coefficients, u_coefficients
    )
    kinetic_t = Polynomial(
        np.imag(_polynomial_coefficients(kinetic_complex)) / complex_step
    )
    potential_t = Polynomial(
        np.imag(_polynomial_coefficients(potential_complex)) / complex_step
    )
    d_alpha_kinetic = (
        2.0 * t_star * kinetic.deriv()
        + t_star * (1.0 - t_star**2) * kinetic_t
    )
    d_alpha_potential = (
        2.0 * t_star * integrated_potential.deriv()
        + t_star * (1.0 - t_star**2) * potential_t
    )
    amplitude_polynomial = (
        3.0 * d_alpha_kinetic * integrated_potential
        - kinetic * d_alpha_potential
    )
    roots = amplitude_polynomial.roots()
    candidates: list[float] = []
    for root in roots:
        if abs(root.imag) > 1.0e-7 * (1.0 + abs(root.real)) or root.real <= 0.0:
            continue
        b_value = float(root.real)
        k_value = float(np.real(kinetic(b_value)))
        w_value = float(np.real(integrated_potential(b_value)))
        slope = float(np.real(amplitude_polynomial.deriv()(b_value)))
        if k_value > 0.0 and w_value < 0.0 and slope < 0.0:
            candidates.append(b_value)
    if not candidates:
        raise _ConstructionError(
            "moment_root",
            "The algebraic amplitude equation has no positive real root passing the stability selection",
        )
    b_value = min(candidates, key=lambda item: abs(item - b_star))
    alpha = _log_sinh_positive(b_value / 2.0)
    t_value = float(np.tanh(b_value / 2.0))
    kinetic_final, potential_final = _kw_polynomials(
        t_value, g_coefficients, u_coefficients
    )
    kinetic_value = float(np.real(kinetic_final(b_value)))
    potential_value = float(np.real(potential_final(b_value)))
    if kinetic_value <= 0.0 or potential_value >= 0.0:
        raise _ConstructionError(
            "moment_scale",
            "No positive radial scale remains after restoring the physical amplitude",
        )
    length_sq = -kinetic_value / (3.0 * potential_value)
    length = sqrt(length_sq)
    beta = beta_star
    if abs(beta) >= 0.85:
        raise _ConstructionError(
            "moment_asymmetry",
            "The asymmetry parameter of the variable-amplitude branch is outside its allowed range",
            value=beta,
            requirement="|beta| < 0.85",
        )
    if not (-8.0 < alpha < 4000.0):
        raise _ConstructionError(
            "moment_amplitude_range",
            "The variable amplitude is outside the allowed numerical range",
            value=alpha,
            requirement="-8 < alpha < 4000",
        )

    def reference(radial: np.ndarray) -> tuple[np.ndarray, ...]:
        x = radial / length
        z = alpha - _log_cosh(x)
        f = z + beta * _log_cosh(z)
        sin_theta, cos_theta = _sin_cos_theta(f)
        z_prime = -np.tanh(x) / length
        f_prime = z_prime * (1.0 + beta * np.tanh(z))
        theta_prime = sin_theta * cos_theta * f_prime
        h = v * sin_theta
        s = w * cos_theta
        metric = v**2 * cos_theta**2 + w**2 * sin_theta**2
        root_metric = np.sqrt(metric)
        n_h = w * sin_theta / root_metric
        n_s = v * cos_theta / root_metric
        kappa = -v * w / metric**1.5
        ell_prime_sq = metric * theta_prime**2
        residual, restoring = _normal_quantities(
            potential, h, s, n_h, n_s, kappa, ell_prime_sq
        )
        if np.any(restoring <= 0.0):
            raise _ConstructionError(
                "transverse_restoring_force",
                "The local normal correction encounters a nonpositive transverse restoring coefficient",
                value=float(np.min(restoring)),
                requirement="M_perp^2 > 0",
            )
        zeta = -residual / restoring
        return h, s, n_h, n_s, kappa, ell_prime_sq, zeta

    derivative_step = max(1.0e-6, 2.0e-5 * length)

    def integrand(radial: np.ndarray) -> np.ndarray:
        h, s, n_h, n_s, kappa, ell_prime_sq, zeta = reference(radial)
        zeta_plus = reference(radial + derivative_step)[-1]
        zeta_minus = reference(radial - derivative_step)[-1]
        zeta_prime = (zeta_plus - zeta_minus) / (2.0 * derivative_step)
        h_displaced = h + zeta * n_h
        s_displaced = s + zeta * n_s
        kinetic_density = 0.5 * (
            (1.0 - kappa * zeta) ** 2 * ell_prime_sq + zeta_prime**2
        )
        energy = kinetic_density + potential.shifted(h_displaced, s_displaced)
        return 4.0 * pi * radial**2 * energy

    if alpha > 0.0:
        if alpha < 350.0:
            wall_x = float(np.arccosh(np.exp(alpha)))
        else:
            wall_x = alpha + log(2.0)
        wall_radius = length * wall_x
        boundaries = [
            0.0,
            max(0.0, wall_radius - 8.0 * length),
            wall_radius,
            wall_radius + 8.0 * length,
            wall_radius + 24.0 * length / (1.0 - beta),
        ]
    else:
        boundaries = [
            0.0,
            2.0 * length,
            8.0 * length,
            24.0 * length / (1.0 - beta),
        ]
    action = _gauss_integral(integrand, boundaries)
    if not np.isfinite(action) or action <= 0.0:
        raise _ConstructionError(
            "nonpositive_action",
            "The variable-amplitude branch did not produce a finite positive action",
            value=action,
            requirement="S_m > 0",
        )
    return action, {
        "alpha": alpha,
        "beta": beta,
        "L_dimensionless": length,
        "b": b_value,
        "candidate_roots": float(len(candidates)),
    }


def _seed_actions(alpha, gamma, eta, epsilon):
    """Minimum over the bend at each fixed alpha, in units sqrt(a_s)/lambda_s."""
    d = eta * epsilon
    v2 = (1 + d) / gamma
    nodes, weights = _gauss_rule(24)
    wall = np.maximum(0., alpha + log(2))
    edges = np.stack([np.zeros_like(wall), np.maximum(0., wall-24),
                      np.maximum(0., wall-9), wall, wall+9, wall+30], axis=1)
    half = np.diff(edges, axis=1)[:, :, None] / 2
    x = (edges[:, :-1, None] + half*(1+nodes)).reshape(len(alpha), -1)
    w = (half*weights).reshape(x.shape)*x*x
    z = alpha[:, None] + log(2) - np.logaddexp(x, -x)
    y, j = np.exp(-np.logaddexp(0., -2*z)), np.exp(-np.logaddexp(0., 2*z))
    overlap = y*j
    th = .5*w*overlap*np.tanh(x)**2
    k = np.stack([(th*(v2*j*(2*y-j)**i + y*(2*j-y)**i)).sum(axis=1)
                  for i in range(3)], axis=1)
    k[:, 1] *= 2
    # Expand 4U = [(1+d)H^2+Sigma^2-1]^2 + 2(1+d)H^2(eta Sigma^2-d).
    a, b, c = d*y, -2*(2+d)*overlap, overlap*((1+d)*j+y)
    mixed, depth = eta*(1+d)/2, d*(1+d)/2
    terms = (a*a/4 + mixed*overlap - depth*y,
             a*b/2 - 2*mixed*overlap + 2*depth*overlap,
             (b*b+2*a*c)/4 + mixed*overlap*(1+2*overlap) - depth*overlap*j,
             b*c/2 - 2*mixed*overlap**2, c*c/4 + mixed*overlap**3)
    v = np.stack([(w*t).sum(axis=1) for t in terms], axis=1)
    # The stationary bends solve 3 K' W - K W' = 0. Batch the companion matrices.
    p = np.zeros((len(alpha), 6))
    for i in range(3):
        for j in range(5):
            if i+j:
                p[:, i+j-1] += (3*i-j)*k[:, i]*v[:, j]
    matrices = np.zeros((len(alpha), 5, 5))
    matrices[:, 1:, :-1] = np.eye(4)
    matrices[:, 0, :] = -p[:, -2::-1]/p[:, -1, None]
    roots = np.linalg.eigvals(matrices)
    inside = (abs(roots.imag) < 1.e-7) & (roots.real > 0) & (roots.real < 1)
    bend = np.column_stack([np.zeros(len(alpha)), np.ones(len(alpha)),
                            np.where(inside, roots.real, 0.)])
    kinetic = poly.polyval(bend, k.T[:, :, None], tensor=False)
    potential = poly.polyval(bend, v.T[:, :, None], tensor=False)
    ok = (kinetic > 0) & (potential < 0)
    size = np.sqrt(kinetic/(3*np.where(ok, -potential, 1.)))
    actions = np.where(ok, (8*pi/3)*kinetic*size, np.inf)
    best = (np.arange(len(alpha)), actions.argmin(axis=1))
    return actions[best], bend[best]


def _center_seed(gamma, eta, epsilon):
    """One fixed scan and a single parabolic interpolation in asinh(alpha)."""
    grid = np.linspace(np.arcsinh(-9.), np.arcsinh(max(25., 16./epsilon)), 58)
    actions, bends = _seed_actions(np.sinh(grid), gamma, eta, epsilon)
    local = ((actions[1:-1] <= actions[:-2]) & (actions[1:-1] <= actions[2:])
             & np.isfinite(actions[1:-1]))
    indices = np.flatnonzero(local)+1
    if not len(indices):
        raise _ConstructionError("center_seed", "No interior seed minimum with K > 0 and W < 0")
    logs = np.log(actions[indices[:, None] + np.arange(-1, 2)])
    good = np.isfinite(logs).all(axis=1)
    left, mid, right = logs[good].T
    curvature = left - 2*mid + right
    shift = np.zeros(len(indices))
    shift[good] = np.divide(left-right, 2*curvature, out=np.zeros_like(left),
                            where=curvature > 0)
    trial = np.sinh(grid[indices]+(grid[1]-grid[0])*np.clip(shift, -1, 1))
    values, trial_bends = _seed_actions(trial, gamma, eta, epsilon)
    candidates = np.r_[actions[indices], values]
    j = np.argmin(candidates)
    if min(actions[0], actions[-1]) < candidates[j]:
        raise _ConstructionError("center_seed_edge", "The seed minimum is outside the amplitude grid")
    return (np.r_[np.sinh(grid[indices]), trial][j],
            np.r_[bends[indices], trial_bends][j])


def _center_profiles(alpha, bend):
    """Center-normalized H and 1-Sigma, their x derivatives, and integration weights."""
    wall = max(0., alpha + log(2))
    breaks = np.unique([0., max(0., wall-8), wall, wall+8, wall+36])
    nodes, weights = _gauss_rule(64)
    half = np.diff(breaks)[:, None]/2
    x = (breaks[:-1, None]+half*(1+nodes)).ravel()
    weight = (half*weights).ravel()*x*x
    sn, cs = _sin_cos_theta(alpha - _log_cosh(x))
    s0, c0 = _sin_cos_theta(np.asarray(alpha))
    f0 = s0*(1-bend*c0**2)
    q0 = s0**2*(1/(1+c0) + bend*c0)
    tp = -sn*cs*np.tanh(x)
    u = np.array([sn*(1-bend*cs**2)/f0, sn**2*(1/(1+cs)+bend*cs)/q0])
    up = np.array([cs*(1+2*bend-3*bend*cs**2)*tp/f0,
                   sn*(1+2*bend-3*bend*sn**2)*tp/q0])
    return weight, u, up, (f0, q0)


def _unit_roots(polynomial):
    coeff = polynomial.coef
    norm = np.max(abs(coeff))
    if not norm:
        return []
    roots = Polynomial(coeff/norm).trim(1.e-13).roots()
    return [min(1., z.real) for z in roots if abs(z.imag) < 2.e-7 and 0 < z.real <= 1+2.e-8]


def _center_amplitudes(gamma, eta, d, weight, u, up, seed):
    """Solve for X=H(0)^2 and b=1-Sigma(0), including the two allowed faces."""
    f, q = u
    fp, qp = up
    fh, qs, f2, f4, q2, q3, q4, f2q, f2q2 = weight @ np.column_stack(
        (fp**2, qp**2, f**2, f**4, q**2, q**3, q**4, f**2*q, f**2*q*q))
    kh, ks = .5*(1+d)/gamma*fh, .5*qs
    p = .25*(1+d)**2*f4
    s = .5*(1+d)*Polynomial([(eta-d)*f2, -2*(1+eta)*f2q, (1+eta)*f2q2])
    t = Polynomial([0., 0., q2, -q3, q4/4])
    b = Polynomial([0., 1.])
    numer = kh*t.deriv()-2*ks*b*s
    denom = 4*ks*p*b-kh*s.deriv()
    linear = 2*(kh*s-ks*p*b*b)
    const = 3*kh*t-ks*b*b*s
    eq = kh*p*numer*numer + linear*numer*denom + const*denom*denom
    # denom > 0 for 0 < b <= 1. Divide out the forbidden root b=0.
    candidates = [(seed[0]**2, seed[1]), (1., 1.)]
    candidates.extend((numer(r)/denom(r), r) for r in _unit_roots(Polynomial(eq.coef[1:])))
    candidates.extend((x, 1.) for x in _unit_roots(Polynomial([const(1.), linear(1.), kh*p])))
    edge = 6*ks*b*(p+s+t) - (kh+ks*b*b)*(s.deriv()+t.deriv())
    candidates.extend((1., r) for r in _unit_roots(edge))
    best = None
    for x, r in candidates:
        if not (0 < x <= 1+2.e-8 and 0 < r <= 1+2.e-8):
            continue
        x, r = min(1., x), min(1., r)
        k, w = kh*x+ks*r*r, p*x*x+s(r)*x+t(r)
        core = (r*(2-r))**2/4 + (1+d)*x*((1+d)*(x-2)/4 + (1+eta)*(1-r)**2/2)
        if k <= 0 or w >= 0 or core >= 0:
            continue
        score = k*sqrt(-k/(3*w))
        if best is None or score < best[0]:
            best = (score, sqrt(x), r)
    if best is None:
        raise _ConstructionError("center_amplitudes", "No physical center with W < 0 and U(0) < 0")
    return best[1:]


def _center_action(potential, shape):
    """Independent-center estimate with two prescribed wall deformations."""
    g, e, d = shape["gamma"], shape["eta"], shape["d"]
    alpha, bend = _center_seed(g, e, shape["epsilon"])
    w, u, up, seed = _center_profiles(alpha, bend)
    a, b = _center_amplitudes(g, e, d, w, u, up, seed)
    amp = np.array([potential.v*a, -b])[:, None]
    h, s = amp*u + np.array([[0.], [1.]])
    hp, sp = amp*up
    du = (s-1)*(s+1)
    K = .5*(w @ (hp*hp+sp*sp))
    W = w @ (.25*du**2+.5*g*h**2*(e-d+(1+e)*du)+.25*g*g*h**4)
    if K <= 0 or W >= 0:
        raise _ConstructionError("center_scale", "The independent-center scale requires K > 0 and W < 0")
    # The wall modes are ordered a_f, a_q, b_f, b_q.
    u1, up1 = u*(1-u), up*(1-2*u)
    shifts = np.vstack((amp*u1, amp*u1*(2*u-1)))
    derivs = np.vstack((amp*up1, amp*up*(6*u1-1)))
    ind = np.arange(4) % 2
    gh, gs = potential.gradient(h, s)
    hh, hs, ss = potential.hessian(h, s)
    dK = ((np.array([hp, sp])[ind]*derivs) @ w)/K
    dW = ((np.array([gh, gs])[ind]*shifts) @ w)/W
    d2K = ((derivs*w) @ derivs.T)*(ind[:, None] == ind[None, :])/K
    d2W = np.array([[w @ (shifts[i]*shifts[j]*(hh, hs, ss)[ind[i]+ind[j]])
                     for j in range(4)] for i in range(4)])/W
    grad = 1.5*dK - .5*dW
    hess = 1.5*(d2K-np.outer(dK, dK)) - .5*(d2W-np.outer(dW, dW))

    def trial(n):
        matrix = hess[:n, :n]
        direction = np.zeros(4)
        if np.linalg.eigvalsh(matrix)[0] > 1.e-12:
            direction[:n] = -np.linalg.solve(matrix, grad[:n])
        else:
            direction[:n] = -grad[:n]
        norm = np.max(np.abs(direction.reshape(2, 2)).sum(axis=0))
        if norm < 1.e-13:
            return (8*pi/3)*K*sqrt(-K/(3*W)), sqrt(-K/(3*W)), np.zeros(4)
        direction /= norm
        dh, ds = (direction[:, None]*shifts).reshape(2, 2, -1).sum(axis=0)
        k = [K, K*(dK @ direction), .5*K*(direction @ d2K @ direction)]
        cubic = g*g*h*dh**3+s*ds**3+g*(1+e)*dh*ds*(h*ds+s*dh)
        quartic = .25*((g*dh*dh+ds*ds)**2+2*g*e*dh**2*ds**2)
        v = [W, W*(dW @ direction), .5*W*(direction @ d2W @ direction), w @ cubic, w @ quartic]
        eq = poly.polysub(3*poly.polymul(poly.polyder(k), v), poly.polymul(k, poly.polyder(v)))
        roots = poly.polyroots(eq)
        inside = (abs(roots.imag) < 1.e-7) & (roots.real > 0) & (roots.real < 1)
        t = np.r_[0., 1., roots.real[inside]]
        kt, wt = poly.polyval(t, k), poly.polyval(t, v)
        good = (wt < 0) & (kt > 0)
        length = np.sqrt(-kt[good]/(3*wt[good]))
        actions = (8*pi/3)*kt[good]*length
        j = actions.argmin()
        return actions[j], length[j], t[good][j]*direction

    action, length, coeff = min(trial(2), trial(4), key=lambda x: x[0])
    return float(action), {
        "alpha": float(alpha), "bend": float(bend), "L_dimensionless": float(length),
        "h_center_over_v": float(a), "s_center_over_w": float(1-b),
        "wall_a_h": float(coeff[0]), "wall_a_s": float(coeff[1]),
        "wall_b_h": float(coeff[2]), "wall_b_s": float(coeff[3]),
    }


def _smoothstep(t):
    t = min(1., max(0., t))
    return t*t*(3-2*t)


def _matched_moment(potential, shape):
    """Match the moment action to the universal soft expansion at small xi."""
    g, eta = shape["gamma"], shape["eta"]
    mass_sq = g*(eta-shape["d"])
    xi = (1+eta)**2*mass_sq/(eta*(2+eta))
    weight = _smoothstep((.02-xi)/.01)
    soft = 18.897251302220496*sqrt(mass_sq)/(g*g*eta*(2+eta))*(1+5.153124626350245*xi)
    if weight == 1.:
        action, diagnostics = soft, {}
    else:
        raw, diagnostics = _moment_action(potential, shape, soft_weight_power=1.5)
        action = (1-weight)*raw + weight*soft
        diagnostics["soft_weight_power"] = 1.5
    diagnostics.update(xi=xi, endpoint_weight=weight)
    return action, diagnostics


def _estimate_reduced(potential, shape, branch):
    """Interpolate actions in narrow overlap strips on the low-epsilon side."""
    g, eta, eps, _ = _domain_values(shape)
    if branch == "center":
        return _center_action(potential, shape)
    if branch == "conic":
        action, diag = _conic_action(potential, shape)
        if not (.35 < g < 2. and eta <= 2.5 and .39 < eps < .4):
            return action, diag
        weight = _smoothstep((eps-.39)/.01)
        next_action = _matched_moment if eta < .8 else _center_action
    elif branch == "moment":
        if g > 1.5 and eta > .7 and eps == .8:
            action, diag = _center_action(potential, shape)
            diag["transition_weight"] = 1.
            return action, diag
        action, diag = _matched_moment(potential, shape)
        if not (g > 1.5 and eta > .7 and .79 < eps < .8):
            return action, diag
        weight = _smoothstep((eps-.79)/.01)
        next_action = _center_action
    else:
        raise _ConstructionError("unknown_branch", "No estimator branch applies")
    other, _ = next_action(potential, shape)
    diag["transition_weight"] = weight
    return (1-weight)*action + weight*other, diag


def estimate_quartic_action(
    a_h: float,
    a_s: float,
    lambda_h: float,
    lambda_s: float,
    lambda_hs: float,
    *,
    temperature: float | None = None,
    source: str = "free",
) -> ActionEstimate:
    """Estimate the action from the five independent quartic coefficients.

    In the four-dimensional thermal convention the returned ``action`` is
    ``S3``.  If ``temperature`` is supplied, ``s3_over_t`` is also returned.
    For dimensionally reduced three-dimensional inputs, ``action`` is already
    the dimensionless exponent ``B`` and ``temperature`` should be omitted.
    """

    parameters = QuarticParameters(a_h, a_s, lambda_h, lambda_s, lambda_hs)
    shape, branch, failures = _validate_quartic(parameters)
    if temperature is not None and (not np.isfinite(temperature) or temperature <= 0.0):
        failures.append(
            FailedCondition(
                "invalid_temperature",
                "temperature must be a finite positive number",
                float(temperature),
                "T > 0",
                "input",
            )
        )
    if failures:
        return ActionEstimate(
            False, None, None, branch, tuple(failures), shape, parameters, source, {}
        )

    potential = _dimensionless_potential(shape)
    try:
        reduced_action, diagnostics = _estimate_reduced(potential, shape, branch)
        if not np.isfinite(reduced_action) or reduced_action <= 0.:
            raise _ConstructionError("nonpositive_action", "The estimated action must be positive and finite")
    except (np.linalg.LinAlgError, FloatingPointError, OverflowError, ZeroDivisionError) as error:
        failure = FailedCondition("numerical_construction", f"Numerical construction failed ({error})")
        return ActionEstimate(False, None, None, branch, (failure,), shape, parameters, source, {})
    except _ConstructionError as error:
        return ActionEstimate(
            False,
            None,
            None,
            branch,
            (error.failure,),
            shape,
            parameters,
            source,
            {},
        )

    action = sqrt(a_s) / lambda_s * reduced_action
    exponent = action / temperature if temperature is not None else None
    diagnostics = {"reduced_action": reduced_action, **diagnostics}
    return ActionEstimate(
        True,
        action,
        exponent,
        branch,
        (),
        shape,
        parameters,
        source,
        diagnostics,
    )


def estimate_ssm_action(
    m_s: float,
    lambda_s: float,
    lambda_hs: float,
    temperature: float,
    *,
    v_0: float = 246.0,
    m_h: float = 125.1,
    g: float = 0.653,
    g_prime: float = 0.358,
    y_t: float = 0.995,
    require_history: bool = True,
) -> ActionEstimate:
    """Estimate ``S3`` and ``S3/T`` for the paper's Z2 singlet model."""

    model = SSMParameters(
        m_s, lambda_s, lambda_hs, temperature, v_0, m_h, g, g_prime, y_t
    )
    failures: list[FailedCondition] = []
    for name, value in asdict(model).items():
        _finite_positive(name, value, failures)
    if failures:
        return ActionEstimate(
            False, None, None, None, tuple(failures), {}, None, "ssm", {}
        )

    lambda_h = m_h**2 / (2.0 * v_0**2)
    mu_h_sq = m_h**2 / 2.0
    mu_s_sq = lambda_hs * v_0**2 / 2.0 - m_s**2
    c_h = (
        (3.0 * g**2 + g_prime**2) / 16.0
        + lambda_h / 2.0
        + y_t**2 / 4.0
        + lambda_hs / 24.0
    )
    c_s = lambda_hs / 6.0 + lambda_s / 4.0
    if require_history:
        history_checks = [
            (
                mu_s_sq > 0.0,
                "ssm_singlet_mass",
                "The zero-temperature parameters do not support the required singlet-phase thermal history",
                mu_s_sq,
                "mu_s^2 > 0",
            ),
            (
                lambda_hs > 2.0 * sqrt(lambda_h * lambda_s),
                "ssm_barrier",
                "The mixed coupling is too small to form a barrier between the two axis phases",
                lambda_hs,
                "lambda_hs > 2 sqrt(lambda_h lambda_s)",
            ),
            (
                mu_s_sq / c_s > mu_h_sq / c_h,
                "ssm_phase_order",
                "The singlet direction does not become unstable first during cooling",
                mu_s_sq / c_s - mu_h_sq / c_h,
                "mu_s^2/c_s > mu_h^2/c_h",
            ),
            (
                mu_s_sq / sqrt(lambda_s) < mu_h_sq / sqrt(lambda_h),
                "ssm_zero_temperature_vacuum",
                "The Higgs-axis vacuum is not the deeper vacuum at zero temperature",
                mu_s_sq / sqrt(lambda_s) - mu_h_sq / sqrt(lambda_h),
                "mu_s^2/sqrt(lambda_s) < mu_h^2/sqrt(lambda_h)",
            ),
        ]
        failures.extend(
            FailedCondition(
                code,
                message,
                float(value),
                requirement,
                "thermal_history",
            )
            for passed, code, message, value, requirement in history_checks
            if not passed
        )
    if failures:
        return ActionEstimate(
            False, None, None, None, tuple(failures), {}, None, "ssm", {}
        )

    a_h = mu_h_sq - c_h * temperature**2
    a_s = mu_s_sq - c_s * temperature**2
    result = estimate_quartic_action(
        a_h,
        a_s,
        lambda_h,
        lambda_s,
        lambda_hs,
        temperature=temperature,
        source="ssm",
    )
    diagnostics = {
        "mu_h_sq": mu_h_sq,
        "mu_s_sq": mu_s_sq,
        "c_h": c_h,
        "c_s": c_s,
        **result.diagnostics,
    }
    return ActionEstimate(
        result.valid,
        result.action,
        result.s3_over_t,
        result.branch,
        result.failures,
        result.shape,
        result.coefficients,
        "ssm",
        diagnostics,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="2FAST.py",
        description="Non-iterative semianalytic action estimator for two-field quartic potentials",
    )
    subparsers = parser.add_subparsers(dest="input_type", required=True)

    free = subparsers.add_parser(
        "free", help="use five independent potential coefficients"
    )
    free.add_argument("--a-h", type=float, required=True)
    free.add_argument("--a-s", type=float, required=True)
    free.add_argument("--lambda-h", type=float, required=True)
    free.add_argument("--lambda-s", type=float, required=True)
    free.add_argument("--lambda-hs", type=float, required=True)
    free.add_argument("--temperature", type=float)
    free.add_argument("--json", action="store_true")

    ssm = subparsers.add_parser(
        "ssm", help="use parameters of the Z2-symmetric singlet model"
    )
    ssm.add_argument("--m-s", type=float, required=True)
    ssm.add_argument("--lambda-s", type=float, required=True)
    ssm.add_argument("--lambda-hs", type=float, required=True)
    ssm.add_argument("--temperature", type=float, required=True)
    ssm.add_argument("--ignore-history", action="store_true")
    ssm.add_argument("--json", action="store_true")
    return parser


def _print_human(result: ActionEstimate) -> None:
    print(f"All conditions satisfied: {'yes' if result.valid else 'no'}")
    if result.shape:
        values = ", ".join(
            f"{name}={value:.8g}" for name, value in result.shape.items()
        )
        print(f"Shape parameters: {values}")
    if result.branch:
        print(f"Estimator branch: {result.branch}")
    if result.valid:
        print(f"S = {result.action:.12g}")
        if result.s3_over_t is not None:
            print(f"S3/T = {result.s3_over_t:.12g}")
        return

    print("Failed conditions:")
    for failure in result.failures:
        detail = (
            f", value={failure.value:.8g}" if failure.value is not None else ""
        )
        required = f", requires {failure.requirement}" if failure.requirement else ""
        print(
            f"- [{failure.stage}/{failure.code}] "
            f"{failure.message}{detail}{required}"
        )


def main() -> None:
    arguments = _parser().parse_args()
    if arguments.input_type == "free":
        result = estimate_quartic_action(
            arguments.a_h,
            arguments.a_s,
            arguments.lambda_h,
            arguments.lambda_s,
            arguments.lambda_hs,
            temperature=arguments.temperature,
        )
    else:
        result = estimate_ssm_action(
            arguments.m_s,
            arguments.lambda_s,
            arguments.lambda_hs,
            arguments.temperature,
            require_history=not arguments.ignore_history,
        )

    if arguments.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        _print_human(result)


if __name__ == "__main__":
    main()
