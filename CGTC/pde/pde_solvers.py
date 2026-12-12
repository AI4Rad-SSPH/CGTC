"""Independent periodic PDE trajectories; no learned labels or copied solutions.

Numerical reference: Kassam & Trefethen (2005), DOI 10.1137/S1064827502410633.
ETDRK4 is implemented from its equations, with contour-stabilized coefficients.
All solver arithmetic is float64/complex128. Exported queries are float32.
"""

from __future__ import annotations

import numpy as np

TASKS = ("advection", "reaction_diffusion", "burgers", "allen_cahn")
MASTER_SEED = 20261026
CONDITION_NAMES = tuple(
    [f"initial_sin_{k}" for k in range(1, 5)]
    + [f"initial_cos_{k}" for k in range(1, 5)]
    + ["advection_speed", "diffusion", "reaction_rate"]
)
EQUATIONS = {
    "advection": "u_t + c*u_x = 0",
    "reaction_diffusion": "u_t - nu*u_xx + rho*u = 0",
    "burgers": "u_t + u*u_x - nu*u_xx = 0",
    "allen_cahn": "u_t - epsilon*u_xx + kappa*(u^3-u) = 0",
}
PARAMETER_RANGES = {
    "advection": {"advection_speed": [0.5, 2.0]},
    "reaction_diffusion": {"diffusion": [0.005, 0.05], "reaction_rate": [0.2, 1.2]},
    "burgers": {"diffusion": [0.01, 0.1]},
    "allen_cahn": {"diffusion": [0.001, 0.01], "reaction_rate": [1.0, 5.0]},
}


def make_conditions(task, case_ids, seed=MASTER_SEED):
    """One independent initial-condition/parameter draw per case, not per seed."""
    if task not in TASKS:
        raise ValueError(task)
    result = []
    for case_id in case_ids:
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, TASKS.index(task), int(case_id)])
        )
        raw = rng.normal(size=(2, 4)) / np.arange(1, 5)[None, :] ** 2
        amplitude = rng.uniform(0.3, 0.9)
        raw *= amplitude / np.sqrt((raw**2).sum(axis=0)).sum()
        condition = np.zeros(11, dtype=np.float64)
        condition[:8] = raw.reshape(-1)
        for name, (low, high) in PARAMETER_RANGES[task].items():
            condition[CONDITION_NAMES.index(name)] = rng.uniform(low, high)
        result.append(condition)
    return np.asarray(result, dtype=np.float64).reshape(-1, 11)


def initial_field(conditions, x):
    conditions = np.atleast_2d(conditions)
    x = np.asarray(x)
    phase = np.pi * np.arange(1, 5)[:, None] * x.reshape(1, -1)
    return conditions[:, :4] @ np.sin(phase) + conditions[:, 4:8] @ np.cos(phase)


def analytic_solution(task, conditions, x, t):
    """Return B×Nx×Nt for either linear equation, including each full IC."""
    c = np.atleast_2d(conditions)
    x = np.asarray(x)
    t = np.asarray(t)
    k = np.arange(1, 5)[None, :, None, None]
    phase = np.pi * k * x[None, None, :, None]
    if task == "advection":
        phase = phase - np.pi * k * c[:, 8, None, None, None] * t[None, None, None, :]
        envelope = 1.0
    elif task == "reaction_diffusion":
        envelope = np.exp(
            -(c[:, 9, None, None, None] * (np.pi * k) ** 2 + c[:, 10, None, None, None])
            * t[None, None, None, :]
        )
    else:
        raise ValueError(task)
    return (
        (c[:, :4, None, None] * np.sin(phase) + c[:, 4:8, None, None] * np.cos(phase))
        * envelope
    ).sum(axis=1)


def etd_coefficients(linear, step, contour_points=32):
    """Stable real-diagonal ETDRK4 coefficients; half-circle quadrature."""
    linear = np.asarray(linear, dtype=np.float64)
    roots = np.exp(1j * np.pi * (np.arange(contour_points) + 0.5) / contour_points)
    z = step * linear[..., None] + roots
    exp = np.exp(z)
    q = step * np.real(np.mean(np.expm1(z / 2) / z, axis=-1))
    f1 = step * np.real(np.mean((-4 - z + exp * (4 - 3 * z + z * z)) / z**3, axis=-1))
    f2 = step * np.real(np.mean((2 + z + exp * (-2 + z)) / z**3, axis=-1))
    f3 = step * np.real(np.mean((-4 - 3 * z - z * z + exp * (4 - z)) / z**3, axis=-1))
    return np.exp(step * linear), np.exp(step * linear / 2), q, f1, f2, f3


def numerical_solution(
    task, conditions, *, nx=512, times=None, substeps=8, initial_override=None
):
    """Periodic Fourier pseudo-spectral spatial solve, vectorized across cases.

    Quadratic/cubic nonlinearities use two-thirds/one-half cutoffs; the
    solution is never manufactured from an analytic field for nonlinear PDEs.
    The numerical quality gate compares against nx=1024,half time step.
    """
    if task not in ("burgers", "allen_cahn"):
        raise ValueError(task)
    if nx % 64:
        raise ValueError("reference nx must be a multiple of 64")
    times = np.linspace(0, 1, 64) if times is None else np.asarray(times, dtype=float)
    if (
        len(times) < 2
        or times[0] != 0
        or not np.allclose(np.diff(times), times[1] - times[0])
    ):
        raise ValueError("uniform output times starting at zero required")
    condition = np.atleast_2d(conditions)
    x = np.linspace(-1, 1, nx, endpoint=False)
    initial = (
        initial_field(condition, x)
        if initial_override is None
        else np.asarray(initial_override)
    )
    if initial.shape != (len(condition), nx):
        raise ValueError("initial shape differs")
    wave = 2 * np.pi * np.fft.fftfreq(nx, d=2 / nx)
    linear = -condition[:, 9, None] * wave[None, :] ** 2
    if task == "allen_cahn":
        linear = linear + condition[:, 10, None]
    h = (times[1] - times[0]) / substeps
    e, e2, q, f1, f2, f3 = etd_coefficients(linear, h)
    cutoff = np.abs(np.fft.fftfreq(nx) * nx) < nx / (3 if task == "burgers" else 4)

    def nonlinear(v):
        u = np.fft.ifft(v, axis=-1).real
        if task == "burgers":
            out = -0.5j * wave[None, :] * np.fft.fft(u * u, axis=-1)
        else:
            out = -condition[:, 10, None] * np.fft.fft(u**3, axis=-1)
        return out * cutoff[None, :]

    v = np.fft.fft(initial, axis=-1)
    result = np.empty((len(condition), nx, len(times)), dtype=np.float64)
    result[:, :, 0] = initial
    for output in range(1, len(times)):
        for _ in range(substeps):
            nv = nonlinear(v)
            a = e2 * v + q * nv
            na = nonlinear(a)
            b = e2 * v + q * na
            nb = nonlinear(b)
            c = e2 * a + q * (2 * nb - nv)
            nc = nonlinear(c)
            v = e * v + f1 * nv + 2 * f2 * (na + nb) + f3 * nc
        result[:, :, output] = np.fft.ifft(v, axis=-1).real
        if not np.isfinite(result[:, :, output]).all():
            raise FloatingPointError("nonfinite reference solution")
    if np.max(np.abs(result)) > 1.05:
        raise FloatingPointError("maximum principle violation; inspect solver")
    return result


def solution_queries(task, conditions, *, nx=512, substeps=8):
    x = np.linspace(-1, 1, 64, endpoint=False)
    t = np.linspace(0, 1, 64)
    if task in ("advection", "reaction_diffusion"):
        values = analytic_solution(task, conditions, x, t)
    else:
        values = numerical_solution(
            task, conditions, nx=nx, times=t, substeps=substeps
        )[:, :: nx // 64, :]
    if values.shape != (len(conditions), 64, 64):
        raise AssertionError(values.shape)
    return values


def numerical_quality(task, probe_ids=(0, 1, 2, 399, 400, 499), seed=MASTER_SEED):
    """Base/finer comparison on predeclared IDs, independent of model scores."""
    conditions = make_conditions(task, probe_ids, seed)
    # Include both diffusion endpoints instead of hoping random probes cover them.
    conditions[0, 9] = PARAMETER_RANGES[task]["diffusion"][0]
    conditions[1, 9] = PARAMETER_RANGES[task]["diffusion"][1]
    if task == "allen_cahn":
        conditions[:2, 10] = PARAMETER_RANGES[task]["reaction_rate"][1]
    coarse = solution_queries(task, conditions, nx=512, substeps=8)
    fine = solution_queries(task, conditions, nx=1024, substeps=16)
    error = np.linalg.norm(
        (coarse - fine).reshape(len(conditions), -1), axis=1
    ) / np.linalg.norm(fine.reshape(len(conditions), -1), axis=1)
    report = {
        "probe_ids": list(probe_ids),
        "probe_conditions": conditions.tolist(),
        "base_spatial_grid": 512,
        "base_substeps_per_output": 8,
        "fine_spatial_grid": 1024,
        "fine_substeps_per_output": 16,
        "relative_l2_per_probe": error.tolist(),
        "maximum_relative_l2": float(error.max()),
        "acceptance_limit": 1e-3,
        "status": "passed" if error.max() <= 1e-3 else "failed",
    }
    if report["status"] != "passed":
        raise ArithmeticError("PDE reference convergence failed: " + str(report))
    return report
