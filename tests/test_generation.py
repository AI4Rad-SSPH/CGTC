import numpy as np
import pytest

from CGTC.pde.pde_solvers import (
    TASKS,
    analytic_solution,
    initial_field,
    make_conditions,
    numerical_solution,
    solution_queries,
)


@pytest.mark.parametrize("task", TASKS)
def test_independent_conditions_and_exact_initial_labels(task):
    conditions = make_conditions(task, range(8))
    np.testing.assert_array_equal(conditions, make_conditions(task, range(8)))
    assert np.unique(conditions, axis=0).shape[0] == 8
    values = solution_queries(task, conditions, nx=128, substeps=4)
    assert values.shape == (8, 64, 64) and np.isfinite(values).all()
    np.testing.assert_allclose(
        values[:, :, 0],
        initial_field(conditions, np.linspace(-1, 1, 64, endpoint=False)),
        atol=1e-12,
    )


def test_linear_exact_solutions_satisfy_equations():
    x = np.linspace(-1, 1, 48, endpoint=False)
    times = np.array([0.25, 0.5, 0.75])
    h = 1e-5
    for task in ["advection", "reaction_diffusion"]:
        c = make_conditions(task, [1, 2])
        u = analytic_solution(task, c, x, times)
        ut = (
            analytic_solution(task, c, x, times + h)
            - analytic_solution(task, c, x, times - h)
        ) / (2 * h)
        ux = (
            analytic_solution(task, c, x + h, times)
            - analytic_solution(task, c, x - h, times)
        ) / (2 * h)
        uxx = (
            analytic_solution(task, c, x + h, times)
            - 2 * u
            + analytic_solution(task, c, x - h, times)
        ) / (h * h)
        residual = (
            ut + c[:, 8, None, None] * ux
            if task == "advection"
            else ut - c[:, 9, None, None] * uxx + c[:, 10, None, None] * u
        )
        assert np.max(np.abs(residual)) < 1e-6


def test_allen_cahn_uniform_nonlinear_ode_reference():
    c = make_conditions("allen_cahn", [0])
    c[0, 10] = 3.0
    value = 0.25
    times = np.linspace(0, 1, 64)
    out = numerical_solution(
        "allen_cahn",
        c,
        nx=64,
        times=times,
        substeps=4,
        initial_override=np.full((1, 64), value),
    )
    expected = value / np.sqrt(
        value**2 + (1 - value**2) * np.exp(-2 * c[0, 10] * times)
    )
    np.testing.assert_allclose(
        out[0], np.broadcast_to(expected, out[0].shape), rtol=2e-8, atol=2e-8
    )


def test_burgers_conserves_spatial_mean():
    c = make_conditions("burgers", [3])
    u = numerical_solution("burgers", c, nx=128, substeps=4)
    np.testing.assert_allclose(u.mean(axis=1), 0, atol=1e-12)


def test_case_has4096_aligned_fully_labeled_queries():
    from CGTC.pde.build_dataset import case_arrays

    task = "advection"
    condition = make_conditions(task, [7])[0]
    truth = solution_queries(task, condition[None])[0]
    data = case_arrays(task, 7, condition, truth)
    assert data["coordinates"].shape == (4096, 3) and data["labels"].shape == (4096, 1)
    assert data["label_mask"].all() and data["label_mask"].sum() == 4096
    np.testing.assert_array_equal(np.sort(data["grid_index"]), np.arange(4096))
    np.testing.assert_array_equal(
        data["labels"][np.argsort(data["grid_index"])].reshape(64, 64),
        truth.astype("float32"),
    )
    # The supplied known initial field is independent of each query's future time.
    restored = data["initial_values"][np.argsort(data["grid_index"])].reshape(64, 64)
    np.testing.assert_array_equal(
        restored, np.broadcast_to(restored[:, 0, None], (64, 64))
    )


def test_seeded_train_val_does_not_touch_independent_test():
    from CGTC.pde.build_dataset import split_lists

    first = split_lists(range(400), 2025)
    second = split_lists(range(400), 2026)
    assert (len(first["train"]), len(first["val_select"])) == (320, 80)
    assert not (set(first["train"]) & set(first["val_select"]))
    assert set(first["train"] + first["val_select"]) == set(range(400))
    assert first != second and first == split_lists(range(400), 2025)
