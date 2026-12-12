"""Task-transfer defaults, distinct from claims about original paper tuning.

The runner exports resolved options and controller settings to configuration.json.
"""

DEFAULTS = {
    "sup": {},
    "fixed": {"weight": 0.05},
    "adaptive": {
        "weight": 0.05,
        "target": 0.1,
        "tolerance": 0.2,
        "up_rate": 1.08,
        "down_rate": 0.97,
        "weight_min": 0.001,
        "weight_max": 0.08,
    },
    "uncertainty": {},
    "famo": {"gamma": 0.01, "weight_lr": 0.025, "famo_max_norm": 1.0},
    "gradnorm": {"alpha": 1.5, "weight_lr": 0.025},
    "pcgrad": {},
    "cagrad": {"alpha": 0.5, "rescale": 1},
    "soap": {
        "weight": 1.0,
        "soap": {
            "betas": (0.95, 0.95),
            "shampoo_beta": -1,
            "eps": 1e-8,
            "precondition_frequency": 10,
            "max_precond_dim": 10000,
            "merge_dims": False,
            "precondition_1d": False,
            "normalize_grads": False,
            "data_format": "channels_first",
            "correct_bias": True,
        },
    },
    "config": {},
    "dcgd": {"dcgd_variant": "center"},
    "cgtc": {"pid": True, "cgtc_overrides": {}},
    "nmt": {"dual_lr": 0.01, "multiplier": 1.0, "project_dual": False},
    "du": {},
    "dpm": {"epsilon": 0.01, "pull_delta": 0.001, "inflation": 1.001},
    "pid_lagrangian": {
        "bound": 0.01,
        "kp": 0.1,
        "ki": 0.01,
        "kd": 0.01,
        "gradient_normalization": False,
        "control_cadence": "step",
    },
}
