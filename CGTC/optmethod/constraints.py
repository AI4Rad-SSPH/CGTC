"""Paper-specific constraint rules; NMT and PID constrain DIFFERENT losses."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class NMT:
    """NMT Algorithm1 with its mandatory normalized primal direction.

    min auxiliary subject to primary<=reference. ``project_dual=False`` keeps
    the published Algorithm1 dual update. Optional nonnegative projection is
    exposed and must be labeled as an implementation variant, never hidden.
    The reference must be measured on the declared training objective at the
    shared anchor; this class does not assert that the anchor is an optimum.
    """

    reference_loss: float
    dual_lr: float = 0.01
    multiplier: float = 1.0
    project_dual: bool = False

    def direction(self, primary, auxiliary):
        if not math.isfinite(self.multiplier) or 1 + self.multiplier <= 0:
            raise FloatingPointError(
                "NMT multiplier gives nonpositive rescaling denominator"
            )
        return (auxiliary + self.multiplier * primary) / (1 + self.multiplier)

    def observe(self, primary_loss):
        self.multiplier += self.dual_lr * (float(primary_loss) - self.reference_loss)
        if self.project_dual:
            self.multiplier = max(0.0, self.multiplier)
        return self.multiplier


@dataclass
class DPM:
    """Dynamic Pulling Method Eqs5–9, including all three branches."""

    epsilon: float = 0.01
    delta: float = 0.001
    inflation: float = 1.001

    def __post_init__(self):
        if self.epsilon < 0 or self.delta <= 0 or self.inflation <= 1:
            raise ValueError("DPM needs epsilon>=0, delta>0 and inflation>1")

    def direction(self, primary, physics, residual):
        if not math.isfinite(float(residual)) or not math.isfinite(self.delta):
            raise FloatingPointError("DPM nonfinite residual or pulling state")
        if residual <= self.epsilon:
            direction = primary.clone()
        elif primary @ physics >= 0:
            direction = primary + physics
        else:
            total = primary + physics
            square = physics.square().sum()
            # A nonzero primary/physics conflict implies nonzero physics norm.
            direction = total + (self.delta - total @ physics) / square * physics
        self.delta = (
            self.delta * self.inflation
            if residual > self.epsilon
            else self.delta / self.inflation
        )
        if not math.isfinite(self.delta):
            raise FloatingPointError(
                "DPM delta overflow; change must be declared, not silently clipped"
            )
        return direction


@dataclass
class PIDLagrangian:
    """Stooke Algorithm2; min primary subject to physics<=bound in this transfer.

    Previous cost starts at0 exactly as in Algorithm2. The primal rescaling
    1/(1+lambda) is performed by the engine. This is distinct from log-PID.
    """

    bound: float = 0.01
    kp: float = 0.1
    ki: float = 0.01
    kd: float = 0.01
    integral: float = 0.0
    previous_cost: float = 0.0
    multiplier: float = 0.0

    def __post_init__(self):
        if self.bound < 0 or min(self.kp, self.ki, self.kd) < 0:
            raise ValueError("PID-Lagrangian bound/gains must be nonnegative")

    def observe(self, cost):
        cost = float(cost)
        if not math.isfinite(cost):
            raise FloatingPointError("nonfinite cost")
        delta = cost - self.bound
        derivative = max(0.0, cost - self.previous_cost)
        self.integral = max(0.0, self.integral + delta)
        self.multiplier = max(
            0.0, self.kp * delta + self.ki * self.integral + self.kd * derivative
        )
        self.previous_cost = cost
        return self.multiplier

    def direction(self, primary, physics, gradient_normalization=False):
        beta = 1.0
        if gradient_normalization:
            beta = primary.norm() / physics.norm().clamp_min(1e-12)
        return (primary + self.multiplier * beta * physics) / (1 + self.multiplier)
