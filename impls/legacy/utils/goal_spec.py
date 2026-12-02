"""Single source of truth for physical Ant goals and frozen preprocessing."""
from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class GoalSpec:
    xy: float = 0.5
    height: float = 0.1
    orientation: float = np.pi / 12
    joints: float = 0.2
    linear_velocity: float = 0.5
    angular_velocity: float = 1.0
    joint_velocity: float = 2.0
    quaternion_min_norm: float = 1e-6

    def to_dict(self):
        return asdict(self)


def errors(state, goal, xp=np):
    s, g = xp.asarray(state), xp.asarray(goal)
    dot = xp.abs(xp.sum(s[..., 3:7] * g[..., 3:7], axis=-1))
    ns = xp.linalg.norm(s[..., 3:7], axis=-1)
    ng = xp.linalg.norm(g[..., 3:7], axis=-1)
    angle = 2 * xp.arccos(xp.clip(dot / xp.maximum(ns * ng, 1e-12), 0, 1))
    # Ant joints are limited hinges; raw angular difference preserves their
    # physical range rather than identifying configurations separated by 2pi.
    return xp.stack([
        xp.linalg.norm(s[..., :2] - g[..., :2], axis=-1),
        xp.abs(s[..., 2] - g[..., 2]), angle,
        xp.max(xp.abs(s[..., 7:15] - g[..., 7:15]), axis=-1),
        xp.linalg.norm(s[..., 15:18] - g[..., 15:18], axis=-1),
        xp.linalg.norm(s[..., 18:21] - g[..., 18:21], axis=-1),
        xp.max(xp.abs(s[..., 21:29] - g[..., 21:29]), axis=-1),
    ], axis=-1)


def reached(state, goal, spec=GoalSpec(), xp=np):
    s, g = xp.asarray(state), xp.asarray(goal)
    bounds = xp.asarray([spec.xy, spec.height, spec.orientation, spec.joints,
                         spec.linear_velocity, spec.angular_velocity, spec.joint_velocity])
    finite = xp.all(xp.isfinite(s), axis=-1) & xp.all(xp.isfinite(g), axis=-1)
    valid = (xp.linalg.norm(s[..., 3:7], axis=-1) >= spec.quaternion_min_norm)
    valid &= xp.linalg.norm(g[..., 3:7], axis=-1) >= spec.quaternion_min_norm
    return finite & valid & xp.all(errors(s, g, xp) <= bounds, axis=-1)


def canonical(state, xp=np):
    """Normalize q and choose the sign of its largest-magnitude component."""
    s = xp.asarray(state)
    q = s[..., 3:7]
    q = q / xp.maximum(xp.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    pivot = xp.take_along_axis(q, xp.argmax(xp.abs(q), axis=-1)[..., None], axis=-1)
    q = q * xp.where(pivot < 0, -1., 1.)
    return xp.concatenate([s[..., :3], q, s[..., 7:]], axis=-1)


@dataclass
class StateTransform:
    mean: np.ndarray
    scale: np.ndarray
    fit_min: np.ndarray
    fit_max: np.ndarray

    @classmethod
    def fit(cls, observations):
        values = canonical(np.asarray(observations, np.float64))
        mean, scale = values.mean(0), np.maximum(values.std(0), 1e-3)
        # Keep quaternion coordinates on the unit sphere; don't z-score them.
        mean[3:7] = 0
        scale[3:7] = 1
        return cls(mean.astype(np.float32), scale.astype(np.float32),
                   values.min(0).astype(np.float32), values.max(0).astype(np.float32))

    def encode(self, states):
        return ((canonical(states) - self.mean) / self.scale).astype(np.float32)

    def decode(self, outputs):
        raw = np.asarray(outputs) * self.scale + self.mean
        qnorm = np.linalg.norm(raw[..., 3:7], axis=-1)
        valid = np.all(np.isfinite(raw), axis=-1) & (qnorm >= 1e-6)
        projected = canonical(raw)
        # Engineering support check, not a calibrated reachability claim.
        margin = np.maximum(0.02, 0.01 * (self.fit_max - self.fit_min))
        valid &= np.all(projected[..., 7:15] >= self.fit_min[7:15] - margin[7:15], axis=-1)
        valid &= np.all(projected[..., 7:15] <= self.fit_max[7:15] + margin[7:15], axis=-1)
        valid &= projected[..., 2] >= max(0., float(self.fit_min[2] - .1))
        valid &= projected[..., 2] <= self.fit_max[2] + .1
        return projected, valid, qnorm

    def to_dict(self):
        return {k: getattr(self, k).tolist() for k in ('mean', 'scale', 'fit_min', 'fit_max')}

    @classmethod
    def from_dict(cls, values):
        return cls(**{k: np.asarray(v, np.float32) for k, v in values.items()})
