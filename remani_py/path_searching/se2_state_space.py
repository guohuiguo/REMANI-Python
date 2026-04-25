"""SE(2) local state-space adapters for REMANI path searching.

The original C++ REMANI front-end uses OMPL DubinsStateSpace and
ReedsSheppStateSpace for local distance/interpolation in car-like SE(2).
This module isolates that dependency behind a small Python interface:

    distance(q0, q1) -> float
    interpolate(q0, q1, u) -> np.ndarray
    sample_segment(q0, q1, step, ...) -> list[np.ndarray]

If OMPL Python bindings are available, OMPLStateSpace can call the native
Dubins/Reeds-Shepp spaces.  Otherwise the planner falls back to
LinearSE2StateSpace.  This keeps the path_searching package runnable while
making the local steering backend replaceable and closer to the C++ design.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np

Array = np.ndarray


def normalize_angle(angle: float) -> float:
    out = float(angle)
    while out > math.pi:
        out -= 2.0 * math.pi
    while out <= -math.pi:
        out += 2.0 * math.pi
    return out


def angle_diff(a: float, b: float) -> float:
    return normalize_angle(float(a) - float(b))


def interpolate_angle(a: float, b: float, u: float) -> float:
    return normalize_angle(float(a) + angle_diff(float(b), float(a)) * float(u))


class SE2StateSpaceProtocol(Protocol):
    def distance(self, q0: Array, q1: Array) -> float: ...
    def interpolate(self, q0: Array, q1: Array, u: float) -> Array: ...
    def sample_segment(
        self,
        q0: Array,
        q1: Array,
        step: float,
        include_start: bool = True,
        include_end: bool = True,
    ) -> list[Array]: ...


@dataclass
class LinearSE2StateSpace:
    """Robust fallback used when OMPL bindings are unavailable.

    This is not a nonholonomic Dubins/Reeds-Shepp model; it is a debugging and
    smoke-test backend.  The important engineering point is that all search code
    talks to the same SE2StateSpace interface, so this class can be replaced by
    OMPL or a pure-Python Dubins/Reeds-Shepp implementation later.
    """

    yaw_weight: float = 0.5

    def distance(self, q0: Array, q1: Array) -> float:
        a = np.asarray(q0, dtype=float).reshape(-1)
        b = np.asarray(q1, dtype=float).reshape(-1)
        return float(np.linalg.norm(a[:2] - b[:2]) + self.yaw_weight * abs(angle_diff(a[2], b[2])))

    def interpolate(self, q0: Array, q1: Array, u: float) -> Array:
        a = np.asarray(q0, dtype=float).reshape(-1)
        b = np.asarray(q1, dtype=float).reshape(-1)
        u = float(min(max(u, 0.0), 1.0))
        out = (1.0 - u) * a + u * b
        out = out.copy()
        out[2] = interpolate_angle(a[2], b[2], u)
        return out

    def sample_segment(
        self,
        q0: Array,
        q1: Array,
        step: float,
        include_start: bool = True,
        include_end: bool = True,
    ) -> list[Array]:
        length = self.distance(q0, q1)
        n = max(int(math.ceil(length / max(float(step), 1.0e-6))), 1)
        us = np.linspace(0.0, 1.0, n + 1)
        if not include_start:
            us = us[1:]
        if not include_end:
            us = us[:-1]
        return [self.interpolate(q0, q1, float(u)) for u in us]


class OMPLStateSpace:
    """Adapter for OMPL Dubins/Reeds-Shepp Python bindings.

    kind="dubins" creates ompl.base.DubinsStateSpace(radius).
    kind="reeds_shepp" creates ompl.base.ReedsSheppStateSpace(radius).

    The wrapper is intentionally defensive because OMPL's Python API has varied
    slightly across versions.  If construction or state access fails, callers can
    catch ImportError/RuntimeError and fall back to LinearSE2StateSpace.
    """

    def __init__(self, kind: str = "dubins", turning_radius: float = 1.0) -> None:
        try:
            from ompl import base as ob  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on external package
            raise ImportError("OMPL Python bindings are not available; use LinearSE2StateSpace fallback.") from exc

        self.kind = kind
        self.turning_radius = float(turning_radius)
        self._ob = ob
        if kind.lower() in {"dubins", "dubin"}:
            self.space = ob.DubinsStateSpace(self.turning_radius)
        elif kind.lower() in {"reeds_shepp", "reedsshepp", "rs"}:
            self.space = ob.ReedsSheppStateSpace(self.turning_radius)
        else:
            raise ValueError(f"Unknown OMPL SE2 state-space kind: {kind}")

    def _alloc(self, q: Array):  # pragma: no cover - depends on external package
        q = np.asarray(q, dtype=float).reshape(-1)
        st = self.space.allocState()
        # Common OMPL Python styles: SE2StateInternal has setX/setY/setYaw.
        if hasattr(st, "setX"):
            st.setX(float(q[0])); st.setY(float(q[1])); st.setYaw(float(q[2]))
        else:
            # Some bindings expose subscript access.
            st[0] = float(q[0]); st[1] = float(q[1]); st[2] = float(q[2])
        return st

    @staticmethod
    def _extract(st) -> Array:  # pragma: no cover - depends on external package
        if hasattr(st, "getX"):
            return np.array([float(st.getX()), float(st.getY()), normalize_angle(float(st.getYaw()))], dtype=float)
        return np.array([float(st[0]), float(st[1]), normalize_angle(float(st[2]))], dtype=float)

    def distance(self, q0: Array, q1: Array) -> float:  # pragma: no cover - depends on external package
        s0 = self._alloc(q0); s1 = self._alloc(q1)
        return float(self.space.distance(s0, s1))

    def interpolate(self, q0: Array, q1: Array, u: float) -> Array:  # pragma: no cover - depends on external package
        s0 = self._alloc(q0); s1 = self._alloc(q1); out = self.space.allocState()
        self.space.interpolate(s0, s1, float(min(max(u, 0.0), 1.0)), out)
        return self._extract(out)

    def sample_segment(self, q0: Array, q1: Array, step: float, include_start: bool = True, include_end: bool = True) -> list[Array]:
        length = self.distance(q0, q1)
        n = max(int(math.ceil(length / max(float(step), 1.0e-6))), 1)
        us = np.linspace(0.0, 1.0, n + 1)
        if not include_start:
            us = us[1:]
        if not include_end:
            us = us[:-1]
        return [self.interpolate(q0, q1, float(u)) for u in us]


class OMPLDubinsStateSpace(OMPLStateSpace):
    def __init__(self, turning_radius: float = 1.0) -> None:
        super().__init__("dubins", turning_radius)


class OMPLReedsSheppStateSpace(OMPLStateSpace):
    def __init__(self, turning_radius: float = 1.0) -> None:
        super().__init__("reeds_shepp", turning_radius)


def make_se2_state_space(kind: str = "linear", turning_radius: float = 1.0, yaw_weight: float = 0.5) -> SE2StateSpaceProtocol:
    """Factory used by KinoAstar/RrtPlanning configs.

    kind values:
        "linear"       always use LinearSE2StateSpace
        "dubins"       try OMPL Dubins, fall back to LinearSE2StateSpace
        "reeds_shepp"  try OMPL Reeds-Shepp, fall back to LinearSE2StateSpace
    """
    k = kind.lower()
    if k == "linear":
        return LinearSE2StateSpace(yaw_weight=yaw_weight)
    try:
        if k in {"dubins", "dubin"}:
            return OMPLDubinsStateSpace(turning_radius=turning_radius)
        if k in {"reeds_shepp", "reedsshepp", "rs"}:
            return OMPLReedsSheppStateSpace(turning_radius=turning_radius)
    except Exception:
        return LinearSE2StateSpace(yaw_weight=yaw_weight)
    raise ValueError(f"Unknown SE2 state-space kind: {kind}")
