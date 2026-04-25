"""Shared helpers for REMANI path searching.

The original C++ implementation uses OMPL Dubins/Reeds-Shepp state spaces for
local steering and one-shot connections.  This Python port keeps the same system
boundary but uses a light-weight SE(2) interpolation backend by default.  You can
replace these helpers with bindings to OMPL later without changing KinoAstar,
SampleMani, RrtPlanning, or PolyTrajOptimizer interfaces.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

import numpy as np

from .se2_state_space import (
    LinearSE2StateSpace,
    OMPLDubinsStateSpace,
    OMPLReedsSheppStateSpace,
    SE2StateSpaceProtocol,
    make_se2_state_space,
)

Array = np.ndarray

DEFAULT_SE2_SPACE = LinearSE2StateSpace()


def normalize_angle(angle: float) -> float:
    out = float(angle)
    while out > math.pi:
        out -= 2.0 * math.pi
    while out <= -math.pi:
        out += 2.0 * math.pi
    return out


def angle_diff(a: float, b: float) -> float:
    return normalize_angle(float(a) - float(b))


def yaw_to_dir(yaw: float) -> Array:
    return np.array([math.cos(yaw), math.sin(yaw)], dtype=float)


def singularity_from_motion(p0: Array, p1: Array, yaw: float, fallback: int = 1, eps: float = 1e-6) -> int:
    delta = np.asarray(p1, dtype=float)[:2] - np.asarray(p0, dtype=float)[:2]
    n = float(np.linalg.norm(delta))
    if n < eps:
        return int(fallback if fallback != 0 else 1)
    return 1 if float(delta @ yaw_to_dir(yaw)) >= 0.0 else -1


def se2_distance(a: Array, b: Array, yaw_weight: float = 0.5) -> float:
    return LinearSE2StateSpace(yaw_weight=yaw_weight).distance(a, b)


def curvature_weighted_distance(p1: Array, p2: Array, yaw1: float, yaw2: float, min_turning_radius: float, curvature_dis_coeff: float) -> float:
    p1 = np.asarray(p1, dtype=float)[:2]
    p2 = np.asarray(p2, dtype=float)[:2]
    diff = p2 - p1
    eu = float(np.linalg.norm(diff))
    if eu < 1e-9:
        return curvature_dis_coeff * abs(angle_diff(yaw2, yaw1))
    straight_target = p1 + eu * yaw_to_dir(yaw1)
    if float(np.linalg.norm(straight_target - p2)) / eu < 0.01:
        return eu
    dyaw = abs(angle_diff(yaw2, yaw1))
    # Same spirit as C++: when an implied radius is too small, yaw change becomes
    # the dominant length proxy.  Keep this robust for degenerate geometries.
    siny, cosy = math.sin(yaw1), math.cos(yaw1)
    A = np.array([[cosy, siny], [2.0 * diff[0], 2.0 * diff[1]]], dtype=float)
    b = np.array([p1[0] * cosy + p1[1] * siny, float(diff @ (p1 + p2))], dtype=float)
    try:
        center = np.linalg.lstsq(A, b, rcond=None)[0]
        radius = float(np.linalg.norm(center - p1))
    except Exception:
        radius = math.inf
    if radius < max(min_turning_radius, 1e-9):
        return float(curvature_dis_coeff * dyaw)
    return eu


def evaluate_duration(length: float, start_v: float, end_v: float, max_vel: float, max_acc: float, acc_scale: float = 0.7) -> float:
    length = max(float(length), 0.0)
    max_vel = max(float(max_vel), 1e-6)
    max_acc = max(float(max_acc) * acc_scale, 1e-6)
    start_v = min(abs(float(start_v)), max_vel)
    end_v = min(abs(float(end_v)), max_vel)
    critical = (max_vel * max_vel - start_v * start_v) / (2.0 * max_acc) + (max_vel * max_vel - end_v * end_v) / (2.0 * max_acc)
    if length >= critical:
        return (max_vel - start_v) / max_acc + (max_vel - end_v) / max_acc + (length - critical) / max_vel
    peak_v = math.sqrt(max(0.0, 0.5 * (start_v * start_v + end_v * end_v + 2.0 * max_acc * length)))
    return (peak_v - start_v) / max_acc + (peak_v - end_v) / max_acc


def evaluate_length(t: float, length: float, total_time: float, start_v: float, end_v: float, max_vel: float, max_acc: float) -> float:
    # C++-compatible trapezoidal/triangular speed profile approximation.
    if total_time <= 1e-9:
        return 0.0
    t = min(max(float(t), 0.0), float(total_time))
    length = max(float(length), 0.0)
    start_v = min(abs(float(start_v)), max_vel)
    end_v = min(abs(float(end_v)), max_vel)
    max_acc = max(float(max_acc), 1e-6)
    max_vel = max(float(max_vel), 1e-6)
    critical = (max_vel * max_vel - start_v * start_v) / (2.0 * max_acc) + (max_vel * max_vel - end_v * end_v) / (2.0 * max_acc)
    if length >= critical:
        t1 = (max_vel - start_v) / max_acc
        t2 = t1 + (length - critical) / max_vel
        if t <= t1:
            return start_v * t + 0.5 * max_acc * t * t
        if t <= t2:
            return start_v * t1 + 0.5 * max_acc * t1 * t1 + (t - t1) * max_vel
        return start_v * t1 + 0.5 * max_acc * t1 * t1 + (t2 - t1) * max_vel + max_vel * (t - t2) - 0.5 * max_acc * (t - t2) ** 2
    peak_v = math.sqrt(max(0.0, 0.5 * (start_v * start_v + end_v * end_v + 2.0 * max_acc * length)))
    tm = (peak_v - start_v) / max_acc
    if t <= tm:
        return start_v * t + 0.5 * max_acc * t * t
    return start_v * tm + 0.5 * max_acc * tm * tm + peak_v * (t - tm) - 0.5 * max_acc * (t - tm) ** 2


def interpolate_angle(a: float, b: float, u: float) -> float:
    return normalize_angle(a + angle_diff(b, a) * float(u))


def interpolate_se2(a: Array, b: Array, u: float) -> Array:
    return DEFAULT_SE2_SPACE.interpolate(a, b, u)


def sample_se2_segment(a: Array, b: Array, step: float = 0.1, include_start: bool = True, include_end: bool = True) -> list[Array]:
    return DEFAULT_SE2_SPACE.sample_segment(a, b, step, include_start=include_start, include_end=include_end)


def collision_free_mm(mm_config: Any, car_state: Array, mani_state: Optional[Array] = None, safe: bool = False) -> bool:
    if mani_state is None:
        dof = int(getattr(getattr(mm_config, "params", object()), "manipulator_dof", 0))
        mani_state = np.zeros(dof, dtype=float)
    try:
        ret = mm_config.check_collision(np.asarray(car_state, dtype=float), np.asarray(mani_state, dtype=float), safe)
    except AttributeError:
        ret = mm_config.checkcollision(np.asarray(car_state, dtype=float), np.asarray(mani_state, dtype=float), safe)
    if isinstance(ret, tuple):
        return not bool(ret[0])
    return not bool(ret)


def car_obs_free(mm_config: Any, car_state: Array, safe: bool = False) -> bool:
    try:
        ret = mm_config.check_car_obs_collision(np.asarray(car_state, dtype=float), True, safe)
    except AttributeError:
        ret = mm_config.checkCarObsCollision(np.asarray(car_state, dtype=float), True, safe)
    if isinstance(ret, tuple):
        return not bool(ret[0])
    return not bool(ret)


def mani_collision_free(mm_config: Any, car_state: Array, mani_state: Array, safe: bool = False) -> bool:
    try:
        ret = mm_config.check_mani_collision(np.asarray(car_state, dtype=float), np.asarray(mani_state, dtype=float), safe)
    except AttributeError:
        ret = mm_config.checkManicollision(np.asarray(car_state, dtype=float), np.asarray(mani_state, dtype=float), safe)
    return not bool(ret)
