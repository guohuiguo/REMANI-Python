"""Voxel ray-casting utilities for REMANI's Python port.

This module ports remani_planner/plan_env/raycast.h and raycast.cpp.
The algorithm is the Amanatides-Woo fast voxel traversal method used by the
original C++ code for occupancy fusion.  Inputs are expressed in voxel/grid
coordinates, not metric world coordinates; GridMap converts between the two.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Optional

import numpy as np

Array = np.ndarray


def signum(x: float | int) -> int:
    return 0 if x == 0 else (-1 if x < 0 else 1)


def mod(value: float, modulus: float) -> float:
    return math.fmod(math.fmod(value, modulus) + modulus, modulus)


def intbound(s: float, ds: float) -> float:
    """Smallest positive t such that s + t * ds is an integer boundary."""
    if ds == 0:
        return math.inf
    if ds < 0:
        return intbound(-s, -ds)
    s = mod(s, 1.0)
    return (1.0 - s) / ds


def raycast(
    start: Array,
    end: Array,
    min_bound: Optional[Array] = None,
    max_bound: Optional[Array] = None,
    *,
    max_points: int = 1500,
) -> list[Array]:
    """Return voxel centers/indices pierced by a segment in grid coordinates.

    This corresponds to both C++ Raycast overloads.  The returned points are
    integer voxel coordinates stored as float numpy arrays to match Eigen::Vector3d.
    """
    start = np.asarray(start, dtype=float).reshape(3)
    end = np.asarray(end, dtype=float).reshape(3)
    if min_bound is None:
        min_bound = np.array([-math.inf, -math.inf, -math.inf], dtype=float)
    else:
        min_bound = np.asarray(min_bound, dtype=float).reshape(3)
    if max_bound is None:
        max_bound = np.array([math.inf, math.inf, math.inf], dtype=float)
    else:
        max_bound = np.asarray(max_bound, dtype=float).reshape(3)

    x, y, z = np.floor(start).astype(int)
    end_x, end_y, end_z = np.floor(end).astype(int)
    direction = end - start
    max_dist_sq = float(direction @ direction)

    dx = end_x - x
    dy = end_y - y
    dz = end_z - z

    step_x = signum(dx)
    step_y = signum(dy)
    step_z = signum(dz)

    if step_x == 0 and step_y == 0 and step_z == 0:
        return []

    t_max_x = intbound(float(start[0]), float(dx))
    t_max_y = intbound(float(start[1]), float(dy))
    t_max_z = intbound(float(start[2]), float(dz))

    t_delta_x = math.inf if dx == 0 else step_x / dx
    t_delta_y = math.inf if dy == 0 else step_y / dy
    t_delta_z = math.inf if dz == 0 else step_z / dz

    out: list[Array] = []
    while True:
        if (
            x >= min_bound[0]
            and x < max_bound[0]
            and y >= min_bound[1]
            and y < max_bound[1]
            and z >= min_bound[2]
            and z < max_bound[2]
        ):
            p = np.array([x, y, z], dtype=float)
            out.append(p)
            if float((p - start) @ (p - start)) > max_dist_sq:
                return out
            if len(out) > max_points:
                raise ValueError("Too many raycast voxels")

        if x == end_x and y == end_y and z == end_z:
            break

        if t_max_x < t_max_y:
            if t_max_x < t_max_z:
                x += step_x
                t_max_x += t_delta_x
            else:
                z += step_z
                t_max_z += t_delta_z
        else:
            if t_max_y < t_max_z:
                y += step_y
                t_max_y += t_delta_y
            else:
                z += step_z
                t_max_z += t_delta_z

    return out


@dataclass
class RayCaster:
    """Stateful step-by-step voxel ray caster.

    This mirrors C++ RayCaster::setInput and RayCaster::step, used by GridMap's
    raycastProcess to stream traversed cells without allocating a full list.
    """

    start: Optional[Array] = None
    end: Optional[Array] = None
    x: int = 0
    y: int = 0
    z: int = 0
    end_x: int = 0
    end_y: int = 0
    end_z: int = 0
    step_x: int = 0
    step_y: int = 0
    step_z: int = 0
    t_max_x: float = math.inf
    t_max_y: float = math.inf
    t_max_z: float = math.inf
    t_delta_x: float = math.inf
    t_delta_y: float = math.inf
    t_delta_z: float = math.inf
    active: bool = False

    def set_input(self, start: Array, end: Array) -> bool:
        self.start = np.asarray(start, dtype=float).reshape(3)
        self.end = np.asarray(end, dtype=float).reshape(3)

        self.x, self.y, self.z = np.floor(self.start).astype(int)
        self.end_x, self.end_y, self.end_z = np.floor(self.end).astype(int)

        dx = self.end_x - self.x
        dy = self.end_y - self.y
        dz = self.end_z - self.z
        self.step_x = signum(dx)
        self.step_y = signum(dy)
        self.step_z = signum(dz)

        if self.step_x == 0 and self.step_y == 0 and self.step_z == 0:
            self.active = False
            return False

        self.t_max_x = intbound(float(self.start[0]), float(dx))
        self.t_max_y = intbound(float(self.start[1]), float(dy))
        self.t_max_z = intbound(float(self.start[2]), float(dz))
        self.t_delta_x = math.inf if dx == 0 else self.step_x / dx
        self.t_delta_y = math.inf if dy == 0 else self.step_y / dy
        self.t_delta_z = math.inf if dz == 0 else self.step_z / dz
        self.active = True
        return True

    def step(self) -> tuple[bool, Array]:
        if not self.active:
            return False, np.zeros(3, dtype=float)

        ray_pt = np.array([self.x, self.y, self.z], dtype=float)
        if self.x == self.end_x and self.y == self.end_y and self.z == self.end_z:
            self.active = False
            return False, ray_pt

        if self.t_max_x < self.t_max_y:
            if self.t_max_x < self.t_max_z:
                self.x += self.step_x
                self.t_max_x += self.t_delta_x
            else:
                self.z += self.step_z
                self.t_max_z += self.t_delta_z
        else:
            if self.t_max_y < self.t_max_z:
                self.y += self.step_y
                self.t_max_y += self.t_delta_y
            else:
                self.z += self.step_z
                self.t_max_z += self.t_delta_z

        return True, ray_pt

    # C++ compatibility aliases
    setInput = set_input
