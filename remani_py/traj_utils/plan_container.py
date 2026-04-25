"""
Python port of remani_planner/traj_utils/include/traj_utils/plan_container.hpp.

This module is intentionally a lightweight container layer.  It does not depend
on ROS; fields such as ros::Time are represented as optional Python objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .poly_traj_utils import Trajectory

Array = np.ndarray


@dataclass
class CarFlatTrajData:
    singul: int = 1
    # Each point is [x, y, t]; endpoint included, start point excluded.
    traj_pts: list[Array] = field(default_factory=list)
    thetas: list[float] = field(default_factory=list)
    start_state: Array = field(default_factory=lambda: np.zeros((0, 0), dtype=float))
    final_state: Array = field(default_factory=lambda: np.zeros((0, 0), dtype=float))


@dataclass
class FlatTrajData:
    singul: int = 1
    # Each point is [x, y, theta, q1, ...]; endpoint included, start excluded.
    traj_pts: list[Array] = field(default_factory=list)
    traj_times: list[float] = field(default_factory=list)
    thetas: list[float] = field(default_factory=list)
    start_state: Array = field(default_factory=lambda: np.zeros((0, 0), dtype=float))
    final_state: Array = field(default_factory=lambda: np.zeros((0, 0), dtype=float))


@dataclass
class GlobalTrajData:
    traj: Trajectory = field(default_factory=Trajectory)
    global_start_time: float = 0.0
    duration: float = 0.0
    glb_t_of_lc_tgt: float = 0.0
    last_glb_t_of_lc_tgt: float = -1.0


@dataclass
class LocalTrajData:
    traj: Trajectory = field(default_factory=Trajectory)
    drone_id: int = -1
    traj_id: int = 0
    duration: float = 0.0
    start_time: float = 0.0
    end_time: float = 0.0
    start_pos: Array = field(default_factory=lambda: np.zeros(0, dtype=float))
    init_angle: float = 0.0
    singul: int = 1


SingulTraj = list[LocalTrajData]
KinoTraj = list[FlatTrajData]


@dataclass
class SingulTrajData:
    singul_traj: SingulTraj = field(default_factory=list)
    traj_id: int = 0
    duration: float = 0.0
    start_time: float = 0.0
    start_time_ros: Any = None

    def add_singul_traj(self, trajectory: Trajectory, world_time: float) -> None:
        if self.traj_id == 0:
            self.start_time = float(world_time)
        local_traj = LocalTrajData()
        local_traj.drone_id = -1
        local_traj.traj_id = self.traj_id + 1
        local_traj.duration = trajectory.get_total_duration()
        local_traj.start_pos = trajectory.get_junc_pos(0)
        local_traj.start_time = float(world_time)
        local_traj.end_time = float(world_time) + local_traj.duration
        local_traj.traj = trajectory
        local_traj.singul = trajectory.get_piece(0).get_singul() if trajectory.get_piece_num() > 0 else 1
        self.traj_id += 1
        self.duration += local_traj.duration
        self.singul_traj.append(local_traj)

    def clear_singul_traj(self) -> None:
        self.singul_traj.clear()
        self.traj_id = 0
        self.duration = 0.0

    def locate_piece_idx(self, t: float) -> tuple[int, float]:
        if not self.singul_traj:
            raise IndexError("SingulTrajData is empty")
        local_t = float(t)
        for idx, local in enumerate(self.singul_traj):
            if local_t <= local.duration:
                return idx, local_t
            local_t -= local.duration
        idx = len(self.singul_traj) - 1
        return idx, self.singul_traj[idx].duration

    def get_piece_idx(self, t: float) -> int:
        idx, _ = self.locate_piece_idx(t)
        return idx

    def get_pos(self, t: float) -> Array:
        idx, local_t = self.locate_piece_idx(t)
        return self.singul_traj[idx].traj.get_pos(local_t)

    def get_vel(self, t: float) -> Array:
        idx, local_t = self.locate_piece_idx(t)
        return self.singul_traj[idx].traj.get_vel(local_t)

    def get_acc(self, t: float) -> Array:
        idx, local_t = self.locate_piece_idx(t)
        return self.singul_traj[idx].traj.get_acc(local_t)

    def get_jer(self, t: float) -> Array:
        idx, local_t = self.locate_piece_idx(t)
        return self.singul_traj[idx].traj.get_jer(local_t)

    def get_car_angle(self, t: float) -> float:
        idx, local_t = self.locate_piece_idx(t)
        return self.singul_traj[idx].traj.get_car_angle(local_t)

    def get_singul(self, t: float) -> int:
        idx, _ = self.locate_piece_idx(t)
        return self.singul_traj[idx].singul

    # C++ aliases
    addSingulTraj = add_singul_traj
    clearSingulTraj = clear_singul_traj
    locatePieceIdx = locate_piece_idx
    getPieceIdx = get_piece_idx
    getPos = get_pos
    getVel = get_vel
    getAcc = get_acc
    getJer = get_jer
    getCarAngle = get_car_angle
    getSingul = get_singul


@dataclass
class TrajContainer:
    global_traj: GlobalTrajData = field(default_factory=GlobalTrajData)
    singul_traj_data: SingulTrajData = field(default_factory=SingulTrajData)

    def set_global_traj(self, trajectory: Trajectory, world_time: float) -> None:
        self.global_traj.traj = trajectory
        self.global_traj.duration = trajectory.get_total_duration()
        self.global_traj.global_start_time = float(world_time)
        self.global_traj.glb_t_of_lc_tgt = float(world_time)
        self.global_traj.last_glb_t_of_lc_tgt = -1.0

    setGlobalTraj = set_global_traj


@dataclass
class PlanParameters:
    # Planning algorithm parameters.
    max_vel: float = 0.0
    max_acc: float = 0.0
    max_mani_vel: float = 0.0
    poly_traj_piece_length: float = 0.0
    poly_traj_piece_time: float = 0.0
    feasibility_tolerance: float = 0.0
    planning_horizon: float = 0.0
    drone_id: int = -1

    # Processing time.
    time_search: float = 0.0
    time_optimize: float = 0.0
    time_adjust: float = 0.0

    mobile_base_dim: int = 2
    manipulator_dim: int = 0
    traj_dim: int = 2
    mobile_base_non_singul_vel: float = 0.01

    # C++ compatibility properties.
    @property
    def max_vel_(self) -> float: return self.max_vel
    @property
    def max_acc_(self) -> float: return self.max_acc
    @property
    def max_mani_vel_(self) -> float: return self.max_mani_vel
    @property
    def feasibility_tolerance_(self) -> float: return self.feasibility_tolerance
    @property
    def planning_horizen_(self) -> float: return self.planning_horizon
    @property
    def time_search_(self) -> float: return self.time_search
    @property
    def time_optimize_(self) -> float: return self.time_optimize
    @property
    def time_adjust_(self) -> float: return self.time_adjust
    @property
    def mobile_base_dim_(self) -> int: return self.mobile_base_dim
    @property
    def manipulator_dim_(self) -> int: return self.manipulator_dim
    @property
    def traj_dim_(self) -> int: return self.traj_dim
    @property
    def mobile_base_non_singul_vel_(self) -> float: return self.mobile_base_non_singul_vel
