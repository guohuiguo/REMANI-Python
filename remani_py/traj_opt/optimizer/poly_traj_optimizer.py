"""
System-level Python port of REMANI's poly_traj_optimizer.cpp.

This file is intentionally not a line-by-line C++ translation.  It preserves the
engineering boundaries of the original planner:

1. Front-end Kino-A* provides piecewise motion-mode segments.
2. Snap/MINCO optimizer adapter generates piecewise 7th-order polynomial trajectories.
3. PolyTrajOptimizer packs variables, calls L-BFGS, evaluates cost and gradients.
4. Local cost oracles handle whole-body obstacle, base feasibility, and joint feasibility.
5. A final hard safety check validates the optimized trajectory.

Dependencies outside poly_traj_optimizer.cpp are represented as Protocol interfaces:
GridMapProtocol, MMConfigProtocol, SnapOptProtocol, KinoAstarProtocol.
You should bind these adapters to your Python versions of GridMap, MMConfig,
MinSnapOpt/MINCO, and KinoAstar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Callable, Iterable, Optional, Protocol, Sequence

import math
import numpy as np

Array = np.ndarray


# =============================================================================
# Protocols / adapters for the rest of the REMANI engineering system
# =============================================================================

class GridMapProtocol(Protocol):
    """Distance field adapter.

    Must return the Euclidean distance to the closest obstacle and the spatial
    gradient of that distance at a 3D query point.
    """

    def get_resolution(self) -> float: ...

    def evaluate_edt_with_grad(self, point_w: Array) -> tuple[float, Array]: ...


class MMConfigProtocol(Protocol):
    """Mobile-manipulator model adapter.

    This protocol deliberately mirrors what poly_traj_optimizer.cpp needs,
    instead of exposing the whole robot model.
    """

    # ---- limits / geometry ----
    def get_base_max_vel(self) -> float: ...
    def get_base_max_acc(self) -> float: ...
    def get_mani_config(self) -> Any: ...
    def get_tq0(self) -> Array: ...
    def get_link_point(self) -> list[Array]: ...

    # ---- base yaw / geometry helpers ----
    def cal_R(self, vel_xy: Array, singul: int) -> Array: ...
    def cald_yaw_dv(self, vel_xy: Array) -> Array: ...

    def get_car_pts_grad_new(
        self,
        pos_xy: Array,
        vel_xy: Array,
        singul: int,
        extra: Array,
    ) -> tuple[list[Array], list[Array]]: ...

    def get_car_pts(self, car_state: Array, extra: Array) -> list[Array]: ...

    # ---- manipulator FK ----
    def get_joint_trans(self, joint_pos: Array) -> tuple[list[Array], list[Array]]: ...

    # ---- hard collision checker ----
    def check_collision(
        self,
        car_state_xyz_yaw: Array,
        joint_state: Array,
        verbose: bool = False,
    ) -> tuple[bool, int]: ...


class TrajectoryProtocol(Protocol):
    duration: float
    end_time: float

    def get_pos(self, t: float) -> Array: ...
    def get_vel(self, t: float) -> Array: ...
    def get_acc(self, t: float) -> Array: ...
    def get_jer(self, t: float) -> Array: ...
    def get_car_angle(self, t: float) -> float: ...
    def get_singul(self, t: float) -> int: ...


class SnapOptProtocol(Protocol):
    """Adapter for poly_traj::MinSnapOpt<8> / MINCO-like backend.

    The C++ code depends heavily on this class.  A faithful Python system port
    should implement this protocol in a dedicated module, not inside the high
    level optimizer.
    """

    def reset(self, *args: Any) -> None: ...

    def generate(self, inner_points: Array, times: Array, ini_state: Array, fin_state: Array) -> None: ...

    def init_grad_cost(self, grad_T: Array) -> float: ...

    def get_grad_to_TP(self, grad_T: Array) -> tuple[Array, Array, Array]:
        """Return gradP, gradIni, gradFin after gdC/gdT accumulation."""
        ...

    def get_b(self) -> Array: ...
    def get_gdC_mut(self) -> Array: ...
    def get_T1(self) -> Array: ...
    def get_traj(self, singul: int) -> TrajectoryProtocol: ...
    def get_init_constrain_points(self, order: int = 1) -> Array: ...


class SnapOptFactory(Protocol):
    def __call__(self, piece_num: int, traj_dim: int) -> SnapOptProtocol: ...


class KinoStatus(IntEnum):
    NO_PATH = 0
    START_COLLISION = 1
    GOAL_COLLISION = 2
    REACH_HORIZON = 3
    SUCCESS = 4


class KinoAstarProtocol(Protocol):
    def search_and_get_simple_path(
        self,
        start_pos: Array,
        start_vel: Array,
        start_yaw: float,
        start_singul: int,
        start_gripper: bool,
        end_pos: Array,
        end_vel: Array,
        end_yaw: float,
        end_gripper: bool,
        init_ctrl: Array,
        continuous_failures_count: int,
    ) -> tuple[KinoStatus, list[list[Array]], list[list[float]], list[int], list[Array]]: ...


# =============================================================================
# Data containers
# =============================================================================

@dataclass
class OptimizerParams:
    # Optimization weights
    cps_num_per_piece: int
    wei_obs: float
    wei_feas: float
    wei_time: float
    wei_mani_self: float
    wei_mani_feas: float
    dense_sample_resolution: int

    # Safety margins
    safe_margin: float = 0.1
    safe_margin_mani: float = 0.1
    self_safe_margin: float = 0.1
    ground_safe_dis: float = 0.1
    ground_safe_margin: float = 0.1
    opt_gear: bool = True

    # Mobile base model
    mobile_base_dof: int = 2
    non_singul_v: float = 0.1
    max_wheel_omega: float = 10.0
    max_wheel_alpha: float = 20.0
    mobile_base_wheel_base: float = 0.5
    mobile_base_wheel_radius: float = 0.1
    mobile_base_length: float = 1.0
    mobile_base_width: float = 0.6
    mobile_base_height: float = 0.4
    mobile_base_check_radius: float = 0.1

    # Manipulator model
    manipulator_dof: int = 0
    manipulator_thickness: float = 0.03
    min_joint_pos: Array = field(default_factory=lambda: np.zeros(0))
    max_joint_pos: Array = field(default_factory=lambda: np.zeros(0))
    max_joint_vel: float = 1.0
    max_joint_acc: float = 1.0

    @property
    def wei_mani_obs(self) -> float:
        return self.wei_obs / 5.0

    @property
    def traj_dim(self) -> int:
        return self.mobile_base_dof + self.manipulator_dof


@dataclass
class ControlPoints:
    points: Array = field(default_factory=lambda: np.zeros((0, 0)))

    def resize_cp(self, dim: int, size: int) -> None:
        self.points = np.zeros((dim, size), dtype=float)


@dataclass
class OptimizeResult:
    good_traj: bool
    final_cost: float
    optimizer_success: bool
    optimizer_message: str
    opt_cps_container: list[Array]
    opt_wps_container: list[Array]
    opt_T_container: list[Array]
    opt_ee_cps_container: list[Array]
    x_opt: Array


@dataclass
class VariableLayout:
    piece_nums: list[int]
    traj_dim: int
    traj_num: int
    p_slices: list[tuple[slice, tuple[int, int]]]
    t_slices: list[slice]
    gear_slices: list[slice]
    angle_slice: slice
    variable_num: int


class SingulTrajData:
    """Simple Python version of the C++ SingulTrajData container."""

    def __init__(self) -> None:
        self.segments: list[tuple[TrajectoryProtocol, float]] = []
        self.duration: float = 0.0

    def clear(self) -> None:
        self.segments.clear()
        self.duration = 0.0

    def add_singul_traj(self, traj: TrajectoryProtocol, start_time: float) -> None:
        self.segments.append((traj, start_time))
        self.duration = max(self.duration, start_time + traj.duration)

    def _locate(self, t: float) -> tuple[TrajectoryProtocol, float]:
        if not self.segments:
            raise RuntimeError("SingulTrajData contains no segments.")
        for traj, start in self.segments:
            if start <= t <= start + traj.duration + 1e-12:
                return traj, min(max(t - start, 0.0), traj.duration)
        traj, start = self.segments[-1]
        return traj, min(max(t - start, 0.0), traj.duration)

    def get_pos(self, t: float) -> Array:
        traj, local_t = self._locate(t)
        return traj.get_pos(local_t)

    def get_vel(self, t: float) -> Array:
        traj, local_t = self._locate(t)
        return traj.get_vel(local_t)

    def get_acc(self, t: float) -> Array:
        traj, local_t = self._locate(t)
        return traj.get_acc(local_t)

    def get_jer(self, t: float) -> Array:
        traj, local_t = self._locate(t)
        return traj.get_jer(local_t)

    def get_car_angle(self, t: float) -> float:
        traj, local_t = self._locate(t)
        return traj.get_car_angle(local_t)

    def get_singul(self, t: float) -> int:
        traj, local_t = self._locate(t)
        return traj.get_singul(local_t)


# =============================================================================
# Math helpers
# =============================================================================

def _norm(v: Array) -> float:
    return float(np.linalg.norm(v))


def _safe_norm(v: Array, eps: float = 1e-9) -> float:
    return max(_norm(v), eps)


def _as_col_major_vec(mat: Array) -> Array:
    """Flatten using Fortran order to match Eigen's column-major MatrixXd storage."""
    return np.asarray(mat, dtype=float).reshape(-1, order="F")


def _from_col_major_vec(vec: Array, shape: tuple[int, int]) -> Array:
    return np.asarray(vec, dtype=float).reshape(shape, order="F")


def _homogeneous_z_grad() -> Array:
    dz = np.zeros(4, dtype=float)
    dz[2] = 1.0
    return dz


# =============================================================================
# PolyTrajOptimizer
# =============================================================================

class PolyTrajOptimizer:
    STOP_FOR_ERROR = 1
    STOP_FOR_REBOUND = 2
    DONT_STOP = 0

    def __init__(
        self,
        grid_map: GridMapProtocol,
        mm_config: MMConfigProtocol,
        params: OptimizerParams,
        snap_factory: SnapOptFactory,
        kino_astar: Optional[KinoAstarProtocol] = None,
    ) -> None:
        self.grid_map = grid_map
        self.mm_config = mm_config
        self.params = params
        self.snap_factory = snap_factory
        self.kino_astar = kino_astar

        self.map_resolution = grid_map.get_resolution()
        self.max_vel = mm_config.get_base_max_vel()
        self.max_acc = mm_config.get_base_max_acc()
        self.manipulator_config = mm_config.get_mani_config()
        self.T_q_0 = np.asarray(mm_config.get_tq0(), dtype=float)
        self.manipulator_link_pts = [np.asarray(p, dtype=float) for p in mm_config.get_link_point()]

        self.B_h = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=float)
        self.C_h = np.zeros((3, 4), dtype=float)
        self.C_h[:3, :3] = np.eye(3)

        self.traj_dim = params.traj_dim
        self.traj_num = 0
        self.variable_num = 0
        self.piece_num_container: list[int] = []
        self.snap_opts: list[SnapOptProtocol] = []
        self.cps_container: list[ControlPoints] = []

        self.ini_state_container: list[Array] = []
        self.fin_state_container: list[Array] = []
        self.singul_container: list[int] = []

        self.iter_num = 0
        self.force_stop_type = self.DONT_STOP

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def optimize_trajectory_lbfgs(
        self,
        ini_state_container: Sequence[Array],
        fin_state_container: Sequence[Array],
        init_inner_pts_container: Sequence[Array],
        init_T_container: Sequence[Array],
        singul_container: Sequence[int],
        *,
        max_iterations: int = 1000,
        gtol: float = 0.0,
        ftol: float = 1e-3,
    ) -> OptimizeResult:
        """Python equivalent of OptimizeTrajectory_lbfgs.

        The original C++ stores output in reference parameters.  The Python
        version returns an OptimizeResult object.
        """
        self.traj_num = len(init_inner_pts_container)
        if self.traj_num != len(init_T_container):
            raise ValueError("traj_num != len(init_T_container)")

        self.ini_state_container = [np.array(s, dtype=float, copy=True) for s in ini_state_container]
        self.fin_state_container = [np.array(s, dtype=float, copy=True) for s in fin_state_container]
        self.singul_container = [int(s) for s in singul_container]

        layout, piece_num_all = self._prepare_problem(init_inner_pts_container)
        x0 = self._pack_initial_x(init_inner_pts_container, init_T_container, layout, piece_num_all)

        self.iter_num = 0
        self.force_stop_type = self.DONT_STOP

        final_cost = math.inf
        x_opt = x0.copy()
        optimizer_success = False
        optimizer_message = "not started"

        try:
            from scipy.optimize import minimize
        except Exception as exc:
            raise ImportError(
                "SciPy is required for the L-BFGS-B optimizer in this Python port. "
                "Install with: pip install scipy"
            ) from exc

        def fun_and_jac(x: Array) -> tuple[float, Array]:
            cost, grad = self.cost_function(x, layout)
            return float(cost), grad

        result = minimize(
            fun_and_jac,
            x0,
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": max_iterations,
                "gtol": gtol,
                "ftol": ftol,
                "maxls": 50,
            },
        )

        x_opt = np.asarray(result.x, dtype=float)
        final_cost = float(result.fun) if result.fun is not None else math.inf
        optimizer_success = bool(result.success)
        optimizer_message = str(result.message)

        singul_traj_data = self._assemble_singul_traj_data()
        good_traj = self.is_traj_safe(singul_traj_data)

        opt_cps_container: list[Array] = []
        opt_wps_container: list[Array] = []
        opt_T_container: list[Array] = []
        opt_ee_cps_container: list[Array] = []
        for trajid in range(self.traj_num):
            opt_cps_container.append(np.array(self.cps_container[trajid].points, copy=True))
            opt_wps_container.append(np.array(self.snap_opts[trajid].get_init_constrain_points(1), copy=True))
            opt_T_container.append(np.array(self.snap_opts[trajid].get_T1(), copy=True))

        return OptimizeResult(
            good_traj=bool(good_traj),
            final_cost=final_cost,
            optimizer_success=optimizer_success,
            optimizer_message=optimizer_message,
            opt_cps_container=opt_cps_container,
            opt_wps_container=opt_wps_container,
            opt_T_container=opt_T_container,
            opt_ee_cps_container=opt_ee_cps_container,
            x_opt=x_opt,
        )

    # -------------------------------------------------------------------------
    # Front-end bridge
    # -------------------------------------------------------------------------

    def astar_with_min_traj(
        self,
        ini_state: Array,
        fin_state: Array,
        start_yaw: float,
        start_singul: int,
        start_gripper: bool,
        end_yaw: float,
        end_gripper: bool,
        init_ctrl: Array,
        continuous_failures_count: int,
    ) -> tuple[KinoStatus, list[list[Array]], list[list[float]], list[SnapOptProtocol], list[int], list[Array]]:
        """Python equivalent of astarWithMinTraj.

        Returns status, simple_path_container, yaw_list_container,
        frontend_snap_container, singul_container, t_list_container.
        """
        if self.kino_astar is None:
            raise RuntimeError("kino_astar adapter is not attached.")

        start_pos = np.asarray(ini_state[:, 0], dtype=float)
        end_pos = np.asarray(fin_state[:, 0], dtype=float)
        start_vel = np.asarray(ini_state[:, 1], dtype=float)
        end_vel = np.asarray(fin_state[:, 1], dtype=float)

        status, simple_path_container, yaw_list_container, singul_container, t_list_container = (
            self.kino_astar.search_and_get_simple_path(
                start_pos,
                start_vel,
                start_yaw,
                start_singul,
                start_gripper,
                end_pos,
                end_vel,
                end_yaw,
                end_gripper,
                np.asarray(init_ctrl, dtype=float),
                int(continuous_failures_count),
            )
        )

        if status in {KinoStatus.NO_PATH, KinoStatus.START_COLLISION, KinoStatus.GOAL_COLLISION}:
            return status, simple_path_container, yaw_list_container, [], singul_container, t_list_container

        frontend_snap_container: list[SnapOptProtocol] = []

        for i, path in enumerate(simple_path_container):
            piece_num = len(path) - 1
            if piece_num > 1:
                inner_pts = np.column_stack(path[1:-1])
            else:
                piece_num = 2
                mid = 0.5 * (path[0] + path[1])
                path.insert(1, mid)
                inner_pts = mid.reshape(-1, 1)
                t_list_container[i] = np.full(2, float(t_list_container[i][0]) / 2.0)

            t_list = np.array(t_list_container[i], dtype=float, copy=True)

            # Inflate piece times to respect manipulator velocity/acceleration limits.
            t_acc = self.params.max_joint_vel / max(self.params.max_joint_acc, 1e-9)
            dist_acc = self.params.max_joint_acc * t_acc * t_acc
            for j in range(piece_num):
                angle1 = path[j][-self.params.manipulator_dof :] if self.params.manipulator_dof > 0 else np.zeros(0)
                angle2 = path[j + 1][-self.params.manipulator_dof :] if self.params.manipulator_dof > 0 else np.zeros(0)
                max_t = float(t_list[j])
                for k in range(self.params.manipulator_dof):
                    err = abs(float(angle1[k] - angle2[k]))
                    if j == 0 or j == piece_num - 1:
                        if err <= dist_acc:
                            t_acc_vel = math.sqrt(err / max(self.params.max_joint_acc, 1e-9))
                        else:
                            t_acc_vel = (err - dist_acc) / max(self.params.max_joint_vel, 1e-9) + 2.0 * t_acc
                    else:
                        t_acc_vel = err / max(self.params.max_joint_vel, 1e-9)
                    max_t = max(max_t, t_acc_vel)
                t_list[j] = max_t

            t_list[0] *= 1.5
            t_list[piece_num - 1] *= 1.5
            t_list_container[i] = t_list

            head_state = np.zeros((self.traj_dim, 4), dtype=float)
            tail_state = np.zeros((self.traj_dim, 4), dtype=float)

            if i > 0:
                head_state[:, 0] = path[0]
                head_state[:2, 1] = singul_container[i] * self.params.non_singul_v * np.array(
                    [math.cos(yaw_list_container[i][0]), math.sin(yaw_list_container[i][0])]
                )
            else:
                head_state = np.array(ini_state, dtype=float, copy=True)
                if start_singul == 0:
                    head_state[:2, 1] = singul_container[i] * self.params.non_singul_v * np.array(
                        [math.cos(yaw_list_container[i][0]), math.sin(yaw_list_container[i][0])]
                    )

            if i < len(simple_path_container) - 1 or status == KinoStatus.REACH_HORIZON:
                tail_state[:, 0] = path[-1]
                tail_state[:2, 1] = singul_container[i] * self.params.non_singul_v * np.array(
                    [math.cos(yaw_list_container[i][-1]), math.sin(yaw_list_container[i][-1])]
                )
            else:
                tail_state = np.array(fin_state, dtype=float, copy=True)
                tail_state[:2, 1] *= singul_container[i]
                tail_state[:2, 2] *= singul_container[i]
                tail_state[:2, 3] *= singul_container[i]

            snap = self.snap_factory(piece_num, self.traj_dim)
            snap.reset(head_state, tail_state, piece_num)
            snap.generate(inner_pts, t_list, head_state, tail_state)
            frontend_snap_container.append(snap)

        return status, simple_path_container, yaw_list_container, frontend_snap_container, singul_container, t_list_container

    # -------------------------------------------------------------------------
    # Variable packing / unpacking
    # -------------------------------------------------------------------------

    def _prepare_problem(self, init_inner_pts_container: Sequence[Array]) -> tuple[VariableLayout, int]:
        self.variable_num = 0
        self.piece_num_container = []
        self.snap_opts = []
        self.cps_container = []
        piece_num_all = 0

        for i, pts in enumerate(init_inner_pts_container):
            pts = np.asarray(pts, dtype=float)
            if pts.ndim != 2 or pts.shape[1] == 0:
                raise ValueError("There is only a piece? Expected at least one inner point.")
            piece_num = pts.shape[1] + 1
            self.piece_num_container.append(piece_num)
            piece_num_all += piece_num

            self._clip_boundary_state(self.ini_state_container[i])
            self._clip_boundary_state(self.fin_state_container[i])

            self.snap_opts.append(self.snap_factory(piece_num, self.traj_dim))
            self.snap_opts[-1].reset(piece_num)
            self.cps_container.append(ControlPoints())

            self.variable_num += self.traj_dim * (piece_num - 1)
            self.variable_num += piece_num

        self.variable_num += self.traj_dim * (self.traj_num - 1)
        self.variable_num += self.traj_num - 1

        offset = 0
        p_slices: list[tuple[slice, tuple[int, int]]] = []
        for piece_num in self.piece_num_container:
            shape = (self.traj_dim, piece_num - 1)
            count = shape[0] * shape[1]
            p_slices.append((slice(offset, offset + count), shape))
            offset += count

        t_slices: list[slice] = []
        for piece_num in self.piece_num_container:
            t_slices.append(slice(offset, offset + piece_num))
            offset += piece_num

        gear_slices: list[slice] = []
        for _ in range(self.traj_num - 1):
            gear_slices.append(slice(offset, offset + self.traj_dim))
            offset += self.traj_dim

        angle_slice = slice(offset, offset + self.traj_num - 1)
        offset += self.traj_num - 1

        assert offset == self.variable_num
        return (
            VariableLayout(
                piece_nums=list(self.piece_num_container),
                traj_dim=self.traj_dim,
                traj_num=self.traj_num,
                p_slices=p_slices,
                t_slices=t_slices,
                gear_slices=gear_slices,
                angle_slice=angle_slice,
                variable_num=self.variable_num,
            ),
            piece_num_all,
        )

    def _clip_boundary_state(self, state: Array) -> None:
        vel_norm = _norm(state[:2, 1])
        if vel_norm >= self.max_vel and vel_norm > 0:
            state[:2, 1] = state[:2, 1] / vel_norm * (self.max_vel - 1.0e-2)
        acc_norm = _norm(state[:2, 2])
        if acc_norm >= self.max_acc and acc_norm > 0:
            state[:2, 2] = state[:2, 2] / acc_norm * (self.max_acc - 1.0e-2)

    def _pack_initial_x(
        self,
        init_inner_pts_container: Sequence[Array],
        init_T_container: Sequence[Array],
        layout: VariableLayout,
        piece_num_all: int,
    ) -> Array:
        x = np.zeros(layout.variable_num, dtype=float)

        for trajid, (sl, shape) in enumerate(layout.p_slices):
            mat = np.asarray(init_inner_pts_container[trajid], dtype=float)
            if mat.shape != shape:
                raise ValueError(f"inner points shape mismatch at traj {trajid}: {mat.shape} != {shape}")
            x[sl] = _as_col_major_vec(mat)

        init_T_all = []
        for trajid, sl in enumerate(layout.t_slices):
            T = np.asarray(init_T_container[trajid], dtype=float).reshape(-1)
            if T.size != self.piece_num_container[trajid]:
                raise ValueError(f"time size mismatch at traj {trajid}")
            x[sl] = T
            init_T_all.append(T)

        init_T = np.concatenate(init_T_all) if init_T_all else np.zeros(0)
        vt_all = np.empty_like(init_T)
        self.real_T_to_virtual_T(init_T, vt_all)
        cursor = 0
        for sl in layout.t_slices:
            size = sl.stop - sl.start
            x[sl] = vt_all[cursor : cursor + size]
            cursor += size

        for i, sl in enumerate(layout.gear_slices):
            x[sl] = self.fin_state_container[i][:, 0]

        angles = np.zeros(self.traj_num - 1, dtype=float)
        for i in range(self.traj_num - 1):
            gear_v = self.fin_state_container[i][:2, 1]
            angles[i] = math.atan2(float(gear_v[1]), float(gear_v[0]))
        x[layout.angle_slice] = angles

        return x

    def _unpack_x(self, x: Array, layout: VariableLayout) -> tuple[list[Array], list[Array], list[Array], Array]:
        P_container: list[Array] = []
        T_container: list[Array] = []
        Gear_container: list[Array] = []

        for sl, shape in layout.p_slices:
            P_container.append(_from_col_major_vec(x[sl], shape))

        for sl in layout.t_slices:
            t = x[sl]
            T = np.empty_like(t)
            self.virtual_T_to_real_T(t, T)
            T_container.append(T)

        for sl in layout.gear_slices:
            Gear_container.append(x[sl].reshape(self.traj_dim, 1))

        Angles = x[layout.angle_slice]
        return P_container, T_container, Gear_container, Angles

    # -------------------------------------------------------------------------
    # Cost function for L-BFGS
    # -------------------------------------------------------------------------

    def cost_function(self, x: Array, layout: VariableLayout) -> tuple[float, Array]:
        g = np.zeros_like(x, dtype=float)
        total_smoo_cost = 0.0
        total_time_cost = 0.0
        total_obs_feas_costs = np.zeros(6, dtype=float)

        P_container: list[Array] = []
        gradP_container: list[Array] = []
        T_container: list[Array] = []
        gradT_container: list[Array] = []
        t_container: list[Array] = []
        gradt_container: list[Array] = []
        Gear_container: list[Array] = []
        gradGear_container: list[Array] = []

        # Inner points: x and g share the same block layout.
        for sl, shape in layout.p_slices:
            P_container.append(_from_col_major_vec(x[sl], shape))
            gradP = _from_col_major_vec(g[sl], shape)
            gradP.fill(0.0)
            gradP_container.append(gradP)

        # Virtual time -> real time.
        for sl in layout.t_slices:
            t = x[sl]
            gradt = g[sl]
            gradt.fill(0.0)
            T = np.empty_like(t)
            self.virtual_T_to_real_T(t, T)
            gradT = np.zeros_like(T)
            t_container.append(t)
            gradt_container.append(gradt)
            T_container.append(T)
            gradT_container.append(gradT)

        # Gear positions.
        for sl in layout.gear_slices:
            Gear_container.append(x[sl].reshape(self.traj_dim, 1))
            gradGear = g[sl].reshape(self.traj_dim, 1)
            gradGear.fill(0.0)
            gradGear_container.append(gradGear)

        # Gear angles.
        Angles = x[layout.angle_slice]
        gradAngles = g[layout.angle_slice]
        gradAngles.fill(0.0)

        # Generate trajectories and accumulate coefficient/time-space costs.
        for trajid in range(self.traj_num):
            IniS = np.array(self.ini_state_container[trajid], dtype=float, copy=True)
            FinS = np.array(self.fin_state_container[trajid], dtype=float, copy=True)

            if trajid > 0:
                theta = float(Angles[trajid - 1])
                IniS[:, 0] = Gear_container[trajid - 1].reshape(-1)
                IniS[:2, 1] = np.array(
                    [-self.params.non_singul_v * math.cos(theta), -self.params.non_singul_v * math.sin(theta)]
                )

            if trajid < self.traj_num - 1:
                theta = float(Angles[trajid])
                FinS[:, 0] = Gear_container[trajid].reshape(-1)
                FinS[:2, 1] = np.array(
                    [self.params.non_singul_v * math.cos(theta), self.params.non_singul_v * math.sin(theta)]
                )

            self.snap_opts[trajid].generate(P_container[trajid], T_container[trajid], IniS, FinS)

            smoo_cost = self.init_and_get_smoothness_grad_cost_to_PT(trajid, gradT_container[trajid])
            obs_feas_costs = np.zeros(6, dtype=float)
            self.add_pvaj_grad_cost_to_CT(
                trajid,
                gradT_container[trajid],
                obs_feas_costs,
                self.params.cps_num_per_piece,
            )

            total_smoo_cost += smoo_cost
            total_obs_feas_costs += obs_feas_costs

        # Convert internal snap gradients to optimization variables.
        for trajid in range(self.traj_num):
            gradP, gradIni, gradFin = self.snap_opts[trajid].get_grad_to_TP(gradT_container[trajid])
            gradP_container[trajid][:] += gradP

            if self.params.opt_gear:
                if trajid > 0:
                    theta = float(Angles[trajid - 1])
                    gradGear_container[trajid - 1][:, 0] += gradIni[:, 0]
                    dv_dtheta = np.array(
                        [self.params.non_singul_v * math.sin(theta), -self.params.non_singul_v * math.cos(theta)]
                    )
                    gradAngles[trajid - 1] += float(gradIni[:2, 1] @ dv_dtheta)

                if trajid < self.traj_num - 1:
                    theta = float(Angles[trajid])
                    gradGear_container[trajid][:, 0] += gradFin[:, 0]
                    dv_dtheta = np.array(
                        [-self.params.non_singul_v * math.sin(theta), self.params.non_singul_v * math.cos(theta)]
                    )
                    gradAngles[trajid] += float(gradFin[:2, 1] @ dv_dtheta)

            time_cost = self.virtual_T_grad_cost(
                T_container[trajid],
                t_container[trajid],
                gradT_container[trajid],
                gradt_container[trajid],
            )
            total_time_cost += time_cost

        # Copy matrix views back to the flattened gradient in Fortran order.
        for trajid, (sl, _) in enumerate(layout.p_slices):
            g[sl] = _as_col_major_vec(gradP_container[trajid])
        for i, sl in enumerate(layout.gear_slices):
            g[sl] = gradGear_container[i].reshape(-1)

        costall = float(total_smoo_cost + total_obs_feas_costs.sum() + total_time_cost)
        self.iter_num += 1
        return costall, g

    # -------------------------------------------------------------------------
    # Time mappings
    # -------------------------------------------------------------------------

    @staticmethod
    def real_T_to_virtual_T(RT: Array, VT: Array) -> None:
        for i in range(RT.size):
            if RT[i] > 1.0:
                VT[i] = math.sqrt(2.0 * RT[i] - 1.0) - 1.0
            else:
                VT[i] = 1.0 - math.sqrt(2.0 / RT[i] - 1.0)

    @staticmethod
    def virtual_T_to_real_T(VT: Array, RT: Array) -> None:
        for i in range(VT.size):
            if VT[i] > 0.0:
                RT[i] = (0.5 * VT[i] + 1.0) * VT[i] + 1.0
            else:
                RT[i] = 1.0 / ((0.5 * VT[i] - 1.0) * VT[i] + 1.0)

    def virtual_T_grad_cost(self, RT: Array, VT: Array, gdRT: Array, gdVT: Array) -> float:
        for i in range(VT.size):
            if VT[i] > 0.0:
                dRT_dVT = VT[i] + 1.0
            else:
                den = (0.5 * VT[i] - 1.0) * VT[i] + 1.0
                dRT_dVT = (1.0 - VT[i]) / (den * den)
            gdVT[i] = (gdRT[i] + self.params.wei_time) * dRT_dVT
        return float(RT.sum() * self.params.wei_time)

    # -------------------------------------------------------------------------
    # Smooth penalty helpers
    # -------------------------------------------------------------------------

    @staticmethod
    def smoothed_l1(x: float, mu: float) -> tuple[bool, float, float]:
        if x < 0.0:
            return False, 0.0, 0.0
        if x > mu:
            return True, x - 0.5 * mu, 1.0
        xdmu = x / mu
        sqrxdmu = xdmu * xdmu
        mumxd2 = mu - 0.5 * x
        f = mumxd2 * sqrxdmu * xdmu
        df = sqrxdmu * ((-0.5) * xdmu + 3.0 * mumxd2 / mu)
        return True, float(f), float(df)

    @staticmethod
    def smoothed_max3(x: float) -> tuple[bool, float, float]:
        if x < 0.0:
            return False, 0.0, 0.0
        return True, x * x * x, 3.0 * x * x

    @staticmethod
    def smoothed_log(x: float, mu: float) -> tuple[bool, float, float]:
        if x <= -mu:
            return False, 0.0, 0.0
        mu4_inv = 1.0 / (mu ** 4)
        if x <= 0.0:
            e1 = x + mu
            e1_2 = e1 * e1
            l = 0.5 * e1_2 * e1 * (mu - x) * mu4_inv
            grad = e1_2 * (mu - 2.0 * x) * mu4_inv
            return True, float(l), float(grad)
        if x <= mu:
            e2 = x - mu
            e2_2 = e2 * e2
            l = 0.5 * (x + mu) * e2_2 * e2 * mu4_inv + 1.0
            grad = e2_2 * (mu + 2.0 * x) * mu4_inv
            return True, float(l), float(grad)
        return True, 1.0, 0.0

    # -------------------------------------------------------------------------
    # Smoothness and PVAJ integral costs
    # -------------------------------------------------------------------------

    def init_and_get_smoothness_grad_cost_to_PT(self, trajid: int, gdT: Array) -> float:
        return float(self.snap_opts[trajid].init_grad_cost(gdT))

    @staticmethod
    def _beta_vectors(s: float) -> tuple[Array, Array, Array, Array, Array]:
        s2 = s * s
        s3 = s2 * s
        s4 = s2 * s2
        s5 = s4 * s
        s6 = s3 * s3
        s7 = s6 * s
        beta0 = np.array([1.0, s, s2, s3, s4, s5, s6, s7], dtype=float)
        beta1 = np.array([0.0, 1.0, 2.0 * s, 3.0 * s2, 4.0 * s3, 5.0 * s4, 6.0 * s5, 7.0 * s6], dtype=float)
        beta2 = np.array([0.0, 0.0, 2.0, 6.0 * s, 12.0 * s2, 20.0 * s3, 30.0 * s4, 42.0 * s5], dtype=float)
        beta3 = np.array([0.0, 0.0, 0.0, 6.0, 24.0 * s, 60.0 * s2, 120.0 * s3, 210.0 * s4], dtype=float)
        beta4 = np.array([0.0, 0.0, 0.0, 0.0, 24.0, 120.0 * s, 360.0 * s2, 840.0 * s3], dtype=float)
        return beta0, beta1, beta2, beta3, beta4

    def add_pvaj_grad_cost_to_CT(self, trajid: int, gdT: Array, costs: Array, K: int) -> None:
        costs.fill(0.0)
        N = gdT.size
        snap = self.snap_opts[trajid]
        B = snap.get_b()
        gdC = snap.get_gdC_mut()
        T1 = snap.get_T1()

        cp_size = N * K + 1
        self.cps_container[trajid].resize_cp(self.traj_dim, cp_size)

        i_dp = 0
        for i in range(N):
            c = B[i * 8 : (i + 1) * 8, :]
            step = float(T1[i]) / float(K)
            s = 0.0

            for j in range(K + 1):
                beta0, beta1, beta2, beta3, beta4 = self._beta_vectors(s)
                alpha = float(j) / float(K)

                pos = c.T @ beta0
                vel = c.T @ beta1
                acc = c.T @ beta2
                jer = c.T @ beta3
                snap4 = c.T @ beta4

                omg = 0.5 if (j == 0 or j == K) else 1.0
                if i_dp < self.cps_container[trajid].points.shape[1]:
                    self.cps_container[trajid].points[:, i_dp] = pos

                # ----------------------- whole-body obstacle cost -----------------------
                active, gradp, gradv, cost_car, cost_mani, cost_self = self.obstacle_grad_cost_for_MM(
                    i_dp, pos, vel, trajid
                )
                if active:
                    gdC[i * 8 : (i + 1) * 8, :] += omg * step * (np.outer(beta0, gradp) + np.outer(beta1, gradv))
                    gdT[i] += omg * ((cost_car + cost_mani + cost_self) / K)
                    gdT[i] += omg * step * (alpha * float(gradp @ vel) + alpha * float(gradv @ acc))
                    costs[0] += omg * step * cost_car
                    costs[1] += omg * step * cost_mani
                    costs[2] += omg * step * cost_self

                # ----------------------- mobile-base feasibility -----------------------
                active, gradv_2d, grada_2d, gradj_2d, cost_base_feas = self.feasibility_grad_cost_car(
                    vel[:2], acc[:2], jer[:2], trajid, dense_sample=False
                )
                if active:
                    gradv = np.zeros(self.traj_dim, dtype=float)
                    grada = np.zeros(self.traj_dim, dtype=float)
                    gradj = np.zeros(self.traj_dim, dtype=float)
                    gradv[:2] = gradv_2d
                    grada[:2] = grada_2d
                    gradj[:2] = gradj_2d
                    gdC[i * 8 : (i + 1) * 8, :] += omg * step * (
                        np.outer(beta1, gradv) + np.outer(beta2, grada) + np.outer(beta3, gradj)
                    )
                    gdT[i] += omg * (cost_base_feas / K)
                    gdT[i] += omg * step * alpha * (
                        float(gradv @ acc) + float(grada @ jer) + float(gradj @ snap4)
                    )
                    costs[3] += omg * step * cost_base_feas

                # ----------------------- dense sampling near low-speed region -----------
                self._add_dense_base_feasibility_cost(
                    trajid=trajid,
                    piece_index=i,
                    c=c,
                    s=s,
                    step=step,
                    alpha=alpha,
                    K=K,
                    j=j,
                    vel=vel,
                    acc=acc,
                    gdC_block=gdC[i * 8 : (i + 1) * 8, :],
                    gdT=gdT,
                    costs=costs,
                )

                # ----------------------- manipulator joint feasibility ------------------
                active, gradp, gradv, grada, cost_joint = self.feasibility_grad_cost_joint(pos, vel, acc)
                if active:
                    gdC[i * 8 : (i + 1) * 8, :] += omg * step * (
                        np.outer(beta0, gradp) + np.outer(beta1, gradv) + np.outer(beta2, grada)
                    )
                    gdT[i] += omg * (cost_joint / K)
                    gdT[i] += omg * step * alpha * (
                        float(gradp @ vel) + float(gradv @ acc) + float(grada @ jer)
                    )
                    costs[4] += omg * step * cost_joint

                s += step
                if j != K or (j == K and i == N - 1):
                    i_dp += 1

    def _add_dense_base_feasibility_cost(
        self,
        trajid: int,
        piece_index: int,
        c: Array,
        s: float,
        step: float,
        alpha: float,
        K: int,
        j: int,
        vel: Array,
        acc: Array,
        gdC_block: Array,
        gdT: Array,
        costs: Array,
    ) -> None:
        min_dense_vel = 0.1
        pen_min_vel = min_dense_vel * min_dense_vel - float(vel[:2] @ vel[:2])
        active_log, pen_min_vel_log, grad_pen_min_vel_log = self.smoothed_log(pen_min_vel, 0.001)
        if not active_log:
            return

        dense_res = max(int(self.params.dense_sample_resolution), 1)
        special_step = step / dense_res
        special_s = s

        if j == 0:
            dis_quantity = dense_res // 2
            dense_alpha = float(j) / K - 1.0 / K / dense_res
        elif j == K:
            special_s = special_s - step / 2.0
            dis_quantity = dense_res // 2
            dense_alpha = float(j) / K - 0.5 / K - 1.0 / K / dense_res
        else:
            special_s = special_s - step / 2.0
            dis_quantity = dense_res
            dense_alpha = float(j) / K - 0.5 / K - 1.0 / K / dense_res

        for l in range(dis_quantity + 1):
            Densebeta0, Densebeta1, Densebeta2, Densebeta3, Densebeta4 = self._beta_vectors(special_s)
            dense_alpha += 1.0 / K / dense_res
            special_s += special_step

            dense_vel = c.T @ Densebeta1
            dense_acc = c.T @ Densebeta2
            dense_jer = c.T @ Densebeta3
            dense_snap = c.T @ Densebeta4
            dense_omg = 0.5 if (l == 0 or l == dis_quantity) else 1.0

            active, gradv_2d, grada_2d, gradj_2d, cost_base_feas = self.feasibility_grad_cost_car(
                dense_vel[:2], dense_acc[:2], dense_jer[:2], trajid, dense_sample=True
            )
            if not active:
                continue

            cost_dense_log = pen_min_vel_log * cost_base_feas

            gradv_gate = np.zeros(self.traj_dim, dtype=float)
            gradv_dense = np.zeros(self.traj_dim, dtype=float)
            grada_dense = np.zeros(self.traj_dim, dtype=float)
            gradj_dense = np.zeros(self.traj_dim, dtype=float)

            gradv_gate[:2] = -2.0 * grad_pen_min_vel_log * cost_base_feas * vel[:2]
            gradv_dense[:2] = pen_min_vel_log * gradv_2d
            grada_dense[:2] = pen_min_vel_log * grada_2d
            gradj_dense[:2] = pen_min_vel_log * gradj_2d

            beta0, beta1, beta2, beta3, beta4 = self._beta_vectors(s)
            gdC_block += dense_omg * special_step * (
                np.outer(beta1, gradv_gate)
                + np.outer(Densebeta1, gradv_dense)
                + np.outer(Densebeta2, grada_dense)
                + np.outer(Densebeta3, gradj_dense)
            )
            gdT[piece_index] += dense_omg * (cost_dense_log / K / dense_res)
            gdT[piece_index] += dense_omg * special_step * (
                alpha * float(gradv_gate @ acc)
                + dense_alpha * float(gradv_dense @ dense_acc)
                + dense_alpha * float(grada_dense @ dense_jer)
                + dense_alpha * float(gradj_dense @ dense_snap)
            )
            costs[3] += dense_omg * special_step * cost_dense_log

    # -------------------------------------------------------------------------
    # Obstacle cost: mobile manipulator whole-body geometry
    # -------------------------------------------------------------------------

    def obstacle_grad_cost_for_MM(
        self,
        i_dp: int,
        pos: Array,
        vel: Array,
        trajid: int,
    ) -> tuple[bool, Array, Array, float, float, float]:
        ret = False
        gradp = np.zeros(self.traj_dim, dtype=float)
        gradv = np.zeros(self.traj_dim, dtype=float)
        costp = 0.0
        costp_mani = 0.0
        costp_self = 0.0

        # --------------------------- car vs environment -----------------------
        d_yaw_d_v = np.asarray(self.mm_config.cald_yaw_dv(vel[:2]), dtype=float)
        car_pts, car_dpts_dyaw = self.mm_config.get_car_pts_grad_new(
            pos[:2], vel[:2], self.singul_container[trajid], np.zeros(3, dtype=float)
        )

        for car_pt, dpt_dyaw in zip(car_pts, car_dpts_dyaw):
            dist, dist_grad = self.grid_map.evaluate_edt_with_grad(np.asarray(car_pt, dtype=float))
            dist_grad = np.asarray(dist_grad, dtype=float)
            dist_err = self.params.mobile_base_check_radius + self.params.safe_margin - float(dist)
            if dist_err > 0.0:
                ret = True
                dist_err2 = dist_err * dist_err
                dist_err3 = dist_err2 * dist_err
                costp += self.params.wei_obs * dist_err3
                gradp[: self.params.mobile_base_dof] -= self.params.wei_obs * 3.0 * dist_err2 * dist_grad[:2]
                yaw_scalar = float(dist_grad[:2] @ np.asarray(dpt_dyaw, dtype=float))
                gradv[: self.params.mobile_base_dof] -= self.params.wei_obs * 3.0 * dist_err2 * yaw_scalar * d_yaw_d_v

        if self.params.manipulator_dof < 1:
            return ret, gradp, gradv, costp, costp_mani, costp_self

        # --------------------------- manipulator vs environment ---------------
        T_w_q = np.eye(4, dtype=float)
        R = np.asarray(self.mm_config.cal_R(vel[:2], self.singul_container[trajid]), dtype=float)
        T_w_q[:2, :2] = R
        T_w_q[:2, 3] = pos[:2]

        T_w_q_grad_x = np.zeros((4, 4), dtype=float)
        T_w_q_grad_x[0, 3] = 1.0
        T_w_q_grad_y = np.zeros((4, 4), dtype=float)
        T_w_q_grad_y[1, 3] = 1.0

        T_joint, T_joint_grad = self.mm_config.get_joint_trans(pos[-self.params.manipulator_dof :])
        T_joint = [np.asarray(T, dtype=float) for T in T_joint]
        T_joint_grad = [np.asarray(T, dtype=float) for T in T_joint_grad]

        T_now = T_w_q @ self.T_q_0
        T_grad_list = [np.zeros((4, 4), dtype=float) for _ in range(2 + self.params.manipulator_dof)]
        T_grad_list[0] = T_w_q_grad_x @ self.T_q_0
        T_grad_list[1] = T_w_q_grad_y @ self.T_q_0

        yaw = math.atan2(
            self.singul_container[trajid] * float(vel[1]),
            self.singul_container[trajid] * float(vel[0]),
        )
        dR_dyaw = np.array([[-math.sin(yaw), -math.cos(yaw)], [math.cos(yaw), -math.sin(yaw)]], dtype=float)
        dT_dyaw = np.zeros((4, 4), dtype=float)
        dT_dyaw[:2, :2] = dR_dyaw
        dT_dyaw = dT_dyaw @ self.T_q_0

        dzdP = _homogeneous_z_grad()
        wei_ground_arg = 5.0

        for i in range(self.params.manipulator_dof):
            for k in range(i + 2):
                T_grad_list[k] = T_grad_list[k] @ T_joint[i]
            T_grad_list[i + 2] = T_now @ T_joint_grad[i]
            T_now = T_now @ T_joint[i]
            dT_dyaw = dT_dyaw @ T_joint[i]

            link_pts = self.manipulator_link_pts[i]
            pts_size = link_pts.shape[1]
            factor = 1.0

            for j in range(pts_size):
                link_pt = link_pts[:, j]
                pt_on_link = (T_now @ link_pt)[:3]
                dist, dist_grad = self.grid_map.evaluate_edt_with_grad(pt_on_link)
                dist_grad = np.asarray(dist_grad, dtype=float)
                dist_err = self.params.manipulator_thickness + self.params.safe_margin_mani - float(dist)

                if dist_err > 0.0:
                    ret = True
                    dist_err2 = dist_err * dist_err
                    dist_err3 = dist_err2 * dist_err
                    dist_grad4 = np.zeros(4, dtype=float)
                    dist_grad4[:3] = dist_grad
                    costp_mani += self.params.wei_mani_obs * factor * dist_err3

                    curr_grad = np.zeros(self.traj_dim, dtype=float)
                    for k in range(i + 3):
                        curr_grad[k] -= (
                            self.params.wei_mani_obs
                            * factor
                            * 3.0
                            * dist_err2
                            * float(dist_grad4 @ (T_grad_list[k] @ link_pt))
                        )
                    gradp += curr_grad

                    d_dist_d_yaw = float(dist_grad4 @ (dT_dyaw @ link_pt))
                    gradv_temp = self.params.wei_mani_obs * factor * 3.0 * dist_err2 * d_dist_d_yaw * d_yaw_d_v
                    gradv[:2] -= gradv_temp

                # Ground safety.
                ground_err_guard = (
                    self.params.manipulator_thickness
                    + self.params.ground_safe_dis
                    + self.params.ground_safe_margin
                    + self.map_resolution
                    - pt_on_link[2]
                )
                if ground_err_guard > 0.0:
                    ground_err = (
                        self.params.manipulator_thickness
                        + self.params.ground_safe_dis
                        + self.params.ground_safe_margin
                        - pt_on_link[2]
                    )
                    active, f_temp, df_ground = self.smoothed_l1(float(ground_err), 0.0005)
                    if active:
                        costp_mani += self.params.wei_mani_obs * wei_ground_arg * factor * f_temp
                        curr_grad = np.zeros(self.traj_dim, dtype=float)
                        for k in range(i + 3):
                            curr_grad[k] -= (
                                self.params.wei_mani_obs
                                * wei_ground_arg
                                * factor
                                * df_ground
                                * float(dzdP @ (T_grad_list[k] @ link_pt))
                            )
                        gradp += curr_grad

        # --------------------------- self collision: manipulator vs car -------
        T_now = self.T_q_0 @ T_joint[0]
        T_grad_list_self = [np.zeros((4, 4), dtype=float) for _ in range(self.params.manipulator_dof)]
        T_grad_list_self[0] = self.T_q_0 @ T_joint_grad[0]
        car_pts_self = self.mm_config.get_car_pts(np.zeros(3, dtype=float), np.zeros(3, dtype=float))

        for i in range(1, self.params.manipulator_dof):
            for j in range(i):
                T_grad_list_self[j] = T_grad_list_self[j] @ T_joint[i]
            T_grad_list_self[i] = T_now @ T_joint_grad[i]
            T_now = T_now @ T_joint[i]

            link_pts = self.manipulator_link_pts[i]
            for j in range(link_pts.shape[1]):
                link_pt = link_pts[:, j]
                pt_on_link = (T_now @ link_pt)[:3]

                for car_pt in car_pts_self:
                    car_pt = np.asarray(car_pt, dtype=float)
                    dist_vec = pt_on_link - car_pt
                    dist = _safe_norm(dist_vec)
                    dist_err = self.params.manipulator_thickness + self.params.mobile_base_check_radius + self.params.self_safe_margin - dist
                    if dist_err > 0.0:
                        ret = True
                        dist_err2 = dist_err * dist_err
                        dist_err3 = dist_err2 * dist_err
                        dist_grad4 = np.zeros(4, dtype=float)
                        dist_grad4[:3] = dist_vec / dist
                        wei_temp = self.params.wei_mani_self
                        costp_self += wei_temp * dist_err3
                        curr_grad = np.zeros(self.traj_dim, dtype=float)
                        for k in range(i + 1):
                            curr_grad[self.params.mobile_base_dof + k] -= (
                                3.0
                                * wei_temp
                                * dist_err2
                                * float((T_grad_list_self[k] @ link_pt) @ dist_grad4)
                            )
                        gradp += curr_grad

                # manipulator self-collision: skip adjacent links.
                if i < 2:
                    continue
                self_active, self_cost, self_grad = self._manipulator_self_collision_for_point(
                    i, j, link_pt, T_joint, T_joint_grad
                )
                if self_active:
                    ret = True
                    costp_self += self_cost
                    gradp += self_grad

        return ret, gradp, gradv, costp, costp_mani, costp_self

    def _manipulator_self_collision_for_point(
        self,
        i: int,
        j: int,
        link_pt_i: Array,
        T_joint: list[Array],
        T_joint_grad: list[Array],
    ) -> tuple[bool, float, Array]:
        ret = False
        cost = 0.0
        gradp = np.zeros(self.traj_dim, dtype=float)

        T_now_self_mani = T_joint[i]
        T_grad_self_mani_list: list[Array] = [T_joint_grad[i]]

        for m in range(i - 2, -1, -1):
            for n in range(len(T_grad_self_mani_list)):
                T_grad_self_mani_list[n] = T_joint[m + 1] @ T_grad_self_mani_list[n]
            T_grad_self_mani_list.append(T_joint_grad[m + 1] @ T_now_self_mani)
            T_now_self_mani = T_joint[m + 1] @ T_now_self_mani

            pt_on_link_m = (T_now_self_mani @ link_pt_i)[:3]
            pts_m = self.manipulator_link_pts[m]
            factor = 1.0 / max(float(pts_m.shape[1]), 1.0)

            for n in range(pts_m.shape[1]):
                pt_check_m = pts_m[:3, n]
                dist_vec = pt_on_link_m - pt_check_m
                dist = _safe_norm(dist_vec)
                dist_err = 2.0 * self.params.manipulator_thickness + self.params.self_safe_margin - dist
                if dist_err <= 0.0:
                    continue
                ret = True
                dist_err2 = dist_err * dist_err
                dist_err3 = dist_err2 * dist_err
                cost += self.params.wei_mani_self * factor * dist_err3
                dist_grad4 = np.zeros(4, dtype=float)
                dist_grad4[:3] = dist_vec / dist

                temp_grad_list_size = len(T_grad_self_mani_list) - 1
                for k in range(temp_grad_list_size, -1, -1):
                    idx = self.params.mobile_base_dof + m + k + 1
                    if 0 <= idx < self.traj_dim:
                        gradp[idx] -= (
                            3.0
                            * self.params.wei_mani_self
                            * factor
                            * dist_err2
                            * float((T_grad_self_mani_list[temp_grad_list_size - k] @ link_pt_i) @ dist_grad4)
                        )
        return ret, cost, gradp

    # -------------------------------------------------------------------------
    # Feasibility cost: differential mobile base
    # -------------------------------------------------------------------------

    def feasibility_grad_cost_car(
        self,
        vel: Array,
        acc: Array,
        jer: Array,
        trajid: int,
        dense_sample: bool,
    ) -> tuple[bool, Array, Array, Array, float]:
        ret = False
        gradv = np.zeros(2, dtype=float)
        grada = np.zeros(2, dtype=float)
        gradj = np.zeros(2, dtype=float)
        cost = 0.0

        vTv = float(vel @ vel)
        if vTv < 1e-12:
            vTv = 1e-12
        aTv = float(acc @ vel)
        aTBv = float(acc @ (self.B_h @ vel))
        jTBv = float(jer @ (self.B_h @ vel))
        v_norm = math.sqrt(vTv)
        vTv_inv = 1.0 / vTv
        vTv_inv2 = vTv_inv * vTv_inv

        if dense_sample:
            pen = self.params.non_singul_v * self.params.non_singul_v - float(vel @ vel)
            active, f, df = self.smoothed_l1(pen, 0.005)
            if active:
                cost += self.params.wei_feas * 1e6 * f
                gradv += -self.params.wei_feas * 1e6 * df * 2.0 * vel
                ret = True

        # Linear speed.
        pen = float(vel @ vel) - self.max_vel * self.max_vel
        active, f, df = self.smoothed_l1(pen, 0.005)
        if active:
            cost += self.params.wei_feas * f
            gradv += self.params.wei_feas * df * 2.0 * vel
            ret = True

        omega = aTBv * vTv_inv
        scalar_vBTa = float(vel @ (self.B_h.T @ acc))
        d_omega_dv = self.B_h.T @ acc / vTv - (aTBv * vel + scalar_vBTa * vel) / (vTv * vTv)
        d_omega_da = vTv_inv * (self.B_h @ vel)

        s = self.singul_container[trajid]
        L = self.params.mobile_base_wheel_base
        r = self.params.mobile_base_wheel_radius

        # Left wheel angular speed.
        wheel_omega_left = (2.0 * s * v_norm - L * omega) / (2.0 * r)
        pen = wheel_omega_left * wheel_omega_left - self.params.max_wheel_omega * self.params.max_wheel_omega
        active, f, df = self.smoothed_l1(pen, 0.005)
        if active:
            cost += self.params.wei_feas * f
            d_wl_dv = (2.0 * s / v_norm * vel - L * d_omega_dv) / (2.0 * r)
            d_wl_da = (-L * d_omega_da) / (2.0 * r)
            gradv += self.params.wei_feas * df * 2.0 * wheel_omega_left * d_wl_dv
            grada += self.params.wei_feas * df * 2.0 * wheel_omega_left * d_wl_da
            ret = True

        # Right wheel angular speed.
        wheel_omega_right = (2.0 * s * v_norm + L * omega) / (2.0 * r)
        pen = wheel_omega_right * wheel_omega_right - self.params.max_wheel_omega * self.params.max_wheel_omega
        active, f, df = self.smoothed_l1(pen, 0.005)
        if active:
            cost += self.params.wei_feas * f
            d_wr_dv = (2.0 * s / v_norm * vel + L * d_omega_dv) / (2.0 * r)
            d_wr_da = (L * d_omega_da) / (2.0 * r)
            gradv += self.params.wei_feas * df * 2.0 * wheel_omega_right * d_wr_dv
            grada += self.params.wei_feas * df * 2.0 * wheel_omega_right * d_wr_da
            ret = True

        # Base angular acceleration.
        alpha = jTBv * vTv_inv - 2.0 * aTBv * aTv * vTv_inv2
        d_alpha_dv = (
            (self.B_h.T @ jer * vTv - 2.0 * jTBv * vel) * vTv_inv2
            - 2.0 * (aTBv * acc + aTv * (self.B_h.T @ acc)) * vTv_inv2
            + 8.0 * vTv_inv2 * vTv_inv * aTBv * aTv * vel
        )
        d_alpha_da = -2.0 * vTv_inv2 * (aTv * (self.B_h @ vel) + aTBv * vel)
        d_alpha_dj = self.B_h @ vel * vTv_inv

        # Left wheel angular acceleration.
        wheel_alpha_left = (2.0 * s * aTv / v_norm - L * alpha) / (2.0 * r)
        pen = wheel_alpha_left * wheel_alpha_left - self.params.max_wheel_alpha * self.params.max_wheel_alpha
        active, f, df = self.smoothed_l1(pen, 0.005)
        if active:
            cost += self.params.wei_feas * f
            d_vnormdot_dv = (v_norm * acc - aTv * vel / v_norm) * vTv_inv
            d_wal_dv = (2.0 * s * d_vnormdot_dv - L * d_alpha_dv) / (2.0 * r)
            d_wal_da = (2.0 * s * vel / v_norm - L * d_alpha_da) / (2.0 * r)
            d_wal_dj = (-L * d_alpha_dj) / (2.0 * r)
            gradv += self.params.wei_feas * df * 2.0 * wheel_alpha_left * d_wal_dv
            grada += self.params.wei_feas * df * 2.0 * wheel_alpha_left * d_wal_da
            gradj += self.params.wei_feas * df * 2.0 * wheel_alpha_left * d_wal_dj
            ret = True

        # Right wheel angular acceleration.
        wheel_alpha_right = (2.0 * s * aTv / v_norm + L * alpha) / (2.0 * r)
        pen = wheel_alpha_right * wheel_alpha_right - self.params.max_wheel_alpha * self.params.max_wheel_alpha
        active, f, df = self.smoothed_l1(pen, 0.005)
        if active:
            cost += self.params.wei_feas * f
            d_vnormdot_dv = (v_norm * acc - aTv * vel / v_norm) * vTv_inv
            d_war_dv = (2.0 * s * d_vnormdot_dv + L * d_alpha_dv) / (2.0 * r)
            d_war_da = (2.0 * s * vel / v_norm + L * d_alpha_da) / (2.0 * r)
            d_war_dj = (L * d_alpha_dj) / (2.0 * r)
            gradv += self.params.wei_feas * df * 2.0 * wheel_alpha_right * d_war_dv
            grada += self.params.wei_feas * df * 2.0 * wheel_alpha_right * d_war_da
            gradj += self.params.wei_feas * df * 2.0 * wheel_alpha_right * d_war_dj
            ret = True

        return ret, gradv, grada, gradj, float(cost)

    # -------------------------------------------------------------------------
    # Feasibility cost: manipulator joints
    # -------------------------------------------------------------------------

    def feasibility_grad_cost_joint(self, pos: Array, vel: Array, acc: Array) -> tuple[bool, Array, Array, Array, float]:
        ret = False
        gradp = np.zeros(self.traj_dim, dtype=float)
        gradv = np.zeros(self.traj_dim, dtype=float)
        grada = np.zeros(self.traj_dim, dtype=float)
        cost = 0.0

        base = self.params.mobile_base_dof
        for i in range(self.params.manipulator_dof):
            idx = base + i

            pen = float(pos[idx] - self.params.max_joint_pos[i])
            active, f, df = self.smoothed_l1(pen, 0.005)
            if active:
                cost += self.params.wei_mani_feas * f
                gradp[idx] += self.params.wei_mani_feas * df
                ret = True

            pen = float(self.params.min_joint_pos[i] - pos[idx])
            active, f, df = self.smoothed_l1(pen, 0.005)
            if active:
                cost += self.params.wei_mani_feas * f
                gradp[idx] -= self.params.wei_mani_feas * df
                ret = True

            pen = float(vel[idx] * vel[idx] - self.params.max_joint_vel * self.params.max_joint_vel)
            active, f, df = self.smoothed_l1(pen, 0.005)
            if active:
                cost += self.params.wei_mani_feas * f
                gradv[idx] += self.params.wei_mani_feas * df * 2.0 * vel[idx]
                ret = True

            pen = float(acc[idx] * acc[idx] - self.params.max_joint_acc * self.params.max_joint_acc)
            active, f, df = self.smoothed_l1(pen, 0.005)
            if active:
                cost += self.params.wei_mani_feas * f
                grada[idx] += self.params.wei_mani_feas * df * 2.0 * acc[idx]
                ret = True

        return ret, gradp, gradv, grada, float(cost)

    # -------------------------------------------------------------------------
    # Hard post-checks
    # -------------------------------------------------------------------------

    def _assemble_singul_traj_data(self) -> SingulTrajData:
        data = SingulTrajData()
        start_time = 0.0
        for i in range(len(self.singul_container)):
            traj = self.snap_opts[i].get_traj(self.singul_container[i])
            data.add_singul_traj(traj, start_time)
            start_time += traj.duration
        return data

    def is_not_feasible(self, traj_data: SingulTrajData, t: float) -> bool:
        feas_tol_percent = 0.05
        vel = traj_data.get_vel(t)[:2]
        acc = traj_data.get_acc(t)[:2]
        jer = traj_data.get_jer(t)[:2]
        singul = traj_data.get_singul(t)

        vTv = float(vel @ vel)
        if vTv < 1e-12:
            return True
        aTv = float(acc @ vel)
        aTBv = float(acc @ (self.B_h @ vel))
        jTBv = float(jer @ (self.B_h @ vel))
        v_norm = math.sqrt(vTv)
        vTv_inv = 1.0 / vTv
        vTv_inv2 = vTv_inv * vTv_inv

        omega = aTBv * vTv_inv
        L = self.params.mobile_base_wheel_base
        r = self.params.mobile_base_wheel_radius
        tol2 = (1.0 + feas_tol_percent) * (1.0 + feas_tol_percent)

        wheel_omega_left = (2.0 * singul * v_norm - L * omega) / (2.0 * r)
        if wheel_omega_left * wheel_omega_left > self.params.max_wheel_omega * self.params.max_wheel_omega * tol2:
            return True

        wheel_omega_right = (2.0 * singul * v_norm + L * omega) / (2.0 * r)
        if wheel_omega_right * wheel_omega_right > self.params.max_wheel_omega * self.params.max_wheel_omega * tol2:
            return True

        alpha = jTBv * vTv_inv - 2.0 * aTBv * aTv * vTv_inv2
        wheel_alpha_left = (2.0 * singul * aTv / v_norm - L * alpha) / (2.0 * r)
        if wheel_alpha_left * wheel_alpha_left > self.params.max_wheel_alpha * self.params.max_wheel_alpha * tol2:
            return True

        wheel_alpha_right = (2.0 * singul * aTv / v_norm + L * alpha) / (2.0 * r)
        if wheel_alpha_right * wheel_alpha_right > self.params.max_wheel_alpha * self.params.max_wheel_alpha * tol2:
            return True

        if self.params.manipulator_dof > 0:
            joint_vel = traj_data.get_vel(t)[-self.params.manipulator_dof :]
            joint_acc = traj_data.get_acc(t)[-self.params.manipulator_dof :]
            if float(np.max(np.abs(joint_vel))) > self.params.max_joint_vel * (1.0 + feas_tol_percent):
                return True
            if float(np.max(np.abs(joint_acc))) > self.params.max_joint_acc * (1.0 + feas_tol_percent):
                return True

        return False

    def is_traj_safe(self, traj_data: SingulTrajData) -> bool:
        dt = 0.01
        T_all = traj_data.duration
        if T_all <= 0.0:
            return False
        t = 0.05
        i_end = int(math.floor(T_all / dt))
        for _ in range(5, i_end):
            collision, coll_type = self.check_collision(traj_data, t)
            if collision:
                return False
            if self.is_not_feasible(traj_data, t):
                return False
            t += dt
        return True

    def check_collision(self, traj_data: SingulTrajData, t: float) -> tuple[bool, int]:
        pos = traj_data.get_pos(t)
        yaw = traj_data.get_car_angle(t)
        car_state = np.array([pos[0], pos[1], yaw], dtype=float)
        joint_state = pos[-self.params.manipulator_dof :] if self.params.manipulator_dof > 0 else np.zeros(0)
        return self.mm_config.check_collision(car_state, joint_state, False)

    # -------------------------------------------------------------------------
    # Visualization bridge replacing ROS marker publishing
    # -------------------------------------------------------------------------

    def sample_backend_mesh_states(
        self,
        traj_data: SingulTrajData,
        *,
        gripper_close: bool = True,
    ) -> list[tuple[Array, Array, bool]]:
        """Return sampled car/joint states for downstream visualization.

        C++ publishes ROS MarkerArray directly.  In Python, keep the optimizer
        independent from ROS: the caller can convert these states to ROS2 markers,
        MeshCat, Open3D, Isaac Sim debug draws, or matplotlib.
        """
        samples: list[tuple[Array, Array, bool]] = []
        t_step = 0.5 / max(self.max_vel, 1e-6)
        t = 0.0
        while t < traj_data.duration - 1e-3:
            pos = traj_data.get_pos(t)
            yaw = traj_data.get_car_angle(t)
            car_state = np.array([pos[0], pos[1], yaw], dtype=float)
            joint_state = pos[-self.params.manipulator_dof :] if self.params.manipulator_dof > 0 else np.zeros(0)
            samples.append((car_state, joint_state, gripper_close))
            t += t_step
        return samples
