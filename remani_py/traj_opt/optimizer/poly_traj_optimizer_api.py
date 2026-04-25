"""
Python interface/API port of:
    remani_planner/traj_opt/include/optimizer/poly_traj_optimizer.hpp

This file is the Python counterpart of the C++ header, not a mechanical syntax
translation.  It defines:

1. public data containers originally declared in the header;
2. engineering interfaces to external REMANI modules;
3. the public/private method boundary of PolyTrajOptimizer;
4. snake_case Python APIs with C++ compatibility aliases where helpful.

The heavy implementation corresponding to poly_traj_optimizer.cpp should live in
    remani_py/traj_opt/optimizer/poly_traj_optimizer.py
or be mixed into this class after the dependent modules are ported.

Original C++ dependencies represented here as Python protocols:
    optimizer/lbfgs.hpp              -> scipy.optimize / OptimizerBackendProtocol
    plan_env/grid_map.h              -> GridMapProtocol
    traj_utils/plan_container.hpp    -> SingulTrajDataProtocol / container classes
    traj_utils/poly_traj_utils.hpp   -> MinSnapOptProtocol / trajectory classes
    path_searching/kino_astar.h      -> KinoAstarProtocol
    path_searching/rrt.h             -> RRTPlanningProtocol
    mm_config/mm_config.hpp          -> MMConfigProtocol
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

Array = np.ndarray


# =============================================================================
# External module protocols: Python replacement of C++ includes
# =============================================================================

@runtime_checkable
class GridMapProtocol(Protocol):
    """Python interface corresponding to plan_env/grid_map.h."""

    def get_resolution(self) -> float:
        """Return map resolution."""
        ...

    def evaluate_edt_with_grad(self, point_w: Array) -> tuple[float, Array]:
        """Return ESDF/EDT distance and gradient at a 3D point in world frame."""
        ...


@runtime_checkable
class MMConfigProtocol(Protocol):
    """Python interface corresponding to mm_config/mm_config.hpp."""

    def get_base_max_vel(self) -> float: ...
    def get_base_max_acc(self) -> float: ...
    def get_mani_config(self) -> Array: ...
    def get_tq0(self) -> Array: ...
    def get_link_point(self) -> list[Array]: ...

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

    def get_joint_trans(self, joint_pos: Array) -> tuple[list[Array], list[Array]]: ...

    def check_collision(
        self,
        car_state_xyz_yaw: Array,
        joint_state: Array,
        verbose: bool = False,
    ) -> tuple[bool, int]: ...


@runtime_checkable
class TrajectoryProtocol(Protocol):
    """Continuous trajectory object, replacing C++ trajectory containers."""

    duration: float
    end_time: float

    def get_pos(self, t: float) -> Array: ...
    def get_vel(self, t: float) -> Array: ...
    def get_acc(self, t: float) -> Array: ...
    def get_jer(self, t: float) -> Array: ...
    def get_car_angle(self, t: float) -> float: ...
    def get_singul(self, t: float) -> int: ...


@runtime_checkable
class SingulTrajDataProtocol(Protocol):
    """Python interface corresponding to SingulTrajData in plan_container.hpp."""

    duration: float

    def clear(self) -> None: ...
    def add_singul_traj(self, traj: TrajectoryProtocol, start_time: float) -> None: ...
    def get_pos(self, t: float) -> Array: ...
    def get_vel(self, t: float) -> Array: ...
    def get_acc(self, t: float) -> Array: ...
    def get_jer(self, t: float) -> Array: ...
    def get_car_angle(self, t: float) -> float: ...
    def get_singul(self, t: float) -> int: ...


@runtime_checkable
class MinSnapOptProtocol(Protocol):
    """Python interface corresponding to poly_traj::MinSnapOpt<8>."""

    def reset(self, *args: Any) -> None: ...

    def generate(
        self,
        inner_points: Array,
        times: Array,
        ini_state: Optional[Array] = None,
        fin_state: Optional[Array] = None,
    ) -> None: ...

    def init_grad_cost(self, grad_T: Array) -> float: ...

    def get_grad_to_TP(self, grad_T: Array) -> tuple[Array, Array, Array]:
        """Return gradP, gradIni, gradFin."""
        ...

    def get_b(self) -> Array: ...
    def get_gdC_mut(self) -> Array: ...
    def get_T1(self) -> Array: ...
    def get_traj(self, singul: int) -> TrajectoryProtocol: ...
    def get_init_constrain_points(self, order: int = 1) -> Array: ...


class MinSnapOptFactoryProtocol(Protocol):
    def __call__(self, piece_num: int, traj_dim: int) -> MinSnapOptProtocol: ...


class KinoStatus(IntEnum):
    NO_PATH = 0
    START_COLLISION = 1
    GOAL_COLLISION = 2
    REACH_HORIZON = 3
    SUCCESS = 4


@runtime_checkable
class KinoAstarProtocol(Protocol):
    """Python interface corresponding to path_searching/kino_astar.h."""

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


@runtime_checkable
class RRTPlanningProtocol(Protocol):
    """Placeholder for path_searching/rrt.h.

    The uploaded poly_traj_optimizer.hpp stores an rrt_plan_ pointer, but the
    corresponding cpp snippet we analyzed does not use it in the main backend
    optimization path.  Keep this protocol so later RRT files can plug in.
    """

    pass


# =============================================================================
# Header-level data classes
# =============================================================================

@dataclass(slots=True)
class ConstrainPoints:
    """Python counterpart of C++ class ConstrainPoints.

    C++ version hard-codes points.resize(8, size_set).  In the broader backend
    implementation we often need traj_dim rows.  Therefore resize_cp keeps the
    C++ default dim=8 but allows passing a different dim when Python optimizer
    stores whole-body samples.
    """

    cp_size: int = 0
    points: Array = field(default_factory=lambda: np.zeros((8, 0), dtype=float))

    def resize_cp(self, size_set: int, dim: int = 8) -> None:
        self.cp_size = int(size_set)
        self.points = np.zeros((int(dim), int(size_set)), dtype=float)


class ForceStopOptimizeType(IntEnum):
    DONT_STOP = 0
    STOP_FOR_REBOUND = 1
    STOP_FOR_ERROR = 2


@dataclass(slots=True)
class PolyTrajOptimizerConfig:
    """Collected parameters originally scattered as C++ class members.

    This config is intentionally close to the .hpp member list, so later yaml
    loading can be implemented in one place instead of hidden inside set_param.
    """

    # public/general geometry
    mobile_base_dof: int = 2
    manipulator_dof: int = 0
    safe_margin: float = 0.1
    self_safe_margin: float = 0.1
    safe_margin_mani: float = 0.1
    ground_safe_margin: float = 0.1
    ground_safe_dis: float = 0.1

    # optimization parameters
    cps_num_per_piece: int = 0
    wei_obs: float = 0.0
    wei_feas: float = 0.0
    wei_time: float = 0.0
    wei_mani_self: float = 0.0
    wei_mani_feas: float = 0.0
    dense_sample_resolution: int = 1

    # mobile-base dynamic and geometry limits
    max_vel: float = 0.0
    max_acc: float = 0.0
    non_singul_v: float = 0.01
    max_wheel_omega: float = 0.0
    max_wheel_alpha: float = 0.0
    mobile_base_wheel_base: float = 0.0
    mobile_base_length: float = 0.0
    mobile_base_width: float = 0.0
    mobile_base_height: float = 0.0
    mobile_base_wheel_radius: float = 0.0
    mobile_base_check_radius: float = 0.0

    # manipulator limits and geometry
    min_joint_pos: Array = field(default_factory=lambda: np.zeros(0, dtype=float))
    max_joint_pos: Array = field(default_factory=lambda: np.zeros(0, dtype=float))
    max_joint_vel: float = 0.0
    max_joint_acc: float = 0.0
    manipulator_thickness: float = 0.0

    # gear optimization
    opt_gear: bool = True

    @property
    def traj_dim(self) -> int:
        return self.mobile_base_dof + self.manipulator_dof

    @property
    def wei_mani_obs(self) -> float:
        # C++: wei_mani_obs_ = wei_obs_ / 5.0
        return self.wei_obs / 5.0


@dataclass(slots=True)
class OptimizeTrajectoryResult:
    """Python replacement of the C++ output reference parameters."""

    success: bool
    opt_cps_container: list[Array]
    opt_wps_container: list[Array]
    opt_T_container: list[Array]
    opt_ee_cps_container: list[Array]
    final_cost: float = float("nan")
    message: str = ""


@dataclass(slots=True)
class AstarWithMinTrajResult:
    """Python replacement for astarWithMinTraj output reference parameters."""

    status: KinoStatus
    simple_path_container: list[list[Array]]
    yaw_list_container: list[list[float]]
    frontend_mj_container: list[MinSnapOptProtocol]
    singul_container: list[int]


# =============================================================================
# PolyTrajOptimizer API class: Python counterpart of the C++ header
# =============================================================================

class PolyTrajOptimizer:
    """Header-level Python API for REMANI's PolyTrajOptimizer.

    This class defines the state and method boundary of the optimizer.  The heavy
    algorithm implementation should be attached in the .py implementation file.
    During incremental porting, keeping this API stable makes it possible to
    port GridMap, MMConfig, MinSnapOpt, and KinoAstar independently.
    """

    def __init__(
        self,
        *,
        grid_map: Optional[GridMapProtocol] = None,
        mm_config: Optional[MMConfigProtocol] = None,
        config: Optional[PolyTrajOptimizerConfig] = None,
        snap_factory: Optional[MinSnapOptFactoryProtocol] = None,
        kino_astar: Optional[KinoAstarProtocol] = None,
        rrt_plan: Optional[RRTPlanningProtocol] = None,
    ) -> None:
        # C++ public members
        self.mobile_base_dof: int = 0
        self.manipulator_dof: int = 0
        self.traj_dim: int = 0
        self.safe_margin: float = 0.0
        self.self_safe_margin: float = 0.0
        self.safe_margin_mani: float = 0.0
        self.ground_safe_margin: float = 0.0
        self.ground_safe_dis: float = 0.0
        self.map_resolution: float = 0.0
        self.first_plot: bool = True

        self.kino_a_star: Optional[KinoAstarProtocol] = kino_astar
        self.rrt_plan: Optional[RRTPlanningProtocol] = rrt_plan

        # C++ private members represented as normal Python attributes.
        self.mm_config: Optional[MMConfigProtocol] = mm_config
        self.grid_map: Optional[GridMapProtocol] = grid_map
        self.snap_factory: Optional[MinSnapOptFactoryProtocol] = snap_factory
        self.snap_opt_container: list[MinSnapOptProtocol] = []
        self.piece_num_container: list[int] = []
        self.cps_container: list[ConstrainPoints] = []
        self.singul_container: list[int] = []
        self.ini_state_container: list[Array] = []
        self.fin_state_container: list[Array] = []
        self.gear_vel_container: list[float] = []

        self.traj_num: int = 0
        self.non_singul_v: float = 0.01
        self.opt_gear: bool = True
        self.snap_opt: Optional[MinSnapOptProtocol] = None
        self.cps: ConstrainPoints = ConstrainPoints()

        # profiling/debug fields from .hpp
        self.times_cal_coll: int = 0
        self.time_cal_matrix: float = 0.0
        self.times_cal_matrix: int = 0
        self.time_cal_dyna: Array = np.zeros(0, dtype=float)
        self.times_cal_dyna: Array = np.zeros(0, dtype=int)
        self.times_query_esdf: Array = np.zeros(0, dtype=int)
        self.time_check_self: Array = np.zeros(0, dtype=float)
        self.times_check_self: Array = np.zeros(0, dtype=int)
        self.time_coll: Array = np.zeros(0, dtype=float)
        self.times_coll: Array = np.zeros(0, dtype=int)
        self.time_coll_other: Array = np.zeros(0, dtype=float)
        self.times_coll_other: Array = np.zeros(0, dtype=int)
        self.obs_viol: bool = False
        self.car_fea_viol: bool = False
        self.mani_fea_viol: bool = False

        self.T_q_0: Array = np.eye(4, dtype=float)
        self.cps_num_per_piece: int = 0
        self.variable_num: int = 0
        self.piece_num: int = 0
        self.iter_num: int = 0
        self.force_stop_type: ForceStopOptimizeType = ForceStopOptimizeType.DONT_STOP

        # weights and limits
        self.wei_obs: float = 0.0
        self.wei_feas: float = 0.0
        self.wei_time: float = 0.0
        self.wei_mani_obs: float = 0.0
        self.wei_mani_self: float = 0.0
        self.wei_mani_feas: float = 0.0
        self.dense_sample_resolution: int = 1

        self.max_vel: float = 0.0
        self.max_acc: float = 0.0
        self.max_wheel_omega: float = 0.0
        self.max_wheel_alpha: float = 0.0
        self.mobile_base_wheel_base: float = 0.0
        self.mobile_base_length: float = 0.0
        self.mobile_base_width: float = 0.0
        self.mobile_base_height: float = 0.0
        self.mobile_base_wheel_radius: float = 0.0
        self.mobile_base_check_radius: float = 0.0
        self.min_joint_pos: Array = np.zeros(0, dtype=float)
        self.max_joint_pos: Array = np.zeros(0, dtype=float)
        self.max_joint_vel: float = 0.0
        self.max_joint_acc: float = 0.0
        self.manipulator_thickness: float = 0.0
        self.manipulator_link_pts: list[Array] = []
        self.manipulator_config: Array = np.zeros(0, dtype=float)

        self.B_h: Array = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=float)
        self.C_h: Array = np.zeros((3, 4), dtype=float)
        self.C_h[:3, :3] = np.eye(3)

        # ROS publishers are intentionally not stored here.  Python port should
        # return visualization samples and let ROS2/MeshCat/Isaac wrappers publish.

        if config is not None:
            self.apply_config(config)
        if grid_map is not None and mm_config is not None:
            self.bind_system(grid_map, mm_config)

    # ------------------------------------------------------------------
    # C++ public API equivalents
    # ------------------------------------------------------------------

    def apply_config(self, config: PolyTrajOptimizerConfig) -> None:
        """Python replacement of parameter fields loaded in setParam."""
        self.mobile_base_dof = config.mobile_base_dof
        self.manipulator_dof = config.manipulator_dof
        self.traj_dim = config.traj_dim

        self.safe_margin = config.safe_margin
        self.self_safe_margin = config.self_safe_margin
        self.safe_margin_mani = config.safe_margin_mani
        self.ground_safe_margin = config.ground_safe_margin
        self.ground_safe_dis = config.ground_safe_dis

        self.cps_num_per_piece = config.cps_num_per_piece
        self.wei_obs = config.wei_obs
        self.wei_feas = config.wei_feas
        self.wei_time = config.wei_time
        self.wei_mani_obs = config.wei_mani_obs
        self.wei_mani_self = config.wei_mani_self
        self.wei_mani_feas = config.wei_mani_feas
        self.dense_sample_resolution = config.dense_sample_resolution

        self.max_vel = config.max_vel
        self.max_acc = config.max_acc
        self.non_singul_v = config.non_singul_v
        self.max_wheel_omega = config.max_wheel_omega
        self.max_wheel_alpha = config.max_wheel_alpha
        self.mobile_base_wheel_base = config.mobile_base_wheel_base
        self.mobile_base_length = config.mobile_base_length
        self.mobile_base_width = config.mobile_base_width
        self.mobile_base_height = config.mobile_base_height
        self.mobile_base_wheel_radius = config.mobile_base_wheel_radius
        self.mobile_base_check_radius = config.mobile_base_check_radius
        self.min_joint_pos = np.asarray(config.min_joint_pos, dtype=float)
        self.max_joint_pos = np.asarray(config.max_joint_pos, dtype=float)
        self.max_joint_vel = config.max_joint_vel
        self.max_joint_acc = config.max_joint_acc
        self.manipulator_thickness = config.manipulator_thickness
        self.opt_gear = config.opt_gear

    def bind_system(self, grid_map: GridMapProtocol, mm_config: MMConfigProtocol) -> None:
        """Bind external modules that were passed through setParam in C++."""
        self.grid_map = grid_map
        self.mm_config = mm_config
        self.map_resolution = grid_map.get_resolution()
        self.max_vel = mm_config.get_base_max_vel()
        self.max_acc = mm_config.get_base_max_acc()
        self.manipulator_config = np.asarray(mm_config.get_mani_config(), dtype=float)
        self.T_q_0 = np.asarray(mm_config.get_tq0(), dtype=float)
        self.manipulator_link_pts = [np.asarray(p, dtype=float) for p in mm_config.get_link_point()]

    def set_param(
        self,
        config: PolyTrajOptimizerConfig,
        grid_map: GridMapProtocol,
        mm_config: MMConfigProtocol,
    ) -> None:
        """Python replacement of setParam(ros::NodeHandle&, GridMap, MMConfig)."""
        self.apply_config(config)
        self.bind_system(grid_map, mm_config)

    def clear_resize_cps_container(self, container_size: int) -> None:
        self.cps_container = [ConstrainPoints() for _ in range(int(container_size))]

    def set_control_points(self, trajid: int, points: Array) -> None:
        points = np.asarray(points, dtype=float)
        while len(self.cps_container) <= trajid:
            self.cps_container.append(ConstrainPoints())
        cp = self.cps_container[trajid]
        cp.resize_cp(points.shape[1], dim=points.shape[0])
        cp.points[:, :] = points

    def get_control_points(self) -> ConstrainPoints:
        return self.cps

    def get_min_snap_opt_container(self) -> list[MinSnapOptProtocol]:
        return self.snap_opt_container

    def get_cps_num_per_piece(self) -> int:
        return self.cps_num_per_piece

    def check_collision(self, traj: SingulTrajDataProtocol, t: float) -> tuple[bool, int]:
        raise NotImplementedError("Implemented in poly_traj_optimizer.py from cpp body.")

    def optimize_trajectory_lbfgs(
        self,
        ini_states_container: Sequence[Array],
        fin_state_container: Sequence[Array],
        inner_pts_container: Sequence[Array],
        init_T_container: Sequence[Array],
        singul_container: Sequence[int],
    ) -> OptimizeTrajectoryResult:
        raise NotImplementedError("Implemented in poly_traj_optimizer.py from cpp body.")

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
    ) -> AstarWithMinTrajResult:
        raise NotImplementedError("Implemented in poly_traj_optimizer.py from cpp body.")

    def display_front_end_mesh(self, simple_path_full: Sequence[Array], yaw_list: Sequence[float]) -> Any:
        """Return visualization data instead of publishing ROS markers directly."""
        raise NotImplementedError

    def display_back_end_mesh(self, traj_data: SingulTrajDataProtocol, init: bool, gripper_close: bool) -> Any:
        """Return visualization data instead of publishing ROS markers directly."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # C++ private API equivalents: keep names visible for cpp-body porting
    # ------------------------------------------------------------------

    def cost_function_callback(self, x: Array) -> tuple[float, Array]:
        raise NotImplementedError

    def early_exit_callback(
        self,
        x: Array,
        g: Array,
        fx: float,
        step: float,
        k: int,
        ls: int,
    ) -> bool:
        return self.force_stop_type in {
            ForceStopOptimizeType.STOP_FOR_ERROR,
            ForceStopOptimizeType.STOP_FOR_REBOUND,
        }

    def real_T_to_virtual_T(self, RT: Array, VT: Array) -> None:
        raise NotImplementedError

    def virtual_T_to_real_T(self, VT: Array, RT: Array) -> None:
        raise NotImplementedError

    def virtual_T_grad_cost(self, RT: Array, VT: Array, gdRT: Array, gdVT: Array) -> float:
        raise NotImplementedError

    def smoothed_l1(self, x: float, mu: float) -> tuple[bool, float, float]:
        raise NotImplementedError

    def smoothed_max3(self, x: float) -> tuple[bool, float, float]:
        raise NotImplementedError

    def smoothed_log(self, x: float, mu: float) -> tuple[bool, float, float]:
        raise NotImplementedError

    def init_and_get_smoothness_grad_cost_to_PT(self, trajid: int, gdT: Array) -> float:
        raise NotImplementedError

    def add_pvaj_grad_cost_to_CT(self, trajid: int, gdT: Array, costs: Array, K: int) -> None:
        raise NotImplementedError

    def obstacle_grad_cost_for_MM(
        self,
        i_dp: int,
        pos: Array,
        vel: Array,
        trajid: int,
    ) -> tuple[bool, Array, Array, float, float, float]:
        raise NotImplementedError

    def feasibility_grad_cost_car(
        self,
        vel: Array,
        acc: Array,
        jer: Array,
        trajid: int,
        dense_sample: bool,
    ) -> tuple[bool, Array, Array, Array, float]:
        raise NotImplementedError

    def feasibility_grad_cost_joint(
        self,
        pos: Array,
        vel: Array,
        acc: Array,
    ) -> tuple[bool, Array, Array, Array, float]:
        raise NotImplementedError

    def is_traj_safe(self, traj_data: SingulTrajDataProtocol) -> bool:
        raise NotImplementedError

    def is_not_feasible(self, traj_data: SingulTrajDataProtocol, t: float) -> bool:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # C++-style compatibility aliases. Prefer snake_case in new Python code.
    # ------------------------------------------------------------------

    setParam = set_param
    clear_resize_Cps_container = clear_resize_cps_container
    setControlPoints = set_control_points
    getControlPoints = get_control_points
    getMinSnapOptContainerPtr = get_min_snap_opt_container
    get_cps_num_prePiece_ = get_cps_num_per_piece
    OptimizeTrajectory_lbfgs = optimize_trajectory_lbfgs
    astarWithMinTraj = astar_with_min_traj
    displayFrontEndMesh = display_front_end_mesh
    displayBackEndMesh = display_back_end_mesh
    costFunctionCallback = cost_function_callback
    earlyExitCallback = early_exit_callback
    RealT2VirtualT = real_T_to_virtual_T
    VirtualT2RealT = virtual_T_to_real_T
    VirtualTGradCost = virtual_T_grad_cost
    smoothedL1 = smoothed_l1
    smoothedMax3 = smoothed_max3
    smoothedLog = smoothed_log
    initAndGetSmoothnessGradCost2PT = init_and_get_smoothness_grad_cost_to_PT
    addPVAJGradCost2CT = add_pvaj_grad_cost_to_CT
    obstacleGradCostforMM = obstacle_grad_cost_for_MM
    feasibilityGradCostCar = feasibility_grad_cost_car
    feasibilityGradCostJoint = feasibility_grad_cost_joint
    IsTrajSafe = is_traj_safe
    IsNotFeasibie = is_not_feasible
