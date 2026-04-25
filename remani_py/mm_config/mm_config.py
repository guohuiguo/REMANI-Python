"""
System-level Python port of REMANI's mm_config module.

Original C++ files:
    remani_planner/mm_config/include/mm_config/mm_config.hpp
    remani_planner/mm_config/src/mm_config.cpp

Design intent:
    - Keep MMConfig as the robot-geometry/kinematics/collision adapter used by
      PolyTrajOptimizer and KinoAstar.
    - Remove direct ROS visualization dependencies from the core module.
    - Return plain Python data structures for markers so callers may publish via
      ROS1/ROS2, visualize via MeshCat/Open3D, or debug in notebooks.
    - Preserve the FastArmer/UR5 conditional branches from the C++ code.

This module does not implement the GridMap itself.  It expects an object with
get_distance(point), get_precise_distance(point), and/or evaluate_edt_with_grad(point).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Protocol, Sequence

import math
import numpy as np

Array = np.ndarray


class GridMapLike(Protocol):
    def get_distance(self, point: Array) -> float: ...
    def get_precise_distance(self, point: Array) -> float: ...


@dataclass(slots=True)
class MMConfigParams:
    # base geometry and differential-drive limits
    mobile_base_dof: int = 2
    mobile_base_length: float = 0.8
    mobile_base_width: float = 0.55
    mobile_base_height: float = 0.30
    mobile_base_check_radius: float = 0.08
    mobile_base_wheel_base: float = 0.370445
    mobile_base_wheel_radius: float = 0.07
    mobile_base_max_wheel_omega: float = 10.0
    mobile_base_max_wheel_alpha: float = 20.0

    # manipulator geometry and limits
    manipulator_dof: int = 6
    manipulator_config: Array = field(default_factory=lambda: np.array([0.18, 0.35, 0.0, 0.35, 0.0, 0.10], dtype=float))
    manipulator_thickness: float = 0.035
    manipulator_min_pos: Array = field(default_factory=lambda: np.full(6, -math.pi, dtype=float))
    manipulator_max_pos: Array = field(default_factory=lambda: np.full(6, math.pi, dtype=float))

    # map/safety margins
    map_resolution: float = 0.05
    car_safe_margin: float = 0.10
    mani_safe_margin: float = 0.10
    self_safe_margin: float = 0.10
    ground_safe_dis: float = 0.10

    # base-to-manipulator fixed transform; C++ reads this but then overwrites it
    # with [0.03, -0.02, mobile_base_height].  Keep that behavior configurable.
    base_mani_fixed_joint_xyz_ypr: Array = field(default_factory=lambda: np.zeros(6, dtype=float))
    override_t_q_0_like_cpp: bool = True

    use_fast_armer: bool = True
    vis_idx_size: int = 100
    mesh_root: str = ""

    @property
    def mobile_base_max_vel(self) -> float:
        return float(self.mobile_base_max_wheel_omega * self.mobile_base_wheel_radius)

    @property
    def mobile_base_max_acc(self) -> float:
        return float(self.mobile_base_max_wheel_alpha * self.mobile_base_wheel_radius)


@dataclass(slots=True)
class MMState:
    time_stamp: float = 0.0
    car_pos: Array = field(default_factory=lambda: np.zeros(2, dtype=float))
    car_vel: Array = field(default_factory=lambda: np.zeros(2, dtype=float))
    car_yaw: float = 0.0
    car_v: float = 0.0
    car_a: float = 0.0
    car_omega: float = 0.0
    car_domega: float = 0.0
    car_R: Array = field(default_factory=lambda: np.eye(2, dtype=float))
    car_input_vel: float = 0.0
    car_input_omega: float = 0.0
    mani_pos: Array = field(default_factory=lambda: np.zeros(0, dtype=float))
    mani_vel: Array = field(default_factory=lambda: np.zeros(0, dtype=float))

    def get_car_xy_yaw(self) -> Array:
        return np.array([self.car_pos[0], self.car_pos[1], self.car_yaw], dtype=float)

    def get_car_xy_yaw_v(self) -> Array:
        return np.array([self.car_pos[0], self.car_pos[1], self.car_yaw, self.car_v], dtype=float)

    # C++ compatibility aliases
    getCarXYYaw = get_car_xy_yaw
    getCarXYYawV = get_car_xy_yaw_v


@dataclass(slots=True)
class MeshMarker:
    marker_id: int
    namespace: str
    alpha: float
    transform: Array
    mesh_resource: str
    scale: Array = field(default_factory=lambda: np.ones(3, dtype=float))


@dataclass(slots=True)
class SphereListMarker:
    marker_id: int
    namespace: str
    alpha: float
    radius: float
    points: list[Array]
    color: Array = field(default_factory=lambda: np.array([1.0, 0.0, 0.0], dtype=float))


class MMConfig:
    """Robot configuration, kinematics, collision sphere model, and visualization data.

    This class is intentionally the bridge between abstract trajectory states
    [x, y, q...] and concrete mobile-manipulator geometry.  The optimizer should
    call this class instead of knowing robot-specific link transforms directly.
    """

    def __init__(self, params: Optional[MMConfigParams] = None, grid_map: Optional[GridMapLike] = None) -> None:
        self.params = params if params is not None else MMConfigParams()
        self.grid_map = grid_map
        self.B_h = np.array([[0.0, -1.0], [1.0, 0.0]], dtype=float)
        self.color_set: list[Array] = []
        self.manipulator_link_pts: list[Array] = []
        self.mesh_resources = self._build_mesh_resources(self.params.mesh_root)
        self.T_q_0 = self._build_T_q_0()
        self.set_color_set()
        self.set_link_point()

    # ------------------------------------------------------------------
    # Construction / configuration
    # ------------------------------------------------------------------

    @classmethod
    def from_dict(cls, data: dict[str, Any], grid_map: Optional[GridMapLike] = None) -> "MMConfig":
        """Build from a ROS/YAML-like flattened dictionary.

        Keys may be written either as C++ ROS parameter names such as
        "mm/mobile_base_length" or as MMConfigParams field names.
        """
        def get(name: str, default: Any) -> Any:
            return data.get(name, data.get(name.replace("/", "_"), default))

        p = MMConfigParams(
            mobile_base_dof=int(get("mm/mobile_base_dof", 2)),
            mobile_base_length=float(get("mm/mobile_base_length", 0.8)),
            mobile_base_width=float(get("mm/mobile_base_width", 0.55)),
            mobile_base_height=float(get("mm/mobile_base_height", 0.30)),
            mobile_base_check_radius=float(get("mm/mobile_base_check_radius", 0.08)),
            mobile_base_wheel_base=float(get("mm/mobile_base_wheel_base", 0.370445)),
            mobile_base_wheel_radius=float(get("mm/mobile_base_wheel_radius", 0.07)),
            mobile_base_max_wheel_omega=float(get("mm/mobile_base_max_wheel_omega", 10.0)),
            mobile_base_max_wheel_alpha=float(get("mm/mobile_base_max_wheel_alpha", 20.0)),
            manipulator_dof=int(get("mm/manipulator_dof", 6)),
            manipulator_config=np.asarray(get("mm/manipulator_config", [0.18, 0.35, 0.0, 0.35, 0.0, 0.10]), dtype=float),
            manipulator_thickness=float(get("mm/manipulator_thickness", 0.035)),
            manipulator_min_pos=np.asarray(get("mm/manipulator_min_pos", [-math.pi] * 6), dtype=float),
            manipulator_max_pos=np.asarray(get("mm/manipulator_max_pos", [math.pi] * 6), dtype=float),
            map_resolution=float(get("grid_map/resolution", 0.05)),
            car_safe_margin=float(get("optimization/safe_margin", 0.10)),
            mani_safe_margin=float(get("optimization/safe_margin_mani", 0.10)),
            self_safe_margin=float(get("optimization/self_safe_margin", 0.10)),
            ground_safe_dis=float(get("optimization/ground_safe_dis", 0.10)),
            base_mani_fixed_joint_xyz_ypr=np.asarray(get("mm/base_mani_fixed_joint_xyz_ypr", [0, 0, 0, 0, 0, 0]), dtype=float),
            use_fast_armer=bool(get("mm/use_fast_armer", True)),
            mesh_root=str(get("mm/mesh_root", "")),
        )
        return cls(p, grid_map=grid_map)

    def set_grid_map(self, grid_map: GridMapLike) -> None:
        self.grid_map = grid_map

    def _build_mesh_resources(self, mesh_root: str) -> dict[str, str]:
        prefix = (mesh_root.rstrip("/") + "/") if mesh_root else ""
        return {
            "mobile_base": prefix + "mobile_base.STL",
            "fastarmer_base0": prefix + "FastArmer/base_link.STL",
            "fastarmer_link1": prefix + "FastArmer/link1.STL",
            "fastarmer_link2": prefix + "FastArmer/link2.STL",
            "fastarmer_link3": prefix + "FastArmer/link3.STL",
            "fastarmer_link4": prefix + "FastArmer/link4.STL",
            "fastarmer_link5": prefix + "FastArmer/link5.STL",
            "fastarmer_link6": prefix + "FastArmer/link6.STL",
            "gripper_base": prefix + "FastArmer/gripper_base.dae",
            "gripper_left": prefix + "FastArmer/gripper_left.dae",
            "gripper_right": prefix + "FastArmer/gripper_right.dae",
            "ur5_base": prefix + "ur5/base.dae",
            "ur5_shoulder": prefix + "ur5/shoulder.dae",
            "ur5_upperarm": prefix + "ur5/upperarm.dae",
            "ur5_forearm": prefix + "ur5/forearm.dae",
            "ur5_wrist1": prefix + "ur5/wrist1.dae",
            "ur5_wrist2": prefix + "ur5/wrist2.dae",
            "ur5_wrist3": prefix + "ur5/wrist3.dae",
        }

    def _build_T_q_0(self) -> Array:
        xyz_ypr = np.asarray(self.params.base_mani_fixed_joint_xyz_ypr, dtype=float)
        T = np.eye(4, dtype=float)
        # C++ applies Z-Y-X angle-axis order for yaw, pitch, roll.
        R = self.euler2rotation(xyz_ypr[5], xyz_ypr[4], xyz_ypr[3])
        T[:3, :3] = R
        T[:3, 3] = xyz_ypr[:3]
        if self.params.override_t_q_0_like_cpp:
            T = np.eye(4, dtype=float)
            T[:3, 3] = np.array([0.03, -0.02, self.params.mobile_base_height], dtype=float)
        return T

    def set_color_set(self) -> None:
        raw = [
            (255, 31, 91),
            (0, 205, 108),
            (0, 154, 222),
            (255, 198, 30),
            (160, 177, 186),
            (234, 96, 22),
            (175, 88, 186),
            (166, 118, 29),
        ]
        self.color_set = [np.asarray(c, dtype=float) / 255.0 for c in raw]

    # ------------------------------------------------------------------
    # Getters matching C++ naming expectations
    # ------------------------------------------------------------------

    def get_mani_dof(self) -> int:
        return self.params.manipulator_dof

    def get_base_dof(self) -> int:
        return self.params.mobile_base_dof

    def get_base_wheel_base(self) -> float:
        return self.params.mobile_base_wheel_base

    def get_tq0(self) -> Array:
        return np.array(self.T_q_0, copy=True)

    def get_link_point(self) -> list[Array]:
        return [np.array(p, copy=True) for p in self.manipulator_link_pts]

    def get_mani_config(self) -> Array:
        return np.array(self.params.manipulator_config, copy=True)

    def get_base_max_vel(self) -> float:
        return self.params.mobile_base_max_vel

    def get_base_max_acc(self) -> float:
        return self.params.mobile_base_max_acc

    def get_use_fast_armer(self) -> bool:
        return self.params.use_fast_armer

    # C++/previous-protocol compatibility aliases
    getManiDof = get_mani_dof
    getBaseDof = get_base_dof
    getBaseWheelBase = get_base_wheel_base
    getTq0 = get_tq0
    getTq0 = get_tq0
    getLinkPoint = get_link_point
    getManiConfig = get_mani_config
    getBaseMaxVel = get_base_max_vel
    getBaseMaxAcc = get_base_max_acc
    getUseFastArmer = get_use_fast_armer

    # ------------------------------------------------------------------
    # Geometry math
    # ------------------------------------------------------------------

    @staticmethod
    def euler2rotation(r: float, p: float, y: float) -> Array:
        cr, sr = math.cos(r), math.sin(r)
        cp, sp = math.cos(p), math.sin(p)
        cy, sy = math.cos(y), math.sin(y)
        Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
        Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
        return Rx @ Ry @ Rz

    def cal_yaw(self, vel_car: Array, traj_dir: int) -> float:
        vel_car = np.asarray(vel_car, dtype=float)
        return math.atan2(float(traj_dir * vel_car[1]), float(traj_dir * vel_car[0]))

    def cal_R(self, vel_car: Array, traj_dir: int) -> Array:
        yaw = self.cal_yaw(vel_car, traj_dir)
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([[c, -s], [s, c]], dtype=float)

    def cald_Rldv(self, vel_car: Array, delta_p: Array, traj_dir: int) -> Array:
        vel_car = np.asarray(vel_car, dtype=float)
        delta_p = np.asarray(delta_p, dtype=float)
        v_norm = max(float(np.linalg.norm(vel_car)), 1e-12)
        vTv = max(float(vel_car @ vel_car), 1e-12)
        dRldv = np.column_stack((delta_p, self.B_h @ delta_p))
        return dRldv * traj_dir / v_norm - np.outer(self.cal_R(vel_car, traj_dir) @ delta_p, vel_car) / vTv

    def cald_yaw_dv(self, vel_car: Array) -> Array:
        vel_car = np.asarray(vel_car, dtype=float)
        vTv = max(float(vel_car @ vel_car), 1e-12)
        return self.B_h @ vel_car / vTv

    calYaw = cal_yaw
    calR = cal_R
    caldRldv = cald_Rldv
    caldYawdV = cald_yaw_dv

    def car_state_to_T(self, car_state: Array) -> Array:
        car_state = np.asarray(car_state, dtype=float)
        T = np.eye(4, dtype=float)
        c, s = math.cos(float(car_state[2])), math.sin(float(car_state[2]))
        T[:3, :3] = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)
        T[:3, 3] = np.array([car_state[0], car_state[1], 0.0], dtype=float)
        return T

    CarState2T = car_state_to_T

    # ------------------------------------------------------------------
    # Manipulator FK and differential FK
    # ------------------------------------------------------------------

    def get_a_joint_tran(self, joint_num: int, theta: float) -> tuple[Array, Array]:
        sinTheta = math.sin(theta)
        cosTheta = math.cos(theta)
        linkLength = float(self.params.manipulator_config[joint_num])
        T = np.eye(4, dtype=float)
        T_grad = np.zeros((4, 4), dtype=float)

        if self.params.use_fast_armer:
            if joint_num == 0:
                T[0, 0] = cosTheta; T[0, 2] = sinTheta
                T[1, 0] = sinTheta; T[1, 1] = 0.0; T[1, 2] = -cosTheta
                T[2, 1] = 1.0; T[2, 2] = 0.0; T[2, 3] = linkLength
                T_grad[0, 0] = -sinTheta; T_grad[0, 2] = cosTheta
                T_grad[1, 0] = cosTheta; T_grad[1, 2] = sinTheta
            elif joint_num == 1:
                T[0, 0] = cosTheta; T[0, 1] = -sinTheta; T[0, 3] = -linkLength * cosTheta
                T[1, 0] = sinTheta; T[1, 1] = cosTheta; T[1, 3] = -linkLength * sinTheta
                T_grad[0, 0] = -sinTheta; T_grad[0, 1] = -cosTheta; T_grad[0, 3] = linkLength * sinTheta
                T_grad[1, 0] = cosTheta; T_grad[1, 1] = -sinTheta; T_grad[1, 3] = -linkLength * cosTheta
            elif joint_num == 2:
                T[0, 0] = -sinTheta; T[0, 2] = cosTheta; T[0, 3] = -linkLength * sinTheta
                T[1, 0] = cosTheta; T[1, 1] = 0.0; T[1, 2] = sinTheta; T[1, 3] = linkLength * cosTheta
                T[2, 1] = 1.0; T[2, 2] = 0.0
                T_grad[0, 0] = -cosTheta; T_grad[0, 2] = -sinTheta; T_grad[0, 3] = -linkLength * cosTheta
                T_grad[1, 0] = -sinTheta; T_grad[1, 2] = cosTheta; T_grad[1, 3] = -linkLength * sinTheta
            elif joint_num == 3:
                T[0, 0] = cosTheta; T[0, 2] = -sinTheta
                T[1, 0] = sinTheta; T[1, 1] = 0.0; T[1, 2] = cosTheta
                T[2, 1] = -1.0; T[2, 2] = 0.0; T[2, 3] = linkLength
                T_grad[0, 0] = -sinTheta; T_grad[0, 2] = -cosTheta
                T_grad[1, 0] = cosTheta; T_grad[1, 2] = -sinTheta
            elif joint_num == 4:
                T[0, 0] = sinTheta; T[0, 2] = cosTheta
                T[1, 0] = -cosTheta; T[1, 1] = 0.0; T[1, 2] = sinTheta
                T[2, 1] = -1.0; T[2, 2] = 0.0
                T_grad[0, 0] = cosTheta; T_grad[0, 2] = -sinTheta
                T_grad[1, 0] = sinTheta; T_grad[1, 2] = cosTheta
            elif joint_num == 5:
                T[0, 0] = cosTheta; T[0, 1] = -sinTheta
                T[1, 0] = sinTheta; T[1, 1] = cosTheta
                T[2, 3] = linkLength
                T_grad[0, 0] = -sinTheta; T_grad[0, 1] = -cosTheta
                T_grad[1, 0] = cosTheta; T_grad[1, 1] = -sinTheta
            else:
                raise IndexError(f"unsupported FastArmer joint_num={joint_num}")
        else:
            if joint_num == 0 or joint_num == 3:
                T[0, 0] = cosTheta; T[0, 2] = -sinTheta
                T[1, 0] = sinTheta; T[1, 1] = 0.0; T[1, 2] = cosTheta
                T[2, 1] = -1.0; T[2, 2] = 0.0; T[2, 3] = linkLength
                T_grad[0, 0] = -sinTheta; T_grad[0, 2] = -cosTheta
                T_grad[1, 0] = cosTheta; T_grad[1, 2] = -sinTheta
            elif joint_num == 4:
                T[0, 0] = cosTheta; T[0, 2] = sinTheta
                T[1, 0] = sinTheta; T[1, 1] = 0.0; T[1, 2] = -cosTheta
                T[2, 1] = 1.0; T[2, 2] = 0.0; T[2, 3] = linkLength
                T_grad[0, 0] = -sinTheta; T_grad[0, 2] = cosTheta
                T_grad[1, 0] = cosTheta; T_grad[1, 2] = sinTheta
            elif joint_num == 1 or joint_num == 2:
                T[0, 0] = cosTheta; T[0, 1] = -sinTheta; T[0, 3] = linkLength * cosTheta
                T[1, 0] = sinTheta; T[1, 1] = cosTheta; T[1, 3] = linkLength * sinTheta
                T_grad[0, 0] = -sinTheta; T_grad[0, 1] = -cosTheta; T_grad[0, 3] = -linkLength * sinTheta
                T_grad[1, 0] = cosTheta; T_grad[1, 1] = -sinTheta; T_grad[1, 3] = linkLength * cosTheta
            elif joint_num == 5:
                T[0, 0] = cosTheta; T[0, 1] = -sinTheta
                T[1, 0] = sinTheta; T[1, 1] = cosTheta
                T[2, 3] = linkLength
                T_grad[0, 0] = -sinTheta; T_grad[0, 1] = -cosTheta
                T_grad[1, 0] = cosTheta; T_grad[1, 1] = -sinTheta
            else:
                raise IndexError(f"unsupported UR5 joint_num={joint_num}")

        return T, T_grad

    getAJointTran = get_a_joint_tran

    def get_joint_trans(self, theta: Array) -> tuple[list[Array], list[Array]]:
        theta = np.asarray(theta, dtype=float)
        T_joint: list[Array] = []
        T_joint_grad: list[Array] = []
        for i in range(self.params.manipulator_dof):
            T, Tg = self.get_a_joint_tran(i, float(theta[i]))
            T_joint.append(T)
            T_joint_grad.append(Tg)
        return T_joint, T_joint_grad

    getJointTrans = get_joint_trans

    def get_joint_t_mat(self, theta: Array) -> list[Array]:
        theta = np.asarray(theta, dtype=float)
        T_joint = [np.eye(4, dtype=float)]
        for i in range(max(self.params.manipulator_dof - 1, 0)):
            T, _ = self.get_a_joint_tran(i, float(theta[i]))
            T_joint.append(T)
        return T_joint

    getJointTMat = get_joint_t_mat

    # ------------------------------------------------------------------
    # Base collision checking points and gradients
    # ------------------------------------------------------------------

    def _base_corners(self, xy: Array, yaw: float, inflate_size: Array) -> list[Array]:
        xy = np.asarray(xy, dtype=float)
        inflate_size = np.asarray(inflate_size, dtype=float)
        R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]], dtype=float)
        dx = (self.params.mobile_base_length + inflate_size[0]) / 2.0 - self.params.mobile_base_check_radius
        dy = (self.params.mobile_base_width + inflate_size[1]) / 2.0 - self.params.mobile_base_check_radius
        deltas = [np.array([dx, dy]), np.array([dx, -dy]), np.array([-dx, -dy]), np.array([-dx, dy])]
        return [xy + R @ d for d in deltas]

    def get_car_pts(self, car_state: Array, inflate_size: Optional[Array] = None) -> list[Array]:
        car_state = np.asarray(car_state, dtype=float)
        if inflate_size is None:
            inflate_size = np.zeros(3, dtype=float)
        else:
            inflate_size = np.asarray(inflate_size, dtype=float)

        corners = self._base_corners(car_state[:2], float(car_state[2]), inflate_size)
        pts: list[Array] = []
        radius = max(self.params.mobile_base_check_radius, 1e-12)
        max_height = self.params.mobile_base_height + inflate_size[2]
        height = radius
        while height < max_height:
            for p in self._sample_rect_perimeter(corners, radius):
                pts.append(np.array([p[0], p[1], height], dtype=float))
            height += radius
        return pts

    getCarPts = get_car_pts

    @staticmethod
    def _sample_rect_perimeter(corners: Sequence[Array], step: float) -> list[Array]:
        pts = [np.array(c, dtype=float) for c in corners]
        for a, b in zip(corners, list(corners[1:]) + [corners[0]]):
            a = np.asarray(a, dtype=float)
            b = np.asarray(b, dtype=float)
            length = float(np.linalg.norm(b - a))
            if length <= 1e-12:
                continue
            dl = step
            while dl < length:
                pts.append(dl / length * (b - a) + a)
                dl += step
        return pts

    def get_car_pts_grad_new(
        self,
        pos_car: Array,
        vel_car: Array,
        traj_dir: int,
        inflate_size: Optional[Array] = None,
    ) -> tuple[list[Array], list[Array]]:
        pos_car = np.asarray(pos_car, dtype=float)
        vel_car = np.asarray(vel_car, dtype=float)
        inflate_size = np.zeros(3, dtype=float) if inflate_size is None else np.asarray(inflate_size, dtype=float)
        yaw = self.cal_yaw(vel_car, traj_dir)
        R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]], dtype=float)
        dRdYaw = np.array([[-math.sin(yaw), -math.cos(yaw)], [math.cos(yaw), -math.sin(yaw)]], dtype=float)
        dx = (self.params.mobile_base_length + inflate_size[0]) / 2.0 - self.params.mobile_base_check_radius
        dy = (self.params.mobile_base_width + inflate_size[1]) / 2.0 - self.params.mobile_base_check_radius
        deltas = [np.array([dx, dy]), np.array([dx, -dy]), np.array([-dx, -dy]), np.array([-dx, dy])]
        corners = [pos_car + R @ d for d in deltas]
        dcorner = [dRdYaw @ d for d in deltas]

        pts: list[Array] = []
        grads: list[Array] = []
        radius = max(self.params.mobile_base_check_radius, 1e-12)
        max_height = self.params.mobile_base_height + inflate_size[2]
        height = radius
        while height < max_height:
            # corners first
            for c, dc in zip(corners, dcorner):
                pts.append(np.array([c[0], c[1], height], dtype=float))
                grads.append(np.array(dc, dtype=float))
            # edges
            for k in range(4):
                a, b = corners[k], corners[(k + 1) % 4]
                da, db = dcorner[k], dcorner[(k + 1) % 4]
                length = float(np.linalg.norm(b - a))
                dl = radius
                while dl < length:
                    r = dl / length
                    p = r * (b - a) + a
                    dp = r * (db - da) + da
                    pts.append(np.array([p[0], p[1], height], dtype=float))
                    grads.append(np.array(dp, dtype=float))
                    dl += radius
            height += radius
        return pts, grads

    getCarPtsGradNew = get_car_pts_grad_new

    def get_car_pts_grad(
        self,
        pos_car: Array,
        vel_car: Array,
        traj_dir: int,
        inflate_size: Optional[Array] = None,
    ) -> tuple[list[Array], list[Array]]:
        # Retained for compatibility.  Internally converts dP/dyaw to dP/dv.
        pts, dpt_dyaw = self.get_car_pts_grad_new(pos_car, vel_car, traj_dir, inflate_size)
        dyaw_dv = self.cald_yaw_dv(vel_car)
        dpt_dv = [np.outer(dp, dyaw_dv) for dp in dpt_dyaw]
        return pts, dpt_dv

    getCarPtsGrad = get_car_pts_grad

    # ------------------------------------------------------------------
    # Collision checks
    # ------------------------------------------------------------------

    def _distance(self, point: Array, precise: bool = True) -> float:
        if self.grid_map is None:
            return math.inf
        if precise and hasattr(self.grid_map, "get_precise_distance"):
            return float(self.grid_map.get_precise_distance(point))
        if hasattr(self.grid_map, "get_distance"):
            return float(self.grid_map.get_distance(point))
        if hasattr(self.grid_map, "evaluate_edt_with_grad"):
            dist, _ = self.grid_map.evaluate_edt_with_grad(point)
            return float(dist)
        raise AttributeError("grid_map must implement get_distance, get_precise_distance, or evaluate_edt_with_grad")

    def check_car_obs_collision(self, car_state: Array, precise: bool = True, safe: bool = False) -> tuple[bool, float]:
        car_pts = self.get_car_pts(car_state)
        safe_dist = self.params.mobile_base_check_radius + (self.params.car_safe_margin if safe else 0.0) + self.params.map_resolution
        min_dist = safe_dist
        for p in car_pts:
            dist = self._distance(p, precise=precise)
            if dist < safe_dist:
                return True, dist
            min_dist = min(min_dist, dist)
        return False, min_dist

    checkCarObsCollision = check_car_obs_collision

    def check_mani_obs_collision(self, car_state: Array, mani_state: Array, safe: bool = False) -> tuple[bool, float]:
        car_state = np.asarray(car_state, dtype=float)
        mani_state = np.asarray(mani_state, dtype=float)
        T_q = self.car_state_to_T(car_state)
        T_now = T_q @ self.T_q_0
        T_joint, _ = self.get_joint_trans(mani_state)
        safe_dist = self.params.manipulator_thickness + (self.params.mani_safe_margin if safe else 0.0)
        min_dist = safe_dist
        for i in range(self.params.manipulator_dof):
            T_now = T_now @ T_joint[i]
            for j in range(self.manipulator_link_pts[i].shape[1]):
                pt = (T_now @ self.manipulator_link_pts[i][:, j])[:3]
                if pt[2] < self.params.ground_safe_dis:
                    return True, float(pt[2])
                dist = self._distance(pt, precise=True)
                if dist < safe_dist:
                    return True, dist
                min_dist = min(min_dist, dist)
        return False, min_dist

    checkManiObsCollision = check_mani_obs_collision

    def check_car_mani_collision(self, mani_state: Array, safe: bool = False) -> tuple[bool, float]:
        mani_state = np.asarray(mani_state, dtype=float)
        safe_dist = self.params.mobile_base_check_radius + self.params.manipulator_thickness + (self.params.self_safe_margin if safe else 0.0)
        car_pts = self.get_car_pts(np.zeros(3, dtype=float))
        T_joint, _ = self.get_joint_trans(mani_state)
        if self.params.manipulator_dof <= 0:
            return False, safe_dist
        T_now = self.T_q_0 @ T_joint[0]
        min_dist = safe_dist
        for i in range(1, self.params.manipulator_dof):
            T_now = T_now @ T_joint[i]
            for j in range(self.manipulator_link_pts[i].shape[1]):
                pt = (T_now @ self.manipulator_link_pts[i][:, j])[:3]
                for cp in car_pts:
                    dist = float(np.linalg.norm(pt - cp))
                    if dist < safe_dist:
                        return True, dist
                    min_dist = min(min_dist, dist)
        return False, min_dist

    checkCarManiCollision = check_car_mani_collision

    def check_mani_mani_collision(self, mani_state: Array, safe: bool = False) -> tuple[bool, float]:
        mani_state = np.asarray(mani_state, dtype=float)
        safe_dist = 2.0 * self.params.manipulator_thickness + (self.params.self_safe_margin if safe else 0.0)
        T_joint, _ = self.get_joint_trans(mani_state)
        points_to_check: list[Array] = []
        num_to_check = 0
        min_dist = safe_dist
        T_now = np.eye(4, dtype=float)
        for i in range(self.params.manipulator_dof):
            T_now = T_now @ T_joint[i]
            if i >= 2:
                num_to_check += self.manipulator_link_pts[i - 2].shape[1]
            for j in range(self.manipulator_link_pts[i].shape[1]):
                pt = (T_now @ self.manipulator_link_pts[i][:, j])[:3]
                points_to_check.append(pt)
                for k in range(num_to_check):
                    dist = float(np.linalg.norm(pt - points_to_check[k]))
                    if dist < safe_dist:
                        return True, dist
                    min_dist = min(min_dist, dist)
        return False, min_dist

    checkManiManiCollision = check_mani_mani_collision

    def check_mani_collision(self, car_state: Array, mani_state: Array, safe: bool = False) -> bool:
        for fn in (self.check_mani_obs_collision, lambda c, m, s: self.check_car_mani_collision(m, s), lambda c, m, s: self.check_mani_mani_collision(m, s)):
            hit, _ = fn(car_state, mani_state, safe)
            if hit:
                return True
        return False

    checkManicollision = check_mani_collision

    def check_collision(self, car_state: Array, mani_state: Array, safe: bool = False) -> tuple[bool, int]:
        hit, _ = self.check_car_obs_collision(car_state, precise=True, safe=safe)
        if hit:
            return True, 0
        hit, _ = self.check_mani_obs_collision(car_state, mani_state, safe=safe)
        if hit:
            return True, 1
        hit, _ = self.check_car_mani_collision(mani_state, safe=safe)
        if hit:
            return True, 2
        hit, _ = self.check_mani_mani_collision(mani_state, safe=safe)
        if hit:
            return True, 3
        return False, -1

    checkcollision = check_collision

    # ------------------------------------------------------------------
    # Collision sphere model
    # ------------------------------------------------------------------

    def set_link_point(self) -> None:
        self.manipulator_link_pts.clear()
        dof = self.params.manipulator_dof
        if self.params.use_fast_armer:
            tables = {
                0: [(0, 0, 0), (0, 0, 0.05), (0, 0, -0.05), (0, -0.05, 0)],
                1: [(0.00, 0, 0), (0.07, 0, 0), (0.14, 0, 0), (0.21, 0, 0), (0.28, 0, 0), (0.35, 0, 0)],
                2: [(0, 0, 0)],
                3: [(0, 0.07, 0), (0, 0.14, 0), (0, 0.21, 0), (0, 0.28, 0), (0, 0.35, 0)],
                4: [(0, 0, 0)],
                5: [(0, 0, -0.10), (0, 0.03, -0.10), (0, -0.03, -0.10), (0, 0.05, -0.05), (0, -0.05, -0.05), (0, 0.06, 0), (0, -0.06, 0)],
            }
        else:
            tables = {
                0: [(0, 0, 0), (0, 0.05, 0)],
                1: [(0, 0, 0.14), (-0.1, 0, 0.14), (-0.2, 0, 0.14), (-0.3, 0, 0.14), (-0.4, 0, 0.14)],
                2: [(0, 0, 0), (-0.1, 0, 0), (-0.2, 0, 0), (-0.3, 0, 0), (-0.4, 0, 0)],
                3: [(0, 0, 0)],
                4: [(0, 0, 0)],
                5: [(0, 0, 0)],
            }
        for i in range(dof):
            pts = tables.get(i, [(0, 0, 0)])
            mat = np.ones((4, len(pts)), dtype=float)
            for j, p in enumerate(pts):
                mat[:3, j] = np.asarray(p, dtype=float)
            self.manipulator_link_pts.append(mat)

    setLinkPoint = set_link_point

    def set_gripper_point(self, gripper_close: bool) -> None:
        if not self.params.use_fast_armer or len(self.manipulator_link_pts) < 6 or self.manipulator_link_pts[5].shape[1] < 7:
            return
        if gripper_close:
            self.manipulator_link_pts[5][:, 5] = np.array([0, 0.02, -0.01, 1.0])
            self.manipulator_link_pts[5][:, 6] = np.array([0, -0.02, -0.01, 1.0])
        else:
            self.manipulator_link_pts[5][:, 5] = np.array([0, 0.06, 0.0, 1.0])
            self.manipulator_link_pts[5][:, 6] = np.array([0, -0.06, 0.0, 1.0])

    setGripperPoint = set_gripper_point

    # ------------------------------------------------------------------
    # Visualization-data generation, replacing ROS MarkerArray publication
    # ------------------------------------------------------------------

    def get_marker(self, marker_id: int, namespace: str, alpha: float, T: Array, mesh_file: str) -> MeshMarker:
        return MeshMarker(marker_id=marker_id, namespace=namespace, alpha=alpha, transform=np.array(T, copy=True), mesh_resource=mesh_file)

    getMarker = get_marker

    def get_car_marker_array(self, namespace: str, idx: int, alpha: float, state: Array) -> list[MeshMarker]:
        state = np.asarray(state, dtype=float)
        T = self.car_state_to_T(state)
        T[2, 3] = 0.06
        return [self.get_marker(idx * self.params.vis_idx_size + 0, namespace, alpha, T, self.mesh_resources["mobile_base"])]

    getCarMarkerArray = get_car_marker_array

    def get_mani_check_ball_marker(self, namespace: str, idx: int, alpha: float, car_state: Array, joint_state: Array) -> list[SphereListMarker]:
        markers: list[SphereListMarker] = []
        T_now = self.car_state_to_T(car_state) @ self.T_q_0
        joint_trans, _ = self.get_joint_trans(joint_state)
        for i in range(self.params.manipulator_dof):
            T_now = T_now @ joint_trans[i]
            pts = [(T_now @ self.manipulator_link_pts[i][:, j])[:3] for j in range(self.manipulator_link_pts[i].shape[1])]
            color = self.color_set[(i + 1) % len(self.color_set)] if self.color_set else np.array([1, 0, 0], dtype=float)
            markers.append(SphereListMarker(idx + 1001 + i, namespace, alpha, self.params.manipulator_thickness, pts, color=color))
        return markers

    def get_mm_marker_array(
        self,
        namespace: str,
        idx: int,
        alpha: float,
        car_state: Array,
        joint_state: Array,
        gripper_close: bool,
    ) -> list[MeshMarker]:
        markers: list[MeshMarker] = []
        markers.extend(self.get_car_marker_array(namespace, idx, alpha, car_state))
        markers.extend(self.get_mani_marker_array(namespace, idx, alpha, car_state, joint_state, gripper_close))
        return markers

    getMMMarkerArray = get_mm_marker_array

    def get_mani_marker_array(
        self,
        namespace: str,
        idx: int,
        alpha: float,
        car_state: Array,
        joint_state: Array,
        gripper_close: bool,
    ) -> list[MeshMarker]:
        if self.params.use_fast_armer:
            return self._get_fastarmer_marker_array(namespace, idx, alpha, car_state, joint_state, gripper_close)
        return self._get_ur5_marker_array(namespace, idx, alpha, car_state, joint_state)

    getManiMarkerArray = get_mani_marker_array

    def _get_fastarmer_marker_array(self, ns: str, idx: int, alpha: float, car_state: Array, theta: Array, gripper_close: bool) -> list[MeshMarker]:
        # This mirrors C++ getManiMarkerArray at a coarse transform level.
        theta = np.asarray(theta, dtype=float)
        markers: list[MeshMarker] = []
        T_now = self.car_state_to_T(car_state) @ self.T_q_0
        base = idx * self.params.vis_idx_size

        def T_fixed(r=0.0, p=0.0, y=0.0, xyz=(0.0, 0.0, 0.0)) -> Array:
            T = np.eye(4, dtype=float)
            T[:3, :3] = self.euler2rotation(r, p, y)
            T[:3, 3] = np.asarray(xyz, dtype=float)
            return T

        T_now = T_now @ T_fixed(y=-math.pi / 2)
        markers.append(self.get_marker(base + 11, ns, alpha, T_now, self.mesh_resources["fastarmer_base0"]))
        mesh_keys = ["fastarmer_link1", "fastarmer_link2", "fastarmer_link3", "fastarmer_link4", "fastarmer_link5", "fastarmer_link6"]
        # Use the analytical transforms for consistency with collision/FK.
        T_col = self.car_state_to_T(car_state) @ self.T_q_0
        joint_trans, _ = self.get_joint_trans(theta)
        for i, key in enumerate(mesh_keys[: self.params.manipulator_dof]):
            T_col = T_col @ joint_trans[i]
            markers.append(self.get_marker(base + 12 + i, ns, alpha, T_col, self.mesh_resources[key]))
        # Simple gripper markers placed at current end frame; detailed finger pose can be refined later.
        if self.params.manipulator_dof > 0:
            T_gripper = np.array(T_col, copy=True)
            T_gripper[:3, 3] += np.array([0.005, 0.005, 0.061])
            markers.append(self.get_marker(base + 18, ns, alpha, T_gripper, self.mesh_resources["gripper_base"]))
            offset = 0.02 if gripper_close else 0.06
            for marker_id, side, yoff in [(base + 19, "gripper_left", offset), (base + 20, "gripper_right", -offset)]:
                T_finger = np.array(T_gripper, copy=True)
                T_finger[:3, 3] += np.array([-0.003, yoff, 0.0])
                markers.append(self.get_marker(marker_id, ns, alpha, T_finger, self.mesh_resources[side]))
        return markers

    def _get_ur5_marker_array(self, ns: str, idx: int, alpha: float, car_state: Array, theta: Array) -> list[MeshMarker]:
        theta = np.asarray(theta, dtype=float)
        markers: list[MeshMarker] = []
        T_now = self.car_state_to_T(car_state) @ self.T_q_0
        base = idx * self.params.vis_idx_size
        keys = ["ur5_base", "ur5_shoulder", "ur5_upperarm", "ur5_forearm", "ur5_wrist1", "ur5_wrist2", "ur5_wrist3"]
        markers.append(self.get_marker(base + 11, ns, alpha, T_now, self.mesh_resources[keys[0]]))
        joint_trans, _ = self.get_joint_trans(theta)
        for i in range(min(self.params.manipulator_dof, 6)):
            T_now = T_now @ joint_trans[i]
            markers.append(self.get_marker(base + 12 + i, ns, alpha, T_now, self.mesh_resources[keys[i + 1]]))
        return markers

