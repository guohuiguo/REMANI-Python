"""System-level Python port of kino_astar.h / kino_astar.cpp.

The C++ KinoAstar first performs a nonholonomic base search over [x, y, yaw],
then calls SampleMani to sample/repair manipulator states along that base route.
This module keeps that engineering contract.  It removes ROS markers and OMPL
hard dependencies, while exposing the same high-level output consumed by
PolyTrajOptimizer.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Optional, Sequence

import numpy as np

from remani_py.traj_utils.plan_container import CarFlatTrajData

from .common import (
    car_obs_free,
    collision_free_mm,
    curvature_weighted_distance,
    evaluate_duration,
    evaluate_length,
    interpolate_angle,
    normalize_angle,
    singularity_from_motion,
    yaw_to_dir,
)
from .sample_mani_rrt import SampleMani, SampleManiConfig
from .se2_state_space import SE2StateSpaceProtocol, make_se2_state_space

Array = np.ndarray


class KinoStatus(IntEnum):
    REACH_HORIZON = 1
    REACH_END = 2
    NO_PATH = 3
    REACH_END_BUT_SHOT_FAILS = 4
    START_COLLISION = 5
    GOAL_COLLISION = 6


class NodeState(IntEnum):
    IN_CLOSE_SET = 0
    IN_OPEN_SET = 1
    NOT_EXPAND = 2


@dataclass
class PathNode:
    index: Array = field(default_factory=lambda: np.zeros(2, dtype=int))
    yaw_idx: int = 0
    state: Array = field(default_factory=lambda: np.zeros(3, dtype=float))
    g_score: float = 0.0
    f_score: float = 0.0
    penalty_score: float = 0.0
    input: Array = field(default_factory=lambda: np.zeros(2, dtype=float))
    parent: Optional["PathNode"] = None
    node_state: NodeState = NodeState.NOT_EXPAND
    singul: int = 0


@dataclass
class KinoAstarConfig:
    manipulator_dof: int = 6
    mobile_base_dof: int = 2
    yaw_resolution: float = 0.3
    lambda_heu: float = 5.0
    allocate_num: int = 100000
    max_search_time: float = 0.1
    traj_forward_penalty: float = 1.0
    traj_back_penalty: float = 1.0
    traj_gear_switch_penalty: float = 15.0
    traj_steer_penalty: float = 0.5
    traj_steer_change_penalty: float = 0.0
    oneshot_check_len: float = 0.2
    check_num: int = 5
    oneshot_range: float = 5.0
    sample_time: float = 0.1
    planning_horizon: float = 10.0
    dist_resolution: float = 0.2
    try_astar_times: int = 20
    non_singul_vel: float = 0.01
    max_vel: float = 0.7
    max_acc: float = 1.4
    max_arc: float = 0.9
    min_turning_radius: float = 0.1
    curvature_dis_coeff: float = 0.4
    mobile_base_wheel_base: float = 0.370445
    use_reeds_shepp_shot: bool = True
    se2_state_space: str = "reeds_shepp"
    fallback_se2_state_space: str = "linear"
    se2_yaw_weight: float = 0.5

    @property
    def traj_dim(self) -> int:
        return self.mobile_base_dof + self.manipulator_dof

    @property
    def time_resolution(self) -> float:
        return self.dist_resolution / max(self.max_vel, 1e-6)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "KinoAstarConfig":
        def get(key: str, default: Any) -> Any:
            return data.get(key, data.get(key.replace("/", "_"), default))
        return cls(
            manipulator_dof=int(get("mm/manipulator_dof", 6)),
            mobile_base_dof=int(get("mm/mobile_base_dof", 2)),
            yaw_resolution=float(get("search/yaw_resolution", 0.3)),
            lambda_heu=float(get("search/lambda_heu", 5.0)),
            allocate_num=int(get("search/allocate_num", 100000)),
            max_search_time=float(get("search/max_seach_time", get("search/max_search_time", 0.1))),
            traj_forward_penalty=float(get("search/traj_forward_penalty", 1.0)),
            traj_back_penalty=float(get("search/traj_back_penalty", 1.0)),
            traj_gear_switch_penalty=float(get("search/traj_gear_switch_penalty", 15.0)),
            traj_steer_penalty=float(get("search/traj_steer_penalty", 0.5)),
            traj_steer_change_penalty=float(get("search/traj_steer_change_penalty", 0.0)),
            max_arc=float(get("search/max_arc", 0.9)),
            oneshot_check_len=float(get("search/oneshot_check_len", 0.2)),
            check_num=int(get("search/check_num", 5)),
            oneshot_range=float(get("search/oneshot_range", 5.0)),
            sample_time=float(get("search/sample_time", 0.1)),
            min_turning_radius=float(get("search/min_turning_radius", 0.1)),
            curvature_dis_coeff=float(get("search/curvatureDisCoe", 0.4)),
            non_singul_vel=float(get("mm/mobile_base_non_singul_vel", 0.01)),
            dist_resolution=float(get("search/dist_resolution", 0.2)),
            try_astar_times=int(get("search/try_astar_times", 20)),
            planning_horizon=float(get("fsm/planning_horizon", 10.0)),
            mobile_base_wheel_base=float(get("mm/mobile_base_wheel_base", 0.370445)),
            se2_state_space=str(get("search/se2_state_space", "reeds_shepp")),
            max_vel=float(get("mm/mobile_base_max_vel", get("max_vel", 0.7))),
            max_acc=float(get("mm/mobile_base_max_acc", get("max_acc", 1.4))),
        )


class _NodeHashTable:
    def __init__(self) -> None:
        self.data: dict[tuple[int, int, int], PathNode] = {}

    def insert(self, idx: Array, yaw_idx: int, node: PathNode) -> None:
        self.data[(int(idx[0]), int(idx[1]), int(yaw_idx))] = node

    def find(self, idx: Array, yaw_idx: int) -> Optional[PathNode]:
        return self.data.get((int(idx[0]), int(idx[1]), int(yaw_idx)))

    def clear(self) -> None:
        self.data.clear()


class KinoAstar:
    def __init__(self, config: Optional[KinoAstarConfig] = None, grid_map: Optional[Any] = None, mm_config: Optional[Any] = None, mani_sample: Optional[SampleMani] = None, state_space: Optional[SE2StateSpaceProtocol] = None) -> None:
        self.config = config if config is not None else KinoAstarConfig()
        self.sdf_map = grid_map
        self.mm_config = mm_config
        self.state_space: SE2StateSpaceProtocol = state_space if state_space is not None else make_se2_state_space(
            self.config.se2_state_space,
            turning_radius=max(self.config.min_turning_radius, 1.0e-6),
            yaw_weight=self.config.se2_yaw_weight,
        )
        sample_cfg = SampleManiConfig(
            mobile_base_dof=self.config.mobile_base_dof,
            manipulator_dof=self.config.manipulator_dof,
            check_num=self.config.check_num,
            max_mani_search_time=self.config.max_search_time,
        )
        self.mani_sample = mani_sample if mani_sample is not None else SampleMani(sample_cfg, mm_config)
        self.expanded_nodes = _NodeHashTable()
        self.open_set: list[tuple[float, int, PathNode]] = []
        self.path_nodes: list[PathNode] = []
        self.flat_trajs: list[CarFlatTrajData] = []
        self.sample_trajs: list[Array] = []
        self.start_state = np.zeros(4, dtype=float)
        self.end_state = np.zeros(4, dtype=float)
        self.start_ctrl = np.zeros(2, dtype=float)
        self.total_traj_time = 0.0
        self.has_path = False
        self.iter_num = 0
        self._heap_counter = 0
        self.grid_interval = 0.1
        self.max_steer = math.atan(self.config.mobile_base_wheel_base / max(self.config.min_turning_radius, 1e-6))
        self.shot_length_list: list[float] = []
        self.shot_time_list: list[float] = []
        self.shot_index: list[int] = []
        self.shot_s_list: list[int] = []

    # ------------------------------------------------------------------
    # Config / lifecycle
    # ------------------------------------------------------------------

    def set_param(self, config: Optional[KinoAstarConfig | dict[str, Any]] = None, env: Optional[Any] = None, mm_config: Optional[Any] = None) -> None:
        if isinstance(config, dict):
            self.config = KinoAstarConfig.from_dict(config)
        elif isinstance(config, KinoAstarConfig):
            self.config = config
        if env is not None:
            self.sdf_map = env
            self.grid_interval = float(env.get_resolution()) if hasattr(env, "get_resolution") else self.grid_interval
        if mm_config is not None:
            self.mm_config = mm_config
            self.mani_sample.mm_config = mm_config
            if hasattr(mm_config, "get_base_max_vel"):
                self.config.max_vel = float(mm_config.get_base_max_vel())
            if hasattr(mm_config, "get_base_max_acc"):
                self.config.max_acc = float(mm_config.get_base_max_acc())
            if hasattr(mm_config, "get_mani_dof"):
                self.config.manipulator_dof = int(mm_config.get_mani_dof())
            if hasattr(mm_config, "get_base_wheel_base"):
                self.config.mobile_base_wheel_base = float(mm_config.get_base_wheel_base())
        self.state_space = make_se2_state_space(
            self.config.se2_state_space,
            turning_radius=max(self.config.min_turning_radius, 1.0e-6),
            yaw_weight=self.config.se2_yaw_weight,
        )
        self.max_steer = math.atan(self.config.mobile_base_wheel_base / max(self.config.min_turning_radius, 1e-6))

    setParam = set_param

    def reset(self) -> None:
        self.expanded_nodes.clear()
        self.open_set.clear()
        self.path_nodes.clear()
        self.flat_trajs.clear()
        self.sample_trajs.clear()
        self.has_path = False
        self.iter_num = 0
        self._heap_counter = 0
        self.shot_length_list.clear()
        self.shot_time_list.clear()
        self.shot_index.clear()
        self.shot_s_list.clear()

    # ------------------------------------------------------------------
    # Public entrypoint used by PolyTrajOptimizer
    # ------------------------------------------------------------------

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
    ) -> tuple[KinoStatus, list[list[Array]], list[list[float]], list[int], list[Array]]:
        simple_path_container: list[list[Array]] = []
        yaw_list_container: list[list[float]] = []
        singul_container: list[int] = []
        t_list_container: list[Array] = []

        self.reset()
        start_pos = np.asarray(start_pos, dtype=float)
        end_pos = np.asarray(end_pos, dtype=float)
        start_vel = np.asarray(start_vel, dtype=float)
        end_vel = np.asarray(end_vel, dtype=float)
        init_ctrl = np.asarray(init_ctrl, dtype=float)
        start_state = np.zeros(4 + self.config.manipulator_dof, dtype=float)
        start_state[:2] = start_pos[:2]
        start_state[2] = normalize_angle(start_yaw)
        start_state[3] = np.linalg.norm(start_vel[:2]) * int(start_singul)
        start_state[4:] = start_pos[-self.config.manipulator_dof :] if self.config.manipulator_dof else []
        end_state = np.zeros_like(start_state)
        end_state[:2] = end_pos[:2]
        end_state[2] = normalize_angle(end_yaw)
        end_state[3] = 0.0
        end_state[4:] = end_pos[-self.config.manipulator_dof :] if self.config.manipulator_dof else []

        if self.mm_config is not None:
            if not collision_free_mm(self.mm_config, start_state[:3], start_state[4:]):
                return KinoStatus.START_COLLISION, [], [], [], []
            if not collision_free_mm(self.mm_config, end_state[:3], end_state[4:]):
                return KinoStatus.GOAL_COLLISION, [], [], [], []

        start_goal_is_close = float(np.linalg.norm(start_pos[:2] - end_pos[:2])) < 8e-2 and self.config.manipulator_dof > 0 and float(np.linalg.norm(start_pos[-self.config.manipulator_dof :] - end_pos[-self.config.manipulator_dof :])) > 1e-1
        astar_succ = False
        if continuous_failures_count < self.config.try_astar_times and not start_goal_is_close:
            status = self.search(start_state, end_state, init_ctrl)
            astar_succ = bool(status == KinoStatus.REACH_END and self.has_path)
        else:
            status = KinoStatus.NO_PATH

        if self.sdf_map is not None and hasattr(self.sdf_map, "reset_astar_buffer"):
            self.sdf_map.reset_astar_buffer()

        if astar_succ:
            self.get_kino_node()
            car_state_list, car_state_check, init_t_list, singul_temp = self._base_samples_for_mani()
        else:
            car_state_list, car_state_check, init_t_list, singul_temp = self._fallback_base_samples(start_pos, end_pos, start_yaw, end_yaw)

        sample_succ, simple_path_container, singul_container, yaw_list_container, t_list_container = self.mani_sample.sample_mani_search(
            astar_succ,
            start_pos[-self.config.manipulator_dof :] if self.config.manipulator_dof else np.zeros(0),
            end_pos[-self.config.manipulator_dof :] if self.config.manipulator_dof else np.zeros(0),
            car_state_list,
            car_state_check,
            init_t_list,
            singul_temp,
            int(start_singul),
        )
        if not sample_succ:
            return KinoStatus.NO_PATH, [], [], [], []

        achieve_horizon = self._truncate_by_horizon(simple_path_container, yaw_list_container, singul_container, t_list_container)
        return (KinoStatus.REACH_HORIZON if achieve_horizon else KinoStatus.REACH_END), simple_path_container, yaw_list_container, singul_container, t_list_container

    KinoAstarSearchAndGetSimplePath = search_and_get_simple_path
    astar_with_min_traj = search_and_get_simple_path

    # ------------------------------------------------------------------
    # Kino-A* search over [x, y, yaw]
    # ------------------------------------------------------------------

    def search(self, start_state: Array, end_state: Array, init_ctrl: Array) -> KinoStatus:
        if self.sdf_map is None:
            # No map attached: use direct base segment and let SampleMani handle joints.
            self.sample_trajs = [start_state[:3].copy(), end_state[:3].copy()]
            self.has_path = True
            return KinoStatus.REACH_END
        self.start_state = np.asarray(start_state[:4], dtype=float).copy()
        self.end_state = np.asarray(end_state[:4], dtype=float).copy()
        self.start_ctrl = np.asarray(init_ctrl, dtype=float).copy()
        start_node = PathNode(
            index=self.sdf_map.pos2d_to_index(self.start_state[:2]),
            yaw_idx=self.yaw_to_index(self.start_state[2]),
            state=self.start_state[:3].copy(),
            g_score=0.0,
            input=np.zeros(2, dtype=float),
            singul=self.get_singularity(self.start_state[3]),
            node_state=NodeState.IN_OPEN_SET,
        )
        start_node.f_score = self.config.lambda_heu * self.get_heu(start_node.state, self.end_state[:3])
        self._push_open(start_node)
        self.expanded_nodes.insert(start_node.index, start_node.yaw_idx, start_node)
        init_search = start_node.singul == 0
        t0 = time.monotonic()
        while self.open_set:
            if time.monotonic() - t0 > self.config.max_search_time:
                return KinoStatus.NO_PATH
            _, _, cur = heapq.heappop(self.open_set)
            if cur.node_state == NodeState.IN_CLOSE_SET:
                continue
            cur.node_state = NodeState.IN_CLOSE_SET
            self.iter_num += 1
            if np.linalg.norm(cur.state[:2] - self.end_state[:2]) < self.config.oneshot_range and init_search:
                if self.is_shot_success(cur.state, self.end_state[:3], cur.singul):
                    self.retrieve_path(cur)
                    self.has_path = True
                    return KinoStatus.REACH_END
            for ctrl in self._input_primitives(init_search, cur):
                singul = self.get_singularity(ctrl[1])
                pro_state = self.state_transit(cur.state, ctrl)
                pro_state[2] = normalize_angle(pro_state[2])
                if not self.sdf_map.is_in_map(pro_state[:2]):
                    continue
                pro_id = self.sdf_map.pos2d_to_index(pro_state[:2])
                pro_yaw_id = self.yaw_to_index(pro_state[2])
                old = self.expanded_nodes.find(pro_id, pro_yaw_id)
                if old is not None and old.node_state == NodeState.IN_CLOSE_SET:
                    continue
                if np.linalg.norm(pro_id - cur.index) == 0 and pro_yaw_id == cur.yaw_idx:
                    continue
                if not self._primitive_collision_free(cur.state, ctrl):
                    continue
                tmp_g = self._primitive_cost(cur, ctrl, singul)
                tmp_f = tmp_g + self.config.lambda_heu * self.get_heu(pro_state, self.end_state[:3])
                if old is None:
                    node = PathNode(index=pro_id, yaw_idx=pro_yaw_id, state=pro_state, g_score=tmp_g, f_score=tmp_f, input=ctrl.copy(), parent=cur, node_state=NodeState.IN_OPEN_SET, singul=singul)
                    self.expanded_nodes.insert(pro_id, pro_yaw_id, node)
                    self._push_open(node)
                elif old.node_state == NodeState.IN_OPEN_SET and tmp_g < old.g_score:
                    old.state = pro_state
                    old.g_score = tmp_g
                    old.f_score = tmp_f
                    old.input = ctrl.copy()
                    old.parent = cur
                    old.singul = singul
                    self._push_open(old)
            init_search = True
        return KinoStatus.NO_PATH

    def _push_open(self, node: PathNode) -> None:
        self._heap_counter += 1
        heapq.heappush(self.open_set, (float(node.f_score), self._heap_counter, node))

    def _input_primitives(self, init_search: bool, cur: PathNode) -> list[Array]:
        out: list[Array] = []
        grid = max(float(self.grid_interval), 1e-3)
        if not init_search and abs(self.start_state[3]) > 1e-9:
            arcs = np.arange(grid, 2.0 * grid + 1e-6, grid) if self.start_state[3] > 0 else np.arange(-grid, -2.0 * grid - 1e-6, -grid)
            for arc in arcs:
                out.append(np.array([0.0, float(arc)], dtype=float))
            return out
        arc_values = np.arange(-self.config.max_arc, self.config.max_arc + 1e-6, 0.5 * self.config.max_arc)
        steer_values = np.arange(-self.max_steer, self.max_steer + 1e-6, 0.5 * self.max_steer)
        for arc in arc_values:
            if abs(arc) < 1e-2:
                continue
            for steer in steer_values:
                if abs(steer) > self.max_steer * 0.9 and abs(arc) > self.config.max_arc * 0.9:
                    continue
                out.append(np.array([float(steer), float(arc)], dtype=float))
        return out

    def _primitive_collision_free(self, state: Array, ctrl: Array) -> bool:
        if self.mm_config is None:
            return True
        for k in range(1, max(self.config.check_num, 1) + 1):
            partial = np.array([ctrl[0], ctrl[1] * k / max(self.config.check_num, 1)], dtype=float)
            xt = self.state_transit(state, partial)
            xt[2] = normalize_angle(xt[2])
            if not car_obs_free(self.mm_config, xt):
                return False
        return True

    def _primitive_cost(self, cur: PathNode, ctrl: Array, singul: int) -> float:
        arc = abs(float(ctrl[1]))
        cost = cur.g_score
        cost += arc * (self.config.traj_forward_penalty if singul > 0 else self.config.traj_back_penalty)
        if singul * cur.singul < 0:
            cost += self.config.traj_gear_switch_penalty
        cost += self.config.traj_steer_penalty * abs(float(ctrl[0])) * arc
        cost += self.config.traj_steer_change_penalty * abs(float(ctrl[0] - cur.input[0]))
        return float(cost)

    def state_transit(self, state0: Array, ctrl_input: Array) -> Array:
        state0 = np.asarray(state0, dtype=float)
        psi = float(ctrl_input[0])
        s = float(ctrl_input[1])
        state1 = np.zeros(3, dtype=float)
        if abs(psi) > 1e-4:
            k = self.config.mobile_base_wheel_base / math.tan(psi)
            state1[0] = state0[0] + k * (math.sin(state0[2] + s / k) - math.sin(state0[2]))
            state1[1] = state0[1] - k * (math.cos(state0[2] + s / k) - math.cos(state0[2]))
            state1[2] = state0[2] + s / k
        else:
            state1[0] = state0[0] + s * math.cos(state0[2])
            state1[1] = state0[1] + s * math.sin(state0[2])
            state1[2] = state0[2]
        state1[2] = normalize_angle(state1[2])
        return state1

    stateTransit = state_transit

    def yaw_to_index(self, yaw: float) -> int:
        return int(math.floor(normalize_angle(yaw) / max(self.config.yaw_resolution, 1e-6)))

    yawToIndex = yaw_to_index
    normalize_angle = staticmethod(normalize_angle)

    def get_singularity(self, vel: float) -> int:
        if abs(float(vel)) <= self.config.non_singul_vel:
            return 0
        return 1 if vel >= 0 else -1

    getSingularity = get_singularity

    def get_heu(self, x1: Array, x2: Array) -> float:
        return float(np.linalg.norm(np.asarray(x1)[:2] - np.asarray(x2)[:2]))

    getHeu = get_heu

    def is_shot_success(self, state1: Array, state2: Array, last_dir: int) -> bool:
        if self.mm_config is None:
            return True
        pts = self.state_space.sample_segment(state1, state2, self.config.oneshot_check_len / 2.0)
        if len(pts) < 2:
            return True
        # Keep C++ behavior: reject one-shot if it requires extra gear switching.
        dir_last = singularity_from_motion(pts[0], pts[1], pts[0][2], last_dir)
        pieces = 1 + (1 if last_dir != 0 and dir_last != last_dir else 0)
        for a, b in zip(pts[:-1], pts[1:]):
            dir_now = singularity_from_motion(a, b, a[2], dir_last)
            if dir_now != dir_last:
                pieces += 1
                dir_last = dir_now
                if pieces > 1:
                    return False
            if not car_obs_free(self.mm_config, a):
                return False
        return True

    is_shot_sucess = is_shot_success

    def retrieve_path(self, end_node: PathNode) -> None:
        self.path_nodes.clear()
        cur: Optional[PathNode] = end_node
        while cur is not None:
            self.path_nodes.append(cur)
            cur = cur.parent
        self.path_nodes.reverse()

    retrievePath = retrieve_path

    # ------------------------------------------------------------------
    # Convert searched base path to time-sampled base route
    # ------------------------------------------------------------------

    def get_kino_node(self) -> None:
        self.get_sample_trajs()
        if self.has_path:
            self.get_trajs_with_time()

    getKinoNode = get_kino_node

    def get_sample_trajs(self) -> None:
        if not self.path_nodes:
            self.sample_trajs = [self.start_state[:3].copy(), self.end_state[:3].copy()]
            return
        rough: list[Array] = []
        for node in self.path_nodes[1:]:
            parent = node.parent
            if parent is None:
                continue
            for k in range(self.config.check_num, 0, -1):
                partial = np.array([node.input[0], node.input[1] * k / self.config.check_num], dtype=float)
                state = self.state_transit(parent.state, partial)
                rough.append(state)
        rough.append(np.array([self.start_state[0], self.start_state[1], normalize_angle(self.start_state[2])], dtype=float))
        rough.reverse()
        if np.linalg.norm(rough[-1][:2] - self.end_state[:2]) > 1e-4:
            rough.extend(self.state_space.sample_segment(rough[-1], self.end_state[:3], self.config.oneshot_check_len, include_start=False))
        self.sample_trajs = [np.asarray(x, dtype=float) for x in rough]

    getSampleTrajs = get_sample_trajs

    def get_trajs_with_time(self) -> None:
        self.flat_trajs.clear()
        if len(self.sample_trajs) < 2:
            self.sample_trajs = [self.start_state[:3].copy(), self.end_state[:3].copy()]
        start_v = abs(float(self.start_state[3]))
        end_v = abs(float(self.end_state[3]))
        last_s = singularity_from_motion(self.sample_trajs[0], self.sample_trajs[1], self.sample_trajs[0][2], 1)
        self.shot_index = [0]
        self.shot_length_list = []
        self.shot_time_list = []
        self.shot_s_list = []
        acc_len = 0.0
        for i in range(len(self.sample_trajs) - 1):
            s1, s2 = self.sample_trajs[i], self.sample_trajs[i + 1]
            cur_s = singularity_from_motion(s1, s2, s1[2], last_s)
            seg_len = self.state_space.distance(s1, s2)
            if cur_s * last_s >= 0:
                acc_len += seg_len
            else:
                self.shot_index.append(i)
                self.shot_s_list.append(last_s)
                self.shot_length_list.append(acc_len)
                self.shot_time_list.append(evaluate_duration(acc_len, self.config.non_singul_vel, self.config.non_singul_vel, self.config.max_vel, self.config.max_acc))
                acc_len = seg_len
            last_s = cur_s
        self.shot_s_list.append(last_s)
        self.shot_length_list.append(acc_len)
        self.shot_time_list.append(evaluate_duration(acc_len, self.config.non_singul_vel, self.config.non_singul_vel, self.config.max_vel, self.config.max_acc))
        self.shot_index.append(len(self.sample_trajs) - 1)
        if len(self.shot_time_list) >= 2:
            self.shot_time_list[0] = evaluate_duration(self.shot_length_list[0], start_v, self.config.non_singul_vel, self.config.max_vel, self.config.max_acc)
            self.shot_time_list[-1] = evaluate_duration(self.shot_length_list[-1], self.config.non_singul_vel, end_v, self.config.max_vel, self.config.max_acc)
        else:
            self.shot_time_list[0] = evaluate_duration(self.shot_length_list[0], start_v, end_v, self.config.max_vel, self.config.max_acc)
        self.total_traj_time = sum(self.shot_time_list)
        for i, length in enumerate(self.shot_length_list):
            local = self.sample_trajs[self.shot_index[i] : self.shot_index[i + 1] + 1]
            if len(local) < 2:
                continue
            init_v = start_v if i == 0 else self.config.non_singul_vel
            fin_v = end_v if i == len(self.shot_length_list) - 1 else self.config.non_singul_vel
            total_t = max(self.shot_time_list[i], 1e-3)
            sample_time = min(self.config.sample_time, total_t / 2.0)
            traj_pts: list[Array] = []
            thetas: list[float] = []
            t = sample_time
            while t < total_t - 1e-9:
                state = self._evaluate_local_pos(local, evaluate_length(t, length, total_t, init_v, fin_v, self.config.max_vel, self.config.max_acc))
                traj_pts.append(np.array([state[0], state[1], sample_time], dtype=float))
                thetas.append(float(state[2]))
                t += sample_time
            traj_pts.append(np.array([local[-1][0], local[-1][1], max(total_t - (t - sample_time), 1e-3)], dtype=float))
            thetas.append(float(local[-1][2]))
            flat = CarFlatTrajData(singul=int(self.shot_s_list[i]), traj_pts=traj_pts, thetas=thetas)
            flat.start_state = self.get_flat_state(np.array([local[0][0], local[0][1], local[0][2], init_v]), np.zeros(2), flat.singul)
            flat.final_state = self.get_flat_state(np.array([local[-1][0], local[-1][1], local[-1][2], fin_v]), np.zeros(2), flat.singul)
            self.flat_trajs.append(flat)

    getTrajsWithTime = get_trajs_with_time

    def _evaluate_local_pos(self, local: list[Array], arc_length: float) -> Array:
        acc = 0.0
        for a, b in zip(local[:-1], local[1:]):
            l = self.state_space.distance(a, b)
            if l < 1e-9:
                continue
            if acc + l >= arc_length:
                u = (arc_length - acc) / l
                return self.state_space.interpolate(a, b, u)
            acc += l
        return local[-1].copy()

    def evaluate_pos(self, input_t: float) -> Array:
        if len(self.sample_trajs) < 2 or not self.shot_time_list:
            return self.end_state[:3].copy()
        t = min(max(float(input_t), 0.0), self.total_traj_time)
        acc_t = 0.0
        for i, T in enumerate(self.shot_time_list):
            if acc_t + T >= t:
                local = self.sample_trajs[self.shot_index[i] : self.shot_index[i + 1] + 1]
                init_v = abs(self.start_state[3]) if i == 0 else self.config.non_singul_vel
                fin_v = abs(self.end_state[3]) if i == len(self.shot_time_list) - 1 else self.config.non_singul_vel
                arc = evaluate_length(t - acc_t, self.shot_length_list[i], T, init_v, fin_v, self.config.max_vel, self.config.max_acc)
                return self._evaluate_local_pos(local, arc)
            acc_t += T
        return self.sample_trajs[-1].copy()

    evaluatePos = evaluate_pos

    def get_flat_state(self, state: Array, control_input: Array, singul: int) -> Array:
        state = np.asarray(state, dtype=float)
        control_input = np.asarray(control_input, dtype=float)
        angle = float(state[2])
        vel = float(state[3])
        R = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]], dtype=float)
        if abs(vel) <= self.config.non_singul_vel:
            vel = singul * self.config.non_singul_vel
        else:
            vel = singul * vel
        flat = np.zeros((2, 3), dtype=float)
        flat[:, 0] = state[:2]
        flat[:, 1] = R @ np.array([vel, 0.0])
        flat[:, 2] = R @ np.array([control_input[1] if control_input.size > 1 else 0.0, math.tan(control_input[0] if control_input.size > 0 else 0.0) / max(self.config.mobile_base_wheel_base, 1e-6) * vel * vel])
        return flat

    getFlatState = get_flat_state

    def _base_samples_for_mani(self) -> tuple[list[Array], list[Array], list[float], list[int]]:
        car_state_list: list[Array] = []
        car_state_check: list[Array] = []
        init_t_list: list[float] = []
        singul_temp: list[int] = []
        base_time = 0.0
        for flat in self.flat_trajs:
            total = sum(float(p[2]) for p in flat.traj_pts)
            piece_nums = max(int(total / max(self.config.time_resolution, 1e-6) + 0.5), 2)
            time_per = total / piece_nums
            res = 0.0
            for _ in range(piece_nums):
                init_t_list.append(time_per)
                singul_temp.append(flat.singul)
                pos = self.evaluate_pos(base_time + res)
                car_state_list.append(pos)
                for k in range(self.config.check_num):
                    car_state_check.append(self.evaluate_pos(base_time + res + k / self.config.check_num * time_per))
                res += time_per
            base_time += total
        car_state_list.append(self.evaluate_pos(max(base_time - 1e-2, 0.0)))
        car_state_check.append(car_state_list[-1])
        return car_state_list, car_state_check, init_t_list, singul_temp

    def _fallback_base_samples(self, start_pos: Array, end_pos: Array, start_yaw: float, end_yaw: float) -> tuple[list[Array], list[Array], list[float], list[int]]:
        a = np.array([start_pos[0], start_pos[1], start_yaw], dtype=float)
        b = np.array([end_pos[0], end_pos[1], end_yaw], dtype=float)
        car_state_list = [a, b]
        car_state_check = [self.state_space.interpolate(a, b, float(u)) for u in np.linspace(0.0, 1.0, max(self.config.check_num, 2))]
        t = float(np.linalg.norm(a[:2] - b[:2]) / max(self.config.max_vel, 1e-6))
        return car_state_list, car_state_check, [max(t, 1e-3)], [1]

    def _truncate_by_horizon(self, simple_path_container: list[list[Array]], yaw_list_container: list[list[float]], singul_container: list[int], t_list_container: list[Array]) -> bool:
        path_length = 0.0
        for trajid, path in enumerate(list(simple_path_container)):
            for i in range(len(path) - 1):
                path_length += float(np.linalg.norm(np.asarray(path[i+1])[:2] - np.asarray(path[i])[:2]))
                if path_length > self.config.planning_horizon:
                    del simple_path_container[trajid + 1 :]
                    del yaw_list_container[trajid + 1 :]
                    del singul_container[trajid + 1 :]
                    del t_list_container[trajid + 1 :]
                    size = min(max(2, i + 1), len(t_list_container[trajid]))
                    simple_path_container[trajid] = simple_path_container[trajid][: size + 1]
                    yaw_list_container[trajid] = yaw_list_container[trajid][: size + 1]
                    t_list_container[trajid] = np.asarray(t_list_container[trajid][:size], dtype=float)
                    return True
        return False

    # Visualization replacements.
    def vis_path(self, path: Sequence[Sequence[Array]], pt: bool = True) -> list[list[Array]]:
        return [[np.asarray(p, dtype=float).copy() for p in block] for block in path]

    visPath = vis_path
