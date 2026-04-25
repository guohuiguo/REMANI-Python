"""System-level Python port of sample_mani_RRT.h / sample_mani_RRT.cpp.

Original role in REMANI:
    KinoAstar first searches the mobile-base route.  SampleMani then repairs or
    samples the manipulator trajectory along that base route.  If the layered
    manipulator search fails, it calls full-state RrtPlanning to fill the gap.

This Python port keeps the same system role and output format used by
PolyTrajOptimizer:
    simple_path_container: list[list[[x, y, q...]]]
    yaw_list_container:    list[list[yaw]]
    singul_container_new: list[int]
    t_list_container:     list[np.ndarray]
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Optional, Sequence

import numpy as np

from .common import collision_free_mm, mani_collision_free, singularity_from_motion
from .rrt import RrtPlanning, RrtPlanningConfig

Array = np.ndarray


class ManiNodeState(IntEnum):
    EXPAND = 0
    NOT_EXPAND = 1
    IN_TREE = 2
    IN_ANTI_TREE = 3
    COLLISION = 4


@dataclass
class ManiPathNode:
    dof: int = 0
    index: int = 0
    state: Array = field(default_factory=lambda: np.zeros(0, dtype=float))
    parent: Optional["ManiPathNode"] = None
    g_score: float = 0.0
    node_state: ManiNodeState = ManiNodeState.NOT_EXPAND
    children: dict[str, "ManiPathNode"] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.state.size == 0 and self.dof > 0:
            self.state = np.zeros(self.dof, dtype=float)


@dataclass
class SampleManiConfig:
    mobile_base_dof: int = 2
    manipulator_dof: int = 6
    manipulator_min_pos: Array = field(default_factory=lambda: np.full(6, -math.pi, dtype=float))
    manipulator_max_pos: Array = field(default_factory=lambda: np.full(6, math.pi, dtype=float))
    manipulator_max_vel: float = 1.0
    manipulator_max_acc: float = 1.0
    manipulator_thickness: float = 0.035
    mobile_base_check_radius: float = 0.08
    check_num: int = 10
    goal_rate: float = 0.4
    max_loop_num: int = 500
    max_mani_search_time: float = 0.1
    self_safe_margin: float = 0.1
    safe_margin_mani: float = 0.1
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if self.manipulator_min_pos.size != self.manipulator_dof:
            self.manipulator_min_pos = np.full(self.manipulator_dof, -math.pi, dtype=float)
        if self.manipulator_max_pos.size != self.manipulator_dof:
            self.manipulator_max_pos = np.full(self.manipulator_dof, math.pi, dtype=float)

    @property
    def traj_dim(self) -> int:
        return self.mobile_base_dof + self.manipulator_dof

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SampleManiConfig":
        def get(key: str, default: Any) -> Any:
            return data.get(key, data.get(key.replace("/", "_"), default))
        dof = int(get("mm/manipulator_dof", 6))
        return cls(
            mobile_base_dof=int(get("mm/mobile_base_dof", 2)),
            manipulator_dof=dof,
            manipulator_min_pos=np.asarray(get("mm/manipulator_min_pos", np.full(dof, -math.pi)), dtype=float),
            manipulator_max_pos=np.asarray(get("mm/manipulator_max_pos", np.full(dof, math.pi)), dtype=float),
            manipulator_max_vel=float(get("mm/manipulator_max_vel", 1.0)),
            manipulator_max_acc=float(get("mm/manipulator_max_acc", 1.0)),
            manipulator_thickness=float(get("mm/manipulator_thickness", 0.035)),
            mobile_base_check_radius=float(get("mm/mobile_base_check_radius", 0.08)),
            check_num=int(get("search/check_num", 10)),
            goal_rate=float(get("search/goal_rate", 0.4)),
            max_loop_num=int(get("search/max_loop_num", 500)),
            max_mani_search_time=float(get("search/max_mani_search_time", 0.1)),
            self_safe_margin=float(get("optimization/self_safe_margin", 0.1)),
            safe_margin_mani=float(get("optimization/safe_margin_mani", 0.1)),
        )


class SampleMani:
    def __init__(self, config: Optional[SampleManiConfig] = None, mm_config: Optional[Any] = None, rrt_plan: Optional[RrtPlanning] = None) -> None:
        self.config = config if config is not None else SampleManiConfig()
        self.mm_config = mm_config
        self.random = random.Random(self.config.seed)
        rrt_cfg = RrtPlanningConfig(
            mobile_base_dof=self.config.mobile_base_dof,
            manipulator_dof=self.config.manipulator_dof,
            max_joint_vel=self.config.manipulator_max_vel,
            max_joint_acc=self.config.manipulator_max_acc,
            min_joint_pos=self.config.manipulator_min_pos.copy(),
            max_joint_pos=self.config.manipulator_max_pos.copy(),
            check_num=self.config.check_num,
        )
        self.rrt_plan = rrt_plan if rrt_plan is not None else RrtPlanning(rrt_cfg, mm_config)
        self.node_pool: dict[str, ManiPathNode] = {}
        self.end_node: Optional[ManiPathNode] = None
        self.car_state_list: list[Array] = []
        self.car_state_list_check: list[Array] = []
        self.t_list: list[float] = []
        self.have_path = False
        self.max_index = 0
        self.tree_max_index = 0
        self.tree_min_index = 1 << 20
        self.tree_count = 0
        self.anti_tree_count = 0

    @property
    def traj_dim(self) -> int:
        return self.config.traj_dim

    def set_param(self, config: Optional[SampleManiConfig | dict[str, Any]] = None, mm_config: Optional[Any] = None) -> None:
        if isinstance(config, dict):
            self.config = SampleManiConfig.from_dict(config)
        elif isinstance(config, SampleManiConfig):
            self.config = config
        if mm_config is not None:
            self.mm_config = mm_config
            self.rrt_plan.mm_config = mm_config

    setParam = set_param

    def init(self, car_state_list: Sequence[Array], car_state_list_check: Sequence[Array], t_list: Sequence[float]) -> None:
        self.reset()
        self.car_state_list = [np.asarray(x, dtype=float).reshape(3) for x in car_state_list]
        self.car_state_list_check = [np.asarray(x, dtype=float).reshape(3) for x in car_state_list_check]
        # C++ multiplies t_list by 3.0 in SampleMani::init to relax joint motion.
        self.t_list = [float(t) * 3.0 for t in t_list]
        self.max_index = len(self.car_state_list)

    def sample_mani_search(
        self,
        astar_succ: bool,
        start_state: Array,
        end_state: Array,
        car_state_list: Sequence[Array],
        car_state_list_check: Sequence[Array],
        t_list: Sequence[float],
        singul_container: Sequence[int],
        start_singul: int,
    ) -> tuple[bool, list[list[Array]], list[int], list[list[float]], list[Array]]:
        self.init(car_state_list, car_state_list_check, t_list)
        start_state = np.asarray(start_state, dtype=float).reshape(self.config.manipulator_dof)
        end_state = np.asarray(end_state, dtype=float).reshape(self.config.manipulator_dof)
        simple_path_container: list[list[Array]] = []
        singul_new: list[int] = []
        yaw_container: list[list[float]] = []
        t_container: list[Array] = []

        ok = self.search(start_state, end_state)
        if ok:
            mani_path = self.get_traj()
            self._pack_layered_result(mani_path, singul_container, simple_path_container, singul_new, yaw_container, t_container)
            return True, simple_path_container, singul_new, yaw_container, t_container

        # Full-state RRT fallback, matching C++ sampleManiSearch repair role.
        if len(self.car_state_list) >= 2:
            full_start = np.r_[self.car_state_list[0][:2], start_state]
            full_end = np.r_[self.car_state_list[-1][:2], end_state]
            start_yaw = [float(self.car_state_list[0][2])]
            end_yaw = [float(self.car_state_list[-1][2])]
            ok_rrt, path, yaws, times = self.rrt_plan.rrt_search_and_get_simple_path(
                [full_start], start_yaw, [full_end], end_yaw, [0.0], [0], [0.0], [self.max_index - 1], [start_singul], [0]
            )
            if ok_rrt and len(path) >= 2:
                singul = int(singul_container[0] if len(singul_container) else 1)
                simple_path_container.append([np.asarray(p, dtype=float) for p in path])
                yaw_container.append([float(y) for y in yaws])
                singul_new.append(singul if singul != 0 else 1)
                t_container.append(np.asarray(times, dtype=float))
                return True, simple_path_container, singul_new, yaw_container, t_container
        return False, [], [], [], []

    sampleManiSearch = sample_mani_search

    def _pack_layered_result(
        self,
        mani_path: Sequence[Array],
        singul_container: Sequence[int],
        simple_path_container: list[list[Array]],
        singul_new: list[int],
        yaw_container: list[list[float]],
        t_container: list[Array],
    ) -> None:
        if not mani_path:
            return
        simple_path: list[Array] = []
        yaw_list: list[float] = []
        t_list_temp: list[float] = []
        singul_now = int(singul_container[0] if len(singul_container) else 1)
        for i in range(len(mani_path)):
            state_full = np.r_[self.car_state_list[i][:2], np.asarray(mani_path[i], dtype=float)]
            if i > 0:
                next_singul = int(singul_container[i - 1] if i - 1 < len(singul_container) else singul_now)
                if next_singul != singul_now:
                    singul_new.append(singul_now if singul_now != 0 else 1)
                    simple_path_container.append(simple_path)
                    yaw_container.append(yaw_list)
                    t_container.append(np.asarray(t_list_temp, dtype=float))
                    simple_path = [np.r_[self.car_state_list[i - 1][:2], np.asarray(mani_path[i - 1], dtype=float)]]
                    yaw_list = [float(self.car_state_list[i - 1][2])]
                    t_list_temp = []
                    singul_now = next_singul
                t_list_temp.append(float(self.t_list[i - 1] / 3.0))
            simple_path.append(state_full)
            yaw_list.append(float(self.car_state_list[i][2]))
        singul_new.append(singul_now if singul_now != 0 else 1)
        simple_path_container.append(simple_path)
        yaw_container.append(yaw_list)
        t_container.append(np.asarray(t_list_temp, dtype=float))

    def search(self, start_state: Array, end_state: Array) -> bool:
        if self.max_index < 2:
            return False
        # Primary path: time-parameterized linear joint interpolation along the
        # base route.  This is exactly the representation expected downstream.
        path = [np.zeros(self.config.manipulator_dof, dtype=float) for _ in range(self.max_index)]
        for i in range(self.max_index):
            u = i / max(self.max_index - 1, 1)
            path[i] = (1.0 - u) * start_state + u * end_state
            path[i] = np.minimum(np.maximum(path[i], self.config.manipulator_min_pos), self.config.manipulator_max_pos)
            if self.mm_config is not None and not mani_collision_free(self.mm_config, self.car_state_list[i], path[i]):
                break
        else:
            for i in range(self.max_index - 1):
                if self._edge_collision(path[i], path[i + 1], i):
                    return False
            self._build_node_chain(path)
            self.have_path = True
            return True
        # Secondary lightweight randomized repair.
        return self._randomized_repair(start_state, end_state)

    def _randomized_repair(self, start_state: Array, end_state: Array) -> bool:
        t0 = time.monotonic()
        best_path = None
        while time.monotonic() - t0 < self.config.max_mani_search_time:
            path = [start_state.copy()]
            ok = True
            for i in range(1, self.max_index - 1):
                u = i / max(self.max_index - 1, 1)
                nominal = (1.0 - u) * start_state + u * end_state
                noise = np.array([self.random.uniform(-0.2, 0.2) for _ in range(self.config.manipulator_dof)], dtype=float)
                q = np.minimum(np.maximum(nominal + noise, self.config.manipulator_min_pos), self.config.manipulator_max_pos)
                if self.mm_config is not None and not mani_collision_free(self.mm_config, self.car_state_list[i], q):
                    ok = False
                    break
                if self._edge_collision(path[-1], q, i - 1):
                    ok = False
                    break
                path.append(q)
            if ok and not self._edge_collision(path[-1], end_state, self.max_index - 2):
                path.append(end_state.copy())
                best_path = path
                break
        if best_path is None:
            return False
        self._build_node_chain(best_path)
        self.have_path = True
        return True

    def _edge_collision(self, q0: Array, q1: Array, idx: int) -> bool:
        if self.mm_config is None:
            return False
        n = max(self.config.check_num, 2)
        for k in range(1, n):
            u = k / n
            q = (1 - u) * q0 + u * q1
            car_idx = min(idx * self.config.check_num + k, len(self.car_state_list_check) - 1)
            car = self.car_state_list_check[car_idx]
            if not mani_collision_free(self.mm_config, car, q):
                return True
        dt = max(self.t_list[min(idx, len(self.t_list) - 1)], 1e-6)
        if np.max(np.abs(q1 - q0) / dt) > self.config.manipulator_max_vel:
            return True
        return False

    def _build_node_chain(self, path: Sequence[Array]) -> None:
        self.node_pool.clear()
        last = None
        for i, q in enumerate(path):
            node = ManiPathNode(self.config.manipulator_dof, i, np.asarray(q, dtype=float).copy(), last, node_state=ManiNodeState.IN_TREE)
            if last is not None:
                last.children[self.calculate_value(node.index, node.state)] = node
                node.g_score = last.g_score + self.estimate_heuristic(last, node)
            self.node_pool[self.calculate_value(node.index, node.state)] = node
            last = node
        self.end_node = last
        self.tree_count = len(path)
        self.tree_max_index = len(path) - 1

    def get_traj(self) -> list[Array]:
        if not self.have_path or self.end_node is None:
            return []
        out = []
        cur = self.end_node
        while cur is not None:
            out.append(cur.state.copy())
            cur = cur.parent
        out.reverse()
        return out

    getTraj = get_traj

    def reset(self) -> None:
        self.node_pool.clear()
        self.car_state_list.clear()
        self.car_state_list_check.clear()
        self.t_list.clear()
        self.have_path = False
        self.tree_max_index = 0
        self.tree_min_index = 1 << 20
        self.tree_count = 0
        self.anti_tree_count = 0
        self.end_node = None
        self.max_index = 0

    def calculate_value(self, idx: int | ManiPathNode, state: Optional[Array] = None) -> str:
        if isinstance(idx, ManiPathNode):
            state = idx.state
            idx = idx.index
        assert state is not None
        parts = [str(int(idx))]
        parts += [str(int(round(float(v) * 100.0))) for v in np.asarray(state, dtype=float)]
        return "|".join(parts)

    calculateValue = calculate_value

    def estimate_heuristic(self, x1: ManiPathNode, x2: ManiPathNode) -> float:
        lo = min(x1.index, x2.index)
        hi = max(x1.index, x2.index)
        dt = sum(self.t_list[lo:hi]) if hi > lo else 1.0
        return float(np.linalg.norm(x1.state - x2.state, ord=1) / max(dt, 1e-6))

    estimateHeuristic = estimate_heuristic

    def feasible_check(self, x1: ManiPathNode, x2: ManiPathNode) -> bool:
        lo = min(x1.index, x2.index)
        hi = max(x1.index, x2.index)
        dt = sum(self.t_list[lo:hi]) if hi > lo else 1.0
        return bool(np.max(np.abs(x2.state - x1.state) / max(dt, 1e-6)) > self.config.manipulator_max_vel)

    feasibleCheck = feasible_check

    def get_tree_num(self) -> int:
        return self.tree_count

    getTreeNum = get_tree_num

    def get_cost(self) -> float:
        if not self.have_path or self.end_node is None:
            return -1.0
        return float(self.end_node.g_score)

    getCost = get_cost
