"""System-level Python port of REMANI path_searching/rrt.h and rrt.cpp.

The C++ RrtPlanning module is a bidirectional, full-state repair planner used by
SampleMani when the layered manipulator search cannot connect start to goal.
It uses OMPL Dubins steering for the mobile base and linear interpolation for
manipulator joints.

This Python version keeps the same planner role and public API but avoids hard
OMPL/ROS dependencies.  It uses a replaceable local-steering approximation over
[x, y, q...] plus yaw, collision checks through MMConfig, and RRT*/rewire-like
bookkeeping compatible with the rest of the Python REMANI port.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Optional, Sequence

import numpy as np

from .common import angle_diff, collision_free_mm, interpolate_angle, normalize_angle, singularity_from_motion
from .se2_state_space import SE2StateSpaceProtocol, make_se2_state_space

Array = np.ndarray


class RRTNodeState(IntEnum):
    TO_EXPAND = 0
    EXPAND = 1
    IN_TREE = 2
    IN_ANTI_TREE = 3
    COLLISION = 4


@dataclass
class PathNodeRRT:
    dof: int = 0
    singul: int = 0
    layer: int = 0
    index: str = ""
    state: Array = field(default_factory=lambda: np.zeros(0, dtype=float))
    yaw: float = 0.0
    parent: Optional["PathNodeRRT"] = None
    g_score: float = 0.0
    f_score: float = 0.0
    node_state: RRTNodeState = RRTNodeState.TO_EXPAND
    children: dict[str, "PathNodeRRT"] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.state.size == 0 and self.dof > 0:
            self.state = np.zeros(self.dof, dtype=float)


@dataclass
class RrtPlanningConfig:
    mobile_base_dof: int = 2
    manipulator_dof: int = 6
    max_vel: float = 0.7
    max_acc: float = 1.4
    max_joint_vel: float = 1.0
    max_joint_acc: float = 1.0
    self_safe_margin: float = 0.1
    safe_margin_mani: float = 0.1
    mani_thickness: float = 0.035
    angle_res: float = 0.01
    max_sample_time: float = 0.20
    max_loop_num: int = 300
    goal_rate: float = 0.05
    check_num: int = 10
    time_resolution: float = 0.2
    min_joint_pos: Array = field(default_factory=lambda: np.full(6, -math.pi, dtype=float))
    max_joint_pos: Array = field(default_factory=lambda: np.full(6, math.pi, dtype=float))
    min_yaw: float = -math.pi
    max_yaw: float = math.pi
    seed: Optional[int] = None
    se2_state_space: str = "dubins"
    se2_yaw_weight: float = 0.5

    def __post_init__(self) -> None:
        if self.min_joint_pos.size != self.manipulator_dof:
            self.min_joint_pos = np.full(self.manipulator_dof, -math.pi, dtype=float)
        if self.max_joint_pos.size != self.manipulator_dof:
            self.max_joint_pos = np.full(self.manipulator_dof, math.pi, dtype=float)

    @property
    def traj_dim(self) -> int:
        return self.mobile_base_dof + self.manipulator_dof

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RrtPlanningConfig":
        def get(key: str, default: Any) -> Any:
            return data.get(key, data.get(key.replace("/", "_"), default))
        dof = int(get("mm/manipulator_dof", 6))
        return cls(
            mobile_base_dof=int(get("mm/mobile_base_dof", 2)),
            manipulator_dof=dof,
            max_vel=float(get("mm/mobile_base_max_vel", get("max_vel", 0.7))),
            max_acc=float(get("mm/mobile_base_max_acc", get("max_acc", 1.4))),
            max_joint_vel=float(get("mm/manipulator_max_vel", 1.0)),
            max_joint_acc=float(get("mm/manipulator_max_acc", 1.0)),
            self_safe_margin=float(get("optimization/self_safe_margin", 0.1)),
            safe_margin_mani=float(get("optimization/safe_margin_mani", 0.1)),
            mani_thickness=float(get("mm/manipulator_thickness", 0.035)),
            max_sample_time=float(get("search/max_sample_time", 0.2)),
            max_loop_num=int(get("search/max_loop_num", 300)),
            goal_rate=float(get("search/goal_rate", 0.05)),
            check_num=int(get("search/check_num", 10)),
            time_resolution=float(get("search/time_resolution", 0.2)),
            se2_state_space=str(get("search/se2_state_space", "dubins")),
            min_joint_pos=np.asarray(get("mm/manipulator_min_pos", np.full(dof, -math.pi)), dtype=float),
            max_joint_pos=np.asarray(get("mm/manipulator_max_pos", np.full(dof, math.pi)), dtype=float),
        )


class RrtPlanning:
    def __init__(self, config: Optional[RrtPlanningConfig] = None, mm_config: Optional[Any] = None, state_space: Optional[SE2StateSpaceProtocol] = None) -> None:
        self.config = config if config is not None else RrtPlanningConfig()
        self.mm_config = mm_config
        self.state_space: SE2StateSpaceProtocol = state_space if state_space is not None else make_se2_state_space(
            self.config.se2_state_space,
            turning_radius=max(0.1, self.config.max_vel / max(self.config.max_acc, 1.0e-6)),
            yaw_weight=self.config.se2_yaw_weight,
        )
        self.random = random.Random(self.config.seed)
        self.end_node: Optional[PathNodeRRT] = None
        self.node_pool: dict[str, PathNodeRRT] = {}
        self.have_path = False
        self.c_max = 1.0e6
        self.c_min = 0.0
        self.sample_start = np.zeros(self.config.traj_dim, dtype=float)
        self.sample_end = np.zeros(self.config.traj_dim, dtype=float)
        self.sample_start_radius = 0.0
        self.sample_end_radius = 0.0
        self.max_size = np.zeros(self.config.traj_dim + 1, dtype=float)
        self.min_size = np.zeros(self.config.traj_dim + 1, dtype=float)
        self.tree_count = 0
        self.anti_tree_count = 0
        self.max_index = 0
        self.tree_max_index = 0
        self.time_resolution = self.config.time_resolution

    # ------------------------------------------------------------------
    # Construction / config
    # ------------------------------------------------------------------

    def set_param(self, config: Optional[RrtPlanningConfig | dict[str, Any]] = None, mm_config: Optional[Any] = None) -> None:
        if isinstance(config, dict):
            self.config = RrtPlanningConfig.from_dict(config)
        elif isinstance(config, RrtPlanningConfig):
            self.config = config
        if mm_config is not None:
            self.mm_config = mm_config
            self.config.max_vel = float(getattr(mm_config, "get_base_max_vel", mm_config.getBaseMaxVel)()) if hasattr(mm_config, "get_base_max_vel") or hasattr(mm_config, "getBaseMaxVel") else self.config.max_vel
        self.time_resolution = self.config.time_resolution
        self.state_space = make_se2_state_space(
            self.config.se2_state_space,
            turning_radius=max(0.1, self.config.max_vel / max(self.config.max_acc, 1.0e-6)),
            yaw_weight=self.config.se2_yaw_weight,
        )

    setParam = set_param

    @property
    def traj_dim(self) -> int:
        return self.config.traj_dim

    # ------------------------------------------------------------------
    # Search entrypoints
    # ------------------------------------------------------------------

    def rrt_search_and_get_simple_path(
        self,
        start_pt_list: Sequence[Array],
        start_yaw_list: Sequence[float],
        end_pt_list: Sequence[Array],
        end_yaw_list: Sequence[float],
        start_g_score_list: Optional[Sequence[float]] = None,
        start_layer_list: Optional[Sequence[int]] = None,
        end_g_score_list: Optional[Sequence[float]] = None,
        end_layer_list: Optional[Sequence[int]] = None,
        start_singul_list: Optional[Sequence[int]] = None,
        end_singul_list: Optional[Sequence[int]] = None,
    ) -> tuple[bool, list[Array], list[float], list[float]]:
        if len(start_pt_list) < 1 or len(end_pt_list) < 1:
            return False, [], [], []
        start_g_score_list = start_g_score_list or [0.0] * len(start_pt_list)
        end_g_score_list = end_g_score_list or [0.0] * len(end_pt_list)
        start_layer_list = start_layer_list or [0] * len(start_pt_list)
        end_layer_list = end_layer_list or [0] * len(end_pt_list)
        start_singul_list = start_singul_list or [0] * len(start_pt_list)
        end_singul_list = end_singul_list or [0] * len(end_pt_list)

        self.init(start_pt_list, end_pt_list)
        ok = self.search(
            start_pt_list,
            start_yaw_list,
            end_pt_list,
            end_yaw_list,
            start_g_score_list,
            start_layer_list,
            end_g_score_list,
            end_layer_list,
            start_singul_list,
            end_singul_list,
        )
        if not ok:
            return False, [], [], []
        path, yaw_list, t_list = self.get_traj()
        return True, path, yaw_list, t_list

    RRTSearchAndGetSimplePath = rrt_search_and_get_simple_path

    def search(
        self,
        start_pt_list: Sequence[Array],
        start_yaw_list: Sequence[float],
        end_pt_list: Sequence[Array],
        end_yaw_list: Sequence[float],
        start_g_score_list: Sequence[float],
        start_layer_list: Sequence[int],
        end_g_score_list: Sequence[float],
        end_layer_list: Sequence[int],
        start_singul_list: Sequence[int],
        end_singul_list: Sequence[int],
    ) -> bool:
        self.reset()
        for s, yaw, g, layer, singul in zip(start_pt_list, start_yaw_list, start_g_score_list, start_layer_list, start_singul_list):
            node = PathNodeRRT(self.traj_dim, int(singul), int(layer), state=np.asarray(s, dtype=float).copy(), yaw=normalize_angle(yaw), g_score=float(g), node_state=RRTNodeState.IN_TREE)
            node.index = self.calculate_value(node.state, node.yaw)
            self.node_pool[node.index] = node
            self.tree_count += 1
        for s, yaw, g, layer, singul in zip(end_pt_list, end_yaw_list, end_g_score_list, end_layer_list, end_singul_list):
            node = PathNodeRRT(self.traj_dim, int(singul), int(layer), state=np.asarray(s, dtype=float).copy(), yaw=normalize_angle(yaw), g_score=float(g), node_state=RRTNodeState.IN_ANTI_TREE)
            node.index = self.calculate_value(node.state, node.yaw)
            self.node_pool[node.index] = node
            self.anti_tree_count += 1

        # First try direct best start-end connection. This is the most common
        # repair case after SampleMani finds two close frontier layers.
        best = None
        best_cost = math.inf
        starts = [n for n in self.node_pool.values() if n.node_state == RRTNodeState.IN_TREE]
        goals = [n for n in self.node_pool.values() if n.node_state == RRTNodeState.IN_ANTI_TREE]
        for a in starts:
            for b in goals:
                c = self.estimate_heuristic(a.state, a.yaw, b.state, b.yaw)
                if c < best_cost and not self.check_collision(a, b.state, b.yaw):
                    best_cost = c
                    best = (a, b)
        if best is not None:
            self.merge_tree(best[0], best[1])
            self.have_path = True
            return True

        t0 = time.monotonic()
        best_pair = None
        while time.monotonic() - t0 < self.config.max_sample_time and len(self.node_pool) < self.config.max_loop_num:
            direction_from_start = self.tree_count <= self.anti_tree_count
            s_rand, yaw_rand = self.sample()
            q_near = self.near(s_rand, yaw_rand, direction_from_start)
            if q_near is None:
                continue
            q_new = self.steer(q_near, s_rand, yaw_rand, self.config.time_resolution)
            if q_new is None:
                continue
            if q_new.node_state in (RRTNodeState.IN_TREE, RRTNodeState.IN_ANTI_TREE) and q_new.node_state != q_near.node_state:
                best_pair = (q_near, q_new)
                break
            self.link_node(q_near, q_new)
            q_new.node_state = q_near.node_state
            if q_new.node_state == RRTNodeState.IN_TREE:
                self.tree_count += 1
            else:
                self.anti_tree_count += 1
            q_other = self.near(q_new.state, q_new.yaw, not direction_from_start)
            if q_other is not None and not self.check_collision(q_new, q_other.state, q_other.yaw):
                best_pair = (q_new, q_other)
                break
        if best_pair is None:
            return False
        self.merge_tree(best_pair[0], best_pair[1])
        self.have_path = True
        return True

    # ------------------------------------------------------------------
    # Core RRT helpers
    # ------------------------------------------------------------------

    def init(self, start_pt_list: Sequence[Array], end_pt_list: Sequence[Array]) -> None:
        start = [np.asarray(s, dtype=float) for s in start_pt_list]
        end = [np.asarray(s, dtype=float) for s in end_pt_list]
        self.sample_start = start[0].copy()
        self.sample_end = end[0].copy()
        self.c_min = float(np.linalg.norm(self.sample_start - self.sample_end))
        all_pts = np.vstack(start + end)
        margin = np.ones(self.traj_dim) * 2.0
        margin[: self.config.mobile_base_dof] = 20.0
        self.min_size[: self.traj_dim] = np.minimum(all_pts.min(axis=0) - margin, np.r_[np.full(self.config.mobile_base_dof, -math.inf), self.config.min_joint_pos])
        self.max_size[: self.traj_dim] = np.maximum(all_pts.max(axis=0) + margin, np.r_[np.full(self.config.mobile_base_dof, math.inf), self.config.max_joint_pos])
        # Clamp infinities to useful planning bounds around endpoints.
        for i in range(self.config.mobile_base_dof):
            self.min_size[i] = float(all_pts[:, i].min() - 20.0)
            self.max_size[i] = float(all_pts[:, i].max() + 20.0)
        self.min_size[self.traj_dim] = self.config.min_yaw
        self.max_size[self.traj_dim] = self.config.max_yaw

    def sample(self) -> tuple[Array, float]:
        if self.random.random() < self.config.goal_rate:
            return self.sample_end.copy(), float(self.random.uniform(self.config.min_yaw, self.config.max_yaw))
        s = np.zeros(self.traj_dim, dtype=float)
        for i in range(self.traj_dim):
            s[i] = self.random.uniform(float(self.min_size[i]), float(self.max_size[i]))
        yaw = self.random.uniform(float(self.min_size[self.traj_dim]), float(self.max_size[self.traj_dim]))
        return s, yaw

    def near(self, s: Array, yaw: float, from_start_tree: bool) -> Optional[PathNodeRRT]:
        wanted = RRTNodeState.IN_TREE if from_start_tree else RRTNodeState.IN_ANTI_TREE
        best, best_cost = None, math.inf
        for n in self.node_pool.values():
            if n.node_state != wanted:
                continue
            d = self.estimate_heuristic(n.state, n.yaw, s, yaw)
            if d < best_cost and (np.linalg.norm(n.state - s) > 1e-6 or abs(angle_diff(n.yaw, yaw)) > 1e-6):
                best, best_cost = n, d
        return best

    def steer(self, q_near: PathNodeRRT, s_rand: Array, yaw_rand: float, step_time: float) -> Optional[PathNodeRRT]:
        s_rand = np.asarray(s_rand, dtype=float)
        diff = s_rand - q_near.state
        s_new = q_near.state.copy()
        max_base_step = max(self.config.max_vel * step_time, 1e-6)
        q0 = np.array([q_near.state[0], q_near.state[1], q_near.yaw], dtype=float)
        q1 = np.array([s_rand[0], s_rand[1], yaw_rand], dtype=float)
        base_dist = max(self.state_space.distance(q0, q1), 1.0e-9)
        u_base = min(1.0, max_base_step / base_dist)
        q_new_base = self.state_space.interpolate(q0, q1, u_base)
        s_new[: self.config.mobile_base_dof] = q_new_base[:2]
        yaw_new = normalize_angle(float(q_new_base[2]))
        for i in range(self.config.manipulator_dof):
            idx = self.config.mobile_base_dof + i
            delta = float(diff[idx])
            lim = self.config.max_joint_vel * step_time
            s_new[idx] += max(min(delta, lim), -lim)
            s_new[idx] = min(max(s_new[idx], self.config.min_joint_pos[i]), self.config.max_joint_pos[i])
        if self.check_collision(q_near, s_new, yaw_new):
            return None
        key = self.calculate_value(s_new, yaw_new)
        node = self.node_pool.get(key)
        if node is None:
            node = PathNodeRRT(self.traj_dim, state=s_new, yaw=yaw_new, node_state=RRTNodeState.EXPAND)
            node.index = key
            self.node_pool[key] = node
        return node

    def check_collision(self, cur_node: PathNodeRRT, next_state: Array | PathNodeRRT, next_yaw: Optional[float] = None) -> bool:
        if isinstance(next_state, PathNodeRRT):
            next_yaw = next_state.yaw
            state = next_state.state
        else:
            state = np.asarray(next_state, dtype=float)
            next_yaw = float(next_yaw if next_yaw is not None else cur_node.yaw)
        if self.mm_config is None:
            return False
        q0 = np.array([cur_node.state[0], cur_node.state[1], cur_node.yaw], dtype=float)
        q1 = np.array([state[0], state[1], next_yaw], dtype=float)
        path_len = self.state_space.distance(q0, q1)
        n = max(self.config.check_num, int(math.ceil(path_len / 0.05)))
        for i in range(n + 1):
            u = i / max(n, 1)
            car = self.state_space.interpolate(q0, q1, u)
            mani = (1 - u) * cur_node.state[self.config.mobile_base_dof :] + u * state[self.config.mobile_base_dof :]
            if not collision_free_mm(self.mm_config, car, mani):
                return True
        return False

    def link_node(self, parent: PathNodeRRT, child: PathNodeRRT) -> None:
        if child.parent is parent:
            return
        if child.parent is not None:
            child.parent.children.pop(child.index, None)
        child.parent = parent
        parent.children[child.index] = child
        child.g_score = parent.g_score + self.estimate_heuristic(parent.state, parent.yaw, child.state, child.yaw)
        child.singul = singularity_from_motion(parent.state, child.state, parent.yaw, parent.singul)

    linkNode = link_node

    def merge_tree(self, a: PathNodeRRT, b: PathNodeRRT) -> None:
        if a.node_state == RRTNodeState.IN_TREE:
            q1, q2 = a, b
        else:
            q1, q2 = b, a
        # Reverse the anti-tree branch and attach to the start tree.
        branch: list[PathNodeRRT] = []
        cur: Optional[PathNodeRRT] = q2
        while cur is not None:
            branch.append(cur)
            cur.node_state = RRTNodeState.IN_TREE
            nxt = cur.parent
            cur.children.clear()
            cur = nxt
        if branch:
            self.link_node(q1, branch[0])
            for i in range(1, len(branch)):
                self.link_node(branch[i - 1], branch[i])
            self.end_node = branch[-1]
        else:
            self.end_node = q1

    mergeTree = merge_tree

    def get_traj(self) -> tuple[list[Array], list[float], list[float]]:
        if not self.have_path or self.end_node is None:
            return [], [], []
        nodes: list[PathNodeRRT] = []
        cur: Optional[PathNodeRRT] = self.end_node
        while cur is not None:
            nodes.append(cur)
            cur = cur.parent
        nodes.reverse()
        path = [n.state.copy() for n in nodes]
        yaws = [float(n.yaw) for n in nodes]
        times = []
        for a, b in zip(nodes[:-1], nodes[1:]):
            times.append(self.get_time(a, b))
        return path, yaws, times

    getTraj = get_traj

    def smooth_traj(self, traj: list[Array], yaw_list: list[float], t_list: list[float]) -> tuple[list[Array], list[float], list[float]]:
        # Conservative smoothing: attempt to shortcut consecutive triples.
        if len(traj) <= 2 or self.mm_config is None:
            return traj, yaw_list, t_list
        keep = [0]
        i = 0
        while i < len(traj) - 1:
            j = len(traj) - 1
            found = False
            node_i = PathNodeRRT(self.traj_dim, state=traj[i], yaw=yaw_list[i])
            while j > i + 1:
                if not self.check_collision(node_i, traj[j], yaw_list[j]):
                    keep.append(j)
                    i = j
                    found = True
                    break
                j -= 1
            if not found:
                keep.append(i + 1)
                i += 1
        keep = sorted(set(keep))
        new_traj = [traj[k] for k in keep]
        new_yaw = [yaw_list[k] for k in keep]
        new_t = [self.get_time(PathNodeRRT(self.traj_dim, state=new_traj[i], yaw=new_yaw[i]), PathNodeRRT(self.traj_dim, state=new_traj[i+1], yaw=new_yaw[i+1])) for i in range(len(new_traj)-1)]
        return new_traj, new_yaw, new_t

    smoothTraj = smooth_traj

    def get_time(self, pre_node: PathNodeRRT, cur_node: PathNodeRRT) -> float:
        q0 = np.array([pre_node.state[0], pre_node.state[1], pre_node.yaw], dtype=float)
        q1 = np.array([cur_node.state[0], cur_node.state[1], cur_node.yaw], dtype=float)
        dt = float(self.state_space.distance(q0, q1) / max(self.config.max_vel, 1e-6))
        for i in range(self.config.manipulator_dof):
            idx = self.config.mobile_base_dof + i
            dt = max(dt, abs(cur_node.state[idx] - pre_node.state[idx]) / max(self.config.max_joint_vel, 1e-6))
        return max(dt, 1e-3)

    getTime = get_time

    def estimate_heuristic(self, s1: Array | PathNodeRRT, yaw1: float | PathNodeRRT, s2: Optional[Array] = None, yaw2: Optional[float] = None) -> float:
        if isinstance(s1, PathNodeRRT) and isinstance(yaw1, PathNodeRRT):
            a, b = s1, yaw1
            return self.estimate_heuristic(a.state, a.yaw, b.state, b.yaw)
        assert s2 is not None and yaw2 is not None
        a = np.asarray(s1, dtype=float)
        b = np.asarray(s2, dtype=float)
        q0 = np.array([a[0], a[1], float(yaw1)], dtype=float)
        q1 = np.array([b[0], b[1], float(yaw2)], dtype=float)
        base_d = self.state_space.distance(q0, q1)
        joint_d = float(np.linalg.norm(a[self.config.mobile_base_dof:] - b[self.config.mobile_base_dof:]))
        return float(base_d + joint_d)

    estimateHeuristic = estimate_heuristic

    def calculate_value(self, s: Array | PathNodeRRT, yaw: Optional[float] = None) -> str:
        if isinstance(s, PathNodeRRT):
            yaw = s.yaw
            s = s.state
        s = np.asarray(s, dtype=float)
        parts = [str(int(round(float(v) * 100.0))) for v in s]
        parts.append(str(int(round(float(yaw if yaw is not None else 0.0) * 100.0))))
        return "|".join(parts)

    calculateValue = calculate_value

    def reset(self) -> None:
        self.node_pool.clear()
        self.have_path = False
        self.tree_count = 0
        self.anti_tree_count = 0
        self.end_node = None

    def get_path_len(self) -> int:
        if not self.have_path or self.end_node is None:
            return -1
        n = 0
        cur = self.end_node
        while cur is not None:
            n += 1
            cur = cur.parent
        return n

    getPathLen = get_path_len

    def get_cost(self) -> float:
        return -1.0 if not self.have_path or self.end_node is None else float(self.end_node.g_score)

    getCost = get_cost

    def get_layer(self) -> tuple[bool, int, int]:
        if not self.have_path or self.end_node is None:
            return False, -1, -1
        end_layer = self.end_node.layer
        cur = self.end_node
        start_layer = cur.layer
        while cur.parent is not None:
            cur = cur.parent
            start_layer = cur.layer
        return True, start_layer, end_layer

    getLayer = get_layer
