"""System-level Python port of REMANI plan_env/grid_map.

The original C++ GridMap mixes four responsibilities:
1. ROS subscriptions/publishers and callbacks;
2. occupancy fusion by raycasting;
3. obstacle inflation and ESDF construction;
4. query APIs used by KinoAstar, MMConfig, and PolyTrajOptimizer.

This Python module keeps the map math and query APIs, while replacing ROS/PCL
I/O with explicit method calls such as integrate_point_cloud(...).  That keeps
GridMap usable in notebooks, unit tests, Isaac Sim, ROS2 wrappers, and the
Pythonized REMANI planner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from typing import Optional, Sequence
import math

import numpy as np

try:
    from scipy import ndimage as _ndi
except Exception:  # pragma: no cover - fallback for minimal environments
    _ndi = None

from .raycast import RayCaster, raycast

Array = np.ndarray


def logit(x: float) -> float:
    return math.log(x / (1.0 - x))


@dataclass(slots=True)
class MappingParameters:
    # Map properties
    resolution: float = 0.1
    map_size: Array = field(default_factory=lambda: np.array([10.0, 10.0, 3.0], dtype=float))
    map_origin: Optional[Array] = None
    local_update_range: Array = field(default_factory=lambda: np.array([5.0, 5.0, 2.0], dtype=float))
    obstacles_inflation: float = 0.0
    frame_id: str = "world"
    pose_type: int = 2

    # Camera/depth params kept for compatibility.  Projection is explicit in Python.
    cx: float = 0.0
    cy: float = 0.0
    fx: float = 1.0
    fy: float = 1.0
    odom_depth_timeout: float = 14.0
    depth_filter_maxdist: float = 5.0
    depth_filter_mindist: float = 0.1
    depth_filter_tolerance: float = 0.1
    depth_filter_margin: int = 0
    use_depth_filter: bool = True
    k_depth_scaling_factor: float = 1000.0
    skip_pixel: int = 2

    # Occupancy probabilities
    p_hit: float = 0.70
    p_miss: float = 0.35
    p_min: float = 0.12
    p_max: float = 0.97
    p_occ: float = 0.80
    min_ray_length: float = 0.0
    max_ray_length: float = 5.0

    local_map_margin: int = 1
    visualization_truncate_height: float = 10.0
    virtual_ceil_height: float = -1.0
    virtual_ceil_yp: float = -1.0
    virtual_ceil_yn: float = -1.0
    ground_height: float = 0.0
    unknown_flag: float = 0.01

    # ESDF
    esdf_slice_height: float = 0.0
    local_bound_inflate: float = 1.0
    use_global_map: bool = False

    @property
    def resolution_inv(self) -> float:
        return 1.0 / self.resolution

    @property
    def map_voxel_num(self) -> Array:
        return np.ceil(self.map_size / self.resolution).astype(int)

    @property
    def map_min_boundary(self) -> Array:
        return self.origin

    @property
    def map_max_boundary(self) -> Array:
        return self.origin + self.map_size

    @property
    def origin(self) -> Array:
        if self.map_origin is not None:
            return np.asarray(self.map_origin, dtype=float)
        return np.array([-self.map_size[0] / 2.0, -self.map_size[1] / 2.0, self.ground_height], dtype=float)

    @classmethod
    def from_dict(cls, d: dict) -> "MappingParameters":
        def get(*names, default=None):
            for name in names:
                if name in d:
                    return d[name]
            return default

        size = np.array(
            [
                get("grid_map/map_size_x", "map_size_x", default=10.0),
                get("grid_map/map_size_y", "map_size_y", default=10.0),
                get("grid_map/map_size_z", "map_size_z", default=3.0),
            ],
            dtype=float,
        )
        local_range = np.array(
            [
                get("grid_map/local_update_range_x", "local_update_range_x", default=5.0),
                get("grid_map/local_update_range_y", "local_update_range_y", default=5.0),
                get("grid_map/local_update_range_z", "local_update_range_z", default=2.0),
            ],
            dtype=float,
        )
        return cls(
            resolution=float(get("grid_map/resolution", "resolution", default=0.1)),
            map_size=size,
            map_origin=np.asarray(get("grid_map/map_origin", "map_origin", default=None), dtype=float)
            if get("grid_map/map_origin", "map_origin", default=None) is not None
            else None,
            local_update_range=local_range,
            obstacles_inflation=float(get("grid_map/obstacles_inflation", "obstacles_inflation", default=0.0)),
            frame_id=str(get("grid_map/frame_id", "frame_id", default="world")),
            ground_height=float(get("grid_map/ground_height", "ground_height", default=0.0)),
            p_hit=float(get("grid_map/p_hit", "p_hit", default=0.70)),
            p_miss=float(get("grid_map/p_miss", "p_miss", default=0.35)),
            p_min=float(get("grid_map/p_min", "p_min", default=0.12)),
            p_max=float(get("grid_map/p_max", "p_max", default=0.97)),
            p_occ=float(get("grid_map/p_occ", "p_occ", default=0.80)),
            max_ray_length=float(get("grid_map/max_ray_length", "max_ray_length", default=5.0)),
            min_ray_length=float(get("grid_map/min_ray_length", "min_ray_length", default=0.0)),
            local_map_margin=int(get("grid_map/local_map_margin", "local_map_margin", default=1)),
            virtual_ceil_height=float(get("grid_map/virtual_ceil_height", "virtual_ceil_height", default=-1.0)),
            esdf_slice_height=float(get("grid_map/esdf_slice_height", "esdf_slice_height", default=0.0)),
            local_bound_inflate=float(get("grid_map/local_bound_inflate", "local_bound_inflate", default=1.0)),
            use_global_map=bool(get("grid_map/use_global_map", "use_global_map", default=False)),
        )

    # C++ compatibility names as properties.
    @property
    def resolution_(self) -> float: return self.resolution
    @property
    def resolution_inv_(self) -> float: return self.resolution_inv
    @property
    def map_origin_(self) -> Array: return self.origin
    @property
    def map_size_(self) -> Array: return self.map_size
    @property
    def map_voxel_num_(self) -> Array: return self.map_voxel_num
    @property
    def map_min_boundary_(self) -> Array: return self.map_min_boundary
    @property
    def map_max_boundary_(self) -> Array: return self.map_max_boundary


@dataclass(slots=True)
class MappingData:
    occupancy_buffer: Array
    occupancy_buffer_neg: Array
    occupancy_buffer_inflate: Array
    distance_buffer: Array
    distance_buffer_neg: Array
    distance_buffer_all: Array
    tmp_buffer1: Array
    tmp_buffer2: Array

    astar_visited: Array
    astar_free_length: Array
    astar_next_state_list: Array
    astar_min_idx: Array
    astar_max_idx: Array

    camera_pos: Array = field(default_factory=lambda: np.zeros(3, dtype=float))
    camera_r_m: Array = field(default_factory=lambda: np.eye(3, dtype=float))
    cam2body: Array = field(default_factory=lambda: np.array([[0.0, -1.0, 0.0, 0.1], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=float))
    proj_points: list[Array] = field(default_factory=list)
    proj_points_cnt: int = 0

    count_hit: Array = field(default_factory=lambda: np.zeros(0, dtype=np.int16))
    count_hit_and_miss: Array = field(default_factory=lambda: np.zeros(0, dtype=np.int16))
    flag_traverse: Array = field(default_factory=lambda: np.zeros(0, dtype=np.int16))
    flag_rayend: Array = field(default_factory=lambda: np.zeros(0, dtype=np.int16))
    raycast_num: int = 0
    cache_voxel: deque = field(default_factory=deque)

    local_bound_min: Array = field(default_factory=lambda: np.zeros(3, dtype=int))
    local_bound_max: Array = field(default_factory=lambda: np.zeros(3, dtype=int))
    occ_need_update: bool = False
    local_updated: bool = False
    has_first_depth: bool = False
    has_odom: bool = False
    has_cloud: bool = False
    esdf_need_update: bool = False


class GridMap:
    POSE_STAMPED = 1
    ODOMETRY = 2
    INVALID_IDX = -10000

    def __init__(self, params: Optional[MappingParameters | dict] = None) -> None:
        if params is None:
            params = MappingParameters()
        elif isinstance(params, dict):
            params = MappingParameters.from_dict(params)
        self.mp = params
        self.prob_hit_log = logit(self.mp.p_hit)
        self.prob_miss_log = logit(self.mp.p_miss)
        self.clamp_min_log = logit(self.mp.p_min)
        self.clamp_max_log = logit(self.mp.p_max)
        self.min_occupancy_log = logit(self.mp.p_occ)
        self._allocate_buffers()

    def _allocate_buffers(self) -> None:
        shape = tuple(int(x) for x in self.mp.map_voxel_num)
        unknown = self.clamp_min_log - self.mp.unknown_flag
        self.md = MappingData(
            occupancy_buffer=np.full(shape, unknown, dtype=float),
            occupancy_buffer_neg=np.zeros(shape, dtype=np.uint8),
            occupancy_buffer_inflate=np.zeros(shape, dtype=np.uint8),
            distance_buffer=np.full(shape, 10000.0, dtype=float),
            distance_buffer_neg=np.full(shape, 10000.0, dtype=float),
            distance_buffer_all=np.full(shape, 10000.0, dtype=float),
            tmp_buffer1=np.zeros(shape, dtype=float),
            tmp_buffer2=np.zeros(shape, dtype=float),
            astar_visited=np.zeros(shape[:2], dtype=bool),
            astar_free_length=np.full(shape[:2], 1e10, dtype=float),
            astar_next_state_list=np.zeros(shape[:2] + (2,), dtype=float),
            astar_min_idx=np.zeros(2, dtype=int),
            astar_max_idx=np.array([shape[0] - 1, shape[1] - 1], dtype=int),
            count_hit=np.zeros(shape, dtype=np.int16),
            count_hit_and_miss=np.zeros(shape, dtype=np.int16),
            flag_traverse=np.full(shape, -1, dtype=np.int16),
            flag_rayend=np.full(shape, -1, dtype=np.int16),
            local_bound_min=np.zeros(3, dtype=int),
            local_bound_max=np.array(shape, dtype=int) - 1,
        )

    # ------------------------------------------------------------------
    # Geometry / index helpers
    # ------------------------------------------------------------------

    def get_resolution(self) -> float:
        return float(self.mp.resolution)

    def get_origin(self) -> Array:
        return self.mp.origin.copy()

    def get_region(self) -> tuple[Array, Array]:
        return self.mp.origin.copy(), self.mp.map_size.copy()

    def get_voxel_num(self) -> Array:
        return self.mp.map_voxel_num.copy()

    def pos_to_index(self, pos: Array) -> Array:
        pos = np.asarray(pos, dtype=float)
        return np.floor((pos[:3] - self.mp.origin) * self.mp.resolution_inv).astype(int)

    def pos2d_to_index(self, pos: Array) -> Array:
        pos = np.asarray(pos, dtype=float)
        return np.floor((pos[:2] - self.mp.origin[:2]) * self.mp.resolution_inv).astype(int)

    def index_to_pos(self, idx: Array) -> Array:
        idx = np.asarray(idx, dtype=int).reshape(3)
        return (idx.astype(float) + 0.5) * self.mp.resolution + self.mp.origin

    def index2d_to_pos(self, idx: Array) -> Array:
        idx = np.asarray(idx, dtype=int).reshape(2)
        return (idx.astype(float) + 0.5) * self.mp.resolution + self.mp.origin[:2]

    def to_address(self, idx: Array | Sequence[int]) -> int:
        idx = np.asarray(idx, dtype=int).reshape(3)
        n = self.mp.map_voxel_num
        return int(idx[0] * n[1] * n[2] + idx[1] * n[2] + idx[2])

    def to_address2d(self, idx: Array | Sequence[int]) -> int:
        idx = np.asarray(idx, dtype=int).reshape(2)
        n = self.mp.map_voxel_num
        return int(idx[0] * n[1] + idx[1])

    def bound_index(self, idx: Array) -> Array:
        idx = np.asarray(idx, dtype=int).copy()
        vmax = self.mp.map_voxel_num[: idx.size] - 1
        return np.minimum(np.maximum(idx, 0), vmax)

    def is_in_map(self, x: Array) -> bool:
        x = np.asarray(x)
        if np.issubdtype(x.dtype, np.integer):
            return bool(np.all(x >= 0) and np.all(x < self.mp.map_voxel_num[: x.size]))
        if x.size == 2:
            return bool(
                x[0] >= self.mp.map_min_boundary[0] + 1e-4
                and x[1] >= self.mp.map_min_boundary[1] + 1e-4
                and x[0] <= self.mp.map_max_boundary[0] - 1e-4
                and x[1] <= self.mp.map_max_boundary[1] - 1e-4
            )
        return bool(np.all(x[:3] >= self.mp.map_min_boundary + 1e-4) and np.all(x[:3] <= self.mp.map_max_boundary - 1e-4))

    # ------------------------------------------------------------------
    # Occupancy and A* helper buffers
    # ------------------------------------------------------------------

    def reset_buffer(self, min_pos: Optional[Array] = None, max_pos: Optional[Array] = None) -> None:
        if min_pos is None:
            min_pos = self.mp.map_min_boundary
        if max_pos is None:
            max_pos = self.mp.map_max_boundary
        min_id = self.bound_index(self.pos_to_index(min_pos))
        max_id = self.bound_index(self.pos_to_index(max_pos))
        sl = tuple(slice(min_id[i], max_id[i] + 1) for i in range(3))
        self.md.occupancy_buffer_inflate[sl] = 0
        self.md.distance_buffer[sl] = 10000.0
        self.md.distance_buffer_all[sl] = 10000.0
        self.md.local_bound_min = np.zeros(3, dtype=int)
        self.md.local_bound_max = self.mp.map_voxel_num - 1

    def init_astar_buffer(self) -> None:
        self.md.astar_min_idx[:] = 0
        self.md.astar_max_idx[:] = self.mp.map_voxel_num[:2] - 1

    def reset_astar_buffer(self) -> None:
        mn = self.bound_index(self.md.astar_min_idx)[:2]
        mx = self.bound_index(self.md.astar_max_idx)[:2]
        self.md.astar_visited[mn[0] : mx[0] + 1, mn[1] : mx[1] + 1] = False
        self.md.astar_free_length[mn[0] : mx[0] + 1, mn[1] : mx[1] + 1] = 1e10
        self.init_astar_buffer()

    def set_astar_heu(self, visited: bool, idx: Array, next_state: Optional[Array] = None, length: float = 1e10) -> None:
        idx = self.bound_index(np.asarray(idx, dtype=int))[:2]
        self.md.astar_visited[idx[0], idx[1]] = bool(visited)
        if visited and next_state is not None:
            self.md.astar_free_length[idx[0], idx[1]] = float(length)
            self.md.astar_next_state_list[idx[0], idx[1], :] = np.asarray(next_state, dtype=float).reshape(2)
            self.md.astar_min_idx = np.minimum(self.md.astar_min_idx, idx)
            self.md.astar_max_idx = np.maximum(self.md.astar_max_idx, idx)

    def get_astar_data(self, pos: Array) -> tuple[bool, Array, float]:
        idx = self.bound_index(self.pos2d_to_index(pos))[:2]
        visited = bool(self.md.astar_visited[idx[0], idx[1]])
        return visited, self.md.astar_next_state_list[idx[0], idx[1]].copy(), float(self.md.astar_free_length[idx[0], idx[1]])

    def set_occupancy(self, pos: Array, occ: float = 1.0) -> None:
        if occ not in (0, 1):
            raise ValueError("occ must be 0 or 1")
        if not self.is_in_map(np.asarray(pos, dtype=float)):
            return
        idx = tuple(self.pos_to_index(pos))
        self.md.occupancy_buffer[idx] = self.clamp_max_log if occ == 1 else self.clamp_min_log
        if occ == 1:
            self.md.occupancy_buffer_inflate[idx] = 1

    def set_occupied(self, pos: Array) -> None:
        if not self.is_in_map(np.asarray(pos, dtype=float)):
            return
        self.md.occupancy_buffer_inflate[tuple(self.pos_to_index(pos))] = 1

    def get_occupancy(self, pos_or_idx: Array) -> int:
        arr = np.asarray(pos_or_idx)
        idx = arr.astype(int) if np.issubdtype(arr.dtype, np.integer) else self.pos_to_index(arr)
        if not self.is_in_map(idx):
            return -1
        return 1 if self.md.occupancy_buffer[tuple(idx)] > self.min_occupancy_log else 0

    def get_inflate_occupancy(self, pos: Array) -> int:
        if not self.is_in_map(np.asarray(pos, dtype=float)):
            return -1
        return int(self.md.occupancy_buffer_inflate[tuple(self.pos_to_index(pos))])

    def is_unknown(self, pos_or_idx: Array) -> bool:
        arr = np.asarray(pos_or_idx)
        idx = self.bound_index(arr.astype(int) if np.issubdtype(arr.dtype, np.integer) else self.pos_to_index(arr))
        return bool(self.md.occupancy_buffer[tuple(idx)] < self.clamp_min_log - 1e-3)

    def is_known_free(self, idx: Array) -> bool:
        idx = self.bound_index(np.asarray(idx, dtype=int))
        return bool(self.md.occupancy_buffer[tuple(idx)] >= self.clamp_min_log and self.md.occupancy_buffer_inflate[tuple(idx)] == 0)

    def is_known_occupied(self, pos_or_idx: Array) -> bool:
        arr = np.asarray(pos_or_idx)
        if not np.issubdtype(arr.dtype, np.integer) and not self.is_in_map(arr):
            return True
        idx = self.bound_index(arr.astype(int) if np.issubdtype(arr.dtype, np.integer) else self.pos_to_index(arr))
        return bool(self.md.occupancy_buffer_inflate[tuple(idx)] == 1)

    # ------------------------------------------------------------------
    # Fusion-ish utilities without ROS/PCL dependency
    # ------------------------------------------------------------------

    def inflate_point(self, idx: Array, step: int) -> list[Array]:
        idx = np.asarray(idx, dtype=int).reshape(3)
        pts: list[Array] = []
        # Match C++: inflate x-y plane only; do not inflate z.
        for x in range(-step, step + 1):
            for y in range(-step, step + 1):
                p = idx + np.array([x, y, 0], dtype=int)
                if self.is_in_map(p):
                    pts.append(p)
        return pts

    def clear_and_inflate_local_map(self) -> None:
        inf_step = 0 if self.mp.obstacles_inflation < 1e-3 else int(math.ceil(self.mp.obstacles_inflation / self.mp.resolution))
        self.md.occupancy_buffer_inflate.fill(0)
        occ_idx = np.argwhere(self.md.occupancy_buffer > self.min_occupancy_log)
        for idx in occ_idx:
            for p in self.inflate_point(idx, inf_step):
                self.md.occupancy_buffer_inflate[tuple(p)] = 1
        if self.mp.virtual_ceil_height > -0.5:
            ceil_id = int(math.floor((self.mp.virtual_ceil_height - self.mp.origin[2]) * self.mp.resolution_inv))
            if 0 <= ceil_id < self.mp.map_voxel_num[2]:
                self.md.occupancy_buffer_inflate[:, :, ceil_id] = 1
        self.md.esdf_need_update = True

    def integrate_point_cloud(self, points_w: Array, camera_pos: Optional[Array] = None, *, inflate: bool = True, use_raycast: bool = False) -> None:
        """Insert a point cloud into the map.

        This is the Python-side replacement for ROS point-cloud callbacks.
        If use_raycast=True, free cells along camera-to-point rays are cleared.
        """
        pts = np.asarray(points_w, dtype=float).reshape(-1, 3)
        if camera_pos is not None:
            self.md.camera_pos = np.asarray(camera_pos, dtype=float).reshape(3)
            self.md.has_odom = True
        for p in pts:
            if not self.is_in_map(p):
                continue
            if camera_pos is not None and use_raycast:
                self.clear_ray(self.md.camera_pos, p)
            idx = tuple(self.pos_to_index(p))
            self.md.occupancy_buffer[idx] = self.clamp_max_log
        if inflate:
            self.clear_and_inflate_local_map()
        else:
            self.md.occupancy_buffer_inflate[:] = (self.md.occupancy_buffer > self.min_occupancy_log).astype(np.uint8)
            self.md.esdf_need_update = True

    def clear_ray(self, start_w: Array, end_w: Array) -> None:
        start_g = np.asarray(start_w, dtype=float) / self.mp.resolution
        end_g = np.asarray(end_w, dtype=float) / self.mp.resolution
        for cell in raycast(start_g, end_g, np.zeros(3), self.mp.map_voxel_num):
            idx = tuple(np.asarray(cell, dtype=int))
            if self.is_in_map(np.asarray(idx)):
                self.md.occupancy_buffer[idx] = self.clamp_min_log

    # ------------------------------------------------------------------
    # ESDF
    # ------------------------------------------------------------------

    def update_esdf_3d(self) -> None:
        occ = self.md.occupancy_buffer_inflate.astype(bool)
        if _ndi is not None:
            self.md.distance_buffer = _ndi.distance_transform_edt(~occ) * self.mp.resolution
            self.md.distance_buffer_neg = _ndi.distance_transform_edt(occ) * self.mp.resolution
        else:  # slow fallback
            self.md.distance_buffer = self._brute_distance_transform(~occ)
            self.md.distance_buffer_neg = self._brute_distance_transform(occ)
        self.md.distance_buffer_all = self.md.distance_buffer.copy()
        inside = self.md.distance_buffer_neg > 0.0
        self.md.distance_buffer_all[inside] += -self.md.distance_buffer_neg[inside] + self.mp.resolution
        self.md.esdf_need_update = False

    def _brute_distance_transform(self, free_mask: Array) -> Array:
        zero_pts = np.argwhere(~free_mask)
        out = np.full(free_mask.shape, 10000.0, dtype=float)
        if zero_pts.size == 0:
            return out
        for idx in np.ndindex(free_mask.shape):
            d2 = np.min(np.sum((zero_pts - np.array(idx)) ** 2, axis=1))
            out[idx] = math.sqrt(float(d2)) * self.mp.resolution
        return out

    def get_distance(self, pos_or_idx: Array) -> float:
        arr = np.asarray(pos_or_idx)
        idx = arr.astype(int) if np.issubdtype(arr.dtype, np.integer) else self.pos_to_index(arr)
        idx = self.bound_index(idx)
        return float(self.md.distance_buffer_all[tuple(idx)])

    def get_precise_distance(self, pos: Array) -> float:
        dist, _ = self.evaluate_edt_with_grad(pos)
        return float(dist)

    def get_surround_pts(self, pos: Array) -> tuple[Array, Array]:
        pos = np.asarray(pos, dtype=float).reshape(3)
        pos_m = pos - 0.5 * self.mp.resolution * np.ones(3)
        idx = self.pos_to_index(pos_m)
        idx = self.bound_index(idx)
        idx_pos = self.index_to_pos(idx)
        diff = (pos - idx_pos) * self.mp.resolution_inv
        diff = np.clip(diff, 0.0, 1.0)
        pts = np.zeros((2, 2, 2, 3), dtype=float)
        for x in range(2):
            for y in range(2):
                for z in range(2):
                    cur = self.bound_index(idx + np.array([x, y, z], dtype=int))
                    pts[x, y, z] = self.index_to_pos(cur)
        return pts, diff

    def get_surround_distance(self, pts: Array) -> Array:
        dists = np.zeros((2, 2, 2), dtype=float)
        for x in range(2):
            for y in range(2):
                for z in range(2):
                    dists[x, y, z] = self.get_distance(pts[x, y, z])
        return dists

    def interpolate_trilinear_edt(self, values: Array, diff: Array) -> float:
        value, _ = self.interpolate_trilinear(values, diff)
        return value

    def interpolate_trilinear_first_grad(self, values: Array, diff: Array) -> Array:
        _, grad = self.interpolate_trilinear(values, diff)
        return grad

    def interpolate_trilinear(self, values: Array, diff: Array) -> tuple[float, Array]:
        values = np.asarray(values, dtype=float).reshape(2, 2, 2)
        diff = np.asarray(diff, dtype=float).reshape(3)
        v00 = (1 - diff[0]) * values[0, 0, 0] + diff[0] * values[1, 0, 0]
        v01 = (1 - diff[0]) * values[0, 0, 1] + diff[0] * values[1, 0, 1]
        v10 = (1 - diff[0]) * values[0, 1, 0] + diff[0] * values[1, 1, 0]
        v11 = (1 - diff[0]) * values[0, 1, 1] + diff[0] * values[1, 1, 1]
        v0 = (1 - diff[1]) * v00 + diff[1] * v10
        v1 = (1 - diff[1]) * v01 + diff[1] * v11
        value = (1 - diff[2]) * v0 + diff[2] * v1

        grad = np.zeros(3, dtype=float)
        grad[2] = (v1 - v0) * self.mp.resolution_inv
        grad[1] = ((1 - diff[2]) * (v10 - v00) + diff[2] * (v11 - v01)) * self.mp.resolution_inv
        grad[0] = (1 - diff[2]) * (1 - diff[1]) * (values[1, 0, 0] - values[0, 0, 0])
        grad[0] += (1 - diff[2]) * diff[1] * (values[1, 1, 0] - values[0, 1, 0])
        grad[0] += diff[2] * (1 - diff[1]) * (values[1, 0, 1] - values[0, 0, 1])
        grad[0] += diff[2] * diff[1] * (values[1, 1, 1] - values[0, 1, 1])
        grad[0] *= self.mp.resolution_inv
        return float(value), grad

    def evaluate_edt(self, pos: Array) -> float:
        pts, diff = self.get_surround_pts(pos)
        dists = self.get_surround_distance(pts)
        return self.interpolate_trilinear_edt(dists, diff)

    def evaluate_first_grad(self, pos: Array) -> Array:
        pts, diff = self.get_surround_pts(pos)
        dists = self.get_surround_distance(pts)
        return self.interpolate_trilinear_first_grad(dists, diff)

    def evaluate_edt_with_grad(self, pos: Array) -> tuple[float, Array]:
        pts, diff = self.get_surround_pts(pos)
        dists = self.get_surround_distance(pts)
        return self.interpolate_trilinear(dists, diff)

    def publish_map(self) -> Array:
        """Return occupied voxel centers instead of publishing ROS PointCloud2."""
        idxs = np.argwhere(self.md.occupancy_buffer > self.min_occupancy_log)
        return np.array([self.index_to_pos(i) for i in idxs], dtype=float) if len(idxs) else np.zeros((0, 3))

    def publish_map_inflate(self, all_info: bool = False) -> Array:
        idxs = np.argwhere(self.md.occupancy_buffer_inflate == 1)
        return np.array([self.index_to_pos(i) for i in idxs], dtype=float) if len(idxs) else np.zeros((0, 3))

    def publish_esdf(self, z: Optional[float] = None) -> Array:
        """Return an ESDF slice as Nx4 [x,y,z,distance] data."""
        if z is None:
            z = self.mp.esdf_slice_height
        out = []
        z_idx = self.bound_index(self.pos_to_index(np.array([0.0, 0.0, z], dtype=float)))[2]
        for x in range(self.mp.map_voxel_num[0]):
            for y in range(self.mp.map_voxel_num[1]):
                pos = self.index_to_pos(np.array([x, y, z_idx], dtype=int))
                out.append([pos[0], pos[1], pos[2], self.get_distance(np.array([x, y, z_idx], dtype=int))])
        return np.array(out, dtype=float)

    # C++ compatibility aliases
    resetBuffer = reset_buffer
    initAstarBuffer = init_astar_buffer
    resetAstarBuffer = reset_astar_buffer
    posToIndex = pos_to_index
    pos2dToIndex = pos2d_to_index
    indexToPos = index_to_pos
    index2dToPos = index2d_to_pos
    toAddress = to_address
    toAddress2d = to_address2d
    boundIndex = bound_index
    isInMap = is_in_map
    setOccupancy = set_occupancy
    setOccupied = set_occupied
    getOccupancy = get_occupancy
    getInflateOccupancy = get_inflate_occupancy
    isUnknown = is_unknown
    isKnownFree = is_known_free
    isKnownOccupied = is_known_occupied
    setAstarHeu = set_astar_heu
    getAstarData = get_astar_data
    inflatePoint = inflate_point
    clearAndInflateLocalMap = clear_and_inflate_local_map
    updateESDF3d = update_esdf_3d
    getDistance = get_distance
    getPreciseDistance = get_precise_distance
    getSurroundPts = get_surround_pts
    getSurroundDistance = get_surround_distance
    interpolateTrilinearEDT = interpolate_trilinear_edt
    interpolateTrilinearFirstGrad = interpolate_trilinear_first_grad
    interpolateTrilinear = interpolate_trilinear
    evaluateEDT = evaluate_edt
    evaluateFirstGrad = evaluate_first_grad
    evaluateEDTWithGrad = evaluate_edt_with_grad
    publishMap = publish_map
    publishMapInflate = publish_map_inflate
    publishESDF = publish_esdf
    getResolution = get_resolution
    getOrigin = get_origin
    getRegion = get_region
    getVoxelNum = get_voxel_num
