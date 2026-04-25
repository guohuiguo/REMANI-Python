#!/usr/bin/env python3
"""
Minimal no-obstacle REMANI Python pipeline smoke test.

This script intentionally uses a base-only robot (manipulator_dof = 0).  Its goal
is not to reproduce a full benchmark scene; it verifies that the Pythonized
modules can be connected end-to-end:

    GridMap -> MMConfig -> KinoAstar -> MinSnapOpt -> lightweight L-BFGS backend
    -> SingulTrajData -> base collision safety check.

Run from repository root:
    PYTHONPATH=. python scripts/run_minimal_pipeline.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import numpy as np

# Make the script runnable directly from this source tree without installation.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from remani_py.plan_env import GridMap, MappingParameters
from remani_py.mm_config import MMConfig, MMConfigParams
from remani_py.path_searching import KinoAstar, KinoAstarConfig, LinearSE2StateSpace
from remani_py.traj_opt.optimizer import MinimalPolyTrajOptimizer


def build_empty_grid_map() -> GridMap:
    params = MappingParameters(
        resolution=1.0,
        map_size=np.array([6.0, 4.0, 2.0], dtype=float),
        map_origin=np.array([-1.0, -2.0, -0.5], dtype=float),
        obstacles_inflation=0.0,
        ground_height=-0.5,
    )
    grid = GridMap(params)
    grid.update_esdf_3d()
    return grid


def build_base_only_mm_config(grid: GridMap) -> MMConfig:
    params = MMConfigParams(
        mobile_base_dof=2,
        manipulator_dof=0,
        mobile_base_length=0.35,
        mobile_base_width=0.25,
        mobile_base_height=0.40,
        mobile_base_check_radius=0.20,
        mobile_base_wheel_base=0.30,
        mobile_base_wheel_radius=0.06,
        mobile_base_max_wheel_omega=12.0,
        mobile_base_max_wheel_alpha=30.0,
        car_safe_margin=0.02,
        map_resolution=grid.get_resolution(),
        ground_safe_dis=-1.0,
    )
    return MMConfig(params, grid_map=grid)


def run_pipeline(verbose: bool = True) -> int:
    grid = build_empty_grid_map()
    mm = build_base_only_mm_config(grid)

    kino_cfg = KinoAstarConfig(
        mobile_base_dof=2,
        manipulator_dof=0,
        max_search_time=0.02,
        oneshot_range=10.0,
        dist_resolution=0.5,
        max_vel=0.5,
        max_acc=1.0,
        check_num=3,
        se2_state_space="linear",
        fallback_se2_state_space="linear",
        min_turning_radius=0.4,
        non_singul_vel=0.10,
        try_astar_times=0,  # force direct fallback route for deterministic smoke test
    )
    kino = KinoAstar(kino_cfg, grid, mm, state_space=LinearSE2StateSpace())

    start = np.array([0.0, 0.0], dtype=float)
    goal = np.array([2.0, 0.0], dtype=float)
    status, simple_paths, yaw_lists, singuls, t_lists = kino.search_and_get_simple_path(
        start_pos=start,
        start_vel=np.array([0.1, 0.0], dtype=float),
        start_yaw=0.0,
        start_singul=1,
        start_gripper=False,
        end_pos=goal,
        end_vel=np.array([0.0, 0.0], dtype=float),
        end_yaw=0.0,
        end_gripper=False,
        init_ctrl=np.zeros(2, dtype=float),
        continuous_failures_count=0,
    )

    if not simple_paths:
        print("[FAIL] KinoAstar did not return a front-end path.")
        print(f"       status={status!r}")
        return 2

    backend = MinimalPolyTrajOptimizer(traj_dim=2, non_singul_v=0.10, time_weight=0.02)
    result = backend.optimize_from_frontend(simple_paths, yaw_lists, singuls, t_lists, max_iterations=20)
    if not result.success:
        print("[FAIL] Minimal backend failed.")
        print(f"       message={result.message}")
        return 3

    safe = backend.is_traj_safe_base_only(result.traj_data, mm, dt=0.5)
    if not safe:
        print("[FAIL] Final trajectory failed base-only safety check.")
        return 4

    if verbose:
        print("[OK] minimal REMANI Python pipeline passed")
        print(f"  front-end status          : {status.name if hasattr(status, 'name') else status}")
        print(f"  number of motion segments : {len(simple_paths)}")
        print(f"  segment sizes             : {[len(p) for p in simple_paths]}")
        print(f"  singul container          : {singuls}")
        print(f"  optimized times           : {[np.round(t, 4).tolist() for t in result.opt_times]}")
        print(f"  final backend cost        : {result.final_cost:.6g}")
        print(f"  total trajectory duration : {result.traj_data.duration:.6g}")
        print(f"  start pos                 : {np.round(result.traj_data.get_pos(0.0), 4)}")
        print(f"  end pos                   : {np.round(result.traj_data.get_pos(result.traj_data.duration), 4)}")
        print(f"  backend message           : {result.message}")

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quiet", action="store_true", help="only return exit code")
    args = parser.parse_args()
    raise SystemExit(run_pipeline(verbose=not args.quiet))
