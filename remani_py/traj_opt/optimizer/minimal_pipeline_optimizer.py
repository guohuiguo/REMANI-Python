"""
Minimal backend optimizer used by scripts/run_minimal_pipeline.py.

This is NOT the full Python port of poly_traj_optimizer.cpp.  It is a small
system-closure adapter whose job is to validate that the Pythonized REMANI
modules can be connected end-to-end:

    KinoAstar output -> MinSnapOpt trajectory -> lightweight L-BFGS time tweak
    -> SingulTrajData -> safety check.

Why this exists
---------------
The full PolyTrajOptimizer cost contains whole-body obstacle gradients, base
wheel feasibility gradients, joint feasibility gradients, gear variables, and
MINCO gradient propagation.  That implementation is developed separately.
For early integration, this class optimizes only piece times against
minimum-jerk/snap smoothness + a small time penalty while keeping the front-end
path fixed.  This catches interface, shape, and trajectory-container errors
before debugging the full nonlinear backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import math
import numpy as np

from remani_py.traj_utils.poly_traj_utils import MinSnapOpt
from remani_py.traj_utils.plan_container import SingulTrajData

Array = np.ndarray


@dataclass(slots=True)
class MinimalBackendResult:
    success: bool
    message: str
    final_cost: float
    snap_opts: list[MinSnapOpt]
    traj_data: SingulTrajData
    opt_times: list[Array]


class MinimalPolyTrajOptimizer:
    """A small backend optimizer for a no-obstacle integration smoke test.

    Parameters
    ----------
    traj_dim:
        Whole-body trajectory dimension.  In the minimal base-only test it is 2.
    non_singul_v:
        Boundary velocity magnitude used to avoid zero-speed yaw singularity.
    time_weight:
        Small penalty on total duration.
    """

    def __init__(self, traj_dim: int, non_singul_v: float = 0.1, time_weight: float = 0.02) -> None:
        self.traj_dim = int(traj_dim)
        self.non_singul_v = float(non_singul_v)
        self.time_weight = float(time_weight)

    def optimize_from_frontend(
        self,
        simple_path_container: Sequence[Sequence[Array]],
        yaw_list_container: Sequence[Sequence[float]],
        singul_container: Sequence[int],
        t_list_container: Sequence[Array],
        *,
        max_iterations: int = 30,
    ) -> MinimalBackendResult:
        if not simple_path_container:
            return MinimalBackendResult(False, "empty front-end path", math.inf, [], SingulTrajData(), [])

        use_scipy = True
        try:
            from scipy.optimize import minimize
        except Exception:
            use_scipy = False
            minimize = None  # type: ignore[assignment]

        opt_times: list[Array] = []
        snap_opts: list[MinSnapOpt] = []
        total_cost = 0.0

        for trajid, path in enumerate(simple_path_container):
            points = [np.asarray(p, dtype=float).reshape(self.traj_dim) for p in path]
            if len(points) < 2:
                return MinimalBackendResult(False, f"segment {trajid} has fewer than 2 points", math.inf, [], SingulTrajData(), [])

            yaw_list = list(yaw_list_container[trajid])
            if len(yaw_list) != len(points):
                # Keep the pipeline robust: infer missing yaws from adjacent points.
                yaw_list = self._infer_yaws(points)

            times0 = np.asarray(t_list_container[trajid], dtype=float).reshape(-1)
            if times0.size != len(points) - 1:
                times0 = self._infer_times(points)
            times0 = np.maximum(times0, 0.05)

            singul = int(singul_container[trajid]) if trajid < len(singul_container) else 1
            if singul == 0:
                singul = 1

            if use_scipy and minimize is not None:
                z0 = np.log(times0)

                def fun_and_grad(z: Array) -> tuple[float, Array]:
                    times = np.exp(z)
                    snap, cost, gradT = self._build_snap_and_cost(points, yaw_list, times, singul)
                    cost += self.time_weight * float(times.sum())
                    # Chain rule: dJ/dz = dJ/dT * dT/dz = dJ/dT * T.
                    grad_z = (gradT + self.time_weight) * times
                    return float(cost), grad_z

                res = minimize(fun_and_grad, z0, method="L-BFGS-B", jac=True, options={"maxiter": max_iterations, "maxls": 20})
                times = np.exp(np.asarray(res.x, dtype=float))
                snap, cost, _ = self._build_snap_and_cost(points, yaw_list, times, singul)
                msg = str(res.message)
            else:
                times = times0
                snap, cost, _ = self._build_snap_and_cost(points, yaw_list, times, singul)
                msg = "scipy unavailable; generated MinSnap trajectory without L-BFGS time refinement"

            opt_times.append(times)
            snap_opts.append(snap)
            total_cost += float(cost + self.time_weight * times.sum())

        traj_data = SingulTrajData()
        start_t = 0.0
        for trajid, snap in enumerate(snap_opts):
            singul = int(singul_container[trajid]) if trajid < len(singul_container) else 1
            if singul == 0:
                singul = 1
            traj = snap.get_traj(singul)
            traj_data.add_singul_traj(traj, start_t)
            start_t += traj.get_total_duration()

        return MinimalBackendResult(True, msg if use_scipy else "no-op backend fallback", total_cost, snap_opts, traj_data, opt_times)

    def is_traj_safe_base_only(self, traj_data: SingulTrajData, mm_config: object | None = None, dt: float = 0.05) -> bool:
        if traj_data.duration <= 0.0:
            return False
        t = 0.0
        while t <= traj_data.duration + 1e-9:
            pos = traj_data.get_pos(t)
            yaw = traj_data.get_car_angle(t)
            if mm_config is not None and hasattr(mm_config, "check_collision"):
                hit, _ = mm_config.check_collision(np.array([pos[0], pos[1], yaw], dtype=float), np.zeros(max(self.traj_dim - 2, 0)))
                if hit:
                    return False
            t += dt
        return True

    def _build_snap_and_cost(self, points: Sequence[Array], yaw_list: Sequence[float], times: Array, singul: int) -> tuple[MinSnapOpt, float, Array]:
        n_piece = len(points) - 1
        inner = np.column_stack(points[1:-1]) if n_piece > 1 else np.zeros((self.traj_dim, 0))
        # MinSnapOpt in this port currently requires at least one inner point for
        # some workflows; for a single piece we add a midpoint and split time.
        if n_piece == 1:
            mid = 0.5 * (points[0] + points[1])
            points = [points[0], mid, points[1]]
            yaw_mid = 0.5 * (yaw_list[0] + yaw_list[-1])
            yaw_list = [yaw_list[0], yaw_mid, yaw_list[-1]]
            times = np.array([times[0] * 0.5, times[0] * 0.5], dtype=float)
            n_piece = 2
            inner = mid.reshape(self.traj_dim, 1)

        head = np.zeros((self.traj_dim, 4), dtype=float)
        tail = np.zeros((self.traj_dim, 4), dtype=float)
        head[:, 0] = points[0]
        tail[:, 0] = points[-1]
        head[:2, 1] = singul * self.non_singul_v * np.array([math.cos(yaw_list[0]), math.sin(yaw_list[0])])
        tail[:2, 1] = singul * self.non_singul_v * np.array([math.cos(yaw_list[-1]), math.sin(yaw_list[-1])])

        snap = MinSnapOpt(self.traj_dim)
        snap.reset(head, tail, n_piece)
        snap.generate(inner, times, head, tail)
        gradT = np.zeros(n_piece, dtype=float)
        cost = snap.init_grad_cost(gradT)
        return snap, float(cost), gradT

    def _infer_yaws(self, points: Sequence[Array]) -> list[float]:
        yaws: list[float] = []
        for i, p in enumerate(points):
            if i < len(points) - 1:
                d = points[i + 1][:2] - p[:2]
            else:
                d = p[:2] - points[i - 1][:2]
            yaws.append(float(math.atan2(d[1], d[0])) if np.linalg.norm(d) > 1e-9 else 0.0)
        return yaws

    def _infer_times(self, points: Sequence[Array]) -> Array:
        out = []
        for i in range(len(points) - 1):
            out.append(max(float(np.linalg.norm(points[i + 1][:2] - points[i][:2])) / 0.5, 0.1))
        return np.asarray(out, dtype=float)
