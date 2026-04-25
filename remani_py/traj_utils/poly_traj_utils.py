"""
System-level Python port of remani_planner/traj_utils/include/traj_utils/poly_traj_utils.hpp.

This module contains the trajectory representation that poly_traj_optimizer.py
expects.  It preserves the original REMANI design:

- Piece: one 7th-order polynomial piece with mobile-base helper methods.
- Trajectory: a sequence of pieces with local-time dispatch.
- BandedSystem: linear-system wrapper used by MinSnapOpt.
- MinSnapOpt: MINCO/minimum-snap style polynomial coefficient generator and
  gradient back-propagation helper.

Implementation policy
---------------------
The C++ code stores the internal MinSnapOpt coefficient matrix ``b`` in ascending
power order, where row 8*i+k is coefficient of t^k for piece i.  The exported
``Piece`` stores coefficients in the original C++ Piece layout: columns are in
reverse order, so column ``degree`` is the constant term.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Sequence

import math
import numpy as np

from . import root_finder as RootFinder

Array = np.ndarray


def _safe_norm(v: Array, eps: float = 1e-9) -> float:
    return max(float(np.linalg.norm(v)), eps)


def _B_h() -> Array:
    return np.array([[0.0, -1.0], [1.0, 0.0]], dtype=float)


@dataclass
class MMState:
    """Minimal Python replacement for remani_planner::MMState used by GetState."""

    car_pos: Array
    car_vel: Array
    car_yaw: float
    car_v: float
    car_a: float
    car_omega: float
    car_domega: float
    mani_pos: Array
    mani_vel: Array


class Piece:
    """One polynomial segment.

    Parameters
    ----------
    duration:
        Piece duration.
    coeff_mat:
        Matrix of shape (dim, degree + 1) in C++ Piece layout.  The last column
        is the constant term, the first column is the highest-order term.
    singul:
        Motion-direction sign, usually +1 or -1.
    degree:
        Polynomial degree.  REMANI uses 7.
    """

    def __init__(
        self,
        duration: float = 0.0,
        coeff_mat: Optional[Array] = None,
        singul: int = 1,
        degree: int = 7,
        mobile_base_wheel_base: float = 0.370445,
        mobile_base_wheel_radius: float = 0.07,
    ) -> None:
        self.duration = float(duration)
        self.degree = int(degree)
        if coeff_mat is None:
            self.coeff_mat = np.zeros((8, self.degree + 1), dtype=float)
        else:
            self.coeff_mat = np.asarray(coeff_mat, dtype=float)
        if self.coeff_mat.ndim != 2 or self.coeff_mat.shape[1] != self.degree + 1:
            raise ValueError("coeff_mat must have shape (dim, degree + 1)")
        self.dim = int(self.coeff_mat.shape[0])
        self.singul = int(singul)
        self.mobile_base_wheel_base = float(mobile_base_wheel_base)
        self.mobile_base_wheel_radius = float(mobile_base_wheel_radius)

    def get_dim(self) -> int:
        return self.dim

    def get_degree(self) -> int:
        return self.degree

    def get_duration(self) -> float:
        return self.duration

    def get_singul(self) -> int:
        return self.singul

    def get_coeff_mat(self) -> Array:
        return self.coeff_mat

    def _eval_derivative(self, t: float, order: int) -> Array:
        out = np.zeros(self.dim, dtype=float)
        tn = 1.0
        # C++ layout: col(degree) is constant, col(0) is highest power.
        for col in range(self.degree - order, -1, -1):
            power = self.degree - col
            coef = 1.0
            for k in range(order):
                coef *= power - k
            out += coef * tn * self.coeff_mat[:, col]
            tn *= t
        return out

    def get_pos(self, t: float) -> Array:
        return self._eval_derivative(float(t), 0)

    def get_vel(self, t: float) -> Array:
        return self._eval_derivative(float(t), 1)

    def get_acc(self, t: float) -> Array:
        return self._eval_derivative(float(t), 2)

    def get_jer(self, t: float) -> Array:
        return self._eval_derivative(float(t), 3)

    def get_car_R(self, t: float) -> Array:
        vel = self.get_vel(t)[:2]
        v_norm = _safe_norm(vel)
        R = np.array([[vel[0], -vel[1]], [vel[1], vel[0]]], dtype=float)
        return self.singul * R / v_norm

    def get_car_Rdot(self, t: float) -> Array:
        vel = self.get_vel(t)[:2]
        acc = self.get_acc(t)[:2]
        v_norm = _safe_norm(vel)
        temp_a_ba = np.array([[acc[0], -acc[1]], [acc[1], acc[0]]], dtype=float)
        temp_v_bv = np.array([[vel[0], -vel[1]], [vel[1], vel[0]]], dtype=float)
        return self.singul * (temp_a_ba / v_norm - temp_v_bv / (v_norm**3) * float(vel @ acc))

    def get_car_angle(self, t: float) -> float:
        vel = self.get_vel(t)[:2]
        return float(math.atan2(self.singul * vel[1], self.singul * vel[0]))

    def get_car_vel(self, t: float) -> float:
        return float(self.singul * np.linalg.norm(self.get_vel(t)[:2]))

    def get_car_acc(self, t: float) -> float:
        vel = self.get_vel(t)[:2]
        acc = self.get_acc(t)[:2]
        v_norm = float(np.linalg.norm(vel))
        if v_norm < 1e-6:
            return 0.0
        return float(self.singul * (vel @ acc) / v_norm)

    def get_car_omega(self, t: float) -> float:
        vel = self.get_vel(t)[:2]
        acc = self.get_acc(t)[:2]
        v2 = float(vel @ vel)
        if v2 < 1e-12:
            return 0.0
        return float((vel[0] * acc[1] - vel[1] * acc[0]) / v2)

    def get_car_domega(self, t: float) -> float:
        vel = self.get_vel(t)[:2]
        acc = self.get_acc(t)[:2]
        jer = self.get_jer(t)[:2]
        v2 = float(vel @ vel)
        if v2 < 1e-12:
            return 0.0
        domega = (vel[0] * jer[1] - vel[1] * jer[0]) / v2
        domega -= 2.0 * (vel[0] * acc[1] - vel[1] * acc[0]) * (vel @ acc) / (v2 * v2)
        return float(domega)

    def _wheel_terms(self, t: float) -> tuple[float, float, float, float]:
        vel = self.get_vel(t)[:2]
        acc = self.get_acc(t)[:2]
        jer = self.get_jer(t)[:2]
        v_norm = _safe_norm(vel)
        v2 = max(float(vel @ vel), 1e-12)
        v2_inv = 1.0 / v2
        v2_inv2 = v2_inv * v2_inv
        B = _B_h()
        aTv = float(acc @ vel)
        aTBv = float(acc @ (B @ vel))
        jTBv = float(jer @ (B @ vel))
        omega = aTBv * v2_inv
        alpha = jTBv * v2_inv - 2.0 * aTBv * aTv * v2_inv2
        return v_norm, omega, aTv, alpha

    def get_car_left_wheel_omega(self, t: float) -> float:
        v_norm, omega, _, _ = self._wheel_terms(t)
        return float((2.0 * self.singul * v_norm - self.mobile_base_wheel_base * omega) / (2.0 * self.mobile_base_wheel_radius))

    def get_car_right_wheel_omega(self, t: float) -> float:
        v_norm, omega, _, _ = self._wheel_terms(t)
        return float((2.0 * self.singul * v_norm + self.mobile_base_wheel_base * omega) / (2.0 * self.mobile_base_wheel_radius))

    def get_car_left_wheel_alpha(self, t: float) -> float:
        v_norm, _, aTv, alpha = self._wheel_terms(t)
        return float((2.0 * self.singul * aTv / v_norm - self.mobile_base_wheel_base * alpha) / (2.0 * self.mobile_base_wheel_radius))

    def get_car_right_wheel_alpha(self, t: float) -> float:
        v_norm, _, aTv, alpha = self._wheel_terms(t)
        return float((2.0 * self.singul * aTv / v_norm + self.mobile_base_wheel_base * alpha) / (2.0 * self.mobile_base_wheel_radius))

    def get_car_state_exp_pos(self, t: float) -> Array:
        vel = self.get_vel(t)[:2]
        acc = self.get_acc(t)[:2]
        jer = self.get_jer(t)[:2]
        state = np.zeros(5, dtype=float)
        state[0] = math.atan2(self.singul * vel[1], self.singul * vel[0])
        state[1] = self.singul * float(np.linalg.norm(vel))
        if abs(state[1]) < 1e-6:
            return state
        v2 = float(vel @ vel)
        state[2] = self.singul * float(vel @ acc) / state[1]
        state[3] = (vel[0] * acc[1] - vel[1] * acc[0]) / (state[1] ** 2)
        state[4] = (vel[0] * jer[1] - vel[1] * jer[0]) / v2
        state[4] -= 2.0 * (vel[0] * acc[1] - vel[1] * acc[0]) * float(vel @ acc) / (v2 * v2)
        return state

    def normalize_pos_coeff_mat(self) -> Array:
        out = np.zeros_like(self.coeff_mat)
        t_pow = 1.0
        for i in range(self.degree, -1, -1):
            out[:, i] = self.coeff_mat[:, i] * t_pow
            t_pow *= self.duration
        return out

    def normalize_vel_coeff_mat(self) -> Array:
        out = np.zeros((self.dim, self.degree), dtype=float)
        n = 1
        t_pow = self.duration
        for i in range(self.degree - 1, -1, -1):
            out[:, i] = n * self.coeff_mat[:, i] * t_pow
            t_pow *= self.duration
            n += 1
        return out

    def normalize_acc_coeff_mat(self) -> Array:
        out = np.zeros((self.dim, self.degree - 1), dtype=float)
        n = 2
        m = 1
        t_pow = self.duration * self.duration
        for i in range(self.degree - 2, -1, -1):
            out[:, i] = n * m * self.coeff_mat[:, i] * t_pow
            n += 1
            m += 1
            t_pow *= self.duration
        return out

    def get_max_vel_rate(self) -> float:
        coeff = None
        n_vel = self.normalize_vel_coeff_mat()
        rows = min(3, n_vel.shape[0])
        for r in range(rows):
            sq = RootFinder.poly_sqr(n_vel[r, :])
            coeff = sq if coeff is None else coeff + sq
        if coeff is None:
            return 0.0
        N = coeff.size
        deri = coeff[:-1] * np.arange(N - 1, 0, -1)
        candidates = RootFinder.solve_polynomial(deri, -0.0625, 1.0625, np.finfo(np.float32).eps / max(self.duration, 1e-9))
        candidates.update({0.0, 1.0})
        max_sqr = 0.0
        for tau in candidates:
            if 0.0 <= tau <= 1.0:
                max_sqr = max(max_sqr, float(self.get_vel(tau * self.duration) @ self.get_vel(tau * self.duration)))
        return math.sqrt(max_sqr)

    def get_max_acc_rate(self) -> float:
        coeff = None
        n_acc = self.normalize_acc_coeff_mat()
        rows = min(3, n_acc.shape[0])
        for r in range(rows):
            sq = RootFinder.poly_sqr(n_acc[r, :])
            coeff = sq if coeff is None else coeff + sq
        if coeff is None:
            return 0.0
        N = coeff.size
        deri = coeff[:-1] * np.arange(N - 1, 0, -1)
        candidates = RootFinder.solve_polynomial(deri, -0.0625, 1.0625, np.finfo(np.float32).eps / max(self.duration, 1e-9))
        candidates.update({0.0, 1.0})
        max_sqr = 0.0
        for tau in candidates:
            if 0.0 <= tau <= 1.0:
                acc = self.get_acc(tau * self.duration)
                max_sqr = max(max_sqr, float(acc @ acc))
        return math.sqrt(max_sqr)

    def check_max_vel_rate(self, max_vel_rate: float) -> bool:
        sqr = max_vel_rate * max_vel_rate
        return self.get_max_vel_rate() < math.sqrt(sqr)

    def check_max_acc_rate(self, max_acc_rate: float) -> bool:
        sqr = max_acc_rate * max_acc_rate
        return self.get_max_acc_rate() < math.sqrt(sqr)

    # C++ aliases
    getDim = get_dim
    getDegree = get_degree
    getDuration = get_duration
    getSingul = get_singul
    getCoeffMat = get_coeff_mat
    getPos = get_pos
    getVel = get_vel
    getAcc = get_acc
    getJer = get_jer
    getCarR = get_car_R
    getCarRdot = get_car_Rdot
    getCarAngle = get_car_angle
    getCarVel = get_car_vel
    getCarAcc = get_car_acc
    getCarOmega = get_car_omega
    getCarDomega = get_car_domega
    getCarLeftWheelOmega = get_car_left_wheel_omega
    getCarRightWheelOmega = get_car_right_wheel_omega
    getCarLeftWheelAlpha = get_car_left_wheel_alpha
    getCarRightWheelAlpha = get_car_right_wheel_alpha
    getCarStateExpPos = get_car_state_exp_pos
    normalizePosCoeffMat = normalize_pos_coeff_mat
    normalizeVelCoeffMat = normalize_vel_coeff_mat
    normalizeAccCoeffMat = normalize_acc_coeff_mat
    getMaxVelRate = get_max_vel_rate
    getMaxAccRate = get_max_acc_rate
    checkMaxVelRate = check_max_vel_rate
    checkMaxAccRate = check_max_acc_rate


class Trajectory:
    def __init__(
        self,
        durs: Optional[Sequence[float]] = None,
        c_mats: Optional[Sequence[Array]] = None,
        singul: int = 1,
        degree: int = 7,
    ) -> None:
        self.degree = int(degree)
        self.pieces: list[Piece] = []
        if durs is not None and c_mats is not None:
            for dur, cmat in zip(durs, c_mats):
                self.pieces.append(Piece(float(dur), np.asarray(cmat, dtype=float), int(singul), self.degree))

    def __iter__(self) -> Iterator[Piece]:
        return iter(self.pieces)

    def __getitem__(self, i: int) -> Piece:
        return self.pieces[i]

    def clear(self) -> None:
        self.pieces.clear()

    def reserve(self, n: int) -> None:
        # No-op in Python; kept for API compatibility.
        return None

    def emplace_back(self, *args) -> None:
        if len(args) == 1 and isinstance(args[0], Piece):
            self.pieces.append(args[0])
        elif len(args) == 3:
            dur, cmat, singul = args
            self.pieces.append(Piece(float(dur), np.asarray(cmat, dtype=float), int(singul), self.degree))
        else:
            raise TypeError("emplace_back expects Piece or (duration, coeff_mat, singul)")

    def append(self, traj: "Trajectory") -> None:
        self.pieces.extend(traj.pieces)

    def get_piece_num(self) -> int:
        return len(self.pieces)

    def get_piece_dim(self) -> int:
        if not self.pieces:
            return 0
        return self.pieces[0].get_dim()

    def get_durations(self) -> Array:
        return np.array([p.get_duration() for p in self.pieces], dtype=float)

    def get_total_duration(self) -> float:
        return float(sum(p.get_duration() for p in self.pieces))

    @property
    def duration(self) -> float:
        return self.get_total_duration()

    @property
    def end_time(self) -> float:
        return self.get_total_duration()

    def get_positions(self) -> Array:
        N = self.get_piece_num()
        dim = self.get_piece_dim()
        out = np.zeros((dim, N + 1), dtype=float)
        for i, p in enumerate(self.pieces):
            out[:, i] = p.get_coeff_mat()[:, self.degree]
        if N > 0:
            out[:, N] = self.pieces[-1].get_pos(self.pieces[-1].get_duration())
        return out

    def locate_piece_idx(self, t: float) -> tuple[int, float]:
        if not self.pieces:
            raise IndexError("Trajectory has no pieces")
        local_t = float(t)
        for idx, piece in enumerate(self.pieces):
            dur = piece.get_duration()
            if local_t <= dur:
                return idx, local_t
            local_t -= dur
        return len(self.pieces) - 1, self.pieces[-1].get_duration()

    def locate_piece_idx_with_ratio(self, t: float) -> tuple[int, float, float]:
        idx, local_t = self.locate_piece_idx(t)
        dur = self.pieces[idx].get_duration()
        return idx, local_t, local_t / max(dur, 1e-12)

    def get_pos(self, t: float) -> Array:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_pos(local_t)

    def get_vel(self, t: float) -> Array:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_vel(local_t)

    def get_acc(self, t: float) -> Array:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_acc(local_t)

    def get_jer(self, t: float) -> Array:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_jer(local_t)

    def get_car_R(self, t: float) -> Array:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_car_R(local_t)

    def get_car_Rdot(self, t: float) -> Array:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_car_Rdot(local_t)

    def get_car_angle(self, t: float) -> float:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_car_angle(local_t)

    def get_car_vel(self, t: float) -> float:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_car_vel(local_t)

    def get_car_acc(self, t: float) -> float:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_car_acc(local_t)

    def get_car_omega(self, t: float) -> float:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_car_omega(local_t)

    def get_car_domega(self, t: float) -> float:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_car_domega(local_t)

    def get_car_left_wheel_omega(self, t: float) -> float:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_car_left_wheel_omega(local_t)

    def get_car_right_wheel_omega(self, t: float) -> float:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_car_right_wheel_omega(local_t)

    def get_car_left_wheel_alpha(self, t: float) -> float:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_car_left_wheel_alpha(local_t)

    def get_car_right_wheel_alpha(self, t: float) -> float:
        idx, local_t = self.locate_piece_idx(t)
        return self.pieces[idx].get_car_right_wheel_alpha(local_t)

    def get_junc_pos(self, junc_idx: int) -> Array:
        if junc_idx != self.get_piece_num():
            return self.pieces[junc_idx].get_coeff_mat()[:, self.degree]
        return self.pieces[junc_idx - 1].get_pos(self.pieces[junc_idx - 1].get_duration())

    def get_junc_vel(self, junc_idx: int) -> Array:
        if junc_idx != self.get_piece_num():
            return self.pieces[junc_idx].get_coeff_mat()[:, self.degree - 1]
        return self.pieces[junc_idx - 1].get_vel(self.pieces[junc_idx - 1].get_duration())

    def get_junc_acc(self, junc_idx: int) -> Array:
        if junc_idx != self.get_piece_num():
            return self.pieces[junc_idx].get_coeff_mat()[:, self.degree - 2] * 2.0
        return self.pieces[junc_idx - 1].get_acc(self.pieces[junc_idx - 1].get_duration())

    def get_junc_jerk(self, junc_idx: int) -> Array:
        if junc_idx != self.get_piece_num():
            return self.pieces[junc_idx].get_coeff_mat()[:, self.degree - 3] * 6.0
        return self.pieces[junc_idx - 1].get_jer(self.pieces[junc_idx - 1].get_duration())

    def get_pos_with_idx_ratio(self, t: float) -> tuple[Array, tuple[int, float]]:
        idx, local_t, ratio = self.locate_piece_idx_with_ratio(t)
        return self.pieces[idx].get_pos(local_t), (idx, ratio)

    def get_max_vel_rate(self) -> float:
        return max((p.get_max_vel_rate() for p in self.pieces), default=0.0)

    def get_max_acc_rate(self) -> float:
        return max((p.get_max_acc_rate() for p in self.pieces), default=0.0)

    def check_max_vel_rate(self, max_vel_rate: float) -> bool:
        return all(p.check_max_vel_rate(max_vel_rate) for p in self.pieces)

    def check_max_acc_rate(self, max_acc_rate: float) -> bool:
        return all(p.check_max_acc_rate(max_acc_rate) for p in self.pieces)

    def get_piece(self, i: int) -> Piece:
        return self.pieces[i]

    def get_state(self, t: float) -> MMState:
        idx, local_t = self.locate_piece_idx(min(float(t), self.get_total_duration()))
        piece = self.pieces[idx]
        pos = piece.get_pos(local_t)
        vel = piece.get_vel(local_t)
        car_state = piece.get_car_state_exp_pos(local_t)
        traj_dim = self.get_piece_dim()
        return MMState(
            car_pos=pos[:2],
            car_vel=vel[:2],
            car_yaw=float(car_state[0]),
            car_v=float(car_state[1]),
            car_a=float(car_state[2]),
            car_omega=float(car_state[3]),
            car_domega=float(car_state[4]),
            mani_pos=pos[: max(traj_dim - 2, 0)],
            mani_vel=vel[: max(traj_dim - 2, 0)],
        )

    # C++ aliases
    GetState = get_state
    getPieceNum = get_piece_num
    getPieceDim = get_piece_dim
    getDurations = get_durations
    getTotalDuration = get_total_duration
    getPositions = get_positions
    locatePieceIdx = locate_piece_idx
    locatePieceIdxWithRatio = locate_piece_idx_with_ratio
    getPos = get_pos
    getVel = get_vel
    getAcc = get_acc
    getJer = get_jer
    getCarR = get_car_R
    getCarRdot = get_car_Rdot
    getCarAngle = get_car_angle
    getCarVel = get_car_vel
    getCarAcc = get_car_acc
    getCarOmega = get_car_omega
    getCarDomega = get_car_domega
    getCarLeftWheelOmega = get_car_left_wheel_omega
    getCarRightWheelOmega = get_car_right_wheel_omega
    getCarLeftWheelAlpha = get_car_left_wheel_alpha
    getCarRightWheelAlpha = get_car_right_wheel_alpha
    getJuncPos = get_junc_pos
    getJuncVel = get_junc_vel
    getJuncAcc = get_junc_acc
    getJuncJerk = get_junc_jerk
    getPoswithIdxRatio = get_pos_with_idx_ratio
    getMaxVelRate = get_max_vel_rate
    getMaxAccRate = get_max_acc_rate
    checkMaxVelRate = check_max_vel_rate
    checkMaxAccRate = check_max_acc_rate
    getPiece = get_piece


class BandedSystem:
    """Dense-backed replacement of the C++ banded LU system.

    The original C++ class stores only the band and performs no-pivot LU for
    speed.  This Python version keeps the same indexing API but uses a dense
    matrix and ``numpy.linalg.solve``.  It is easier to validate and can later be
    replaced by scipy.linalg.solve_banded if profiling shows this is a bottleneck.
    """

    def __init__(self) -> None:
        self.N = 0
        self.lower_bw = 0
        self.upper_bw = 0
        self.mat: Optional[Array] = None

    def create(self, n: int, p: int, q: int) -> None:
        self.N = int(n)
        self.lower_bw = int(p)
        self.upper_bw = int(q)
        self.mat = np.zeros((self.N, self.N), dtype=float)

    def destroy(self) -> None:
        self.mat = None
        self.N = 0

    def reset(self) -> None:
        if self.mat is None:
            raise RuntimeError("BandedSystem not created")
        self.mat.fill(0.0)

    def __getitem__(self, ij: tuple[int, int]) -> float:
        if self.mat is None:
            raise RuntimeError("BandedSystem not created")
        i, j = ij
        return float(self.mat[i, j])

    def __setitem__(self, ij: tuple[int, int], value: float) -> None:
        if self.mat is None:
            raise RuntimeError("BandedSystem not created")
        i, j = ij
        self.mat[i, j] = float(value)

    def factorize_LU(self) -> None:
        # No-op for dense solve path.
        return None

    def solve(self, b: Array) -> Array:
        if self.mat is None:
            raise RuntimeError("BandedSystem not created")
        sol = np.linalg.solve(self.mat, b)
        b[:, :] = sol
        return b

    def solve_adj(self, b: Array) -> Array:
        if self.mat is None:
            raise RuntimeError("BandedSystem not created")
        sol = np.linalg.solve(self.mat.T, b)
        b[:, :] = sol
        return b

    # C++ aliases
    factorizeLU = factorize_LU
    solveAdj = solve_adj


class MinSnapOpt:
    """Python port of poly_traj::MinSnapOpt<traj_dim_> for degree-7 pieces."""

    def __init__(self, traj_dim: int = 8) -> None:
        self.traj_dim = int(traj_dim)
        self.N = 0
        self.headPVAJ = np.zeros((self.traj_dim, 4), dtype=float)
        self.tailPVAJ = np.zeros((self.traj_dim, 4), dtype=float)
        self.b = np.zeros((0, self.traj_dim), dtype=float)
        self.A = BandedSystem()
        self.T1 = np.zeros(0, dtype=float)
        self.T2 = np.zeros(0, dtype=float)
        self.T3 = np.zeros(0, dtype=float)
        self.T4 = np.zeros(0, dtype=float)
        self.T5 = np.zeros(0, dtype=float)
        self.T6 = np.zeros(0, dtype=float)
        self.T7 = np.zeros(0, dtype=float)
        self.gdC = np.zeros((0, self.traj_dim), dtype=float)

    def reset(self, *args) -> None:
        if len(args) == 1:
            piece_num = int(args[0])
        elif len(args) == 3:
            head_state, tail_state, piece_num = args
            self.headPVAJ = np.asarray(head_state, dtype=float)
            self.tailPVAJ = np.asarray(tail_state, dtype=float)
        else:
            raise TypeError("reset expects piece_num or (head_state, tail_state, piece_num)")
        self.N = piece_num
        self.A.create(8 * self.N, 8, 8)
        self.b = np.zeros((8 * self.N, self.traj_dim), dtype=float)
        self.gdC = np.zeros_like(self.b)
        self.T1 = np.zeros(self.N, dtype=float)
        self.T2 = np.zeros(self.N, dtype=float)
        self.T3 = np.zeros(self.N, dtype=float)
        self.T4 = np.zeros(self.N, dtype=float)
        self.T5 = np.zeros(self.N, dtype=float)
        self.T6 = np.zeros(self.N, dtype=float)
        self.T7 = np.zeros(self.N, dtype=float)

    def _update_time_powers(self, ts: Array) -> None:
        self.T1 = np.asarray(ts, dtype=float).reshape(-1).copy()
        if self.T1.size != self.N:
            raise ValueError(f"Expected {self.N} piece durations, got {self.T1.size}")
        self.T2 = self.T1 * self.T1
        self.T3 = self.T2 * self.T1
        self.T4 = self.T2 * self.T2
        self.T5 = self.T4 * self.T1
        self.T6 = self.T4 * self.T2
        self.T7 = self.T4 * self.T3

    def generate(self, inPs: Array, ts: Array, headState: Optional[Array] = None, tailState: Optional[Array] = None) -> None:
        if headState is not None:
            self.headPVAJ = np.asarray(headState, dtype=float)
        if tailState is not None:
            self.tailPVAJ = np.asarray(tailState, dtype=float)
        inPs = np.asarray(inPs, dtype=float)
        self._update_time_powers(ts)
        self.A.reset()
        self.b.fill(0.0)

        A = self.A
        N = self.N
        T1, T2, T3, T4, T5, T6, T7 = self.T1, self.T2, self.T3, self.T4, self.T5, self.T6, self.T7

        A[0, 0] = 1.0
        A[1, 1] = 1.0
        A[2, 2] = 2.0
        A[3, 3] = 6.0
        self.b[0, :] = self.headPVAJ[:, 0]
        self.b[1, :] = self.headPVAJ[:, 1]
        self.b[2, :] = self.headPVAJ[:, 2]
        self.b[3, :] = self.headPVAJ[:, 3]

        for i in range(N - 1):
            A[8 * i + 4, 8 * i + 4] = 24.0
            A[8 * i + 4, 8 * i + 5] = 120.0 * T1[i]
            A[8 * i + 4, 8 * i + 6] = 360.0 * T2[i]
            A[8 * i + 4, 8 * i + 7] = 840.0 * T3[i]
            A[8 * i + 4, 8 * i + 12] = -24.0
            A[8 * i + 5, 8 * i + 5] = 120.0
            A[8 * i + 5, 8 * i + 6] = 720.0 * T1[i]
            A[8 * i + 5, 8 * i + 7] = 2520.0 * T2[i]
            A[8 * i + 5, 8 * i + 13] = -120.0
            A[8 * i + 6, 8 * i + 6] = 720.0
            A[8 * i + 6, 8 * i + 7] = 5040.0 * T1[i]
            A[8 * i + 6, 8 * i + 14] = -720.0
            A[8 * i + 7, 8 * i] = 1.0
            A[8 * i + 7, 8 * i + 1] = T1[i]
            A[8 * i + 7, 8 * i + 2] = T2[i]
            A[8 * i + 7, 8 * i + 3] = T3[i]
            A[8 * i + 7, 8 * i + 4] = T4[i]
            A[8 * i + 7, 8 * i + 5] = T5[i]
            A[8 * i + 7, 8 * i + 6] = T6[i]
            A[8 * i + 7, 8 * i + 7] = T7[i]
            A[8 * i + 8, 8 * i] = 1.0
            A[8 * i + 8, 8 * i + 1] = T1[i]
            A[8 * i + 8, 8 * i + 2] = T2[i]
            A[8 * i + 8, 8 * i + 3] = T3[i]
            A[8 * i + 8, 8 * i + 4] = T4[i]
            A[8 * i + 8, 8 * i + 5] = T5[i]
            A[8 * i + 8, 8 * i + 6] = T6[i]
            A[8 * i + 8, 8 * i + 7] = T7[i]
            A[8 * i + 8, 8 * i + 8] = -1.0
            A[8 * i + 9, 8 * i + 1] = 1.0
            A[8 * i + 9, 8 * i + 2] = 2.0 * T1[i]
            A[8 * i + 9, 8 * i + 3] = 3.0 * T2[i]
            A[8 * i + 9, 8 * i + 4] = 4.0 * T3[i]
            A[8 * i + 9, 8 * i + 5] = 5.0 * T4[i]
            A[8 * i + 9, 8 * i + 6] = 6.0 * T5[i]
            A[8 * i + 9, 8 * i + 7] = 7.0 * T6[i]
            A[8 * i + 9, 8 * i + 9] = -1.0
            A[8 * i + 10, 8 * i + 2] = 2.0
            A[8 * i + 10, 8 * i + 3] = 6.0 * T1[i]
            A[8 * i + 10, 8 * i + 4] = 12.0 * T2[i]
            A[8 * i + 10, 8 * i + 5] = 20.0 * T3[i]
            A[8 * i + 10, 8 * i + 6] = 30.0 * T4[i]
            A[8 * i + 10, 8 * i + 7] = 42.0 * T5[i]
            A[8 * i + 10, 8 * i + 10] = -2.0
            A[8 * i + 11, 8 * i + 3] = 6.0
            A[8 * i + 11, 8 * i + 4] = 24.0 * T1[i]
            A[8 * i + 11, 8 * i + 5] = 60.0 * T2[i]
            A[8 * i + 11, 8 * i + 6] = 120.0 * T3[i]
            A[8 * i + 11, 8 * i + 7] = 210.0 * T4[i]
            A[8 * i + 11, 8 * i + 11] = -6.0
            self.b[8 * i + 7, :] = inPs[:, i]

        A[8 * N - 4, 8 * N - 8] = 1.0
        A[8 * N - 4, 8 * N - 7] = T1[N - 1]
        A[8 * N - 4, 8 * N - 6] = T2[N - 1]
        A[8 * N - 4, 8 * N - 5] = T3[N - 1]
        A[8 * N - 4, 8 * N - 4] = T4[N - 1]
        A[8 * N - 4, 8 * N - 3] = T5[N - 1]
        A[8 * N - 4, 8 * N - 2] = T6[N - 1]
        A[8 * N - 4, 8 * N - 1] = T7[N - 1]
        A[8 * N - 3, 8 * N - 7] = 1.0
        A[8 * N - 3, 8 * N - 6] = 2.0 * T1[N - 1]
        A[8 * N - 3, 8 * N - 5] = 3.0 * T2[N - 1]
        A[8 * N - 3, 8 * N - 4] = 4.0 * T3[N - 1]
        A[8 * N - 3, 8 * N - 3] = 5.0 * T4[N - 1]
        A[8 * N - 3, 8 * N - 2] = 6.0 * T5[N - 1]
        A[8 * N - 3, 8 * N - 1] = 7.0 * T6[N - 1]
        A[8 * N - 2, 8 * N - 6] = 2.0
        A[8 * N - 2, 8 * N - 5] = 6.0 * T1[N - 1]
        A[8 * N - 2, 8 * N - 4] = 12.0 * T2[N - 1]
        A[8 * N - 2, 8 * N - 3] = 20.0 * T3[N - 1]
        A[8 * N - 2, 8 * N - 2] = 30.0 * T4[N - 1]
        A[8 * N - 2, 8 * N - 1] = 42.0 * T5[N - 1]
        A[8 * N - 1, 8 * N - 5] = 6.0
        A[8 * N - 1, 8 * N - 4] = 24.0 * T1[N - 1]
        A[8 * N - 1, 8 * N - 3] = 60.0 * T2[N - 1]
        A[8 * N - 1, 8 * N - 2] = 120.0 * T3[N - 1]
        A[8 * N - 1, 8 * N - 1] = 210.0 * T4[N - 1]
        self.b[8 * N - 4, :] = self.tailPVAJ[:, 0]
        self.b[8 * N - 3, :] = self.tailPVAJ[:, 1]
        self.b[8 * N - 2, :] = self.tailPVAJ[:, 2]
        self.b[8 * N - 1, :] = self.tailPVAJ[:, 3]

        A.factorize_LU()
        A.solve(self.b)

    def get_b(self) -> Array:
        return self.b

    def get_T1(self) -> Array:
        return self.T1

    def get_gdC(self) -> Array:
        return self.gdC

    def get_gdC_mut(self) -> Array:
        return self.gdC

    def get_traj_jerk_cost(self) -> float:
        energy = 0.0
        for i in range(self.N):
            b = self.b
            energy += 576.0 * float(b[8 * i + 4] @ b[8 * i + 4]) * self.T1[i]
            energy += 2880.0 * float(b[8 * i + 4] @ b[8 * i + 5]) * self.T2[i]
            energy += 4800.0 * float(b[8 * i + 5] @ b[8 * i + 5]) * self.T3[i]
            energy += 5760.0 * float(b[8 * i + 4] @ b[8 * i + 6]) * self.T3[i]
            energy += 21600.0 * float(b[8 * i + 5] @ b[8 * i + 6]) * self.T4[i]
            energy += 10080.0 * float(b[8 * i + 4] @ b[8 * i + 7]) * self.T4[i]
            energy += 25920.0 * float(b[8 * i + 6] @ b[8 * i + 6]) * self.T5[i]
            energy += 40320.0 * float(b[8 * i + 5] @ b[8 * i + 7]) * self.T5[i]
            energy += 100800.0 * float(b[8 * i + 6] @ b[8 * i + 7]) * self.T6[i]
            energy += 100800.0 * float(b[8 * i + 7] @ b[8 * i + 7]) * self.T7[i]
        return float(energy)

    def add_grad_J_by_T(self, gdT: Array) -> None:
        for i in range(self.N):
            b = self.b
            gdT[i] += 576.0 * float(b[8 * i + 4] @ b[8 * i + 4])
            gdT[i] += 5760.0 * float(b[8 * i + 4] @ b[8 * i + 5]) * self.T1[i]
            gdT[i] += 14400.0 * float(b[8 * i + 5] @ b[8 * i + 5]) * self.T2[i]
            gdT[i] += 17280.0 * float(b[8 * i + 4] @ b[8 * i + 6]) * self.T2[i]
            gdT[i] += 86400.0 * float(b[8 * i + 5] @ b[8 * i + 6]) * self.T3[i]
            gdT[i] += 40320.0 * float(b[8 * i + 4] @ b[8 * i + 7]) * self.T3[i]
            gdT[i] += 129600.0 * float(b[8 * i + 6] @ b[8 * i + 6]) * self.T4[i]
            gdT[i] += 201600.0 * float(b[8 * i + 5] @ b[8 * i + 7]) * self.T4[i]
            gdT[i] += 604800.0 * float(b[8 * i + 6] @ b[8 * i + 7]) * self.T5[i]
            gdT[i] += 705600.0 * float(b[8 * i + 7] @ b[8 * i + 7]) * self.T6[i]

    def add_grad_J_by_C(self, gdC: Array) -> None:
        for i in range(self.N):
            b = self.b
            gdC[8 * i + 7] += 10080.0 * b[8 * i + 4] * self.T4[i] + 40320.0 * b[8 * i + 5] * self.T5[i] + 100800.0 * b[8 * i + 6] * self.T6[i] + 201600.0 * b[8 * i + 7] * self.T7[i]
            gdC[8 * i + 6] += 5760.0 * b[8 * i + 4] * self.T3[i] + 21600.0 * b[8 * i + 5] * self.T4[i] + 51840.0 * b[8 * i + 6] * self.T5[i] + 100800.0 * b[8 * i + 7] * self.T6[i]
            gdC[8 * i + 5] += 2880.0 * b[8 * i + 4] * self.T2[i] + 9600.0 * b[8 * i + 5] * self.T3[i] + 21600.0 * b[8 * i + 6] * self.T4[i] + 40320.0 * b[8 * i + 7] * self.T5[i]
            gdC[8 * i + 4] += 1152.0 * b[8 * i + 4] * self.T1[i] + 2880.0 * b[8 * i + 5] * self.T2[i] + 5760.0 * b[8 * i + 6] * self.T3[i] + 10080.0 * b[8 * i + 7] * self.T4[i]

    def solve_adj_grad_C(self, gdC: Array) -> None:
        self.A.solve_adj(gdC)

    def add_prop_C_to_T(self, adjGdC: Array, gdT: Array) -> None:
        b = self.b
        N = self.N
        for i in range(N - 1):
            B1 = np.zeros((8, self.traj_dim), dtype=float)
            B1[3] = -(b[8 * i + 1] + 2.0 * self.T1[i] * b[8 * i + 2] + 3.0 * self.T2[i] * b[8 * i + 3] + 4.0 * self.T3[i] * b[8 * i + 4] + 5.0 * self.T4[i] * b[8 * i + 5] + 6.0 * self.T5[i] * b[8 * i + 6] + 7.0 * self.T6[i] * b[8 * i + 7])
            B1[4] = B1[3]
            B1[5] = -(2.0 * b[8 * i + 2] + 6.0 * self.T1[i] * b[8 * i + 3] + 12.0 * self.T2[i] * b[8 * i + 4] + 20.0 * self.T3[i] * b[8 * i + 5] + 30.0 * self.T4[i] * b[8 * i + 6] + 42.0 * self.T5[i] * b[8 * i + 7])
            B1[6] = -(6.0 * b[8 * i + 3] + 24.0 * self.T1[i] * b[8 * i + 4] + 60.0 * self.T2[i] * b[8 * i + 5] + 120.0 * self.T3[i] * b[8 * i + 6] + 210.0 * self.T4[i] * b[8 * i + 7])
            B1[7] = -(24.0 * b[8 * i + 4] + 120.0 * self.T1[i] * b[8 * i + 5] + 360.0 * self.T2[i] * b[8 * i + 6] + 840.0 * self.T3[i] * b[8 * i + 7])
            B1[0] = -(120.0 * b[8 * i + 5] + 720.0 * self.T1[i] * b[8 * i + 6] + 2520.0 * self.T2[i] * b[8 * i + 7])
            B1[1] = -(720.0 * b[8 * i + 6] + 5040.0 * self.T1[i] * b[8 * i + 7])
            B1[2] = -5040.0 * b[8 * i + 7]
            gdT[i] += float(np.sum(B1 * adjGdC[8 * i + 4 : 8 * i + 12]))

        B2 = np.zeros((4, self.traj_dim), dtype=float)
        i = N - 1
        B2[0] = -(b[8 * N - 7] + 2.0 * self.T1[i] * b[8 * N - 6] + 3.0 * self.T2[i] * b[8 * N - 5] + 4.0 * self.T3[i] * b[8 * N - 4] + 5.0 * self.T4[i] * b[8 * N - 3] + 6.0 * self.T5[i] * b[8 * N - 2] + 7.0 * self.T6[i] * b[8 * N - 1])
        B2[1] = -(2.0 * b[8 * N - 6] + 6.0 * self.T1[i] * b[8 * N - 5] + 12.0 * self.T2[i] * b[8 * N - 4] + 20.0 * self.T3[i] * b[8 * N - 3] + 30.0 * self.T4[i] * b[8 * N - 2] + 42.0 * self.T5[i] * b[8 * N - 1])
        B2[2] = -(6.0 * b[8 * N - 5] + 24.0 * self.T1[i] * b[8 * N - 4] + 60.0 * self.T2[i] * b[8 * N - 3] + 120.0 * self.T3[i] * b[8 * N - 2] + 210.0 * self.T4[i] * b[8 * N - 1])
        B2[3] = -(24.0 * b[8 * N - 4] + 120.0 * self.T1[i] * b[8 * N - 3] + 360.0 * self.T2[i] * b[8 * N - 2] + 840.0 * self.T3[i] * b[8 * N - 1])
        gdT[N - 1] += float(np.sum(B2 * adjGdC[8 * N - 4 : 8 * N]))

    def add_prop_C_to_P(self, adjGdC: Array) -> tuple[Array, Array, Array]:
        gdInP = np.zeros((self.traj_dim, max(self.N - 1, 0)), dtype=float)
        for i in range(self.N - 1):
            gdInP[:, i] = adjGdC[8 * i + 7]
        gdHead = adjGdC[:4, :].T.copy()
        gdTail = adjGdC[-4:, :].T.copy()
        return gdInP, gdHead, gdTail

    def get_grad_to_TP(self, gdT: Array) -> tuple[Array, Array, Array]:
        self.solve_adj_grad_C(self.gdC)
        self.add_prop_C_to_T(self.gdC, gdT)
        return self.add_prop_C_to_P(self.gdC)

    def init_grad_cost(self, gdT: Array) -> float:
        gdT.fill(0.0)
        self.gdC.fill(0.0)
        cost = self.get_traj_jerk_cost()
        self.add_grad_J_by_T(gdT)
        self.add_grad_J_by_C(self.gdC)
        return cost

    def get_traj(self, singul: int) -> Trajectory:
        traj = Trajectory(degree=7)
        traj.reserve(self.N)
        for i in range(self.N):
            # Internal b is ascending powers (8, dim).  Piece expects dim x 8
            # with reversed columns, exactly like C++ rowwise().reverse().
            cmat = self.b[8 * i : 8 * (i + 1), :].T[:, ::-1]
            traj.emplace_back(float(self.T1[i]), cmat, int(singul))
        return traj

    def get_init_constrain_points(self, K: int) -> Array:
        pts = np.zeros((self.traj_dim, self.N * K + 1), dtype=float)
        i_dp = 0
        for i in range(self.N):
            c = self.b[8 * i : 8 * (i + 1), :]
            step = float(self.T1[i]) / float(K)
            s = 0.0
            for j in range(K + 1):
                beta0 = np.array([1.0, s, s**2, s**3, s**4, s**5, s**6, s**7], dtype=float)
                pts[:, i_dp] = c.T @ beta0
                s += step
                if j != K or (j == K and i == self.N - 1):
                    i_dp += 1
        return pts

    def get_constrain_points(self) -> Array:
        return self.get_init_constrain_points(1)

    # C++ aliases
    addGradJbyT = add_grad_J_by_T
    addGradJbyC = add_grad_J_by_C
    solveAdjGradC = solve_adj_grad_C
    addPropCtoT = add_prop_C_to_T
    addPropCtoP = add_prop_C_to_P
    get_b = get_b
    get_T1 = get_T1
    getConstrainPoints = get_constrain_points
    get_gdC = get_gdC
    getTrajJerkCost = get_traj_jerk_cost
    getTraj = get_traj
    getInitConstrainPoints = get_init_constrain_points
    getGrad2TP = get_grad_to_TP
    initGradCost = init_grad_cost
