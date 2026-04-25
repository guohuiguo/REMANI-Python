import math
import numpy as np

from remani_py.mm_config import MMConfig, MMConfigParams


class InfiniteClearanceMap:
    def get_distance(self, point):
        return 1e6

    def get_precise_distance(self, point):
        return 1e6


def test_mm_config_basic_fk_and_collision_api():
    params = MMConfigParams(
        mobile_base_length=0.8,
        mobile_base_width=0.5,
        mobile_base_height=0.3,
        mobile_base_check_radius=0.1,
        manipulator_dof=6,
        manipulator_config=np.array([0.18, 0.35, 0.0, 0.35, 0.0, 0.10]),
        use_fast_armer=True,
    )
    mm = MMConfig(params, grid_map=InfiniteClearanceMap())
    theta = np.zeros(6)
    T_joint, T_grad = mm.get_joint_trans(theta)
    assert len(T_joint) == 6
    assert T_joint[0].shape == (4, 4)
    assert T_grad[0].shape == (4, 4)

    car_pts = mm.get_car_pts(np.array([0.0, 0.0, 0.0]))
    assert len(car_pts) > 0

    pts, grads = mm.get_car_pts_grad_new(np.array([0.0, 0.0]), np.array([1.0, 0.0]), 1)
    assert len(pts) == len(grads)

    hit, coll_type = mm.check_collision(np.array([0.0, 0.0, 0.0]), theta, safe=False)
    assert isinstance(hit, bool)
    assert isinstance(coll_type, int)


def test_yaw_and_rotation():
    mm = MMConfig(MMConfigParams())
    yaw = mm.cal_yaw(np.array([1.0, 0.0]), 1)
    assert abs(yaw) < 1e-12
    R = mm.cal_R(np.array([0.0, 1.0]), 1)
    assert np.allclose(R, np.array([[0.0, -1.0], [1.0, 0.0]]), atol=1e-12)
