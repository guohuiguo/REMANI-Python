import numpy as np

from remani_py.path_searching import LinearSE2StateSpace, make_se2_state_space, RrtPlanning, RrtPlanningConfig


class DummyMM:
    def check_collision(self, car_state, mani_state, safe=False):
        return (False, -1)
    def check_car_obs_collision(self, car_state, precise=True, safe=False):
        return (False, 999.0)
    def check_mani_collision(self, car_state, mani_state, safe=False):
        return False


def test_linear_se2_state_space_basic():
    sp = LinearSE2StateSpace()
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, np.pi / 2])
    assert sp.distance(a, b) > 1.0
    mid = sp.interpolate(a, b, 0.5)
    assert np.allclose(mid[:2], [0.5, 0.0])
    pts = sp.sample_segment(a, b, 0.2)
    assert len(pts) >= 2


def test_factory_fallback_is_runnable():
    # On machines without OMPL bindings this returns LinearSE2StateSpace;
    # with OMPL installed it returns the native adapter.  Either way the
    # interface must work.
    sp = make_se2_state_space("dubins", turning_radius=0.5)
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([1.0, 0.0, 0.0])
    assert sp.distance(a, b) > 0.0
    assert sp.interpolate(a, b, 1.0).shape == (3,)


def test_rrt_uses_injected_state_space():
    mm = DummyMM()
    sp = LinearSE2StateSpace()
    cfg = RrtPlanningConfig(manipulator_dof=1, min_joint_pos=np.array([-3.14]), max_joint_pos=np.array([3.14]), max_sample_time=0.01)
    rrt = RrtPlanning(cfg, mm, state_space=sp)
    ok, path, yaws, times = rrt.rrt_search_and_get_simple_path(
        [np.array([0.0, 0.0, 0.0])], [0.0],
        [np.array([1.0, 0.0, 0.5])], [0.0],
    )
    assert ok
    assert len(path) >= 2
    assert len(times) == len(path) - 1
