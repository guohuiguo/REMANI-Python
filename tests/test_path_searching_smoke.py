import numpy as np

from remani_py.path_searching import KinoAstar, KinoAstarConfig, RrtPlanning, RrtPlanningConfig, SampleMani, SampleManiConfig, KinoStatus
from remani_py.plan_env.grid_map import GridMap, MappingParameters


class DummyMM:
    def __init__(self, dof=2):
        self.dof = dof
    def get_base_max_vel(self): return 1.0
    def get_base_max_acc(self): return 2.0
    def get_mani_dof(self): return self.dof
    def get_base_wheel_base(self): return 0.4
    def check_collision(self, car_state, mani_state, safe=False): return (False, -1)
    def check_car_obs_collision(self, car_state, precise=True, safe=False): return (False, 999.0)
    def check_mani_collision(self, car_state, mani_state, safe=False): return False


def test_rrt_direct():
    mm = DummyMM(2)
    cfg = RrtPlanningConfig(manipulator_dof=2, min_joint_pos=np.array([-3.14, -3.14]), max_joint_pos=np.array([3.14, 3.14]), max_sample_time=0.02)
    rrt = RrtPlanning(cfg, mm)
    ok, path, yaws, times = rrt.rrt_search_and_get_simple_path([np.array([0,0,0,0.0])], [0.0], [np.array([1,0,0.5,0.5])], [0.0])
    assert ok
    assert len(path) >= 2
    assert len(times) == len(path) - 1


def test_sample_mani_linear():
    mm = DummyMM(2)
    cfg = SampleManiConfig(manipulator_dof=2, manipulator_min_pos=np.array([-3.14,-3.14]), manipulator_max_pos=np.array([3.14,3.14]))
    sm = SampleMani(cfg, mm)
    car = [np.array([0,0,0.0]), np.array([1,0,0.0]), np.array([2,0,0.0])]
    checks = [car[0], car[0], car[1], car[1], car[2], car[2], car[2], car[2], car[2], car[2]]
    ok, simple, singul, yaw, times = sm.sample_mani_search(True, np.array([0.0,0.0]), np.array([0.5,0.5]), car, checks, [0.5,0.5], [1,1], 1)
    assert ok
    assert len(simple) == 1
    assert len(simple[0]) == 3


def test_kino_astar_entrypoint_without_map():
    mm = DummyMM(2)
    cfg = KinoAstarConfig(manipulator_dof=2, max_search_time=0.02, planning_horizon=10)
    ka = KinoAstar(cfg, None, mm)
    status, simple, yaws, singul, times = ka.search_and_get_simple_path(
        np.array([0,0,0.0,0.0]), np.zeros(2), 0.0, 1, False,
        np.array([1,0,0.3,0.4]), np.zeros(2), 0.0, False, np.zeros(2), 0
    )
    assert status in (KinoStatus.REACH_END, KinoStatus.REACH_HORIZON)
    assert len(simple) >= 1
    assert len(yaws[0]) == len(simple[0])
