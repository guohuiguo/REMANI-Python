import numpy as np

from remani_py.traj_utils import MinSnapOpt, SingulTrajData


def test_min_snap_one_piece_smoke():
    dim = 8
    opt = MinSnapOpt(dim)
    opt.reset(1)
    head = np.zeros((dim, 4))
    tail = np.zeros((dim, 4))
    tail[0, 0] = 1.0
    tail[1, 0] = 1.0
    inner = np.zeros((dim, 0))
    T = np.array([1.0])
    opt.generate(inner, T, head, tail)
    traj = opt.get_traj(1)
    assert np.allclose(traj.get_pos(0.0)[:2], [0, 0])
    assert np.allclose(traj.get_pos(1.0)[:2], [1, 1], atol=1e-6)
    gdT = np.zeros(1)
    cost = opt.init_grad_cost(gdT)
    assert np.isfinite(cost)


def test_singul_traj_data_smoke():
    dim = 8
    opt = MinSnapOpt(dim)
    opt.reset(1)
    head = np.zeros((dim, 4))
    tail = np.zeros((dim, 4))
    tail[0, 0] = 1.0
    inner = np.zeros((dim, 0))
    opt.generate(inner, np.array([1.0]), head, tail)
    data = SingulTrajData()
    data.add_singul_traj(opt.get_traj(1), 0.0)
    assert data.duration == 1.0
    assert data.get_piece_idx(0.5) == 0
