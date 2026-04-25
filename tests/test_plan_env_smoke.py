import numpy as np

from remani_py.plan_env import GridMap, MappingParameters, RayCaster, raycast


def test_raycast_basic():
    pts = raycast(np.array([0.2, 0.2, 0.2]), np.array([3.2, 0.2, 0.2]), np.zeros(3), np.array([10, 10, 10]))
    assert len(pts) >= 3
    assert np.allclose(pts[0], [0, 0, 0])

    caster = RayCaster()
    assert caster.set_input(np.array([0.2, 0.2, 0.2]), np.array([2.2, 0.2, 0.2]))
    ok, p0 = caster.step()
    assert ok
    assert np.allclose(p0, [0, 0, 0])


def test_grid_map_esdf_and_queries():
    params = MappingParameters(resolution=0.5, map_size=np.array([5.0, 5.0, 2.0]), ground_height=0.0)
    gm = GridMap(params)
    gm.set_occupancy(np.array([0.0, 0.0, 0.5]), 1)
    gm.clear_and_inflate_local_map()
    gm.update_esdf_3d()

    d_occ, g_occ = gm.evaluate_edt_with_grad(np.array([0.0, 0.0, 0.5]))
    assert np.isfinite(d_occ)
    assert g_occ.shape == (3,)

    d_far, g_far = gm.evaluate_edt_with_grad(np.array([1.5, 0.0, 0.5]))
    assert np.isfinite(d_far)
    assert d_far >= d_occ

    assert gm.get_occupancy(np.array([0.0, 0.0, 0.5])) == 1
    assert gm.get_inflate_occupancy(np.array([0.0, 0.0, 0.5])) == 1


def test_astar_buffer():
    gm = GridMap(MappingParameters(resolution=1.0, map_size=np.array([6.0, 6.0, 2.0])))
    idx = gm.pos2d_to_index(np.array([0.0, 0.0]))
    gm.set_astar_heu(True, idx, np.array([1.0, 2.0]), 3.0)
    visited, next_state, length = gm.get_astar_data(np.array([0.0, 0.0]))
    assert visited
    assert np.allclose(next_state, [1.0, 2.0])
    assert length == 3.0
