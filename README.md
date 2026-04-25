# REMANI traj_utils Python Port

This directory is a system-level Python port of:

- `remani_planner/traj_utils/include/traj_utils/root_finder.hpp`
- `remani_planner/traj_utils/include/traj_utils/poly_traj_utils.hpp`
- `remani_planner/traj_utils/include/traj_utils/plan_container.hpp`

The uploaded C++ `src/main.cpp` only contains an `empty()` stub, so there is no
runtime logic to port from that file.

## Layout

```text
remani_py/
  traj_utils/
    root_finder.py       # polynomial utilities / root solving API
    poly_traj_utils.py   # Piece, Trajectory, BandedSystem, MinSnapOpt
    plan_container.py    # trajectory containers used by optimizer/manager
```

## Design notes

- The original C++ files are header-only.  The Python port separates them into
  runtime modules.
- `BandedSystem` uses a dense NumPy solve first.  This is easier to validate;
  it can later be replaced by `scipy.linalg.solve_banded`.
- `root_finder.py` keeps the original public API but uses NumPy roots instead of
  reproducing all Sturm-sequence internals.  This keeps the system maintainable.
- `MinSnapOpt` preserves the original coefficient conventions used by
  `poly_traj_optimizer.cpp`.

## Quick smoke test

```bash
cd remani_py_port
python -m pytest tests/test_traj_utils_smoke.py
```


## mm_config port

`remani_py/mm_config/mm_config.py` is the Python system-level port of `remani_planner/mm_config/include/mm_config/mm_config.hpp` and `remani_planner/mm_config/src/mm_config.cpp`. It preserves MMConfig as the robot model adapter used by trajectory optimization: base yaw/R helpers, FastArmer/UR5 joint transforms, collision sphere sampling, car/manipulator/self collision checks, and visualization data generation without direct ROS Marker publishing.

## Added plan_env Python port

This package now includes `remani_py.plan_env`:

- `raycast.py`: Amanatides-Woo style voxel traversal used by occupancy fusion.
- `grid_map.py`: ROS-free occupancy grid, obstacle inflation, ESDF construction, and trilinear EDT/gradient query APIs.

The C++ `GridMap` mixes ROS/PCL I/O with map math.  The Python version keeps the core map data structure and query API and replaces subscribers/publishers with explicit methods such as `integrate_point_cloud(...)`, `publish_map(...)`, `publish_map_inflate(...)`, and `publish_esdf(...)` that return NumPy arrays.

## Added path_searching layer

This package now includes a system-level Python port of:

- `remani_planner/path_searching/include/path_searching/kino_astar.h`
- `remani_planner/path_searching/include/path_searching/rrt.h`
- `remani_planner/path_searching/include/path_searching/sample_mani_RRT.h`
- `remani_planner/path_searching/src/kino_astar.cpp`
- `remani_planner/path_searching/src/rrt.cpp`
- `remani_planner/path_searching/src/sample_mani_RRT.cpp`

Files:

```text
remani_py/path_searching/
├── __init__.py
├── common.py
├── kino_astar.py
├── rrt.py
└── sample_mani_rrt.py
```

The Python port keeps the original system contract:

1. `KinoAstar` searches the mobile-base route in SE(2)-like state space.
2. `SampleMani` samples/repairs manipulator joint states along that base route.
3. `RrtPlanning` is the full-state fallback used when the layered manipulator repair fails.
4. Output is still `simple_path_container`, `yaw_list_container`, `singul_container`, and `t_list_container`, which can be passed into the Python `PolyTrajOptimizer` port.

Unlike the C++ implementation, the default Python port does not require ROS or OMPL.  The OMPL Dubins/Reeds-Shepp local connection is represented by a replaceable lightweight SE(2) steering approximation in `path_searching/common.py`.  If exact OMPL behavior is needed later, replace those helper functions or provide Python bindings while keeping the public planner APIs unchanged.

## 2026-04-25 update: pluggable SE(2) local state space

The `path_searching` layer now has `remani_py/path_searching/se2_state_space.py`.
It isolates local SE(2) distance/interpolation behind a small interface:

```python
space.distance(q0, q1)
space.interpolate(q0, q1, u)
space.sample_segment(q0, q1, step)
```

`KinoAstar` and `RrtPlanning` now accept an injected `state_space` and rebuild one
from config when `set_param()` is called.  The default factory tries OMPL
Dubins/Reeds-Shepp backends when requested and falls back to `LinearSE2StateSpace`
when OMPL Python bindings are unavailable.  This keeps the current package
runnable while making the front-end local connector closer to the original C++
REMANI design, where OMPL Dubins/Reeds-Shepp spaces are used for local steering.

Manual smoke check used in this port:

```bash
cd remani_py_se2_work
PYTHONPATH=. /usr/bin/python3 - <<'PY'
from remani_py.path_searching import LinearSE2StateSpace, make_se2_state_space
import numpy as np
sp = LinearSE2StateSpace()
print(sp.distance(np.array([0,0,0]), np.array([1,0,1.57])))
PY
```
