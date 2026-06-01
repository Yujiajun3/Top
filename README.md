# TOP — Trajectory Optimization via Parallel optimization

TOP is a quadrotor global trajectory planner: a sampling-based front end finds a
collision-free path through an occupancy map, and a MinCO back end refines it
into a smooth, dynamically-feasible polynomial trajectory. The optimization
splits the trajectory into segments and enforces continuity between them with
**ADMM**, so the per-segment subproblems are independent and solved in
parallel (OpenMP on CPU; an experimental CuPy version runs on GPU).

Built on the [GCopter](https://github.com/ZJU-FAST-Lab/GCopter) framework by
Zhepei Wang.

## Pipeline

```
 mockamap ──/voxel_map──┬─► path_finder (occ_map + RRT*) ──/path_topic──┐
                        │                                               ▼
   user goal ──/move_base_simple/goal──► path_finder            global_planning (TOP)
                                                                 ├─ TOP/trajectory
                                                                 └─ top/convergence
```

`mockamap` generates a random occupancy map and publishes it on `/voxel_map`.
Both the front end and the back end consume that single map. A start/goal sent
on `/move_base_simple/goal` triggers an RRT\* search; the resulting waypoint path
is published on `/path_topic`, which the TOP node optimizes into a trajectory.

## Packages

| Package | Role |
|---|---|
| `top` | TOP back end (`global_planning` node): MinCO + parallel ADMM optimizer, RViz/convergence visualization, GPU scripts |
| `path_finder` | Sampling-based front end (RRT\*, RRT, RRT#, BRRT, BRRT\*) over an `occ_map` |
| `occ_grid` | Occupancy-grid map used by the front end |
| `map_gen/mockamap` | Random map generator |
| `self_msgs_and_srvs`, `rviz_plugins`, `misc` | Shared messages, an RViz goal-tool plugin, helpers |

## Dependencies

- **ROS Noetic** (Ubuntu 20.04)
- A **C++17** compiler (gcc)
- **Eigen** ≥ 3.4.0 — older versions reject brace-enclosed matrix initializers
- **OMPL**, **PCL**, **OpenMP**
- **libdw / libdwarf** — pretty stack traces via [backward-cpp](https://github.com/bombela/backward-cpp)
- *(optional)* **Python 3.8 + uv** — convergence-curve plotting and the GPU
  trajectory script; see [`top/scripts/ENV.md`](top/scripts/ENV.md)

```bash
sudo apt install ros-noetic-ompl libpcl-dev libeigen3-dev libdw-dev libdwarf-dev
```

## Build

```bash
mkdir -p ~/top_ws/src && cd ~/top_ws/src
# place this repository (the Top/ folder) here
cd ~/top_ws
catkin_make
source devel/setup.bash      # or setup.zsh
```

## Run

One command brings up the whole stack — map generator, TOP back end,
path-finder front end and RViz:

```bash
roslaunch top global_planning.launch
```

The map geometry is defined once at the top of that launch file and shared by
`mockamap` and the `path_finder` occupancy map, so they can never drift out of
sync. Override the map size (in metres) on the command line if you like; the
occupancy-map origin is derived automatically:

```bash
roslaunch top global_planning.launch map_size_x:=100 map_size_y:=100
roslaunch top global_planning.launch rviz:=false        # headless
```

### Sending a start and goal

The front end has two modes, selected by the `pair_start_goal` arg:

- **`true` (default)** — publish both the start and the goal on
  `/move_base_simple/goal`, alternating (1st click = start, 2nd = goal → plan).
- **`false`** — publish the start once on `/initialpose` (RViz *2D Pose
  Estimate*), then the goal on `/move_base_simple/goal` to plan.

From the command line (paired mode, z = 1.0 m):

```bash
# start
rostopic pub -1 /move_base_simple/goal geometry_msgs/PoseStamped \
  '{header: {frame_id: "map"}, pose: {position: {x: -10, y: -10, z: 1.0}, orientation: {w: 1.0}}}'
# goal -> plans
rostopic pub -1 /move_base_simple/goal geometry_msgs/PoseStamped \
  '{header: {frame_id: "map"}, pose: {position: {x: 10, y: 10, z: 1.0}, orientation: {w: 1.0}}}'
```

Tuning for the optimizer lives in
[`top/config/global_planning.yaml`](top/config/global_planning.yaml) (dynamic
limits, ADMM iteration/penalty schedule, cost weights, …).

## Convergence curves (optional)

Set `PlotConvergence: true` in `global_planning.yaml`; the back end then
publishes per-iteration primal/dual residual and cost on `/top/convergence`.
Plot them in the Python venv:

```bash
cd top && uv run --python .venv python scripts/plot_convergence.py
```

See [`top/scripts/ENV.md`](top/scripts/ENV.md) for the one-time venv setup.

## GPU trajectory script (experimental)

`top/scripts/main.py` is a standalone CuPy implementation of the same ADMM-MinCO
optimizer; it builds a demo route, optimizes it on the GPU and publishes the
trajectory. It needs an NVIDIA GPU/driver and the CUDA 12.x toolkit — setup and
run instructions are in [`top/scripts/ENV.md`](top/scripts/ENV.md).

## Acknowledgements

- [GCopter](https://github.com/ZJU-FAST-Lab/GCopter) — the framework TOP is built on
- [mockamap](https://github.com/HKUST-Aerial-Robotics/mockamap) — map generator
- [matplotlib-cpp](https://github.com/Cryoris/matplotlib-cpp), [backward-cpp](https://github.com/bombela/backward-cpp)

## License

See [`LICENSE`](LICENSE). Copyright © 2021 Zhepei Wang and Fei Gao.
