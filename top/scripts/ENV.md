# TOP Python environment (uv)

A single [uv](https://docs.astral.sh/uv/)-managed virtual environment provides
matplotlib (with an interactive GUI backend) for the convergence-curve plot
subscriber and numpy/cupy for the GPU algorithm scripts.

The C++ node does NOT embed matplotlib. When `PlotConvergence` is enabled it just
publishes the per-iteration residual/cost curves on the ROS topic
`/top/convergence`; `scripts/plot_convergence.py` (run in this venv) subscribes
and draws them. This keeps matplotlib in a clean Python process, where its GUI
backend works reliably.

## One-time setup

```bash
# install uv once, if needed:
#   curl -LsSf https://astral.sh/uv/install.sh | sh
cd <path>/TOP_WS/src/Top/top
bash scripts/setup_env.sh          # creates ./.venv (Python 3.8)
```

The venv is built from the **system `/usr/bin/python3.8`** on purpose: the C++
node (`global_planning`) embeds `libpython3.8` for matplotlib, so the venv's
wheels must share that interpreter's ABI.

## Watch the convergence curves

1. Set `PlotConvergence: true` in `config/global_planning.yaml` and launch the
   planner normally (no special environment needed — the C++ node only publishes
   a topic):

   ```bash
   roslaunch top global_planning.launch
   ```

2. In another terminal, run the plot subscriber in the venv:

   ```bash
   source /opt/ros/noetic/setup.bash
   source <path>/TOP_WS/devel/setup.bash
   cd <path>/TOP_WS/src/Top/top
   uv run --python .venv python scripts/plot_convergence.py
   ```

After each solve a window shows the ADMM primal/dual residual (log scale) and the
cost vs. iteration. You can also inspect the raw topic with standard ROS tools:
`rostopic echo /top/convergence`.

## Run the GPU algorithm (`scripts/main.py`)

`main.py` is the **GPU (CuPy) implementation of the TOP ADMM-MinCO optimizer**:
it generates waypoints, optimizes the trajectory on the GPU, publishes it on
`/trajectory` (`top/PolyTraj`), and visualizes it with matplotlib. It is a `rospy`
node.

### Requirements
- An **NVIDIA GPU with a working driver** (`libcuda.so.1`). CuPy will not even
  `import` without it — this is a hard requirement, the code has no CPU fallback.
- The CUDA 12.x toolkit (this workspace has nvcc 12.8); the venv installs
  `cupy-cuda12x` to match.

### One-time setup
`bash scripts/setup_env.sh` (see above) installs everything `main.py` needs:
numpy, matplotlib + PyQt5, cupy-cuda12x, and the ROS Python deps (PyYAML,
rospkg, catkin_pkg, netifaces, defusedxml) that `rospy`/message types require in
an isolated venv.

### Run
`rospy` and the generated messages come from ROS; numpy/cupy/matplotlib from the
venv. Source ROS + the workspace, then run the venv's Python directly:

```bash
source /opt/ros/noetic/setup.bash
source <path>/TOP_WS/devel/setup.bash       # provides rospy + top.msg
cd <path>/TOP_WS/src/Top/top
roscore &                                   # main.py is a ROS node
./.venv/bin/python scripts/main.py
```

### Verified on this machine (no GPU)
Everything except the GPU step is confirmed working: all scripts compile, the
venv imports numpy/matplotlib(Qt5Agg), and `rospy` + `top.msg.PolyTraj` import
in the venv. `main.py` runs up to `import cupy`, which fails here with
`ImportError: libcuda.so.1: cannot open shared object file` — i.e. only the
absent GPU driver blocks it. On a GPU machine the setup above runs as-is.
(The earlier `from gcopter.msg import PolyTraj` was fixed to `from top.msg ...`.)
