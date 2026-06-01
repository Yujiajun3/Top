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

## Run a GPU python script

The GPU scripts (`main.py`, ...) are ROS nodes, so source ROS first; `rospy` and
the generated messages come from ROS, while numpy/cupy/matplotlib come from the venv:

```bash
source /opt/ros/noetic/setup.bash
source <path>/TOP_WS/devel/setup.bash       # provides rospy + top.msg
cd <path>/TOP_WS/src/Top/top
uv run --python .venv python scripts/main.py
```

(Requires a working NVIDIA driver/GPU for cupy. Note: the scripts still import
`gcopter.msg`; this must be updated to `top.msg` — tracked in the backlog.)
