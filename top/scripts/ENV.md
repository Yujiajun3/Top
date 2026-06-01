# TOP Python environment (uv)

A single [uv](https://docs.astral.sh/uv/)-managed virtual environment provides
matplotlib (with an interactive GUI backend) for the convergence-curve plots and
numpy/cupy for the GPU algorithm scripts.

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

## Run the planner with convergence plots (C++)

1. Set `PlotConvergence: true` in `config/global_planning.yaml`.
2. Launch via the wrapper (it points the embedded interpreter at the venv):

```bash
bash scripts/run_planning.sh
```

After each solve an interactive window shows the ADMM primal/dual residual
(log scale) and the cost vs. iteration.

> Why a wrapper? The embedded interpreter is the system python3.8, whose
> site-packages carry an older matplotlib that shadows the venv's. The wrapper
> sets `PYTHONPATH` to the venv and `MPLCPP_NO_SITE=1`, which makes the embedded
> interpreter skip system site-packages and use the venv's matplotlib + PyQt5.
> A normal `roslaunch top global_planning.launch` (PlotConvergence off) does not
> load matplotlib at all and needs none of this.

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
