#!/usr/bin/env bash
#
# Launch the TOP planner with the uv venv providing matplotlib, so that the
# PlotConvergence option (interactive residual/cost curves) works.
#
# The C++ node embeds the system libpython3.8. We point it at the venv via
# PYTHONPATH and set MPLCPP_NO_SITE=1 so the embedded interpreter skips the
# system site-packages (which carries an older matplotlib that would clash).
#
# Usage:  bash scripts/run_planning.sh
# (set PlotConvergence: true in config/global_planning.yaml to see the plots)
#
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # package root (top/)
WS_DIR="$(cd "$PKG_DIR/../../.." && pwd)"                    # catkin workspace (TOP_WS)
VENV_SP="$PKG_DIR/.venv/lib/python3.8/site-packages"

if [[ ! -d "$VENV_SP" ]]; then
    echo "error: venv not found. Run 'bash scripts/setup_env.sh' first." >&2
    exit 1
fi

# shellcheck disable=SC1091
source /opt/ros/noetic/setup.bash
# shellcheck disable=SC1091
source "$WS_DIR/devel/setup.bash"

export PYTHONPATH="$VENV_SP:${PYTHONPATH:-}"   # venv first -> its matplotlib wins
export MPLCPP_NO_SITE=1                         # embedded interpreter: skip system site-packages
export MPLBACKEND=Qt5Agg                        # interactive GUI backend (PyQt5)

exec roslaunch top global_planning.launch "$@"
