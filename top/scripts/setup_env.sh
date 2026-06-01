#!/usr/bin/env bash
#
# Build the uv-managed Python environment for the TOP package.
# Creates <package>/.venv (Python 3.8) with matplotlib + PyQt5 (display) and
# numpy + cupy (GPU scripts). One-time setup; re-run to update dependencies.
#
# Usage:  bash scripts/setup_env.sh
#
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # package root (top/)
cd "$PKG_DIR"

if ! command -v uv >/dev/null 2>&1; then
    echo "error: 'uv' not found. Install it with:" >&2
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi

# Match the system python3.8 that the C++ node embeds (matplotlibcpp), so that
# wheels (numpy, PyQt5, ...) are ABI-compatible with the embedded interpreter.
echo ">> creating venv (.venv) from /usr/bin/python3.8"
uv venv --python /usr/bin/python3.8 .venv

echo ">> installing dependencies from scripts/requirements.txt"
uv pip install --python .venv -r scripts/requirements.txt

echo
echo "Done. Virtual environment ready at: $PKG_DIR/.venv"
echo "  - run the planner with convergence plots:  bash scripts/run_planning.sh"
echo "  - run a GPU python script:                 see scripts/ENV.md"
