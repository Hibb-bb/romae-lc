#!/bin/bash
# Build the Python environment of period/ again: period/.venv.
#   bash period/setup_env.sh          (from the repo root; removes an old period/.venv first)
#
# Why a second environment: cuPeriod and nifty-ls need other numpy and CUDA versions than the
# main .venv (torch). The two stay apart; results go from one to the other as files.
#
# Notes for this machine (aarch64):
#   * nifty-ls has no ready wheel for aarch64, so it is compiled from source. The compile needs
#     the Python headers. The system Python has none, so the environment must use a Python that
#     uv manages itself: --python-preference only-managed.
#   * The uv cache and the project are on different file systems, so hard links fail:
#     UV_LINK_MODE=copy.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_LINK_MODE=copy

rm -rf period/.venv
uv venv --python-preference only-managed --python 3.12 period/.venv
uv pip install --python period/.venv/bin/python -r period/requirements.txt

# A short check on the CPU (set the thread count: OpenBLAS crashes at exit on a node with 100+ cores).
OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8 period/.venv/bin/python - <<'EOF'
import cuperiod, nifty_ls, numpy, pyarrow
from nifty_ls.core import AVAILABLE_BACKENDS
print("cuperiod", cuperiod.__version__, "| numpy", numpy.__version__, "| pyarrow", pyarrow.__version__)
print("nifty-ls backends:", AVAILABLE_BACKENDS)
EOF
echo "ok: period/.venv is ready. Run the tests: period/.venv/bin/python -m pytest period/tests -q"
