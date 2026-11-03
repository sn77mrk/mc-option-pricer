#!/usr/bin/env bash
# One command on a Mac: venv, build the C++ extension, tests, experiments, report (~2-4 min).
#   bash run_all_mac.sh
set -euo pipefail
cd "$(dirname "$0")"

PY=""
for c in python3.13 python3.12 python3.11 python3.10 /opt/homebrew/bin/python3 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then echo "Need Python 3.10+"; exit 1; fi
if ! command -v c++ >/dev/null 2>&1; then echo "Need a C++ compiler: run  xcode-select --install"; exit 1; fi
echo ">>> using $($PY --version), $(c++ --version | head -1)"

if [ ! -d .venv ]; then "$PY" -m venv .venv; fi
source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt
export PYTHONFAULTHANDLER=1 PYTHONUNBUFFERED=1

echo ">>> building the C++ extension"
python setup.py build_ext --inplace -q 2>&1 | grep -v -i "deprecat\|warning\|!!\|\*\*\*\|setup.py\|pypa\|########\|^ *$" || true
python -c "import mcpricer; print('>>> mcpricer built,', mcpricer.hardware_threads(), 'hardware threads')"

echo ">>> unit tests"
python -m pytest -q tests

echo ">>> experiments"
mkdir -p results
python experiments/run_all.py --out results 2>&1 | tee results/run_log.txt
python experiments/report.py results > /dev/null
echo ">>> ALL DONE: results/REPORT.md"
open results/REPORT.md 2>/dev/null || true
