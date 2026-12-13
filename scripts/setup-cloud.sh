#!/usr/bin/env bash
set -euo pipefail
python -m pip install 'torch==2.10.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install pytest numpy scipy matplotlib
python -c 'import torch; print(torch.__version__)'
