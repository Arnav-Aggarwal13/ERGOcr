#!/bin/bash
# Build the ERGOcr environment on MIT ORCD Engaging.
# Run on a login node (installs only; no GPU needed to install).
#   bash env/setup_env.sh
set -euo pipefail

ENV_DIR="$HOME/orcd/scratch/envs/ergocr"   # scratch, per ORCD docs (not pool, not home)

module load miniforge/25.11.0-0
mkdir -p "$(dirname "$ENV_DIR")"

# Python 3.11: supported by torch 2.7 and paddlepaddle-gpu 3.0.0
mamba create -y -p "$ENV_DIR" python=3.11 pip
source activate "$ENV_DIR"

# Keep pip from reusing stale caches in $HOME
export PIP_CACHE_DIR="$HOME/orcd/scratch/.pip-cache"

# 1) PyTorch (CUDA 12.6 wheels, bundles its own CUDA libs via nvidia-* pip packages)
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126

# 2) Ultralytics, pinned to the version that trained best.pt (8.3.115)
pip install ultralytics==8.3.115 "numpy==1.26.4"

# 3) PaddlePaddle GPU, CUDA 12.6 build (same CUDA 12.6 family as torch above)
pip install paddlepaddle-gpu==3.0.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/ \
    --extra-index-url https://pypi.org/simple

# 4) PaddleOCR 3.0.0 (pulls paddlex[ocr]==3.0.0, which provides TextRecognition)
pip install "paddleocr==3.0.0"

# 5) Script's other imports
pip install openai pandas matplotlib

# 6) Resolve the opencv duplicate (ultralytics wants opencv-python, paddlex wants contrib)
pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python || true
pip install --no-deps opencv-contrib-python==4.10.0.84

# 7) Late installs can drag numpy to 2.x; re-pin (pandas 1.5.3 / paddlex 3.0.0 need <2)
pip install "numpy==1.26.4"

pip freeze > "$(dirname "$0")/requirements.lock.txt"
echo "Done. Activate with: module load miniforge/25.11.0-0 && source activate $ENV_DIR"
