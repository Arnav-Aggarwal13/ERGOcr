#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --account=mit_amf_standard_cpu
#SBATCH --qos=mit_amf_standard_cpu
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:15:00
#SBATCH -o env/logs/fix_%j.out
cd /home/arnav813/ERGOcr
module load miniforge/25.11.0-0
source activate ~/orcd/scratch/envs/ergocr
export PIP_CACHE_DIR="$HOME/orcd/scratch/.pip-cache"
pip install "numpy==1.26.4"
pip freeze > env/requirements.lock.txt
grep -E "^(numpy|pandas|matplotlib)==" env/requirements.lock.txt
