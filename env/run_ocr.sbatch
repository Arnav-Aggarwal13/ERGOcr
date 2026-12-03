#!/bin/bash
#SBATCH -p mit_normal_gpu
#SBATCH --account=mit_amf_standard_gpu
#SBATCH --qos=mit_amf_standard_gpu
#SBATCH -G 1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:45:00
#SBATCH -o env/logs/run_ocr_%j.out
cd /home/arnav813/ERGOcr
module load miniforge/25.11.0-0
source activate ~/orcd/scratch/envs/ergocr
nvidia-smi -L
python run_ocr.py
