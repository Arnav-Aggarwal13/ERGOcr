#!/bin/bash
#SBATCH -p mit_normal
#SBATCH --account=mit_amf_standard_cpu
#SBATCH --qos=mit_amf_standard_cpu
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o env/logs/build_%j.out
cd /home/arnav813/ERGOcr
bash env/setup_env.sh
