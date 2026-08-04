#!/bin/bash
#SBATCH --account=pi_ljiao_umassd_edu
#SBATCH --partition=umd-cscdr-gpu,gpu
#SBATCH --qos=long
#SBATCH --constraint=vram80
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --job-name=csi_stage1
#SBATCH --output=job_output_csi_stage1.txt
#SBATCH --error=job_error_csi_stage1.txt

echo "Job started on $(date)"

source ~/.bashrc
conda activate fetch_env

cd /project/pi_ljiao_umassd_edu/mahmuda/Person-in-WiFi-3D-repo/csi_llm

python CSI_llm_train.py

echo "Job completed after training"