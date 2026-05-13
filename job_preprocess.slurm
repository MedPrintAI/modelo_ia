#!/bin/bash
#SBATCH --job-name=nnunet-preprocess
#SBATCH --partition=gpu
#SBATCH --account=lab_vinicius
#SBATCH --gres=gpu:1
#SBATCH --nodelist=gpunode01
#SBATCH --mem=60G
#SBATCH --time=00:30:00
#SBATCH --output=logs/preprocess_%j.out
#SBATCH --error=logs/preprocess_%j.err

set -euo pipefail

echo "========================================"
echo "Job: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start: $(date)"
echo "========================================"

cd "$SLURM_SUBMIT_DIR"

# GARANTE QUE EXISTE O DIRETÓRIO DE LOGS ANTES DE REDIRECIONAR A SAÍDA
mkdir -p logs

exec > >(tee -a "logs/preprocess_${SLURM_JOB_ID}.log") 2>&1

export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/lib/x86_64-linux-gnu"

# ==============================
# AMBIENTE
# ==============================
source ~/MedPrint/venv/bin/activate

# ==============================
# VARS
# ==============================
export nnUNet_raw="$PWD/data/nnunet"
export nnUNet_preprocessed="$PWD/data/nnunet_preprocessed"
export nnUNet_results="$PWD/modelo_treinado"

# ==============================
# PREPROCESS
# ==============================
nnUNetv2_plan_and_preprocess \
    -d 001 \
    --verify_dataset_integrity

echo -e "\n"
echo "========================================"
echo "Preprocess finalizado: $(date)"
echo "========================================"