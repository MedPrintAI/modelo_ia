#!/bin/bash
#SBATCH --job-name=nnunet-stl
#SBATCH --partition=gpu
#SBATCH --account=lab_vinicius
#SBATCH --gres=gpu:1
#SBATCH --nodelist=gpunode01
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/stl_%j.out
#SBATCH --error=logs/stl_%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

exec > >(tee -a "logs/stl_${SLURM_JOB_ID}.log") 2>&1

# ambiente
source ~/MedPrint/venv/bin/activate

export nnUNet_raw="$PWD/data/nnunet"
export nnUNet_preprocessed="$PWD/data/nnunet_preprocessed"
export nnUNet_results="$PWD/modelo_treinado"

INPUT_DIR="$nnUNet_raw/Dataset001_BoneLesions/imagesTs"
PRED_DIR="$PWD/predictions"
STL_DIR="$PWD/stl_outputs"

mkdir -p "$PRED_DIR"
mkdir -p "$STL_DIR"

echo "=============================="
echo "INFERENCIA"
echo "=============================="

nnUNetv2_predict \
    -i "$INPUT_DIR" \
    -o "$PRED_DIR" \
    -d 001 \
    -c 3d_fullres \
    -f 0 \
    -chk checkpoint_best.pth

echo "=============================="
echo "CONVERTENDO PARA STL"
echo "=============================="

python src/posprocessamento/batch_stl.py \
    -i "$PRED_DIR" \
    -o "$STL_DIR"

echo "=============================="
echo "FINALIZADO"
echo "=============================="