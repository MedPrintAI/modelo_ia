#!/bin/bash
###############################################################################
#           SLURM - nnU-Net Pipeline Completo (Auto + Telegram)
###############################################################################

#SBATCH --job-name=nnunet-pipeline
#SBATCH --partition=gpu
#SBATCH --account=lab_vinicius
#SBATCH --gres=gpu:1
#SBATCH --nodelist=gpunode01
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

# ==============================
# CONFIG
# ==============================

PROJECT_DIR="$SLURM_SUBMIT_DIR"
SCRIPT_PATH="src/treinamento/treinar_local.py"

TOKEN="8772826251:AAGnRv9w5zmNjfko7uKqg5M2SfAQdp7cg1A"
CHAT_ID="8765231840"

PATIENCE=20
FOLDS=(0 1 2 3 4)

mkdir -p logs

# ==============================
# FUNCOES
# ==============================

# -------------------------------------------------------------------
# send_msg: envia mensagem ao Telegram com retry (3 tentativas)
# A flag --connect-timeout garante que não trava por tempo indefinido.
# -------------------------------------------------------------------
send_msg() {
    local text="$1"
    local attempt
    for attempt in 1 2 3; do
        local http_code
        http_code=$(curl -s -o /dev/null -w "%{http_code}" \
            --connect-timeout 10 \
            --max-time 15 \
            -X POST "https://api.telegram.org/bot${TOKEN}/sendMessage" \
            -d "chat_id=${CHAT_ID}" \
            --data-urlencode "text=${text}")

        if [[ "$http_code" == "200" ]]; then
            return 0
        fi

        echo "[telegram] tentativa $attempt falhou (HTTP $http_code)" >&2
        sleep 2
    done
    echo "[telegram] AVISO: mensagem nao entregue apos 3 tentativas" >&2
    return 1
}


run_fold() {
    local FOLD=$1
    local LOG_FILE="logs/fold_${FOLD}_${SLURM_JOB_ID}.log"

    echo "========================================"
    echo "🚀 Iniciando fold $FOLD"
    echo "========================================"

    CUDA_VISIBLE_DEVICES=0 \
    python "$SCRIPT_PATH" --treinar --skip-preprocess --fold $FOLD \
        2>&1 | awk '{print "[" strftime("%Y-%m-%d %H:%M:%S") "] " $0; fflush()}' >> "$LOG_FILE" &

    TRAIN_PID=$!

    # ==============================
    # MONITORAMENTO
    # ==============================
    last_epoch=0
    last_improvement_epoch=0
    best_dice=0

    sleep 10  # espera log começar

    while kill -0 "$TRAIN_PID" 2>/dev/null; do

        # pega última epoch
        epoch=$(grep -Eo "Epoch [0-9]+" "$LOG_FILE" | tail -1 | awk '{print $2}' || echo 0)
        if [[ -n "$epoch" ]]; then
            last_epoch=$epoch
        fi

        # pega último melhor dice
        dice_line=$(grep "New best EMA pseudo Dice" "$LOG_FILE" | tail -1 || true)

        if [[ -n "$dice_line" ]]; then
            dice=$(echo "$dice_line" | grep -oE "[0-9]+\.[0-9]+" | tail -1)

            # se melhorou, atualiza
            if [[ "$dice" != "$best_dice" ]]; then
                best_dice=$dice
                last_improvement_epoch=$last_epoch

                echo "📈 Fold $FOLD melhorou → Dice $best_dice (epoch $last_epoch)"
            fi
        fi

        # calcula estagnação
        epochs_without_improve=$((last_epoch - last_improvement_epoch))

        echo "[fold $FOLD] epoch=$last_epoch | sem melhora=$epochs_without_improve"

        if (( epochs_without_improve >= PATIENCE )); then
            echo "⚠️ Fold $FOLD estagnou ($epochs_without_improve épocas sem melhora)"

            kill -SIGINT "$TRAIN_PID" 2>/dev/null || true
            sleep 10

            if kill -0 "$TRAIN_PID" 2>/dev/null; then
                kill -9 "$TRAIN_PID" 2>/dev/null || true
            fi

            break
        fi

        sleep 30
    done

    wait "$TRAIN_PID" 2>/dev/null || true

    echo "✅ Fold $FOLD finalizado"
    send_msg "✅ Fold $FOLD finalizado (Dice: $best_dice)"
}

# ==============================
# INICIO
# ==============================

echo "========================================"
echo "Job:   $SLURM_JOB_ID"
echo "Node:  $SLURM_NODELIST"
echo "Start: $(date)"
echo "========================================"

cd "$PROJECT_DIR"
export PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/lib/x86_64-linux-gnu"

nvidia-smi

# testa Telegram antes de começar — avisa logo se não funcionar
if send_msg "Pipeline iniciado (Job ${SLURM_JOB_ID} | Node ${SLURM_NODELIST})"; then
    echo "Telegram OK"
else
    echo "AVISO: Telegram nao funcionando — verifique TOKEN e CHAT_ID" >&2
fi

# ==============================
# EXECUCAO SEQUENCIAL (1 GPU)
# ==============================

for FOLD in "${FOLDS[@]}"; do
    run_fold "$FOLD" 0
done

# ==============================
# FINAL
# ==============================

send_msg "Pipeline completo finalizado! (Job ${SLURM_JOB_ID})"

echo -e "\n"
echo "========================================"
echo "Fim: $(date)"
echo "========================================"