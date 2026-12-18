#!/bin/bash
# f_target do MUSE-Sítio (partição v2, só livros) com o código do OpenUnlearning, na MotoZ.
# Configs: configs/experiment/finetune/sitio/default.yaml e configs/experiment/eval/sitio/default.yaml.
#
# Uso (de dentro de um tmux, a partir da raiz do repo):
#   ./scripts/sitio_finetune.sh            # treino + eval do base + eval a cada 2 épocas
#   SKIP_TRAIN=1 ./scripts/sitio_finetune.sh   # só os evals
set -uo pipefail

TASK=${TASK:-sitio_v2_llama1b_full}
GPUS=${GPUS:-1,2}          # índices do nvidia-smi; NUNCA a 0 (06:00.0, instável)
EVAL_GPU=${EVAL_GPU:-1}
EVAL_EVERY=${EVAL_EVERY:-2}   # épocas
VENV=${VENV:-/mnt/B-SSD/$USER/ic/venv-ou}

source "$VENV/bin/activate"
export HF_HOME=${HF_HOME:-/mnt/B-SSD/$USER/ic/hf}
export CUDA_DEVICE_ORDER=PCI_BUS_ID              # índices CUDA = índices do nvidia-smi
export NCCL_P2P_DISABLE=1                        # P2P entre as placas (pontes PCIe diferentes) trava o NCCL 2.27
export DS_SKIP_CUDA_CHECK=1                      # torch cu126 x nvcc 12.8 da máquina: o DeepSpeed 0.15.4 recusa sem isso
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
GA=$((4 / NGPU))                                 # batch efetivo 4 = 1 x GA x n_gpus

if [ -z "${SKIP_TRAIN:-}" ]; then
    MASTER_PORT=$(python -c "import socket; s=socket.socket(); s.bind(('', 0)); print(s.getsockname()[1]); s.close()")
    CUDA_VISIBLE_DEVICES=$GPUS accelerate launch \
        --config_file configs/accelerate/motoz_config.yaml --num_processes "$NGPU" \
        --main_process_port "$MASTER_PORT" \
        src/train.py experiment=finetune/sitio/default task_name="$TASK" \
        trainer.args.gradient_accumulation_steps=$GA || { echo "treino falhou"; exit 1; }
fi

run_eval() {  # $1 = modelo, $2 = nome do eval
    CUDA_VISIBLE_DEVICES=$EVAL_GPU python src/eval.py experiment=eval/sitio/default \
        task_name="$2" model.model_args.pretrained_model_name_or_path="$1"
}

run_eval meta-llama/Llama-3.2-1B "${TASK}_base"
CKPTS=$(ls -d saves/finetune/"$TASK"/checkpoint-* | sort -t- -k2 -n)
STEPS_EP=$(echo "$CKPTS" | head -1 | sed 's/.*checkpoint-//')
for ck in $CKPTS; do
    step=${ck##*-}; ep=$((step / STEPS_EP))
    [ $((ep % EVAL_EVERY)) -eq 0 ] && run_eval "$ck" "${TASK}_ep${ep}"
done
echo "FIM"
