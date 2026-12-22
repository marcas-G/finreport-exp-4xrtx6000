#!/usr/bin/env bash
# ==============================================================================
# Turnkey 4 x NVIDIA Quadro RTX 6000 (24GB, Turing sm_75) Experiment Launcher
# Thesis: 《面向企业财报的长上下文文本表示与检索研究》 (Chapters 4 & 5 Full Suite)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM="false"
# Turing sm_75 critical setting: force XFORMERS/SDPA attention in vLLM (never FlashAttention-2 sm_80+)
export VLLM_ATTENTION_BACKEND="XFORMERS"

echo "=================================================================="
echo "[Step 0/4] Hardware & CUDA Environment Check (4 x RTX 6000 24GB)"
echo "=================================================================="
nvidia-smi
python3 -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPUs:', torch.cuda.device_count(), '| Device 0:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

echo "=================================================================="
echo "[Step 1/4] Downloading / Verifying 5 Open-Source Checkpoints"
echo "=================================================================="
python3 scripts/download_models.py

echo "=================================================================="
echo "[Step 2/4] Running 20-Second End-to-End Pipeline Sanity Check"
echo "=================================================================="
python3 run_experiments.py --smoke-test
rm -rf _smoke_work _smoke_results

echo "=================================================================="
echo "[Step 3/4] Running Full Chapter 4 & Chapter 5 Experiment Suite"
echo "=================================================================="
mkdir -p logs results
python3 run_experiments.py --stage all --resume 2>&1 | tee logs/full_run_4x_rtx6000.log

echo "=================================================================="
echo "[Step 4/4] Packaging Lightweight Results Archive (< 5 MB)"
echo "=================================================================="
tar -czf finreport_results_to_send_back.tar.gz results/ logs/full_run_4x_rtx6000.log
echo "[DONE] All 14 tables generated in results/ALL_CH4_CH5_TABLES.md!"
echo "Please copy finreport_results_to_send_back.tar.gz back to your local PC for thesis backfill."
