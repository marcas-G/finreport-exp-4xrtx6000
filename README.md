# FinReport Long-Context Representation & Retrieval Experiments (4 x RTX 6000 24GB)

Turnkey Chapter 4 & Chapter 5 experiment suite + pre-processed 5-benchmark financial corpus (`DocFinQA-IR`, `TAT-QA-IR`, `MultiHiertt-IR`, `CFQA-Full`, `FinConf-Diag`), engineered for **4 x NVIDIA Quadro RTX 6000 (24GB, Turing `sm_75`, `FP16 + PyTorch SDPA`)**.

## Quick Start on `4 x RTX 6000` Linux Server

```bash
# 1. Clone repository (no git-lfs or login needed)
git clone https://github.com/marcas-G/finreport-exp-4xrtx6000.git
cd finreport-exp-4xrtx6000

# 2. Inside tmux: unpack split datasets + install deps + run all 14 tables
tmux new -s finexp
bash setup_and_run.sh
```

### Alternative: Single-File Release Tarball (`wget`)

```bash
wget https://github.com/marcas-G/finreport-exp-4xrtx6000/releases/download/v1.0.0/finreport_exp_4x_rtx6000_bundle.tar.gz
tar -xzf finreport_exp_4x_rtx6000_bundle.tar.gz
cd finreport_exp_4x_rtx6000_bundle/exp_suite_4x_rtx6000
pip install -r requirements.txt
bash run_all_4x_rtx6000.sh
```

When finished, copy back `exp_suite_4x_rtx6000/finreport_results_to_send_back.tar.gz` (`< 5 MB`).
