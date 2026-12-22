#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

bash unpack_data.sh
cd exp_suite_4x_rtx6000
pip install -r requirements.txt
bash run_all_4x_rtx6000.sh
