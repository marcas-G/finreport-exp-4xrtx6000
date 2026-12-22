#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${REPO_ROOT}"

if [ -f "data/processed/cfqa_full/units.jsonl" ] && [ -f "data/processed/docfinqa_ir/units.jsonl" ]; then
    echo "[OK] data/processed/ already unpacked."
    exit 0
fi

echo "[1/2] Merging and extracting data_archive/processed_datasets.tar.gz.part* ..."
cat data_archive/processed_datasets.tar.gz.part* | tar -xzf -
echo "[2/2] Dataset extraction complete! Verified folders:"
ls -lh data/processed/
