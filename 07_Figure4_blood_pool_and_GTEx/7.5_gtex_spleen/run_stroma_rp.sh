#!/usr/bin/env bash
# Hypotheses 1 and 2 on all 241 slides. Log: spleen/logs/run_stroma_rp.log ; ends with "ALL DONE".
set -euo pipefail
PY=/home/hanfei/miniconda3/envs/pet_seg/bin/python
cd /mnt/HDD_1/HDD2_users/hanfei/基因关联/spleen
$PY -I code/05_stroma_redpulp.py all
$PY -I code/06_models_stroma_rp.py all
echo "ALL DONE"
