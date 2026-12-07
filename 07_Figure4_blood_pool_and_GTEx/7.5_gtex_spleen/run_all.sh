#!/usr/bin/env bash
# Full spleen H&E run (241 donors, 4 workers). Log: spleen/logs/run_all.log ; ends with "ALL DONE".
set -euo pipefail
PY=/home/hanfei/miniconda3/envs/pet_seg/bin/python
cd /mnt/HDD_1/HDD2_users/hanfei/基因关联/spleen
$PY -I code/01_extract.py all
$PY -I code/02_segment.py all
$PY -I code/03_rna_scores.py
$PY -I code/04_age_models.py all
echo "ALL DONE"
