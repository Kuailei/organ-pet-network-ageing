#!/bin/bash
# After Part B finished: fat PETMRI with all 8 workers once fat PETCT (5 workers) completes.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=/home/hanfei/miniconda3/envs/R452/bin/Rscript
cd /mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf
while pgrep -f "file=code/run_partA.R --args fat PETCT" > /dev/null; do sleep 20; done
echo "$(date '+%F %T') finished fat PETCT" >> logs/partA_all.log
nice -n 5 $R code/run_partA.R fat PETMRI 2000 8 > logs/partA_fat_PETMRI.log 2>&1 || echo "FAILED fat PETMRI" >> logs/partA_all.log
echo "$(date '+%F %T') finished fat PETMRI" >> logs/partA_all.log
echo "$(date '+%F %T') ALL DONE" >> logs/partA_all.log
