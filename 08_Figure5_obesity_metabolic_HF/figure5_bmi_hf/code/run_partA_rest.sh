#!/bin/bash
# Continue Part A after si PETMRI (already running) with 5 workers; 3 cores are reserved for Part B compression.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
R=/home/hanfei/miniconda3/envs/R452/bin/Rscript
cd /mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf
while pgrep -f "run_partA.R --args si PETMRI" > /dev/null; do sleep 20; done
echo "$(date '+%F %T') finished si PETMRI" >> logs/partA_all.log
for job in "si PETCT" "fat PETCT" "fat PETMRI"; do
  set -- $job
  nice -n 5 $R code/run_partA.R $1 $2 2000 5 > logs/partA_$1_$2.log 2>&1 || echo "FAILED $job" >> logs/partA_all.log
  echo "$(date '+%F %T') finished $job" >> logs/partA_all.log
done
echo "$(date '+%F %T') ALL DONE" >> logs/partA_all.log
