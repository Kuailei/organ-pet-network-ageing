#!/usr/bin/env bash
# R7 master script. Usage: nohup bash run_all.sh > /dev/null 2>&1 &     (R7_PILOT=1 for the pilot)
# Stages run in order; a failed stage is logged and every stage depending on it is skipped. Finished stages (.done) are skipped,
# so re-running this script resumes after an interruption. Total CPU <= 12 (R7_WORKERS), BLAS threads = 1.
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export R7_WORKERS=${R7_WORKERS:-12}
PY=/home/hanfei/miniconda3/envs/pet_seg/bin/python
RS=/home/hanfei/miniconda3/envs/R452/bin/Rscript
cd "$(dirname "$0")"
RUN=$($PY -c "import sys; sys.path.insert(0,'.'); from r7_common import RUN; print(RUN)" 2>/dev/null)
mkdir -p "$RUN/logs"
LOG="$RUN/logs/run_all_$(date +%Y%m%d_%H%M%S).log"
exec >>"$LOG" 2>&1
echo "$(date '+%F %T') start RUN=$RUN pid=$$"
echo $$ > "$RUN/logs/run_all.pid"
$PY -c "import sys; sys.path.insert(0,'.'); from r7_common import *; js(dict(started=__import__('datetime').datetime.now().isoformat()), RUN/'logs'/'started.json')" 2>/dev/null
declare -A DEP=( [00_QC]="" [01_reproduce]="00_QC" [02_metrics]="01_reproduce" [03_age_effects]="02_metrics" [04_retest]="02_metrics"
                 [05_criteria]="03_age_effects 04_retest" [06_decomposition]="03_age_effects" [07_fat]="02_metrics" [08_nodes]="02_metrics"
                 [13_figures]="05_criteria 06_decomposition 07_fat 08_nodes" [14_source_data]="05_criteria 06_decomposition 07_fat 08_nodes"
                 [15_report]="14_source_data" )
declare -A CMD=( [00_QC]="$PY s00_qc.py" [01_reproduce]="$PY s01_reproduce.py" [02_metrics]="$PY s02_metrics.py" [03_age_effects]="$PY s03_age.py"
                 [04_retest]="$PY s04_retest.py" [05_criteria]="$PY s05_criteria.py" [06_decomposition]="$PY s06_decomposition.py"
                 [07_fat]="$PY s07_fat.py" [08_nodes]="$PY s08_nodes.py" [13_figures]="$RS s09_figures.R $RUN"
                 [14_source_data]="$PY s10_source.py" [15_report]="$PY s11_report.py" )
ORDER="00_QC 01_reproduce 02_metrics 03_age_effects 04_retest 05_criteria 06_decomposition 07_fat 08_nodes 14_source_data 13_figures 15_report"
for st in $ORDER; do
  if [ -f "$RUN/logs/$st.done" ]; then echo "$(date '+%F %T') skip $st (done)"; continue; fi
  ok=1; for d in ${DEP[$st]}; do [ -f "$RUN/logs/$d.done" ] || ok=0; done
  if [ $ok = 0 ]; then echo "$(date '+%F %T') SKIP $st: dependency failed (${DEP[$st]})"; continue; fi
  echo "$(date '+%F %T') begin $st"
  if ${CMD[$st]} > "$RUN/logs/$st.log" 2>&1; then
    [ -f "$RUN/logs/$st.done" ] || echo ok > "$RUN/logs/$st.done"
    echo "$(date '+%F %T') end $st"
  else
    echo "$(date '+%F %T') FAILED $st (see $RUN/logs/$st.log)"; tail -5 "$RUN/logs/$st.log"
  fi
done
echo "$(date '+%F %T') finished"
rm -f "$RUN/logs/run_all.pid"
