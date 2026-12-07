#!/usr/bin/env bash
# R8 master script. Usage: nohup setsid bash run_all.sh >/dev/null 2>&1 &     (R8_PILOT=1 for the pilot)
# Total budget with R7 is 24 cores, so R8 runs in parallel (set R8_WAIT_R7=1 to queue behind R7). Runs the stages in order; failed stages are logged and every
# dependent stage is skipped. Finished stages (.done) and per-subject FF/HU caches are reused, so re-running resumes.
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
export R8_WORKERS=${R8_WORKERS:-12}
PY=/home/hanfei/miniconda3/envs/pet_seg/bin/python
RS=/home/hanfei/miniconda3/envs/R452/bin/Rscript
cd "$(dirname "$0")"
RUN=$($PY -c "import sys; sys.path.insert(0,'.'); from r8_common import RUN; print(RUN)" 2>/dev/null)
mkdir -p "$RUN/logs"
LOG="$RUN/logs/run_all_$(date +%Y%m%d_%H%M%S).log"
exec >>"$LOG" 2>&1
echo $$ > "$RUN/logs/run_all.pid"
R7PID=/mnt/HDD_1/HDD2_users/hanfei/age/R7_metric_benchmark/runs/937f8570af28/logs/run_all.pid
while [ "${R8_WAIT_R7:-0}" = 1 ] && [ -f "$R7PID" ] && kill -0 "$(cat $R7PID)" 2>/dev/null; do
  echo "$(date '+%F %T') waiting for R7 (pid $(cat $R7PID)) to finish (shared 12-core budget)"; sleep 300
done
echo "$(date '+%F %T') start RUN=$RUN pid=$$"
$PY -c "import sys,datetime; sys.path.insert(0,'.'); from r8_common import *; js(dict(started=datetime.datetime.now().isoformat()), RUN/'logs'/'started.json')" 2>/dev/null
declare -A DEP=( [00_mapping]="" [01_dixon_ff]="00_mapping" [02_ct_hu]="00_mapping" [03_qc]="01_dixon_ff 02_ct_hu" [04_fat_descriptives]="03_qc"
                 [05_mediation]="04_fat_descriptives" [07_source_data]="05_mediation" [06_figures]="07_source_data" [08_report]="07_source_data" )
declare -A CMD=( [00_mapping]="$PY s00_mapping.py" [01_dixon_ff]="$PY s01_ff.py" [02_ct_hu]="$PY s02_hu.py" [03_qc]="$PY s03_qc.py"
                 [04_fat_descriptives]="$PY s04_desc.py" [05_mediation]="$PY s05_mediation.py" [07_source_data]="$PY s07_source.py"
                 [06_figures]="$RS s06_figures.R $RUN" [08_report]="$PY s08_report.py" )
for st in 00_mapping 01_dixon_ff 02_ct_hu 03_qc 04_fat_descriptives 05_mediation 07_source_data 06_figures 08_report; do
  if [ -f "$RUN/logs/$st.done" ]; then echo "$(date '+%F %T') skip $st (done)"; continue; fi
  ok=1; for d in ${DEP[$st]}; do [ -f "$RUN/logs/$d.done" ] || ok=0; done
  if [ $ok = 0 ]; then echo "$(date '+%F %T') SKIP $st: dependency failed (${DEP[$st]})"; continue; fi
  echo "$(date '+%F %T') begin $st"
  if ${CMD[$st]} > "$RUN/logs/$st.log" 2>&1; then
    [ -f "$RUN/logs/$st.done" ] || echo ok > "$RUN/logs/$st.done"; echo "$(date '+%F %T') end $st"
  else
    echo "$(date '+%F %T') FAILED $st (see $RUN/logs/$st.log)"; tail -5 "$RUN/logs/$st.log"
  fi
done
echo "$(date '+%F %T') finished"; rm -f "$RUN/logs/run_all.pid"
