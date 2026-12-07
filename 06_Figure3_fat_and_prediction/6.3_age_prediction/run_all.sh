#!/usr/bin/env bash
# R9 master script. Usage: [R9_PILOT=1] bash code/run_all.sh
# Stages are skipped when their .done marker exists (resume = run the same command again).
set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
CODE=/mnt/HDD_1/HDD2_users/hanfei/age/R9_prediction/code
PY=/home/hanfei/miniconda3/envs/pet_seg/bin/python
RS=/home/hanfei/miniconda3/envs/R452/bin/Rscript
RUN=$($PY -c "import sys; sys.path.insert(0,'$CODE'); from r9_common import RUN, ensure_dirs; ensure_dirs(); print(RUN)")
LOG=$RUN/logs/run_all_$(date +%Y%m%d_%H%M%S).log
START=$(date '+%Y-%m-%d %H:%M:%S')
echo "run dir $RUN  pilot=${R9_PILOT:-0}  pid $$" | tee -a "$LOG"

stage() {  # name, command...
  local name=$1; shift
  if [ -f "$RUN/logs/$name.done" ]; then echo "$(date '+%F %T') skip $name (done)" | tee -a "$LOG"; return 0; fi
  echo "$(date '+%F %T') begin $name" | tee -a "$LOG"
  if "$@" >> "$RUN/logs/$name.log" 2>&1; then
    echo "$(date '+%F %T') end $name" | tee -a "$LOG"
  else
    echo "$(date '+%F %T') FAILED $name (see logs/$name.log); dependent stages stopped" | tee -a "$LOG"; exit 1
  fi
}

stage 00_QC            $PY $CODE/s00_qc.py
stage 01_features      $PY $CODE/s01_features.py
stage 02_external      $PY $CODE/s02_external.py
stage 03_cv_mri        $PY $CODE/s03_cv.py PETMRI
stage 04_cv_ct         $PY $CODE/s03_cv.py PETCT
stage 05_sensitivity   $PY $CODE/s05_sensitivity.py
stage 06_supplementary $PY $CODE/s06_supplementary.py
if [ ! -f "$RUN/logs/07_figures.done" ]; then
  stage 07_figures_r   $RS $CODE/s07_figures.R "$RUN"
  echo '{"stage": "07_figures"}' > "$RUN/logs/07_figures.done"
fi
stage 08_source_data   $PY $CODE/s08_source.py
stage 09_report        $PY $CODE/s09_report.py

$PY - <<EOF
import sys; sys.path.insert(0, '$CODE')
from r9_common import *
lk = rjs(RUN / '00_QC' / 'config_locked.json')
js(dict(config_hash=config_hash(), pilot=PILOT, start='$START', end=now(), lock_time=lk['lock_time'],
        test_set_timing=rjs(RUN / '02_external' / 'test_set_timing.json'), input_sha256=lk['input_sha256'],
        code_sha256={str(f.relative_to(CODE)): sha(f) for f in sorted(CODE.rglob('*')) if f.is_file() and f.suffix in ('.py', '.R', '.sh')},
        exclusion_lists=dict(E7=str(EXCL / 'E7.csv'), EX=str(EXCL / 'EX.csv'))), RUN / 'complete.json')
EOF
echo "$(date '+%F %T') finished" | tee -a "$LOG"
