#!/usr/bin/env bash
# R3 global-scale check master script: inputs -> V0 reproduction + scores -> GAMs -> co-ageing inference -> figures -> report.
# Total CPU <= 12 (worker pools <= 12, BLAS/OpenMP threads = 1). Waits for the R1 test-retest run (if active) so that the two
# analyses never run concurrently. Resumable: score/GAM/inference outputs are cached with content fingerprints.
set -uo pipefail
CODE=/mnt/HDD_1/HDD2_users/hanfei/age/R3_global_scale_check/code
PY=/home/hanfei/miniconda3/envs/pet_seg/bin/python
RS=/home/hanfei/miniconda3/envs/R452/bin/Rscript
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MPLBACKEND=Agg FONTCONFIG_FILE=$CODE/fonts_R3.conf R3_PILOT=0 R3_WORKERS=12
cd "$CODE"
RUN=$($PY -c "import sys;sys.path.insert(0,'.');import r3_common as c;print(c.RUN)" 2>/dev/null)
LOGS=$RUN/logs; mkdir -p "$LOGS"
echo "R3 run_all pid=$$ run=$RUN"
R1_PID=${R1_PID:-635927}
while kill -0 "$R1_PID" 2>/dev/null && [ "$(ps -o args= -p "$R1_PID")" = "bash ./run_all.sh" ]; do
  echo "[$(date '+%F %T')] waiting for R1 run_all (pid $R1_PID) to finish (CPU limit 12)"; sleep 120; done
START=$(date -Iseconds); echo "R3 start $START"
stage () { local name=$1; shift; echo "=== [$(date '+%F %T')] stage $name"; rm -f "$LOGS/$name.done" "$LOGS/$name.failed"
  if "$@"; then date -Iseconds > "$LOGS/$name.done"; echo "=== [$(date '+%F %T')] $name done"
  else local rc=$?; echo "rc=$rc" > "$LOGS/$name.failed"; echo "!!! $name FAILED (rc=$rc); dependent stages not run"; exit $rc; fi; }
stage 00_inputs   $PY 00_inputs.py
stage 01_scores   $PY 01_scores.py
stage 02_gam      $PY 02_gam.py
stage 03_coaging  $PY 03_coaging.py
stage 04_figures  $RS 04_figures.R "$RUN"
stage 05_report   $PY 05_report.py
$PY - "$RUN" "$START" <<'PYEOF'
import sys, json, hashlib, glob, os, datetime
run, start = sys.argv[1], sys.argv[2]
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
code = {os.path.basename(p): sha(p) for p in sorted(glob.glob('/mnt/HDD_1/HDD2_users/hanfei/age/R3_global_scale_check/code/*')) if os.path.isfile(p)}
lock = json.load(open(f'{run}/00_QC/locked_config.json'))
outs = {os.path.relpath(p, run): sha(p) for p in sorted(glob.glob(f'{run}/0[1-9]_*/**/*', recursive=True)) if os.path.isfile(p) and not p.endswith('.rds')}
json.dump(dict(status='complete', config_hash=lock['config_hash'], started=start, finished=datetime.datetime.now().isoformat(),
               code_sha256=code, input_sha256=lock['input_sha256'], n_output_files=len(outs), output_sha256=outs), open(f'{run}/complete.json', 'w'), indent=1)
print('complete.json written')
PYEOF
echo "R3 finished $(date -Iseconds)"
