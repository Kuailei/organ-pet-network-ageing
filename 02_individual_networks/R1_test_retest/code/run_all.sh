#!/usr/bin/env bash
# R1 master script: audit -> images -> determinism/linearity -> statistics -> R figures -> reports.
# Total CPU <= 12: 12 single-threaded image workers; all BLAS/OpenMP pools pinned to 1 thread.
# Resumable: image stage skips (subject, session) whose complete.json fingerprint matches the inputs.
set -uo pipefail
CODE=/mnt/HDD_1/HDD2_users/hanfei/age/R1_test_retest/code
PY=/home/hanfei/miniconda3/envs/pet_seg/bin/python
RS=/home/hanfei/miniconda3/envs/R452/bin/Rscript
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MPLBACKEND=Agg FONTCONFIG_FILE=$CODE/fonts_R1.conf
cd "$CODE"
HASH=$($PY -c "import sys;sys.path.insert(0,'.');import r1_common as c;print(c.config_hash())" 2>/dev/null)
RUN=/mnt/HDD_1/HDD2_users/hanfei/age/R1_test_retest/runs/$HASH
LOGS=$RUN/logs; mkdir -p "$LOGS"
START=$(date -Iseconds)
echo "R1 run_all start $START  config_hash=$HASH  pid=$$"
stage () {  # name, command...
  local name=$1; shift
  echo "=== [$(date '+%F %T')] stage $name: $*"
  rm -f "$LOGS/$name.done" "$LOGS/$name.failed"
  if "$@"; then
    date -Iseconds > "$LOGS/$name.done"; echo "=== [$(date '+%F %T')] stage $name done"
  else
    local rc=$?
    echo "rc=$rc $(date -Iseconds)" > "$LOGS/$name.failed"
    echo "!!! stage $name FAILED (rc=$rc); dependent stages not run"
    exit $rc
  fi
}
stage 00_audit        $PY 00_audit.py
stage 01_images       $PY 01_images.py --workers 12
stage 01b_determinism $PY 01_images.py --check --workers 6
stage 02_stats        $PY 02_stats.py
stage 03_figures      $RS 03_figures.R "$RUN"
stage 04_report       $PY 04_report.py
$PY - "$RUN" "$START" <<'EOF'
import sys, json, hashlib, glob, os, datetime
run, start = sys.argv[1], sys.argv[2]
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
code = {os.path.basename(p): sha(p) for p in sorted(glob.glob('/mnt/HDD_1/HDD2_users/hanfei/age/R1_test_retest/code/*')) if os.path.isfile(p)}
locked = json.load(open(f'{run}/01_inputs/locked_config.json'))
outs = {os.path.relpath(p, run): sha(p) for d in ['04_reliability', '05_derived_scores', '06_noise_structure', '07_figures', '08_source_data', '09_report']
        for p in sorted(glob.glob(f'{run}/{d}/*')) if os.path.isfile(p)}
json.dump(dict(status='complete', config_hash=locked['config_hash'], started=start, finished=datetime.datetime.now().isoformat(),
               code_sha256=code, input_sha256=locked['input_sha256'], output_sha256=outs), open(f'{run}/complete.json', 'w'), indent=1)
print('complete.json written')
EOF
echo "R1 run_all finished $(date -Iseconds)"
