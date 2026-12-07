#!/usr/bin/env bash
# R3b master script: reproduce -> DICOM covariates -> extreme scans -> common component -> adjusted co-ageing -> figures -> report.
# Total CPU <= 12 (pools <= 12 workers, BLAS/OpenMP = 1 thread). Waits while an R1 run_all is active. Resumable (fingerprinted caches).
set -uo pipefail
CODE=/mnt/HDD_1/HDD2_users/hanfei/age/R3_global_scale_check/R3b_common_factor/code
PY=/home/hanfei/miniconda3/envs/pet_seg/bin/python
RS=/home/hanfei/miniconda3/envs/R452/bin/Rscript
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MPLBACKEND=Agg R3B_PILOT=${R3B_PILOT:-0} R3B_WORKERS=12
export FONTCONFIG_FILE=/mnt/HDD_1/HDD2_users/hanfei/age/R3_global_scale_check/code/fonts_R3.conf
cd "$CODE"
RUN=$($PY -c "import sys;sys.path.insert(0,'.');import b_common as c;print(c.RUN)" 2>/dev/null)
LOGS=$RUN/logs; mkdir -p "$LOGS"
echo "R3b run_all pid=$$ run=$RUN pilot=$R3B_PILOT"
r1_active () { for p in $(pgrep -f run_all); do [ "$p" = "$$" ] && continue; case "$(readlink /proc/$p/cwd 2>/dev/null)" in *R1_test_retest*) return 0;; esac; done; return 1; }
while r1_active; do
  echo "[$(date '+%F %T')] R1 analysis running - waiting (CPU limit 12)"; sleep 120; done
START=$(date -Iseconds); echo "R3b start $START"
stage () { local name=$1; shift
  if [ -f "$LOGS/$name.done" ] && [ "${FORCE:-0}" != 1 ]; then echo "=== $name already done ($(cat "$LOGS/$name.done")) - skipped"; return 0; fi
  echo "=== [$(date '+%F %T')] stage $name"; rm -f "$LOGS/$name.failed"
  if "$@"; then date -Iseconds > "$LOGS/$name.done"; echo "=== [$(date '+%F %T')] $name done"
  else local rc=$?; echo "rc=$rc" > "$LOGS/$name.failed"; echo "!!! $name FAILED (rc=$rc); dependent stages not run"; exit $rc; fi; }
stage 01_reproduce        $PY s01_reproduce.py
stage 02_tech_covariates  $PY s02_tech_covariates.py
stage 03_extreme_scans    $PY s03_extreme_scans.py
stage 04_common_component $PY s04_common_component.py
stage 05_adjusted_coaging $PY s05_adjusted.py
stage 06_figures          $RS s06_figures.R "$RUN"
stage 07_report           $PY s07_report.py
$PY - "$RUN" "$START" <<'PYEOF'
import sys, json, hashlib, glob, os, datetime
sys.path.insert(0, '.')
import b_common as c
run, start = sys.argv[1], sys.argv[2]
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
code = {os.path.basename(p): sha(p) for p in sorted(glob.glob(str(c.CODE / '*'))) if os.path.isfile(p)}
inputs = {k: sha(v) for k, v in {'R3G_complete.json': c.R3G / 'complete.json', 'stage05_residual_correlation.csv': c.S05 / 'residual_correlation.csv',
          'coaging.py': c.DISC / 'coaging.py', 'organ_aging_common.py': c.DISC / 'organ_aging_common.py', 'ct_clinical': c.CT_CLINICAL,
          'mri_selected_subjects': c.MRI_SELECTED, 'ct_analysis_subjects': c.CT / '00_QC' / 'analysis_subjects.csv'}.items()}
outs = {os.path.relpath(p, run): sha(p) for p in sorted(glob.glob(f'{run}/0[0-9]_*/**/*', recursive=True)) if os.path.isfile(p) and not p.endswith('.png')}
json.dump(dict(status='complete', config_hash=c.config_hash(), pilot=c.PILOT, config=c.CONFIG, started=start, finished=datetime.datetime.now().isoformat(),
               code_sha256=code, input_sha256=inputs, n_output_files=len(outs), output_sha256=outs), open(f'{run}/complete.json', 'w'), indent=1, default=str)
print('complete.json written')
PYEOF
echo "R3b finished $(date -Iseconds)"
