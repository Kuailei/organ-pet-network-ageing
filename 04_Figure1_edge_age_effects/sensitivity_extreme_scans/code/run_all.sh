#!/usr/bin/env bash
# Master script: reproduce -> screening -> Figure 1 -> R5 -> Figure 2 -> R4 -> figures -> report.
# A failed stage stops only the stages that depend on it. Total CPU <= 12 (pools <= 12, BLAS/OpenMP = 1 thread).
# Waits while another project's run_all (R1 / R3b / R5) is active. Resumable: .done markers + fingerprinted caches.
set -uo pipefail
CODE=/mnt/HDD_1/HDD2_users/hanfei/age/sensitivity_extreme_scans/code
PY=/home/hanfei/miniconda3/envs/pet_seg/bin/python
RS=/home/hanfei/miniconda3/envs/R452/bin/Rscript
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONWARNINGS=ignore MPLBACKEND=Agg SE_PILOT=${SE_PILOT:-0} SE_WORKERS=12 R5_WORKERS=12
export FONTCONFIG_FILE=/mnt/HDD_1/HDD2_users/hanfei/age/R3_global_scale_check/code/fonts_R3.conf
cd "$CODE"
RUN=$($PY -c "import sys;sys.path.insert(0,'.');import se_common as c;print(c.RUN)" 2>/dev/null)
LOGS=$RUN/logs; mkdir -p "$LOGS"
echo "run_all pid=$$ run=$RUN pilot=$SE_PILOT"
others () { for p in $(pgrep -f "run_all|run_R5.sh"); do [ "$p" = "$$" ] && continue
  case "$(readlink /proc/$p/cwd 2>/dev/null)" in *R1_test_retest*|*R3b_common_factor*|*R5_obesity_direction*) return 0;; esac; done; return 1; }
while others; do echo "[$(date '+%F %T')] another analysis is running - waiting (CPU limit 12)"; sleep 120; done
START=$(date -Iseconds); echo "start $START"
declare -A FAILED
stage () { local name=$1 deps=$2; shift 2
  for d in $deps; do if [ -n "${FAILED[$d]:-}" ] || [ ! -f "$LOGS/$d.done" ]; then echo "--- $name skipped (dependency $d not done)"; FAILED[$name]=1; echo "dependency $d" > "$LOGS/$name.skipped"; return 0; fi; done
  if [ -f "$LOGS/$name.done" ] && [ "${FORCE:-0}" != 1 ]; then echo "=== $name already done - skipped"; return 0; fi
  echo "=== [$(date '+%F %T')] stage $name"; rm -f "$LOGS/$name.failed" "$LOGS/$name.skipped"
  if "$@"; then date -Iseconds > "$LOGS/$name.done"; echo "=== [$(date '+%F %T')] $name done"
  else local rc=$?; echo "rc=$rc" > "$LOGS/$name.failed"; FAILED[$name]=1; echo "!!! $name FAILED (rc=$rc); dependent stages will be skipped"; fi; }
stage 00_reproduce   ""                         $PY s00_reproduce.py
stage 01_screening   "00_reproduce"             $PY s01_screening.py
stage 02_fig1        "01_screening"             $PY s02_fig1.py
stage 03_R5          "02_fig1"                  $PY s03_r5.py
stage 04_fig2        "01_screening"             $PY s04_fig2.py
stage 05_R4          "01_screening"             $PY s05_r4.py
stage 06_figures     "02_fig1 03_R5 04_fig2"    $RS s06_figures.R "$RUN"
stage 07_report      "02_fig1 03_R5 04_fig2 05_R4" $PY s07_report.py
if [ -f "$LOGS/07_report.done" ]; then
$PY - "$RUN" "$START" <<'PYEOF'
import sys, json, hashlib, glob, os, datetime
sys.path.insert(0, '.')
import se_common as c
run, start = sys.argv[1], sys.argv[2]
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
code = {os.path.relpath(p, c.CODE): sha(p) for p in sorted(glob.glob(str(c.CODE / '**' / '*'), recursive=True)) if os.path.isfile(p)}
inputs = {k: sha(v) for k, v in {'R2_edge_age_effects_gam.csv': c.R2 / 'edge_age_effects_gam.csv', 'all_connectomes.npz': c.SRC / 'all_connectomes.npz',
          'S04_organ_deviation.npz': c.S04 / 'organ_deviation.npz', 'S05_coaging_edges.csv': c.S05 / 'coaging_edges.csv',
          'R5_Supp_S3_age_axis.csv': c.R5_RUN / '08_source_data' / 'Supp_S3_age_axis.csv', 'R3B_tech_PETMRI': c.R3B / '02_tech_covariates' / 'tech_covariates_PETMRI.csv',
          'R3B_tech_PETCT': c.R3B / '02_tech_covariates' / 'tech_covariates_PETCT.csv', 'GTEx_h1_results.csv': c.GTEX / 'results' / 'within_donor_aging_FDG17_muD' / 'h1_results.csv'}.items()}
ex = json.load(open(f'{run}/01_screening/screening_summary.json'))['EX']
outs = {os.path.relpath(p, run): sha(p) for p in sorted(glob.glob(f'{run}/0[0-9]_*/**/*', recursive=True))
        if os.path.isfile(p) and not p.endswith(('.png', '.rds', '.npy', '.gz')) and os.path.getsize(p) < 200e6}
json.dump(dict(status='complete', config_hash=c.config_hash(), pilot=c.PILOT, exclusion_lists=dict(E7=c.E7, EX=ex), config=c.CONFIG,
               started=start, finished=datetime.datetime.now().isoformat(), code_sha256=code, input_sha256=inputs,
               n_output_files=len(outs), output_sha256=outs), open(f'{run}/complete.json', 'w'), indent=1, ensure_ascii=False, default=str)
print('complete.json written')
PYEOF
fi
echo "finished $(date -Iseconds); failed/skipped: ${!FAILED[*]}"
