# Extract per-replicate raw BMI5 coefficients from R5 E7 fixed-axis bootstrap (read only) -> wide CSV
suppressPackageStartupMessages(library(data.table))
B <- '/mnt/HDD_1/HDD2_users/hanfei/age/sensitivity_extreme_scans/runs/33be5720fd2d/03_R5/E7/05_bootstrap/main'
out <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf/results/intermediate/R5_E7_boot_bmi_raw.csv.gz'
rows <- list()
for (f in sort(list.files(B, 'batch_.*\\.rds$', full.names = TRUE))) {
  x <- readRDS(f)
  for (r in x$reps) {
    if (!isTRUE(r$valid)) next
    for (co in c('PETMRI', 'PETCT')) rows[[length(rows) + 1]] <- data.table(rep = r$rep, cohort = co, t(r[[co]]$bmi))
  }
}
d <- rbindlist(rows); setorder(d, cohort, rep)
fwrite(d, out); cat('rows', nrow(d), 'reps', length(unique(d$rep)), '\n')
