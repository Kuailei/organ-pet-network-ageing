# Extract per-replicate 41->68 contrasts (raw) and BMI5 coefficients from frozen R5 bootstrap batches.
# Usage: Rscript r7_extract_boot.R <R5_run_dir> <out.csv.gz>
args <- commandArgs(TRUE); run <- args[1]
bdir <- file.path(run, '05_bootstrap', 'main'); meta <- jsonlite::fromJSON(file.path(bdir, 'branch_meta.json'))
fs <- sort(list.files(bdir, '^batch_\\d+\\.rds$', full.names = TRUE)); rows <- list()
for (f in fs) { x <- readRDS(f); if (!identical(x$engine_hash, meta$engine_hash)) next
  for (z in x$reps) for (co in c('PETMRI', 'PETCT')) {
    if (!z$valid) { rows[[length(rows) + 1]] <- data.frame(rep = z$rep, valid = FALSE, cohort = co, what = 'contrast', t(rep(NA_real_, 105))); next }
    rows[[length(rows) + 1]] <- data.frame(rep = z$rep, valid = TRUE, cohort = co, what = 'contrast', t(z[[co]]$contrast[, 'c4168']))
    rows[[length(rows) + 1]] <- data.frame(rep = z$rep, valid = TRUE, cohort = co, what = 'bmi5', t(z[[co]]$bmi))
  } }
out <- do.call(rbind, rows); names(out)[5:109] <- paste0('e', 0:104)
con <- gzfile(args[2], 'w'); write.csv(out, con, row.names = FALSE); close(con)
