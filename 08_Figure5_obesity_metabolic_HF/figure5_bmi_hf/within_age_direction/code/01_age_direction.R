# Within-cohort age direction on the frozen ageing axis A78 (PLAN.md v1, locked 2026-11-23; sha256 in PLAN.lock).
# Per edge, per cohort: W ~ s(age, cr, k = 6) + male (+ factor(scanner) in healthy PET/CT), REML.
# a_e = [f(68) - f(41)] / sigma_e (frozen E7 sigma); c = A.a; cos = c / ||a||. Bootstrap B = 2000 within cohort, stratified.
suppressPackageStartupMessages({library(mgcv); library(data.table); library(parallel)})
args <- commandArgs(TRUE); B <- if (length(args)) as.integer(args[1]) else 2000L; NC <- 20L
HB <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'; OUT <- file.path(HB, 'within_age_direction'); RS <- file.path(OUT, 'results')
E7 <- '/mnt/HDD_1/HDD2_users/hanfei/age/sensitivity_extreme_scans/runs/33be5720fd2d/03_R5/E7'
SEED <- 20261122
ax <- fread(file.path(HB, 'results/A78_axis.csv')); EDGE <- ax$edge_id; A <- ax$A
SIG <- fread(file.path(E7, '02_age_axis/frozen_age_axis.csv'))[match(EDGE, edge_id), sigma]
N13 <- c('spleen', 'kidney', 'liver', 'stomach', 'pancreas', 'adrenal_glands', 'lung', 'thyroid_gland', 'intestine',
         'subcutaneous_fat', 'torso_fat', 'skeletal_muscle', 'vertebrae')
bp <- fread(file.path(HB, 'hf_ageing_branches/results/bloodpool.csv'))[, .(id, BMI)]
sc <- fread(file.path(E7, '01_inputs/subjects_PETCT.csv'), colClasses = list(character = 'PID'))
load_cohort <- function(ver) {
  sfx <- if (ver == 'scaled') 'scaled' else ''
  H <- fread(file.path(HB, 'amendment2_reseg/results/intermediate', paste0('partB_healthy_W', sfx, '.csv')))
  stopifnot(nrow(H) == nrow(sc), all(H$id == sprintf('CT%03d', seq_len(nrow(sc)))), all(H$age == sc$age), all(H$male == sc$male))
  H[, `:=`(scanner = factor(sc$scanner), BMI = sc$BMI, strat = paste(male, sc$scanner))]
  hf <- merge(fread(file.path(HB, 'nicms/results', paste0('hf_W', sfx, '.csv'))), bp, by = 'id', all.x = TRUE)[, strat := as.character(male)]
  ni <- merge(fread(file.path(HB, 'nicms/results', paste0('nicms_W', sfx, '.csv'))), bp, by = 'id', all.x = TRUE)[, strat := as.character(male)]
  stopifnot(nrow(hf) == 122, nrow(ni) == 62)
  list(HFrEF = hf, NICMS = ni, healthy = H)
}
VERS <- list(primary = list(w = 'raw', k = 6, bmi = FALSE, range = NULL),
             bmi = list(w = 'raw', k = 6, bmi = TRUE, range = NULL),
             age35_73 = list(w = 'raw', k = 6, bmi = FALSE, range = c(35, 73)),
             k4 = list(w = 'raw', k = 4, bmi = FALSE, range = NULL),
             scaled = list(w = 'scaled', k = 6, bmi = FALSE, range = NULL))
age_effect <- function(d, coh, v) {
  rhs <- paste0('s(age, bs = "cr", k = ', v$k, ') + male', if (coh == 'healthy') ' + scanner' else '', if (v$bmi) ' + BMI' else '')
  nd <- data.frame(age = c(41, 68), male = 0, BMI = 24)
  if (coh == 'healthy') nd$scanner <- factor(levels(d$scanner)[1], levels = levels(d$scanner))
  out <- numeric(length(EDGE)); edf <- numeric(length(EDGE))
  for (i in seq_along(EDGE)) {
    df <- data.frame(d[, c('age', 'male', if (coh == 'healthy') 'scanner', if (v$bmi) 'BMI'), with = FALSE], y = d[[EDGE[i]]])
    f <- gam(as.formula(paste('y ~', rhs)), data = df, method = 'REML')
    p <- predict(f, nd); out[i] <- (p[2] - p[1]) / SIG[i]; edf[i] <- sum(f$edf[grep('s\\(age', names(f$edf))])
  }
  list(a = out, edf = edf)
}
summ <- function(a) c(c = sum(A * a), cos = sum(A * a) / sqrt(sum(a^2)), norm = sqrt(sum(a^2)))
organC <- function(a) { ii <- match(sub('__.*', '', EDGE), N13); jj <- match(sub('.*__', '', EDGE), N13)
  C <- numeric(13); for (e in seq_along(EDGE)) { C[ii[e]] <- C[ii[e]] + .5 * A[e] * a[e]; C[jj[e]] <- C[jj[e]] + .5 * A[e] * a[e] }; setNames(C, N13) }
strat_idx <- function(strat) unlist(lapply(split(seq_along(strat), strat), function(ix) ix[sample.int(length(ix), length(ix), replace = TRUE)]), use.names = FALSE)
COH <- c('HFrEF', 'NICMS', 'healthy')
dir_rows <- list(); con_rows <- list(); sens_rows <- list()
for (vn in names(VERS)) {
  v <- VERS[[vn]]; dat <- load_cohort(v$w)
  if (v$bmi) dat <- lapply(dat, function(d) d[!is.na(BMI)])
  if (!is.null(v$range)) dat <- lapply(dat, function(d) d[age >= v$range[1] & age <= v$range[2]])
  t0 <- Sys.time(); pt <- lapply(COH, function(k) age_effect(dat[[k]], k, v)); names(pt) <- COH
  cat(vn, 'point done', format(Sys.time() - t0), '; n =', sapply(dat, nrow), '\n')
  set.seed(SEED); idx <- lapply(seq_len(B), function(b) lapply(COH, function(k) strat_idx(dat[[k]]$strat)))
  bs <- mclapply(seq_len(B), function(b) sapply(seq_along(COH), function(j) summ(age_effect(dat[[COH[j]]][idx[[b]][[j]]], COH[j], v)$a)),
                 mc.cores = NC)
  ok <- !sapply(bs, inherits, 'try-error'); arr <- simplify2array(bs[ok])   # 3 stats x 3 cohorts x B
  dimnames(arr)[1:2] <- list(c('c', 'cos', 'norm'), COH)
  saveRDS(list(point = pt, boot = arr), file.path(RS, paste0('boot_', vn, '.rds')))
  cat(vn, 'bootstrap done', sum(ok), 'replicates', format(Sys.time() - t0), '\n')
  q <- function(x) quantile(x, c(.025, .975), na.rm = TRUE)
  for (k in COH) {
    s <- summ(pt[[k]]$a)
    r <- data.table(version = vn, cohort = k, n = nrow(dat[[k]]), c = s['c'], c_lo = q(arr['c', k, ])[1], c_hi = q(arr['c', k, ])[2],
                    cos = s['cos'], cos_lo = q(arr['cos', k, ])[1], cos_hi = q(arr['cos', k, ])[2], norm_a = s['norm'],
                    median_edf = median(pt[[k]]$edf), B_ok = dim(arr)[3])
    if (vn == 'primary') dir_rows[[k]] <- r else sens_rows[[length(sens_rows) + 1]] <- r
  }
  for (pr in list(c('HFrEF', 'NICMS'), c('HFrEF', 'healthy'), c('NICMS', 'healthy'))) {
    sa <- summ(pt[[pr[1]]]$a); sb <- summ(pt[[pr[2]]]$a)
    dc <- arr['c', pr[1], ] - arr['c', pr[2], ]; dcos <- arr['cos', pr[1], ] - arr['cos', pr[2], ]
    con_rows[[length(con_rows) + 1]] <- data.table(version = vn, contrast = paste(pr, collapse = ' - '),
      role = if (pr[2] == 'NICMS') 'primary (same scanner)' else 'descriptive (cross-scanner)',
      dc = sa['c'] - sb['c'], dc_lo = q(dc)[1], dc_hi = q(dc)[2], ratio_c = sa['c'] / sb['c'],
      dcos = sa['cos'] - sb['cos'], dcos_lo = q(dcos)[1], dcos_hi = q(dcos)[2])
  }
  if (vn == 'primary') {
    fwrite(data.table(edge = EDGE, A = A, HFrEF = pt$HFrEF$a, NICMS = pt$NICMS$a, healthy = pt$healthy$a), file.path(RS, 'edges.csv'))
    fwrite(data.table(organ = N13, HFrEF = organC(pt$HFrEF$a), NICMS = organC(pt$NICMS$a), healthy = organC(pt$healthy$a)), file.path(RS, 'organ_contrib.csv'))
    fwrite(data.table(edge = EDGE, HFrEF = pt$HFrEF$edf, NICMS = pt$NICMS$edf, healthy = pt$healthy$edf), file.path(RS, 'edf.csv'))
  }
}
dir <- rbindlist(dir_rows); con <- rbindlist(con_rows); sens <- rbindlist(sens_rows)
fwrite(dir, file.path(RS, 'direction.csv')); fwrite(con, file.path(RS, 'contrast.csv')); fwrite(sens, file.path(RS, 'sensitivity.csv'))
print(dir, digits = 3); print(con, digits = 3); print(sens, digits = 3); cat('done\n')
