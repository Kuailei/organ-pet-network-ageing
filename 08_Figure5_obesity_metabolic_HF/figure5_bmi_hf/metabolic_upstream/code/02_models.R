# metabolic_upstream step 2 (PLAN.md v2, locked 2026-11-23): per-edge GAMs, bootstrap, QAP.
# Usage: Rscript 02_models.R <main|sens> <B> <workers>
suppressPackageStartupMessages({library(mgcv); library(parallel); library(data.table)})
args <- commandArgs(TRUE); mode <- args[1]; B <- as.integer(args[2]); workers <- as.integer(args[3])
AGE <- '/mnt/HDD_1/HDD2_users/hanfei/age'; E7 <- file.path(AGE, 'sensitivity_extreme_scans/runs/33be5720fd2d/03_R5/E7')
MU <- file.path(AGE, 'figure5_bmi_hf/metabolic_upstream'); RS <- file.path(MU, 'results')
source(file.path(AGE, 'R5_obesity_direction/code/R5_lib.R'))   # rep_seeds, strat_sample, add_bmi5
SEED <- 20261123
ax <- read.csv(file.path(E7, '02_age_axis/frozen_age_axis.csv')); A <- ax$A; sig <- ax$sigma; E <- nrow(ax)
ORG <- unique(c(ax$organ_1, ax$organ_2)); FAT <- c('subcutaneous_fat', 'torso_fat')
A78 <- read.csv(file.path(AGE, 'figure5_bmi_hf/results/A78_axis.csv')); i78 <- match(A78$edge_id, ax$edge_id)
iS1 <- which(!(ax$organ_1 %in% FAT | ax$organ_2 %in% FAT)); AS1 <- A[iS1] / sqrt(sum(A[iS1]^2))
s0 <- read.csv(file.path(E7, '01_inputs/subjects_PETCT.csv'), colClasses = c(PID = 'character', clinical_pid = 'character'))
x <- read.csv(file.path(RS, 'inputs_HC.csv')); ro <- read.csv(file.path(AGE, 'figure5_bmi_hf/private/metabolic_upstream_row_order.csv'), colClasses = c(PID = 'character'))
stopifnot(identical(ro$PID, s0$PID), identical(ro$id, x$id))
bmi_mean <- mean(read.csv(file.path(E7, '01_inputs/subjects_PETMRI.csv'))$BMI)
x <- add_bmi5(x, bmi_mean); x$scanner <- factor(x$scanner)
rdW <- function(f) { w <- read.csv(file.path(E7, '01_inputs', f), colClasses = c(PID = 'character'), check.names = FALSE)
  stopifnot(identical(w$PID, s0$PID), identical(colnames(w)[-1], ax$edge_id)); as.matrix(w[, -1]) }
W <- rdW('W_PETCT.csv')
Ff <- read.csv(file.path(AGE, 'R8_fat_mediation/runs/cfedae007c14/03_qc/mediator_PETCT_ct_fat_index_e1.csv'), colClasses = c(PID = 'character'))
stopifnot(identical(Ff$PID, s0$PID)); Fm <- as.matrix(Ff[, -1])
MET <- c('log_TG_HDL', 'eGFR', 'uric_acid', 'log_ALT'); EXPO <- c(MET, 'log_CRP')
zs <- function(v) (v - mean(v, na.rm = TRUE)) / sd(v, na.rm = TRUE)
main_rows <- which(complete.cases(x[, c(MET, 'BMI')]))
gfit <- function(d, f) gam(as.formula(f), data = d, method = 'REML')
cf <- function(d, f, term) coef(gfit(d, f))[[term]]
pv <- function(b) min(1, 2 * min(mean(b <= 0, na.rm = TRUE), mean(b >= 0, na.rm = TRUE)))
proj <- function(D, Ax = A, ix = seq_len(E)) { D <- D[ix]; c(c = sum(Ax * D), cos = sum(Ax * D) / sqrt(sum(D^2))) }
organC <- function(D) sapply(ORG, function(o) { e <- ax$organ_1 == o | ax$organ_2 == o; .5 * sum(A[e] * D[e]) })

# ---- one full fit of the main analysis on data d (rows already selected / resampled); Wm, Fmm aligned with d
fit_main <- function(d, Wm, Fmm) {
  for (v in MET) d[[paste0(v, '_z')]] <- zs(d[[v]])
  rhs0 <- "s(age, bs='cr', k=6) + male + BMI5 + factor(scanner)"
  metz <- paste(paste0(MET, '_z'), collapse = ' + ')
  dc <- d[!is.na(d$log_CRP), ]; dc$log_CRP_z <- zs(dc$log_CRP); Wc <- Wm[!is.na(d$log_CRP), , drop = FALSE]
  hs <- !is.na(d$risk_count); dh <- d[hs, ]; Wh <- Wm[hs, , drop = FALSE]
  dh$grp <- factor(paste(ifelse(dh$BMI >= 24, 'OW', 'NW'), ifelse(dh$risk_count >= 2, 'MU', 'MH'), sep = ':'),
                   levels = c('NW:MH', 'NW:MU', 'OW:MH', 'OW:MU'))
  out <- matrix(NA_real_, E, 17, dimnames = list(NULL, c(paste0('D_', EXPO), 'B0', 'Bmet', 'B0f', 'Bmetf', 'Bfat', 'Bboth',
                                                         'G_NW:MU', 'G_OW:MH', 'G_OW:MU', 'n_fat', 'n_crp', 'n_grp')))
  for (e in seq_len(E)) {
    d$y <- Wm[, e]
    out[e, 'B0'] <- cf(d, paste('y ~', rhs0), 'BMI5')
    for (v in MET) out[e, paste0('D_', v)] <- cf(d, paste('y ~', rhs0, '+', paste0(v, '_z')), paste0(v, '_z'))
    out[e, 'Bmet'] <- cf(d, paste('y ~', rhs0, '+', metz), 'BMI5')
    dc$y <- Wc[, e]; out[e, 'D_log_CRP'] <- cf(dc, paste('y ~', rhs0, '+ log_CRP_z'), 'log_CRP_z'); out[e, 'n_crp'] <- nrow(dc)
    dh$y <- Wh[, e]; g <- coef(gfit(dh, paste("y ~ s(age, bs='cr', k=6) + male + factor(scanner) + grp")))
    out[e, c('G_NW:MU', 'G_OW:MH', 'G_OW:MU')] <- g[c('grpNW:MU', 'grpOW:MH', 'grpOW:MU')]; out[e, 'n_grp'] <- nrow(dh)
    # fat set: per-edge complete cases of the CT fat index of the edge's organs (as Fig 5 M1)
    ok <- rep(TRUE, nrow(d)); tf <- character(0)
    for (k in 1:2) { o <- c(ax$organ_1[e], ax$organ_2[e])[k]; v <- c('Fi', 'Fj')[k]
      if (o %in% colnames(Fmm) && any(is.finite(Fmm[, o]))) { d[[v]] <- Fmm[, o]; ok <- ok & is.finite(d[[v]]); tf <- c(tf, sprintf("s(%s, bs='cr', k=4)", v)) } }
    ds <- d[ok, ]; out[e, 'n_fat'] <- nrow(ds); ft <- paste(tf, collapse = ' + ')
    out[e, 'B0f'] <- cf(ds, paste('y ~', rhs0), 'BMI5'); out[e, 'Bmetf'] <- cf(ds, paste('y ~', rhs0, '+', metz), 'BMI5')
    out[e, 'Bfat'] <- if (length(tf)) cf(ds, paste('y ~', rhs0, '+', ft), 'BMI5') else out[e, 'B0f']
    out[e, 'Bboth'] <- if (length(tf)) cf(ds, paste('y ~', rhs0, '+', metz, '+', ft), 'BMI5') else out[e, 'Bmetf']
  }
  out[, 1:14] <- out[, 1:14] / sig   # effects in discovery-sigma units; n_* columns unchanged
  out
}
summ_main <- function(M) {
  r <- c()
  for (v in EXPO) { D <- M[, paste0('D_', v)]
    r[paste0(v, c('_c', '_cos'))] <- proj(D); r[paste0(v, c('_c78', '_cos78'))] <- proj(D, A78$A, i78); r[paste0(v, c('_cS1', '_cosS1'))] <- proj(D, AS1, iS1) }
  for (b in c('B0', 'Bmet', 'B0f', 'Bmetf', 'Bfat', 'Bboth')) r[paste0(b, c('_c', '_cos'))] <- proj(M[, b])
  for (b in c('B0', 'Bmet')) { r[paste0(b, '_c78')] <- proj(M[, b], A78$A, i78)[1]; r[paste0(b, '_cS1')] <- proj(M[, b], AS1, iS1)[1] }
  r['expl_met'] <- 1 - r['Bmet_c'] / r['B0_c']; r['expl_met78'] <- 1 - r['Bmet_c78'] / r['B0_c78']; r['expl_metS1'] <- 1 - r['Bmet_cS1'] / r['B0_cS1']
  r['expl_fat_f'] <- 1 - r['Bfat_c'] / r['B0f_c']; r['expl_met_f'] <- 1 - r['Bmetf_c'] / r['B0f_c']; r['expl_both_f'] <- 1 - r['Bboth_c'] / r['B0f_c']
  for (g in c('G_NW:MU', 'G_OW:MH', 'G_OW:MU')) r[paste0(g, c('_c', '_cos'))] <- proj(M[, g])
  r[paste0('C_', ORG)] <- organC(M[, 'D_log_TG_HDL'])
  r
}
# ---- sensitivity fits: M0, M_TGHDL, M_met only
fit_sens <- function(d, Wm, extra, Ax, sg) {
  for (v in MET) d[[paste0(v, '_z')]] <- zs(d[[v]])
  rhs0 <- paste("s(age, bs='cr', k=6) + male + BMI5 + factor(scanner)", extra)
  out <- matrix(NA_real_, E, 3, dimnames = list(NULL, c('D_TGHDL', 'B0', 'Bmet')))
  for (e in seq_len(E)) { d$y <- Wm[, e]
    out[e, 'B0'] <- cf(d, paste('y ~', rhs0), 'BMI5')
    out[e, 'D_TGHDL'] <- cf(d, paste('y ~', rhs0, '+ log_TG_HDL_z'), 'log_TG_HDL_z')
    out[e, 'Bmet'] <- cf(d, paste('y ~', rhs0, '+', paste(paste0(MET, '_z'), collapse = ' + ')), 'BMI5') }
  out <- out / sg
  c(TGHDL_c = sum(Ax * out[, 1]), TGHDL_cos = sum(Ax * out[, 1]) / sqrt(sum(out[, 1]^2)),
    B0_c = sum(Ax * out[, 2]), Bmet_c = sum(Ax * out[, 3]), expl_met = 1 - sum(Ax * out[, 3]) / sum(Ax * out[, 2]))
}
strata_of <- function(d) { st <- as.character(interaction(d$sex, d$scanner, drop = TRUE)); if (min(table(st)) < 10) st <- as.character(d$sex); st }
seeds <- rep_seeds(SEED, max(B, 1))
boot <- function(d, Wm, Fmm, FUN, summ) {
  st <- strata_of(d)
  one <- function(r) { assign('.Random.seed', seeds[[r]], envir = .GlobalEnv); idx <- strat_sample(st)
    if (length(unique(d$scanner[idx])) < 2) return(NULL)
    tryCatch(summ(FUN(d[idx, , drop = FALSE], Wm[idx, , drop = FALSE], if (is.null(Fmm)) NULL else Fmm[idx, , drop = FALSE])), error = function(e) NULL) }
  bl <- mclapply(seq_len(B), one, mc.cores = workers, mc.preschedule = FALSE)
  ok <- !sapply(bl, function(z) is.null(z) || inherits(z, 'try-error')); do.call(rbind, bl[ok])
}
t0 <- Sys.time()
if (mode == 'main') {
  d <- x[main_rows, ]; Wm <- W[main_rows, ]; Fmm <- Fm[main_rows, ]
  M <- fit_main(d, Wm, Fmm); pt <- summ_main(M)
  cat('point done', format(Sys.time() - t0), '; n =', nrow(d), '; c_BMI(M0) =', round(pt['B0_c'], 3), '\n')
  if (abs(pt['B0_c'] - 0.954) >= 0.05) { fwrite(data.table(t(pt)), file.path(RS, 'STOPPED_consistency_point.csv')); stop('consistency check failed: c_BMI(M0) = ', pt['B0_c']) }
  fwrite(data.table(edge_id = ax$edge_id, A = A, M), file.path(RS, 'edges_main.csv'))
  saveRDS(list(point = pt, M = M), file.path(RS, 'main_point.rds'))
  # QAP on each exposure's D (|cos|), 15 organ labels, 4,999 permutations
  set.seed(SEED); oi <- match(ax$organ_1, ORG); oj <- match(ax$organ_2, ORG)
  perms <- replicate(4999, sample.int(length(ORG)))
  qap <- rbindlist(lapply(EXPO, function(v) { D <- M[, paste0('D_', v)]; Mx <- matrix(NA, 15, 15); Mx[cbind(oi, oj)] <- D; Mx[cbind(oj, oi)] <- D
    nul <- apply(perms, 2, function(p) { Dp <- Mx[cbind(p[oi], p[oj])]; abs(sum(A * Dp) / sqrt(sum(Dp^2))) })
    data.table(exposure = v, cos = pt[paste0(v, '_cos')], P_QAP = (1 + sum(nul >= abs(pt[paste0(v, '_cos')]))) / 5000, null_q95 = quantile(nul, .95)) }))
  fwrite(qap, file.path(RS, 'qap.csv')); print(qap)
  bt <- boot(d, Wm, Fmm, fit_main, summ_main)
  fwrite(as.data.table(bt), file.path(RS, 'boot_main.csv'))
  cat('bootstrap done', nrow(bt), 'valid;', format(Sys.time() - t0), '\n')
}
if (mode == 'sens') {
  Wsul <- rdW('W_SUL_PETCT.csv'); sul <- read.csv(file.path(E7, '06_sensitivity/S2_SUL_axis.csv')); stopifnot(identical(sul$edge_id, ax$edge_id))
  base <- complete.cases(x[, c(MET, 'BMI')])
  S <- list(
    S1_same_day = list(rows = base & x$date_gap_days == 0, extra = '', W = W, A = A, sg = sig),
    S2_uptake_dose = list(rows = base & complete.cases(x[, c('uptake_min', 'dose_MBq')]), extra = '+ uptake_min + dose_MBq', W = W, A = A, sg = sig),
    S5_SUL = list(rows = base, extra = '', W = Wsul, A = sul$A, sg = sul$sigma),
    S6_bloodpool = list(rows = base & is.finite(x$log_aorta), extra = '+ log_aorta', W = W, A = A, sg = sig),
    S7a_glucose_cov = list(rows = base & is.finite(x$log_glucose), extra = '+ log_glucose', W = W, A = A, sg = sig),
    S7b_glucose_lt7 = list(rows = base & !is.na(x$fasting_glucose) & x$fasting_glucose < 7, extra = '', W = W, A = A, sg = sig))
  if (tolower(as.character(x$bloodpool_ok[1])) != 'true') S$S6_bloodpool <- NULL   # pandas writes True/False as text
  res <- list()
  for (k in names(S)) { v <- S[[k]]; rows <- which(v$rows); d <- x[rows, ]; Wm <- v$W[rows, ]
    FUN <- function(dd, ww, ff) fit_sens(dd, ww, v$extra, v$A, v$sg)
    pt <- FUN(d, Wm, NULL); bt <- boot(d, Wm, NULL, FUN, identity)
    q <- apply(bt, 2, quantile, c(.025, .975), na.rm = TRUE)
    res[[k]] <- data.table(analysis = k, n = nrow(d), stat = names(pt), est = pt, lo = q[1, ], hi = q[2, ], B_valid = nrow(bt))
    fwrite(rbindlist(res), file.path(RS, 'sensitivity.csv')); cat(k, 'done', format(Sys.time() - t0), '\n') }
  print(rbindlist(res), digits = 3)
}
cat('finished', format(Sys.time() - t0), '\n')
