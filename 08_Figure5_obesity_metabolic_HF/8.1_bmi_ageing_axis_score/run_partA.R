# Figure 5 Part A: §2.1 individual ageing-axis scores s_i and §2.2 fat-index-adjusted BMI projection.
# Usage: Rscript run_partA.R <si|fat> <PETMRI|PETCT> <B> [workers]
# Inputs read only: SENS/03_R5/E7 (W, subjects, frozen axis), R8 (Dixon FF / CT fat index, erosion 1), R7 (PET fat-like P90).
suppressPackageStartupMessages({library(mgcv); library(parallel); library(data.table)})
args <- commandArgs(TRUE)
mode <- args[1]; cohort <- args[2]; B <- as.integer(args[3]); workers <- if (length(args) > 3) as.integer(args[4]) else 8L
stopifnot(workers <= 8)
AGE <- '/mnt/HDD_1/HDD2_users/hanfei/age'
R5 <- file.path(AGE, 'sensitivity_extreme_scans/runs/33be5720fd2d/03_R5/E7')
R8 <- file.path(AGE, 'R8_fat_mediation/runs/cfedae007c14/03_qc')
OUT <- file.path(AGE, 'figure5_bmi_hf/results')
source(file.path(AGE, 'R5_obesity_direction/code/R5_lib.R'))   # frozen helpers: rep_seeds, strat_sample, add_bmi5 (no side effects)
SEED <- 20261122
FAT <- c('subcutaneous_fat', 'torso_fat')

ax <- read.csv(file.path(R5, '02_age_axis/frozen_age_axis.csv'))
A <- ax$A; sig <- ax$sigma; E <- nrow(ax)
sm <- read.csv(file.path(R5, '01_inputs/subjects_PETMRI.csv'), colClasses = c(PID = 'character'))
bmi_mean <- mean(sm$BMI)   # fixed discovery BMI mean (R5 rule)
rdw <- function(co) { w <- read.csv(file.path(R5, '01_inputs', paste0('W_', co, '.csv')), colClasses = c(PID = 'character'), check.names = FALSE); w }
s <- read.csv(file.path(R5, '01_inputs', paste0('subjects_', cohort, '.csv')), colClasses = c(PID = 'character', clinical_pid = 'character'))
Wd <- rdw(cohort); stopifnot(identical(Wd$PID, s$PID)); W <- as.matrix(Wd[, -1]); stopifnot(identical(colnames(W), ax$edge_id))
s <- add_bmi5(s, bmi_mean)
rhs_noBMI <- if (cohort == 'PETMRI') "s(age, bs='cr', k=6) + male" else "s(age, bs='cr', k=6) + male + factor(scanner)"
rhs_M0 <- paste(rhs_noBMI, '+ BMI5')
strata <- if (cohort == 'PETMRI') as.character(s$sex) else as.character(interaction(s$sex, s$scanner, drop = TRUE))
if (min(table(strata)) < 10) strata <- as.character(s$sex)
gfit <- function(d, f) gam(as.formula(f), data = d, method = 'REML', family = gaussian())
seeds <- rep_seeds(SEED, max(B, 1))
cat(format(Sys.time()), mode, cohort, 'n =', nrow(s), 'B =', B, 'workers =', workers, '\n')

# ---------------------------------------------------------------- §2.1
si_scores <- function(d, Wm) {
  Z <- matrix(NA_real_, nrow(d), E)
  for (e in seq_len(E)) { d$y <- Wm[, e]; f <- gfit(d, paste('y ~', rhs_noBMI)); Z[, e] <- residuals(f) / sig[e] }
  as.vector(Z %*% A)
}
si_slope <- function(d, si) { d$si <- si; b <- coef(lm(si ~ BMI5 + male, data = d)); b[['BMI5']] }

if (mode == 'si') {
  t0 <- Sys.time()
  si <- si_scores(s, W); slope <- si_slope(s, si)
  d <- s; d$si <- si
  fl <- summary(lm(si ~ BMI5 + male, data = d))
  fc <- gam(si ~ s(BMI, k = 5) + male, data = d, method = 'REML')
  grid <- data.frame(BMI = seq(quantile(d$BMI, .01), quantile(d$BMI, .99), length.out = 100), male = mean(d$male))
  pr <- predict(fc, grid, se.fit = TRUE)
  cat('point done', format(Sys.time() - t0), '\n')
  one <- function(r) {
    assign('.Random.seed', seeds[[r]], envir = .GlobalEnv)
    idx <- strat_sample(strata); db <- s[idx, , drop = FALSE]; rownames(db) <- NULL
    if (cohort == 'PETCT' && length(unique(db$scanner)) < 2) return(NA_real_)
    tryCatch(si_slope(db, si_scores(db, W[idx, , drop = FALSE])), error = function(e) NA_real_)
  }
  bs <- if (B > 0) unlist(mclapply(seq_len(B), one, mc.cores = workers, mc.preschedule = FALSE)) else numeric(0)
  fwrite(data.table(PID = s$PID, cohort = cohort, age = s$age, male = s$male, BMI = s$BMI, BMI5 = s$BMI5, s_i = si),
         file.path(AGE, 'figure5_bmi_hf/private/intermediate', paste0('si_', cohort, '.csv')))
  fwrite(data.table(rep = seq_along(bs), slope = bs), file.path(OUT, 'intermediate', paste0('si_boot_', cohort, '.csv')))
  fwrite(data.table(cohort = cohort, BMI = grid$BMI, fit = pr$fit, se = pr$se.fit), file.path(OUT, 'intermediate', paste0('si_curve_', cohort, '.csv')))
  ci <- if (length(bs)) quantile(bs, c(.025, .975), na.rm = TRUE) else c(NA, NA)
  res <- data.table(cohort = cohort, n = nrow(d), slope_BMI5 = slope, se_lm = fl$coefficients['BMI5', 2],
                    ci_low = ci[[1]], ci_high = ci[[2]], P_lm = fl$coefficients['BMI5', 4],
                    P_boot_two_sided = if (length(bs)) min(1, 2 * min(mean(bs <= 0, na.rm = TRUE), mean(bs >= 0, na.rm = TRUE))) else NA,
                    B_valid = sum(is.finite(bs)), seed = SEED, curve_edf = summary(fc)$edf, curve_p = summary(fc)$s.table[1, 4],
                    bmi_mean_discovery = bmi_mean)
  fwrite(res, file.path(OUT, 'intermediate', paste0('si_slope_', cohort, '.csv')))
  print(res); cat(format(Sys.time()), 'done\n')
}

# ---------------------------------------------------------------- §2.2
if (mode == 'fat') {
  Ff <- read.csv(file.path(R8, if (cohort == 'PETMRI') 'mediator_PETMRI_dixon_ff_e1.csv' else 'mediator_PETCT_ct_fat_index_e1.csv'),
                 colClasses = c(PID = 'character'), check.names = FALSE)
  Pf <- read.csv(file.path(AGE, 'figure5_bmi_hf/private/intermediate', paste0('petff_P90_', cohort, '.csv')), colClasses = c(PID = 'character'))
  stopifnot(identical(Ff$PID, s$PID), identical(Pf$PID, s$PID))
  # subsample: PET/MRI participants with Dixon FF (not all-missing); PET/CT all
  keep <- rowSums(is.finite(as.matrix(Ff[, -1]))) > 0
  s <- s[keep, ]; W <- W[keep, , drop = FALSE]; Ff <- Ff[keep, ]; Pf <- Pf[keep, ]; strata <- strata[keep]
  Fm <- as.matrix(Ff[, -1]); Pm <- as.matrix(Pf[, -1])
  # M2 term form per organ, fixed on the point sample
  pform <- sapply(colnames(Pm), function(o) { u <- length(unique(Pm[, o])); if (u >= 10) 'smooth' else if (u >= 2) 'linear' else 'omit' })
  cat('M2 forms:', paste(names(pform), pform, collapse = '; '), '\n')
  fm_term <- function(v, form) if (form == 'smooth') sprintf("s(%s, bs='cr', k=4)", v) else v
  fall <- 0L
  fit_edge <- function(d, e, Fm, Pm, Wm) {
    oi <- ax$organ_1[e]; oj <- ax$organ_2[e]
    d$y <- Wm[, e]; ok <- rep(TRUE, nrow(d)); t1 <- character(0); t2 <- character(0)
    for (k in 1:2) {
      o <- c(oi, oj)[k]; v <- c('Fi', 'Fj')[k]; pv <- c('Pi', 'Pj')[k]
      if (o %in% colnames(Fm) && any(is.finite(Fm[, o]))) { d[[v]] <- Fm[, o]; ok <- ok & is.finite(d[[v]]); t1 <- c(t1, sprintf("s(%s, bs='cr', k=4)", v)) }
      if (!(o %in% FAT) && pform[[o]] != 'omit') {
        d[[pv]] <- Pm[, o]; f <- pform[[o]]
        if (f == 'smooth' && length(unique(d[[pv]][ok])) < 5) f <- 'linear'
        t2 <- c(t2, fm_term(pv, f))
      }
    }
    ds <- d[ok, , drop = FALSE]
    b0 <- coef(gfit(ds, paste('y ~', rhs_M0)))[['BMI5']]
    b1 <- if (length(t1)) coef(gfit(ds, paste('y ~', rhs_M0, '+', paste(t1, collapse = ' + '))))[['BMI5']] else b0
    b2 <- if (length(t2)) coef(gfit(ds, paste('y ~', rhs_M0, '+', paste(t2, collapse = ' + '))))[['BMI5']] else b0
    c(n = nrow(ds), D0 = b0 / sig[e], D1 = b1 / sig[e], D2 = b2 / sig[e], nF = length(t1), nP = length(t2))
  }
  summ <- function(M) {
    D0 <- M[, 'D0']; D1 <- M[, 'D1']; D2 <- M[, 'D2']
    c0 <- sum(A * D0); c1 <- sum(A * D1); c2 <- sum(A * D2)
    c(c0 = c0, c1 = c1, c2 = c2, cos0 = c0 / sqrt(sum(D0^2)), cos1 = c1 / sqrt(sum(D1^2)), cos2 = c2 / sqrt(sum(D2^2)),
      nD0 = sqrt(sum(D0^2)), nD1 = sqrt(sum(D1^2)), nD2 = sqrt(sum(D2^2)), expl1 = 1 - c1 / c0, expl2 = 1 - c2 / c0)
  }
  t0 <- Sys.time()
  P <- t(sapply(seq_len(E), function(e) fit_edge(s, e, Fm, Pm, W)))
  pt <- summ(P)
  cat('point done', format(Sys.time() - t0), '\n'); print(round(pt, 4))
  fwrite(data.table(edge_id = ax$edge_id, A = A, P), file.path(OUT, 'intermediate', paste0('fat_edges_', cohort, '.csv')))
  one <- function(r) {
    assign('.Random.seed', seeds[[r]], envir = .GlobalEnv)
    idx <- strat_sample(strata); db <- s[idx, , drop = FALSE]; rownames(db) <- NULL
    if (cohort == 'PETCT' && length(unique(db$scanner)) < 2) return(NULL)
    M <- tryCatch(t(sapply(seq_len(E), function(e) fit_edge(db, e, Fm[idx, , drop = FALSE], Pm[idx, , drop = FALSE], W[idx, , drop = FALSE]))),
                  error = function(err) NULL)
    if (is.null(M)) return(NULL)
    c(rep = r, summ(M))
  }
  bl <- if (B > 0) mclapply(seq_len(B), one, mc.cores = workers, mc.preschedule = FALSE) else list()
  ok <- !sapply(bl, function(z) is.null(z) || inherits(z, 'try-error'))
  bt <- if (any(ok)) as.data.table(do.call(rbind, bl[ok])) else data.table()
  fwrite(bt, file.path(OUT, 'intermediate', paste0('fat_boot_', cohort, '.csv')))
  fwrite(data.table(cohort = cohort, n_subsample = nrow(s), n_edge_min = min(P[, 'n']), n_edge_max = max(P[, 'n']),
                    t(pt), B_valid = sum(ok), seed = SEED, M2_forms = paste(names(pform), pform, sep = ':', collapse = ';')),
         file.path(OUT, 'intermediate', paste0('fat_point_', cohort, '.csv')))
  cat(format(Sys.time()), 'done; valid', sum(ok), '\n')
}
