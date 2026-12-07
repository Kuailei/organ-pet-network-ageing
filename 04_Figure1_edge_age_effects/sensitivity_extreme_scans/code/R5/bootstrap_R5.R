# R5 subject-level bootstrap. Usage:
#   Rscript bootstrap_R5.R <run_dir> run <branch>      (main | S2_SUL | S4a_uptake_dose | S4b_reconstruction | S4c_same_day)
#   Rscript bootstrap_R5.R <run_dir> summarize
# Whole subjects (all 105 edges + covariates) are resampled; duplicates are kept (rows are positional, never de-duplicated by PID).
# PET/MRI uses replicate stream r; PET/CT uses the first substream of stream r (so CT draws are identical across branches sharing the CT sample).
args <- commandArgs(TRUE); run <- args[1]; mode <- args[2]; branch <- if (length(args) > 2) args[3] else NA
code_dir <- dirname(sub('--file=', '', grep('--file=', commandArgs(FALSE), value = TRUE)))
source(file.path(code_dir, 'R5_lib.R'))
cfg <- r5_paths(run)$cfg; inp <- read_inputs(run); E <- inp$edges; ni <- E$i + 1; nj <- E$j + 1
BC <- cfg$bootstrap; workers <- min(12L, as.integer(Sys.getenv('R5_WORKERS', '12')))
bmi_mean <- mean(inp$sm$BMI)
ax <- read.csv(file.path(run, '02_age_axis', 'frozen_age_axis.csv')); lo <- ax$age_low[1]; hi <- ax$age_high[1]
log <- function(...) { cat(format(Sys.time(), '%F %T'), ..., '\n'); flush.console() }
ENGINE_VERSION <- 'R5_boot_v1'

choose_strata <- function(d, vars) {
  # pre-specified rule: all strata >= min_stratum_n, else collapse (drop last var), else unstratified
  while (length(vars)) {
    s <- interaction(d[, vars, drop = FALSE], drop = TRUE)
    if (min(table(s)) >= BC$min_stratum_n) return(list(vars = vars, strata = as.character(s), sizes = table(s)))
    vars <- vars[-length(vars)]
  }
  list(vars = character(0), strata = rep('all', nrow(d)), sizes = table(rep('all', nrow(d))))
}

branch_spec <- function(b) {
  sm <- add_bmi5(inp$sm, bmi_mean); sc <- add_bmi5(inp$sc, bmi_mean)
  eps <- list(c4168 = c(lo, hi), c3070 = c(30, 70))
  mri <- list(d = sm, Y = inp$Wm, rhs = RHS$PETMRI); ct <- list(d = sc, Y = inp$Wc, rhs = RHS$PETCT)
  s <- switch(b,
    main = list(B = BC$B_main, cohorts = list(PETMRI = mri, PETCT = ct)),
    S2_SUL = { k1 <- sm$SUL_available; k2 <- sc$SUL_available
      list(B = BC$B_sensitivity, cohorts = list(PETMRI = list(d = sm[k1, ], Y = inp$Wm_SUL[k1, ], rhs = RHS$PETMRI),
                                                 PETCT = list(d = sc[k2, ], Y = inp$Wc_SUL[k2, ], rhs = RHS$PETCT))) },
    S4a_uptake_dose = { k1 <- complete.cases(sm[, c('uptake_min', 'dose_MBq')]); k2 <- complete.cases(sc[, c('uptake_min', 'dose_MBq')])
      list(B = BC$B_sensitivity, cohorts = list(PETMRI = list(d = sm[k1, ], Y = inp$Wm[k1, ], rhs = RHS$PETMRI_tech),
                                                 PETCT = list(d = sc[k2, ], Y = inp$Wc[k2, ], rhs = RHS$PETCT_tech))) },
    S4b_reconstruction = list(B = BC$B_sensitivity, cohorts = list(PETCT = list(d = sc, Y = inp$Wc, rhs = RHS$PETCT_recon))),
    S4c_same_day = { k <- sc$date_gap_days == 0
      list(B = BC$B_sensitivity, cohorts = list(PETCT = list(d = sc[k, ], Y = inp$Wc[k, ], rhs = RHS$PETCT))) },
    stop('unknown branch'))
  for (co in names(s$cohorts)) {
    vars <- if (co == 'PETMRI') BC$strata_PETMRI else BC$strata_PETCT
    s$cohorts[[co]]$st <- choose_strata(s$cohorts[[co]]$d, vars)
  }
  s$endpoints <- eps; s
}

one_rep <- function(r, s, seeds) {
  out <- list(rep = r, valid = TRUE, reasons = character(0))
  for (co in names(s$cohorts)) {
    cc <- s$cohorts[[co]]
    seed <- if (co == 'PETMRI') seeds[[r]] else nextRNGSubStream(seeds[[r]])
    assign('.Random.seed', seed, envir = .GlobalEnv)
    idx <- strat_sample(cc$st$strata)
    d <- cc$d[idx, , drop = FALSE]; rownames(d) <- NULL; d$bootstrap_row_id <- seq_along(idx)
    Y <- cc$Y[idx, , drop = FALSE]
    why <- character(0)
    if (grepl('scanner', cc$rhs) && length(unique(d$scanner)) < length(unique(cc$d$scanner))) why <- c(why, 'missing_scanner_level')
    if (grepl('recon', cc$rhs) && length(unique(d$recon)) < length(unique(cc$d$recon))) why <- c(why, 'missing_recon_level')
    if (any(apply(Y, 2, sd) < cfg$tolerances$sd_min)) why <- c(why, 'near_zero_edge_sd')
    res <- if (length(why)) NULL else tryCatch(fit_edges_light(d, Y, cc$rhs, s$endpoints), error = function(e) { why <<- c(why, conditionMessage(e)); NULL })
    if (!is.null(res) && !all(res$ok)) why <- c(why, paste0('edge_fit_failed:', paste(which(!res$ok) - 1, collapse = ',')))
    out[[co]] <- list(idx = idx, bmi = res$bmi, contrast = res$contrast, sd = res$sd)
    if (length(why)) { out$valid <- FALSE; out$reasons <- c(out$reasons, paste(co, why)) }
  }
  out
}

engine_hash <- digest::digest(c(readLines(file.path(code_dir, 'R5_lib.R')), deparse(choose_strata), deparse(branch_spec), deparse(one_rep), ENGINE_VERSION), algo = 'sha256')
DEBUG_B <- as.integer(Sys.getenv('R5_DEBUG_B', '0'))

if (mode == 'run') {
  s <- branch_spec(branch)
  bdir <- file.path(run, '05_bootstrap', branch)
  if (DEBUG_B > 0) { s$B <- DEBUG_B; BC$batch_size <- DEBUG_B; bdir <- file.path(run, 'logs', 'debug_bootstrap', branch); log('DEBUG mode B =', DEBUG_B, '-> ', bdir) }
  dir.create(bdir, recursive = TRUE, showWarnings = FALSE)
  max_attempt <- ceiling(s$B * BC$max_attempt_factor)
  seeds <- rep_seeds(BC$seed, max_attempt)
  meta <- list(branch = branch, B_target = s$B, max_attempt = max_attempt, engine_hash = engine_hash, seed = BC$seed,
    config_hash = cfg$config_hash, workers = workers,
    cohorts = lapply(s$cohorts, function(cc) list(n = nrow(cc$d), rhs = cc$rhs, strata_vars = cc$st$vars, strata_sizes = as.list(cc$st$sizes))))
  write_json(meta, file.path(bdir, 'branch_meta.json'), auto_unbox = TRUE, pretty = TRUE)
  bs <- BC$batch_size; nb <- ceiling(max_attempt / bs)
  count_valid <- function() {
    fs <- list.files(bdir, '^batch_\\d+\\.rds$', full.names = TRUE); v <- 0
    for (f in fs) { x <- readRDS(f); if (identical(x$engine_hash, engine_hash)) v <- v + sum(sapply(x$reps, `[[`, 'valid')) }
    v
  }
  for (b in seq_len(nb)) {
    f <- file.path(bdir, sprintf('batch_%04d.rds', b))
    if (file.exists(f)) { x <- readRDS(f); if (identical(x$engine_hash, engine_hash)) next else log('engine hash changed; recomputing', f) }
    if (count_valid() >= s$B) break
    reps <- ((b - 1) * bs + 1):min(b * bs, max_attempt)
    t0 <- Sys.time()
    res <- mclapply(reps, one_rep, s = s, seeds = seeds, mc.cores = workers, mc.preschedule = FALSE)
    bad <- sapply(res, function(z) inherits(z, 'try-error') || is.null(z))
    if (any(bad)) stop('worker error in batch ', b)
    atomic_saveRDS(list(engine_hash = engine_hash, branch = branch, reps = res), f)
    log(branch, 'batch', b, '/', nb, 'reps', min(reps), '-', max(reps), 'valid', sum(sapply(res, `[[`, 'valid')),
        'secs', round(as.numeric(difftime(Sys.time(), t0, units = 'secs')), 1), 'cum_valid', count_valid())
  }
  nv <- count_valid()
  write_json(list(branch = branch, valid = nv, target = s$B, status = if (nv >= s$B) 'complete' else 'incomplete_max_attempts_reached',
                  finished = format(Sys.time(), tz = 'UTC', usetz = TRUE)), file.path(bdir, 'branch_status.json'), auto_unbox = TRUE)
  log(branch, 'done valid', nv)
}

if (mode == 'summarize') {
  od <- if (DEBUG_B > 0) file.path(run, 'logs', 'debug_bootstrap') else file.path(run, '05_bootstrap'); sig <- ax$sigma; A <- ax$A; aM <- ax$a
  load_branch <- function(b) {
    bdir <- file.path(od, b); if (!dir.exists(bdir)) return(NULL)
    meta <- fromJSON(file.path(bdir, 'branch_meta.json'))
    fs <- sort(list.files(bdir, '^batch_\\d+\\.rds$', full.names = TRUE)); reps <- list()
    for (f in fs) { x <- readRDS(f); if (identical(x$engine_hash, meta$engine_hash)) reps <- c(reps, x$reps) }
    reps <- reps[order(sapply(reps, `[[`, 'rep'))]
    valid <- sapply(reps, `[[`, 'valid'); used <- reps[valid][seq_len(min(sum(valid), meta$B_target))]
    fails <- unlist(lapply(reps[!valid], `[[`, 'reasons'))
    list(meta = meta, used = used, attempted = length(reps), n_valid = sum(valid), n_failed = sum(!valid), fails = fails)
  }
  runsum <- list(); intervals <- list(); repl <- list(); organ_iv <- list(); edge_iv <- list()
  summarise_metric <- function(branch, itype, cohort, metric, x, point) {
    ci <- pct_ci(x)
    data.frame(branch = branch, interval_type = itype, cohort = cohort, metric = metric, point = point, ci_low = ci[1], ci_high = ci[2],
               boot_mean = mean(x, na.rm = TRUE), boot_sd = sd(x, na.rm = TRUE), prop_positive = mean(x > 0, na.rm = TRUE), B_used = sum(is.finite(x)))
  }
  dir_stab <- function(Dm, Dhat) {
    U <- Dm / sqrt(rowSums(Dm^2)); mrl <- sqrt(sum(colMeans(U)^2))
    ang <- acos(pmin(1, pmax(-1, as.vector(U %*% (Dhat / sqrt(sum(Dhat^2))))))) * 180 / pi
    c(mean_resultant_length = mrl, median_angle_to_point_deg = median(ang), p95_angle_deg = as.numeric(quantile(ang, .95)))
  }
  pt <- read.csv(file.path(run, '04_projection', 'projection_summary.csv'))
  em <- read.csv(file.path(run, '03_edge_effects', 'edge_effects_PETMRI.csv')); ec <- read.csv(file.path(run, '03_edge_effects', 'edge_effects_PETCT.csv'))
  Dhat <- list(PETMRI = em$D_std, PETCT = ec$D_std)
  nf <- !E$involves_fat
  # ---------------- main ----------------
  M <- load_branch('main')
  if (!is.null(M)) {
    runsum[['main']] <- data.frame(branch = 'main', B_target = M$meta$B_target, attempted = M$attempted, valid = M$n_valid, failed = M$n_failed,
      used = length(M$used), valid_fraction = M$n_valid / max(1, M$attempted), failure_reasons = paste(unique(M$fails), collapse = ' | '),
      status = if (length(M$used) >= M$meta$B_target) 'complete' else 'incomplete')
    U <- M$used; nb <- length(U)
    get <- function(co, what) do.call(rbind, lapply(U, function(z) if (what == 'contrast') z[[co]]$contrast[, 'c4168'] else if (what == 'c3070') z[[co]]$contrast[, 'c3070'] else z[[co]][[what]]))
    bm <- list(PETMRI = get('PETMRI', 'bmi'), PETCT = get('PETCT', 'bmi'))
    cm <- list(PETMRI = get('PETMRI', 'contrast'), PETCT = get('PETCT', 'contrast'))
    c37 <- get('PETMRI', 'c3070'); sdm <- get('PETMRI', 'sd')
    ax37 <- read.csv(file.path(run, '02_age_axis', 'sensitivity_age_axis_30_70.csv')); A37 <- ax37$A
    for (co in c('PETMRI', 'PETCT')) {
      # fixed axis
      Df <- sweep(bm[[co]], 2, sig, '/')
      G <- lapply(seq_len(nb), function(r) decompose(A, Df[r, ], ni, nj))
      met <- data.frame(rep = sapply(U, `[[`, 'rep'), cohort = co, interval_type = 'fixed_axis',
        c = sapply(G, `[[`, 'c'), cosine = sapply(G, `[[`, 'cosine'), aligned_energy_fraction = sapply(G, `[[`, 'fraction'),
        norm_D = sapply(G, `[[`, 'normD'), norm_R = sapply(G, `[[`, 'normR'))
      met$c_no_fat_restricted <- as.vector(Df[, nf] %*% A[nf]); met$c_fat_edges <- met$c - met$c_no_fat_restricted
      Ar <- unitv(A[nf]); met$c_no_fat_unit <- as.vector(Df[, nf] %*% Ar); met$cosine_no_fat_unit <- met$c_no_fat_unit / sqrt(rowSums(Df[, nf]^2))
      met$c_axis30_70 <- as.vector(Df %*% A37); met$cosine_axis30_70 <- met$c_axis30_70 / met$norm_D
      repl[[paste(co, 'fixed')]] <- met
      p <- pt[pt$cohort == co, ]
      g0 <- decompose(A, Dhat[[co]], ni, nj)
      pts <- c(c = p$c, cosine = p$cosine, aligned_energy_fraction = p$aligned_energy_fraction, norm_D = p$norm_D, norm_R = p$norm_R,
               c_no_fat_restricted = sum(A[nf] * Dhat[[co]][nf]), c_fat_edges = p$c - sum(A[nf] * Dhat[[co]][nf]),
               c_no_fat_unit = sum(Ar * Dhat[[co]][nf]), cosine_no_fat_unit = sum(Ar * Dhat[[co]][nf]) / sqrt(sum(Dhat[[co]][nf]^2)),
               c_axis30_70 = sum(A37 * Dhat[[co]]), cosine_axis30_70 = sum(A37 * Dhat[[co]]) / sqrt(sum(Dhat[[co]]^2)))
      for (m in names(pts)) intervals[[paste(co, 'fixed', m)]] <- summarise_metric('main', 'fixed_axis_subject_bootstrap', co, m, met[[m]], pts[[m]])
      st <- dir_stab(Df, Dhat[[co]])
      for (m in names(st)) intervals[[paste(co, 'stab', m)]] <- data.frame(branch = 'main', interval_type = 'direction_stability', cohort = co, metric = m, point = st[[m]],
        ci_low = NA, ci_high = NA, boot_mean = NA, boot_sd = NA, prop_positive = NA, B_used = nb)
      OC <- do.call(rbind, lapply(G, `[[`, 'organ_contrib'))
      organ_iv[[co]] <- data.frame(cohort = co, organ = cfg$nodes, point = g0$organ_contrib,
        ci_low = apply(OC, 2, function(x) pct_ci(x)[1]), ci_high = apply(OC, 2, function(x) pct_ci(x)[2]), prop_positive = colMeans(OC > 0), B_used = nb)
      edge_iv[[co]] <- data.frame(cohort = co, edge_id = E$edge_id, D_std = Dhat[[co]], D_boot_ci_low = apply(Df, 2, function(x) pct_ci(x)[1]),
        D_boot_ci_high = apply(Df, 2, function(x) pct_ci(x)[2]), contrib = g0$edge_contrib,
        contrib_ci_low = apply(sweep(Df, 2, A, '*'), 2, function(x) pct_ci(x)[1]), contrib_ci_high = apply(sweep(Df, 2, A, '*'), 2, function(x) pct_ci(x)[2]))
      # age-axis cross-platform (CT age contrast vs fixed a_MRI)
      if (co == 'PETCT') {
        aC <- sweep(cm$PETCT, 2, sig, '/'); cosv <- as.vector(aC %*% aM) / (sqrt(rowSums(aC^2)) * sqrt(sum(aM^2)))
        pcc <- read.csv(file.path(run, '04_projection', 'age_axis_crossplatform.csv'))
        intervals[['agecross']] <- summarise_metric('main', 'fixed_axis_subject_bootstrap (PETCT resampled; a_MRI fixed)', 'PETCT', 'cosine_aCT_aMRI', cosv, pcc$cosine)
      }
    }
    # full-pipeline (axis re-estimated in each replicate with fixed endpoints)
    aB <- cm$PETMRI / sdm; AB <- aB / sqrt(rowSums(aB^2))
    full <- list()
    for (co in c('PETMRI', 'PETCT')) {
      Db <- bm[[co]] / sdm
      G <- lapply(seq_len(nb), function(r) decompose(AB[r, ], Db[r, ], ni, nj))
      met <- data.frame(rep = sapply(U, `[[`, 'rep'), cohort = co, interval_type = 'full_pipeline',
        c = sapply(G, `[[`, 'c'), cosine = sapply(G, `[[`, 'cosine'), aligned_energy_fraction = sapply(G, `[[`, 'fraction'),
        norm_D = sapply(G, `[[`, 'normD'), norm_R = sapply(G, `[[`, 'normR'), norm_a = sqrt(rowSums(aB^2)),
        cos_Aboot_Afrozen = as.vector(AB %*% A))
      repl[[paste(co, 'full')]] <- met
      p <- pt[pt$cohort == co, ]
      for (m in c('c', 'cosine', 'aligned_energy_fraction', 'norm_D', 'norm_R')) intervals[[paste(co, 'full', m)]] <- summarise_metric('main', 'full_pipeline_bootstrap (axis+sigma re-estimated)', co, m, met[[m]], p[[m]])
      if (co == 'PETMRI') intervals[['axisstab']] <- summarise_metric('main', 'full_pipeline_bootstrap (axis+sigma re-estimated)', 'PETMRI', 'cos_Aboot_Afrozen', met$cos_Aboot_Afrozen, 1)
      if (co == 'PETCT') { aC <- cm$PETCT / sdm; cosv <- rowSums(aC * aB) / (sqrt(rowSums(aC^2)) * sqrt(rowSums(aB^2)))
        pcc <- read.csv(file.path(run, '04_projection', 'age_axis_crossplatform.csv'))
        intervals[['agecross_full']] <- summarise_metric('main', 'full_pipeline_bootstrap (axis+sigma re-estimated)', 'PETCT', 'cosine_aCT_aMRI', cosv, pcc$cosine) }
    }
    idxs <- do.call(rbind, lapply(U, function(z) data.frame(rep = z$rep, cohort = c(rep('PETMRI', length(z$PETMRI$idx)), rep('PETCT', length(z$PETCT$idx))),
      bootstrap_row_id = c(seq_along(z$PETMRI$idx), seq_along(z$PETCT$idx)), subject_row = c(z$PETMRI$idx, z$PETCT$idx))))
    con <- gzfile(file.path(od, 'bootstrap_indices_main.csv.gz'), 'w'); write.csv(idxs, con, row.names = FALSE); close(con)
  }
  # ---------------- sensitivity branches ----------------
  sens_axis <- list(S2_SUL = file.path(run, '06_sensitivity', 'S2_SUL_axis.csv'))
  for (b in c('S2_SUL', 'S4a_uptake_dose', 'S4b_reconstruction', 'S4c_same_day')) {
    X <- load_branch(b); if (is.null(X)) next
    runsum[[b]] <- data.frame(branch = b, B_target = X$meta$B_target, attempted = X$attempted, valid = X$n_valid, failed = X$n_failed,
      used = length(X$used), valid_fraction = X$n_valid / max(1, X$attempted), failure_reasons = paste(unique(X$fails), collapse = ' | '),
      status = if (length(X$used) >= X$meta$B_target) 'complete' else 'incomplete')
    if (b == 'S2_SUL') { sa <- read.csv(sens_axis$S2_SUL); Ab <- sa$A; sb <- sa$sigma } else { Ab <- A; sb <- sig }
    sp <- read.csv(file.path(run, '06_sensitivity', 'sensitivity_point_estimates.csv'))
    for (co in names(X$meta$cohorts)) {
      Bm <- do.call(rbind, lapply(X$used, function(z) z[[co]]$bmi)); Df <- sweep(Bm, 2, sb, '/')
      G <- lapply(seq_len(nrow(Df)), function(r) decompose(Ab, Df[r, ], ni, nj))
      met <- data.frame(rep = sapply(X$used, `[[`, 'rep'), cohort = co, interval_type = 'fixed_axis', branch = b,
        c = sapply(G, `[[`, 'c'), cosine = sapply(G, `[[`, 'cosine'), aligned_energy_fraction = sapply(G, `[[`, 'fraction'), norm_D = sapply(G, `[[`, 'normD'), norm_R = sapply(G, `[[`, 'normR'))
      repl[[paste(b, co)]] <- met
      p <- sp[sp$branch == b & sp$cohort == co, ]
      for (m in c('c', 'cosine', 'aligned_energy_fraction', 'norm_D', 'norm_R')) intervals[[paste(b, co, m)]] <- summarise_metric(b, 'fixed_axis_subject_bootstrap', co, m, met[[m]], p[[m]])
    }
  }
  write.csv(do.call(rbind, runsum), file.path(od, 'bootstrap_run_summary.csv'), row.names = FALSE)
  iv <- do.call(rbind, intervals); rownames(iv) <- NULL
  write.csv(iv[grepl('^fixed|direction', iv$interval_type) & iv$branch == 'main', ], file.path(od, 'intervals_fixed_axis.csv'), row.names = FALSE)
  write.csv(iv[grepl('^full', iv$interval_type), ], file.path(od, 'intervals_full_pipeline.csv'), row.names = FALSE)
  write.csv(iv[iv$branch != 'main', ], file.path(od, 'intervals_sensitivity.csv'), row.names = FALSE)
  write.csv(iv, file.path(od, 'intervals_all.csv'), row.names = FALSE)
  if (length(organ_iv)) write.csv(do.call(rbind, organ_iv), file.path(od, 'intervals_organ_contributions_fixed_axis.csv'), row.names = FALSE)
  if (length(edge_iv)) write.csv(do.call(rbind, edge_iv), file.path(od, 'intervals_edge_D_fixed_axis.csv'), row.names = FALSE)
  rr <- repl[grepl('fixed$', names(repl))]; if (length(rr)) write.csv(do.call(rbind, rr), file.path(od, 'replicates_fixed_axis_main.csv'), row.names = FALSE)
  rr <- repl[grepl('full$', names(repl))]; if (length(rr)) write.csv(do.call(rbind, rr), file.path(od, 'replicates_full_pipeline_main.csv'), row.names = FALSE)
  rr <- repl[grepl('^S', names(repl))]; if (length(rr)) write.csv(do.call(rbind, rr), file.path(od, 'replicates_sensitivity.csv'), row.names = FALSE)
  log('summary written'); print(do.call(rbind, runsum))
}
