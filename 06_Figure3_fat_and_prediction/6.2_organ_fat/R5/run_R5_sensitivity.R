# R5 pre-specified sensitivity analyses. Usage: Rscript run_R5_sensitivity.R <run_dir> point|assemble
args <- commandArgs(TRUE); run <- args[1]; mode <- args[2]
code_dir <- dirname(sub('--file=', '', grep('--file=', commandArgs(FALSE), value = TRUE)))
source(file.path(code_dir, 'R5_lib.R'))
cfg <- r5_paths(run)$cfg; inp <- read_inputs(run); E <- inp$edges; ni <- E$i + 1; nj <- E$j + 1
bmi_mean <- mean(inp$sm$BMI); od <- file.path(run, '06_sensitivity')
ax <- read.csv(file.path(run, '02_age_axis', 'frozen_age_axis.csv')); A <- ax$A; sig <- ax$sigma; lo <- ax$age_low[1]; hi <- ax$age_high[1]
sm <- add_bmi5(inp$sm, bmi_mean); sc <- add_bmi5(inp$sc, bmi_mean)
nf <- !E$involves_fat
log <- function(...) { cat(format(Sys.time(), '%F %T'), ..., '\n'); flush.console() }
prow <- function(branch, cohort, n, axis, A_use, D, extra = list()) {
  g <- decompose(A_use, D, ni, nj)
  do.call(data.frame, c(list(branch = branch, cohort = cohort, n = n, axis = axis, c = g$c, cosine = g$cosine, aligned_energy_fraction = g$fraction,
             norm_D = g$normD, norm_R = g$normR, n_edges = length(D)), extra, list(stringsAsFactors = FALSE)))
}

if (mode == 'point') {
  em <- read.csv(file.path(run, '03_edge_effects', 'edge_effects_PETMRI.csv')); ec <- read.csv(file.path(run, '03_edge_effects', 'edge_effects_PETCT.csv'))
  rows <- list(); avail <- list(); edge_out <- list()
  # main (reference rows)
  rows$main_m <- prow('main', 'PETMRI', nrow(sm), 'A (41->68, W)', A, em$D_std)
  rows$main_c <- prow('main', 'PETCT', nrow(sc), 'A (41->68, W)', A, ec$D_std)
  # ---- S1 no fat (derived; no refit) ----
  Ar <- unitv(A[nf])
  for (co in c('PETMRI', 'PETCT')) {
    D <- if (co == 'PETMRI') em$D_std else ec$D_std
    rows[[paste0('S1r', co)]] <- data.frame(branch = 'S1_no_fat_restricted', cohort = co, n = if (co == 'PETMRI') nrow(sm) else nrow(sc),
      axis = 'A restricted to 78 non-fat edges (NOT renormalised; additive part of full c)', c = sum(A[nf] * D[nf]), cosine = NA,
      aligned_energy_fraction = NA, norm_D = sqrt(sum(D[nf]^2)), norm_R = NA, n_edges = sum(nf),
      fat_edge_contribution = sum(A[!nf] * D[!nf]), full_c = sum(A * D), additivity_error = sum(A * D) - sum(A[nf] * D[nf]) - sum(A[!nf] * D[!nf]))
    rows[[paste0('S1u', co)]] <- prow('S1_no_fat_unit', co, if (co == 'PETMRI') nrow(sm) else nrow(sc), 'A_restricted renormalised to unit length (78 edges; secondary)', Ar, D[nf])
  }
  stopifnot(sum(nf) == 78, length(unique(c(E$organ_1[nf], E$organ_2[nf]))) == 13)
  avail$S1 <- data.frame(branch = 'S1_no_fat', status = 'complete', reason = 'derived from main matrices; 13 nodes/78 edges', n_PETMRI = nrow(sm), n_PETCT = nrow(sc),
    method = 'drop subcutaneous_fat and torso_fat (Visceral adipose tissue); restricted c with original A/sigma; unit-restricted secondary', baseline = 'main (same subjects)', B = cfg$bootstrap$B_main)
  # ---- S2 SUL (fixed compressed representation) ----
  km <- sm$SUL_available; kc <- sc$SUL_available
  if (sum(km) > 50 && sum(kc) > 50) {
    log('S2 SUL fits')
    fm <- fit_edges_full(sm[km, ], inp$Wm_SUL[km, ], RHS$PETMRI, list(c4168 = c(lo, hi)), E$edge_id, kcheck = FALSE)
    s_sul <- apply(inp$Wm_SUL[km, ], 2, sd)
    if (any(s_sul < cfg$tolerances$sd_min)) stop('SUL sigma ~0')
    a_sul <- fm$tab$contrast_raw_c4168 / s_sul; A_sul <- unitv(a_sul)
    write.csv(data.frame(E[, c('edge_index', 'edge_id')], age_low = lo, age_high = hi, a_raw = fm$tab$contrast_raw_c4168, sigma = s_sul, a = a_sul, A = A_sul,
                         note = 'SUL-representation discovery axis (new sensitivity axis; not equivalent to main A)'), file.path(od, 'S2_SUL_axis.csv'), row.names = FALSE)
    fc <- fit_edges_full(sc[kc, ], inp$Wc_SUL[kc, ], RHS$PETCT, list(c4168 = c(lo, hi)), E$edge_id, kcheck = FALSE)
    Dm <- fm$tab$bmi5_raw / s_sul; Dc <- fc$tab$bmi5_raw / s_sul
    rows$S2m <- prow('S2_SUL', 'PETMRI', sum(km), 'A_SUL (41->68, SUL W; new axis)', A_sul, Dm, list(cos_A_SUL_vs_A_main = sum(A_sul * A)))
    rows$S2c <- prow('S2_SUL', 'PETCT', sum(kc), 'A_SUL (41->68, SUL W; new axis)', A_sul, Dc, list(cos_A_SUL_vs_A_main = sum(A_sul * A)))
    edge_out$S2 <- rbind(data.frame(branch = 'S2_SUL', cohort = 'PETMRI', fm$tab[, c('edge_id', 'bmi5_raw', 'p_BMI', 'q_BMI')], D_std = Dm),
                         data.frame(branch = 'S2_SUL', cohort = 'PETCT', fc$tab[, c('edge_id', 'bmi5_raw', 'p_BMI', 'q_BMI')], D_std = Dc))
    avail$S2 <- data.frame(branch = 'S2_SUL', status = 'complete', reason = 'DICOM weight/height available in both cohorts', n_PETMRI = sum(km), n_PETCT = sum(kc),
      method = 'q=LBM/weight (Janmahasatian; EANM v2.0); D\'=qD on fixed K4000 representation; W\'=exp(-qD); new discovery sigma_SUL and A_SUL', baseline = 'main (same subjects; all subjects SUL-eligible)', B = cfg$bootstrap$B_sensitivity)
  } else avail$S2 <- data.frame(branch = 'S2_SUL', status = 'skipped_missing_data', reason = 'insufficient weight/height', n_PETMRI = sum(km), n_PETCT = sum(kc), method = '', baseline = '', B = 0)
  # ---- S3 blood pool ----
  avail$S3 <- data.frame(branch = 'S3_bloodpool', status = 'skipped_missing_data',
    reason = 'No verified same-exam blood-pool SUV/ROI exists in either cohort cache (15 compressed nodes only; aorta label exists in the PET/MRI label map but was never extracted/validated). Creating it would require a new voxel-level segmentation/extraction pipeline, which is out of scope; liver/heart/fat/muscle are not substituted.',
    n_PETMRI = 0, n_PETCT = 0, method = 'not run', baseline = '', B = 0)
  # ---- S4a uptake time + dose ----
  log('S4a uptake/dose fits')
  k1 <- complete.cases(sm[, c('uptake_min', 'dose_MBq')]); k2 <- complete.cases(sc[, c('uptake_min', 'dose_MBq')])
  f1 <- fit_edges_full(sm[k1, ], inp$Wm[k1, ], RHS$PETMRI_tech, list(c4168 = c(lo, hi)), E$edge_id, kcheck = FALSE)
  f2 <- fit_edges_full(sc[k2, ], inp$Wc[k2, ], RHS$PETCT_tech, list(c4168 = c(lo, hi)), E$edge_id, kcheck = FALSE)
  rows$S4am <- prow('S4a_uptake_dose', 'PETMRI', sum(k1), 'A (41->68, W)', A, f1$tab$bmi5_raw / sig)
  rows$S4ac <- prow('S4a_uptake_dose', 'PETCT', sum(k2), 'A (41->68, W)', A, f2$tab$bmi5_raw / sig)
  if (sum(k1) < nrow(sm) || sum(k2) < nrow(sc)) stop('S4a subset differs from main: add same-subset baseline')
  avail$S4a <- data.frame(branch = 'S4a_uptake_dose', status = 'complete', reason = 'uptake (min) and dose (MBq) complete in both cohorts', n_PETMRI = sum(k1), n_PETCT = sum(k2),
    method = 'main model + uptake_min + dose_MBq (linear)', baseline = 'main (identical subjects)', B = cfg$bootstrap$B_sensitivity)
  # ---- S4b reconstruction instead of scanner (PET/CT only) ----
  log('S4b reconstruction fits')
  f3 <- fit_edges_full(sc, inp$Wc, RHS$PETCT_recon, list(c4168 = c(lo, hi)), E$edge_id, kcheck = FALSE)
  rows$S4b <- prow('S4b_reconstruction', 'PETCT', nrow(sc), 'A (41->68, W)', A, f3$tab$bmi5_raw / sig)
  avail$S4b <- data.frame(branch = 'S4b_reconstruction', status = 'complete', reason = 'ReconstructionMethod (3 levels) nested in scanner; replaces scanner (not added)', n_PETMRI = NA, n_PETCT = nrow(sc),
    method = 'PET/CT: s(age)+male+BMI5+factor(recon)', baseline = 'main (identical subjects)', B = cfg$bootstrap$B_sensitivity)
  # ---- S4c same-day clinical/imaging (PET/CT only) ----
  k <- sc$date_gap_days == 0
  log('S4c same-day fits n =', sum(k))
  f4 <- fit_edges_full(sc[k, ], inp$Wc[k, ], RHS$PETCT, list(c4168 = c(lo, hi)), E$edge_id, kcheck = FALSE)
  rows$S4c <- prow('S4c_same_day', 'PETCT', sum(k), 'A (41->68, W)', A, f4$tab$bmi5_raw / sig)
  avail$S4c <- data.frame(branch = 'S4c_same_day', status = 'complete', reason = sprintf('%d/%d PET/CT with exam date = PET date; PET/MRI BMI from same DICOM header (not applicable)', sum(k), nrow(sc)),
    n_PETMRI = NA, n_PETCT = sum(k), method = 'main PET/CT model on same-day subset', baseline = 'main full PET/CT sample (the subset is the treatment)', B = cfg$bootstrap$B_sensitivity)
  edge_out$S4 <- rbind(data.frame(branch = 'S4a_uptake_dose', cohort = 'PETMRI', f1$tab[, c('edge_id', 'bmi5_raw', 'p_BMI', 'q_BMI')], D_std = f1$tab$bmi5_raw / sig),
                       data.frame(branch = 'S4a_uptake_dose', cohort = 'PETCT', f2$tab[, c('edge_id', 'bmi5_raw', 'p_BMI', 'q_BMI')], D_std = f2$tab$bmi5_raw / sig),
                       data.frame(branch = 'S4b_reconstruction', cohort = 'PETCT', f3$tab[, c('edge_id', 'bmi5_raw', 'p_BMI', 'q_BMI')], D_std = f3$tab$bmi5_raw / sig),
                       data.frame(branch = 'S4c_same_day', cohort = 'PETCT', f4$tab[, c('edge_id', 'bmi5_raw', 'p_BMI', 'q_BMI')], D_std = f4$tab$bmi5_raw / sig))
  # ---- S5 endpoints 30->70 (derived from main fits) ----
  a37 <- read.csv(file.path(run, '02_age_axis', 'sensitivity_age_axis_30_70.csv'))
  rows$S5m <- prow('S5_axis_30_70', 'PETMRI', nrow(sm), 'A_30->70 (discovery; supplementary)', a37$A, em$D_std, list(cos_A3070_vs_A_main = sum(a37$A * A)))
  rows$S5c <- prow('S5_axis_30_70', 'PETCT', nrow(sc), 'A_30->70 (discovery; supplementary)', a37$A, ec$D_std, list(cos_A3070_vs_A_main = sum(a37$A * A)))
  avail$S5a <- data.frame(branch = 'S5_axis_30_70', status = 'complete', reason = 'both endpoints inside both cohorts\' observed age range', n_PETMRI = nrow(sm), n_PETCT = nrow(sc),
    method = 'alternative discovery contrast 30->70 y from same models', baseline = 'main', B = cfg$bootstrap$B_main)
  # ---- S5 exploratory BMI nonlinearity and age x BMI ----
  log('S5 exploratory nonlinearity / interaction')
  nl <- list()
  for (co in c('PETMRI', 'PETCT')) {
    d <- if (co == 'PETMRI') sm else sc; Y <- if (co == 'PETMRI') inp$Wm else inp$Wc
    base <- if (co == 'PETMRI') RHS$PETMRI else RHS$PETCT
    res <- t(sapply(seq_len(ncol(Y)), function(e) {
      f0 <- fit_one(d, Y[, e], base)
      f1 <- fit_one(d, Y[, e], sub('BMI5', "s(BMI5, bs='cr', k=5)", base, fixed = TRUE))
      fi <- fit_one(d, Y[, e], paste(base, '+ age:BMI5'))
      an <- anova(f0, f1, test = 'F'); pn <- an[2, 'Pr(>F)']; if (!is.finite(pn)) pn <- 1  # spline collapsed to linear (no extra df)
      pt_i <- summary(fi)$p.table; ti <- pt_i[grepl('age', rownames(pt_i)) & grepl('BMI5', rownames(pt_i)), ]
      c(p_BMI_nonlinear = pn, edf_BMI_spline = summary(f1)$s.table[grep('BMI5', rownames(summary(f1)$s.table)), 'edf'],
        aic_linear = AIC(f0), aic_spline = AIC(f1), ageXBMI5_coef = ti[['Estimate']], ageXBMI5_p = ti[['Pr(>|t|)']])
    }))
    res <- data.frame(cohort = co, edge_id = E$edge_id, res)
    res$q_BMI_nonlinear <- p.adjust(res$p_BMI_nonlinear, 'BH'); res$q_ageXBMI5 <- p.adjust(res$ageXBMI5_p, 'BH')
    nl[[co]] <- res
  }
  nl <- do.call(rbind, nl)
  write.csv(nl, file.path(od, 'S5_exploratory_BMI_nonlinearity_ageXBMI.csv'), row.names = FALSE)
  avail$S5b <- data.frame(branch = 'S5_BMI_nonlinear_ageXBMI', status = 'complete (exploratory)',
    reason = 'per-edge: linear BMI5 model vs model with s(BMI5, cr, k=5) replacing it, approximate F test (anova.gam); separate model with linear age:BMI5 term; BH within cohort x test (105)',
    n_PETMRI = nrow(sm), n_PETCT = nrow(sc), method = 'exploratory; no bootstrap', baseline = 'main', B = 0)
  pe <- do.call(rbind, lapply(rows, function(x) { for (v in c('fat_edge_contribution', 'full_c', 'additivity_error', 'cos_A_SUL_vs_A_main', 'cos_A3070_vs_A_main')) if (!v %in% names(x)) x[[v]] <- NA; x }))
  write.csv(pe, file.path(od, 'sensitivity_point_estimates.csv'), row.names = FALSE)
  write.csv(do.call(rbind, avail), file.path(od, 'sensitivity_availability.csv'), row.names = FALSE)
  write.csv(do.call(rbind, edge_out), file.path(od, 'sensitivity_edge_effects.csv'), row.names = FALSE)
  print(pe[, c('branch', 'cohort', 'n', 'c', 'cosine', 'norm_D')])
}

if (mode == 'assemble') {
  pe <- read.csv(file.path(od, 'sensitivity_point_estimates.csv')); av <- read.csv(file.path(od, 'sensitivity_availability.csv'))
  iv <- read.csv(file.path(run, '05_bootstrap', 'intervals_all.csv'))
  get_iv <- function(branch, cohort, metric) { r <- iv[iv$branch == branch & iv$cohort == cohort & iv$metric == metric & grepl('^fixed', iv$interval_type), ]
    if (nrow(r)) r[1, c('ci_low', 'ci_high', 'B_used')] else data.frame(ci_low = NA, ci_high = NA, B_used = NA) }
  out <- list()
  for (k in seq_len(nrow(pe))) {
    p <- pe[k, ]; b <- p$branch; co <- p$cohort
    map <- switch(b,
      main = list(c = c('main', 'c'), cosine = c('main', 'cosine')),
      S1_no_fat_restricted = list(c = c('main', 'c_no_fat_restricted')),
      S1_no_fat_unit = list(c = c('main', 'c_no_fat_unit'), cosine = c('main', 'cosine_no_fat_unit')),
      S5_axis_30_70 = list(c = c('main', 'c_axis30_70'), cosine = c('main', 'cosine_axis30_70')),
      list(c = c(b, 'c'), cosine = c(b, 'cosine')))
    for (m in names(map)) {
      ci <- get_iv(map[[m]][1], co, map[[m]][2])
      out[[length(out) + 1]] <- data.frame(branch = b, cohort = co, n = p$n, axis = p$axis, metric = m, point = p[[m]], ci_low = ci$ci_low, ci_high = ci$ci_high,
        B = ci$B_used, interval = 'fixed-axis subject bootstrap 95% percentile',
        scale_comparable_to_main_c = b %in% c('main', 'S1_no_fat_restricted', 'S4a_uptake_dose', 'S4b_reconstruction', 'S4c_same_day'))
    }
  }
  res <- do.call(rbind, out)
  # mark sign of CI
  res$ci_excludes_zero <- with(res, ifelse(is.na(ci_low), NA, ci_low > 0 | ci_high < 0))
  write.csv(res, file.path(od, 'sensitivity_results.csv'), row.names = FALSE)
  print(res[, c('branch', 'cohort', 'metric', 'point', 'ci_low', 'ci_high', 'B')])
}
