# R5: stage 'axis' (freeze discovery age axis from R2; PET/MRI BMI effects) then stage 'edges' (PET/CT fits + projection)
# Usage: Rscript fit_R5_edges.R <run_dir> axis|edges
args <- commandArgs(TRUE); run <- args[1]; stage <- args[2]
code_dir <- dirname(sub('--file=', '', grep('--file=', commandArgs(FALSE), value = TRUE)))
source(file.path(code_dir, 'R5_lib.R'))
cfg <- r5_paths(run)$cfg; inp <- read_inputs(run); E <- inp$edges; ne <- nrow(E)
TOL <- cfg$tolerances; nodes <- cfg$nodes
ni <- E$i + 1; nj <- E$j + 1
bmi_mean <- mean(inp$sm$BMI)
R2 <- cfg$paths$disc_R2_dir_abs  # sensitivity_extreme_scans: absolute path of the re-run R2 output
sha <- function(f) digest::digest(file = f, algo = 'sha256')
log <- function(...) cat(format(Sys.time(), '%F %T'), ..., '\n')

if (stage == 'axis') {
  r2e <- read.csv(file.path(R2, 'edge_age_effects_gam.csv'))
  stopifnot(nrow(r2e) == 105, all(r2e$roi_i == E$organ_1), all(r2e$roi_j == E$organ_2), all(r2e$edge_index == E$edge_index))
  stopifnot(all(r2e$status == 'ok'), length(unique(r2e$age_low)) == 1, length(unique(r2e$age_high)) == 1)
  lo <- r2e$age_low[1]; hi <- r2e$age_high[1]
  stopifnot(lo == 41, hi == 68)  # sensitivity_extreme_scans: endpoints fixed to the original 41/68 (not re-estimated)
  models <- readRDS(file.path(R2, 'gam_models.rds'))
  stopifnot(length(models) == 105)
  d <- inp$sm; d <- add_bmi5(d, bmi_mean)
  prov_checks <- list(); reuse <- list()
  for (e in seq_len(ne)) {
    f <- models[[as.character(e - 1)]]; mf <- f$model
    stopifnot(nrow(mf) == nrow(d))
    y_diff <- max(abs(mf$y - inp$Wm[, e])); age_diff <- max(abs(mf$age - d$age))
    bmic_diff <- max(abs(mf$BMI_c - (d$BMI - bmi_mean))); male_diff <- max(abs(mf$male - d$male))
    fstr <- paste(deparse(formula(f)), collapse = '')
    nd <- data.frame(age = c(lo, hi), male = mean(d$male), BMI_c = 0)
    Xp <- predict(f, nd, type = 'lpmatrix'); L <- Xp[2, ] - Xp[1, ]
    delta <- sum(L * coef(f)); sig <- sd(inp$Wm[, e])
    pt <- summary(f)$p.table
    reuse[[e]] <- data.frame(edge_index = e - 1, a_raw = delta, sigma = sig,
      bmi_c_coef = pt['BMI_c', 'Estimate'], bmi_c_se = pt['BMI_c', 'Std. Error'], bmi_c_p = pt['BMI_c', 'Pr(>|t|)'],
      method = f$method, family = f$family$family, k = f$smooth[[1]]$bs.dim, bs = class(f$smooth[[1]])[1])
    prov_checks[[e]] <- data.frame(edge_index = e - 1, y_maxdiff = y_diff, age_maxdiff = age_diff, BMI_c_maxdiff = bmic_diff,
      male_maxdiff = male_diff, formula = fstr, delta_raw_vs_R2 = abs(delta - r2e$delta_raw[e]),
      delta_std_vs_R2 = abs(delta / sig - r2e$delta_std[e]))
  }
  ru <- do.call(rbind, reuse); pc <- do.call(rbind, prov_checks)
  stopifnot(all(pc$y_maxdiff == 0), all(pc$age_maxdiff == 0), all(pc$BMI_c_maxdiff < 1e-10), all(pc$male_maxdiff == 0),
            all(pc$delta_raw_vs_R2 < 1e-10), all(pc$delta_std_vs_R2 < 1e-9), all(ru$method == 'REML'), all(ru$k == 6))
  if (any(ru$sigma < TOL$sd_min)) stop('Near-zero edge SD: axis not estimable as 105-edge axis')
  a <- ru$a_raw / ru$sigma; na <- sqrt(sum(a^2))
  if (na < TOL$axis_norm_min) stop('Age axis norm ~0: primary analysis not estimable')
  A <- a / na
  ax <- data.frame(E[, c('edge_index', 'edge_id', 'organ_1', 'organ_2', 'display', 'involves_fat')],
    age_low = lo, age_high = hi, a_raw = ru$a_raw, sigma = ru$sigma, a = a, A = A, norm_a = na,
    R2_delta_std = r2e$delta_std, R2_q_age = r2e$q_age, R2_edf = r2e$edf)
  write.csv(ax, file.path(run, '02_age_axis', 'frozen_age_axis.csv'), row.names = FALSE)
  write.csv(pc, file.path(run, '02_age_axis', 'R2_reuse_consistency_checks.csv'), row.names = FALSE)
  # Refit with the R5 parameterisation (BMI5) to verify equivalence and obtain diagnostics + 30->70 contrast
  log('Refitting PET/MRI 105 edges with R5 parameterisation for verification/diagnostics')
  eps <- list(c4168 = c(lo, hi), c3070 = c(30, 70))
  fm <- fit_edges_full(d, inp$Wm, RHS$PETMRI, eps, E$edge_id)
  saveRDS(fm$models, file.path(run, '03_edge_effects', 'gam_models_PETMRI_R5refit.rds'))
  t <- fm$tab
  ref_chk <- data.frame(edge_index = E$edge_index, bmi5_reuse = 5 * ru$bmi_c_coef, bmi5_refit = t$bmi5_raw,
    abs_diff = abs(5 * ru$bmi_c_coef - t$bmi5_raw), rel_diff = abs(5 * ru$bmi_c_coef - t$bmi5_raw) / abs(t$bmi5_raw),
    contrast_reuse = ru$a_raw, contrast_refit = t$contrast_raw_c4168, contrast_abs_diff = abs(ru$a_raw - t$contrast_raw_c4168))
  write.csv(ref_chk, file.path(run, '02_age_axis', 'R5_refit_vs_R2_model_check.csv'), row.names = FALSE)
  # Primary PET/MRI BMI effect: reused R2 models (coefficient of BMI_c x 5, applied once)
  out <- data.frame(E[, c('edge_index', 'edge_id', 'organ_1', 'organ_2', 'display', 'involves_fat')], cohort = 'PETMRI', n = nrow(d),
    source = 'R2 gam_models.rds (BMI_c coefficient x5, applied once)',
    bmi5_raw = 5 * ru$bmi_c_coef, bmi5_se_raw = 5 * ru$bmi_c_se,
    bmi5_ci_low_raw = 5 * (ru$bmi_c_coef - 1.96 * ru$bmi_c_se), bmi5_ci_high_raw = 5 * (ru$bmi_c_coef + 1.96 * ru$bmi_c_se),
    sigma_discovery = ru$sigma)
  out$D_std <- out$bmi5_raw / ru$sigma; out$D_ci_low <- out$bmi5_ci_low_raw / ru$sigma; out$D_ci_high <- out$bmi5_ci_high_raw / ru$sigma
  out$p_BMI <- ru$bmi_c_p; out$q_BMI <- p.adjust(out$p_BMI, 'BH')
  out$age_contrast_raw <- ru$a_raw; out$age_contrast_std <- a; out$age_contrast_se_raw <- t$contrast_se_c4168
  out$age_contrast_30_70_raw <- t$contrast_raw_c3070; out$age_contrast_30_70_std <- t$contrast_raw_c3070 / ru$sigma
  out$p_age <- r2e$p_age; out$q_age <- p.adjust(out$p_age, 'BH'); out$edf <- r2e$edf
  out$converged <- r2e$converged; out$k_index <- r2e$k_index; out$k_p <- r2e$k_p
  out$basis_check_flag <- r2e$k_index < 1 & r2e$k_p < 0.05
  for (v in c('design_rank', 'design_cols', 'concurvity_age_worst', 'cooks_max', 'n_cooks_gt_4_over_n', 'hat_max', 'resid_skew', 'resid_exkurt')) out[[v]] <- t[[v]]
  write.csv(out, file.path(run, '03_edge_effects', 'edge_effects_PETMRI.csv'), row.names = FALSE)
  # 30->70 sensitivity axis (pre-specified supplementary)
  a37 <- t$contrast_raw_c3070 / ru$sigma
  write.csv(data.frame(E[, c('edge_index', 'edge_id')], age_low = 30, age_high = 70, a_raw = t$contrast_raw_c3070, sigma = ru$sigma, a = a37, A = unitv(a37)),
            file.path(run, '02_age_axis', 'sensitivity_age_axis_30_70.csv'), row.names = FALSE)
  # design rank / collinearity audit (both cohorts; covariates only, no outcomes)
  vif <- function(X) { X <- as.data.frame(X); sapply(names(X), function(v) { r2 <- summary(lm(X[[v]] ~ ., data = X[, setdiff(names(X), v), drop = FALSE]))$r.squared; 1 / (1 - r2) }) }
  sc <- add_bmi5(inp$sc, bmi_mean); sc$scanner_uMI550 <- as.numeric(sc$scanner == 'uMI 550')
  da <- rbind(
    data.frame(cohort = 'PETMRI', model = 'age+male+BMI5', rank = qr(model.matrix(~ age + male + BMI5, d))$rank, ncol = 4),
    data.frame(cohort = 'PETCT', model = 'age+male+BMI5+scanner', rank = qr(model.matrix(~ age + male + BMI5 + factor(scanner), sc))$rank, ncol = 5),
    data.frame(cohort = 'PETCT', model = 'age+male+BMI5+recon', rank = qr(model.matrix(~ age + male + BMI5 + factor(recon), sc))$rank, ncol = 6),
    data.frame(cohort = 'PETCT', model = 'age+male+BMI5+scanner+recon (nested; NOT used)', rank = qr(model.matrix(~ age + male + BMI5 + factor(scanner) + factor(recon), sc))$rank, ncol = 7),
    data.frame(cohort = 'PETMRI', model = 'age+male+BMI5+uptake+dose', rank = qr(model.matrix(~ age + male + BMI5 + uptake_min + dose_MBq, d))$rank, ncol = 6),
    data.frame(cohort = 'PETCT', model = 'age+male+BMI5+scanner+uptake+dose', rank = qr(model.matrix(~ age + male + BMI5 + factor(scanner) + uptake_min + dose_MBq, sc))$rank, ncol = 7))
  v1 <- vif(d[, c('age', 'male', 'BMI5', 'uptake_min', 'dose_MBq')]); v2 <- vif(sc[, c('age', 'male', 'BMI5', 'scanner_uMI550', 'uptake_min', 'dose_MBq')])
  write.csv(da, file.path(run, '00_QC', 'design_rank_audit.csv'), row.names = FALSE)
  write.csv(rbind(data.frame(cohort = 'PETMRI', variable = names(v1), VIF = v1), data.frame(cohort = 'PETCT', variable = names(v2), VIF = v2)),
            file.path(run, '00_QC', 'collinearity_VIF.csv'), row.names = FALSE)
  write.csv(as.data.frame(table(scanner = sc$scanner, recon = sc$recon)), file.path(run, '00_QC', 'scanner_reconstruction_nesting.csv'), row.names = FALSE)
  prov <- list(source = 'Reused completed R2 GAM (not re-run): age_effects_gam_4e059e9499d4',
    R2_dir = R2, R2_config = fromJSON(file.path(R2, 'config.json')),
    R2_file_sha256 = sapply(c('edge_age_effects_gam.csv', 'gam_models.rds', 'gam_statistics.csv', 'analysis_subjects.csv', 'config.json', 'gam_predictions.csv'), function(x) sha(file.path(R2, x))),
    model = "connectivity ~ s(age, bs='cr', k=6) + male + BMI_centered; gaussian identity; REML; n=870",
    endpoints = c(age_low = lo, age_high = hi), endpoint_definition = 'discovery P10/P90 of age (R2 frozen numeric values), reused for PET/CT',
    sigma_definition = 'sample SD (ddof=1) of each edge W over the 870 R2 subjects (identical to R2 delta_std denominator)',
    a_definition = 'a_e = [f(68)-f(41)]/sigma_e = R2 delta_std', A_definition = 'A = a/||a||, all 105 edges, no selection',
    norm_a = na, direction = 'positive = from younger (41) to older (68)',
    checks = list(max_y_diff = max(pc$y_maxdiff), max_delta_raw_diff = max(pc$delta_raw_vs_R2), max_delta_std_diff = max(pc$delta_std_vs_R2),
                  refit_bmi5_max_rel_diff = max(ref_chk$rel_diff), refit_contrast_max_abs_diff = max(ref_chk$contrast_abs_diff)),
    frozen_utc = format(Sys.time(), tz = 'UTC', usetz = TRUE),
    frozen_age_axis_sha256 = sha(file.path(run, '02_age_axis', 'frozen_age_axis.csv')),
    PETCT_BMI_effects_read_before_freeze = FALSE)
  write_json(prov, file.path(run, '02_age_axis', 'age_axis_provenance.json'), auto_unbox = TRUE, pretty = TRUE, digits = NA)
  log('Axis frozen. ||a|| =', na, ' refit max rel diff BMI5 =', max(ref_chk$rel_diff))
}

if (stage == 'edges') {
  prov <- fromJSON(file.path(run, '02_age_axis', 'age_axis_provenance.json'))
  stopifnot(prov$frozen_age_axis_sha256 == sha(file.path(run, '02_age_axis', 'frozen_age_axis.csv')))
  ax <- read.csv(file.path(run, '02_age_axis', 'frozen_age_axis.csv'))
  lo <- ax$age_low[1]; hi <- ax$age_high[1]; sig <- ax$sigma; A <- ax$A
  sc <- add_bmi5(inp$sc, bmi_mean)
  log('Fitting PET/CT 105 edges')
  fc <- fit_edges_full(sc, inp$Wc, RHS$PETCT, list(c4168 = c(lo, hi), c3070 = c(30, 70)), E$edge_id)
  saveRDS(fc$models, file.path(run, '03_edge_effects', 'gam_models_PETCT.rds'))
  t <- fc$tab
  out <- data.frame(E[, c('edge_index', 'edge_id', 'organ_1', 'organ_2', 'display', 'involves_fat')], cohort = 'PETCT', n = nrow(sc),
    source = 'R5 new fit: W ~ s(age,cr,k=6)+male+BMI5+factor(scanner), REML',
    bmi5_raw = t$bmi5_raw, bmi5_se_raw = t$bmi5_se, bmi5_ci_low_raw = t$bmi5_ci_low_raw, bmi5_ci_high_raw = t$bmi5_ci_high_raw,
    sigma_discovery = sig)
  out$D_std <- out$bmi5_raw / sig; out$D_ci_low <- out$bmi5_ci_low_raw / sig; out$D_ci_high <- out$bmi5_ci_high_raw / sig
  out$p_BMI <- t$p_BMI; out$q_BMI <- t$q_BMI
  out$age_contrast_raw <- t$contrast_raw_c4168; out$age_contrast_std <- t$contrast_raw_c4168 / sig; out$age_contrast_se_raw <- t$contrast_se_c4168
  out$age_contrast_30_70_raw <- t$contrast_raw_c3070; out$age_contrast_30_70_std <- t$contrast_raw_c3070 / sig
  out$p_age <- t$p_age; out$q_age <- t$q_age; out$edf <- t$edf; out$converged <- t$converged
  out$k_index <- t$k_index; out$k_p <- t$k_p; out$basis_check_flag <- t$k_index < 1 & t$k_p < 0.05
  for (v in c('design_rank', 'design_cols', 'concurvity_age_worst', 'cooks_max', 'n_cooks_gt_4_over_n', 'hat_max', 'resid_skew', 'resid_exkurt', 'outer_conv')) out[[v]] <- t[[v]]
  out$sd_PETCT_own <- t$sd_y
  write.csv(out, file.path(run, '03_edge_effects', 'edge_effects_PETCT.csv'), row.names = FALSE)

  em <- read.csv(file.path(run, '03_edge_effects', 'edge_effects_PETMRI.csv'))
  ps <- list(); oc <- list(); ec <- list()
  for (co in c('PETMRI', 'PETCT')) {
    D <- if (co == 'PETMRI') em$D_std else out$D_std; n <- if (co == 'PETMRI') nrow(inp$sm) else nrow(sc)
    g <- decompose(A, D, ni, nj)
    ps[[co]] <- data.frame(cohort = co, n = n, axis = 'frozen PET/MRI A (41->68)', c = g$c, cosine = g$cosine, aligned_energy_fraction = g$fraction,
      norm_D = g$normD, norm_R = g$normR, n_edges = length(D), n_same_direction_edges = sum(g$edge_contrib > 0),
      n_opposite_direction_edges = sum(g$edge_contrib < 0), n_q_BMI_lt_0.05 = sum((if (co == 'PETMRI') em$q_BMI else out$q_BMI) < .05),
      chk_normA = g$checks[['normA']], chk_dotAR = g$checks[['dotAR']], chk_recon = g$checks[['recon']], chk_energy = g$checks[['energy']],
      chk_sum_edge = g$checks[['sum_edge']], chk_sum_organ = g$checks[['sum_organ']])
    oc[[co]] <- data.frame(cohort = co, organ = nodes, display = unlist(cfg$display_names[nodes]), organ_contribution = g$organ_contrib)
    ec[[co]] <- data.frame(cohort = co, E[, c('edge_index', 'edge_id', 'organ_1', 'organ_2', 'display', 'involves_fat')], A = A, D_std = D,
      edge_signed_contribution = g$edge_contrib, R_orthogonal = g$R)
  }
  ps <- do.call(rbind, ps)
  tol_ok <- with(ps, abs(chk_normA - 1) < TOL$identity_abs & abs(chk_dotAR) < TOL$identity_abs & chk_recon < TOL$identity_abs &
                   abs(chk_energy) < TOL$identity_abs & abs(chk_sum_edge) < TOL$identity_abs & abs(chk_sum_organ) < TOL$identity_abs)
  ps$identities_pass <- tol_ok
  write.csv(ps, file.path(run, '04_projection', 'projection_summary.csv'), row.names = FALSE)
  write.csv(do.call(rbind, oc), file.path(run, '04_projection', 'organ_contributions.csv'), row.names = FALSE)
  write.csv(do.call(rbind, ec), file.path(run, '04_projection', 'edge_contributions.csv'), row.names = FALSE)
  # age-axis cross-platform correspondence (CT axis used only here / exploratory)
  aCT <- out$age_contrast_std; aM <- ax$a
  cc <- data.frame(comparison = 'a_PETCT vs a_PETMRI (41->68, discovery sigma)', n_edges = 105,
    cosine = sum(aCT * aM) / sqrt(sum(aCT^2) * sum(aM^2)), pearson = cor(aCT, aM), spearman = cor(aCT, aM, method = 'spearman'),
    norm_a_PETCT = sqrt(sum(aCT^2)), norm_a_PETMRI = sqrt(sum(aM^2)), projection_aCT_on_A = sum(aCT * A),
    n_sign_agree = sum(sign(aCT) == sign(aM)))
  write.csv(cc, file.path(run, '04_projection', 'age_axis_crossplatform.csv'), row.names = FALSE)
  print(ps[, 1:9]); print(cc)
  if (!all(tol_ok)) stop('Projection identities failed')
}
