# POST HOC (not in PLAN.md; written 2026-11-24 after the results were known, in answer to "why is cos only 0.40-0.67?").
# Estimation noise inflates ||a|| and pulls cos towards 0. E||a_hat||^2 = ||a||^2 + sum_e Var(a_e), so
# noise-corrected cos = (a_disc . a_coh) / sqrt((||a_disc||^2 - sum v_disc) * (||a_coh||^2 - sum v_coh)),
# and the expected observed cos if the true direction were exactly A is sqrt(R_disc * R_coh), R = 1 - sum v / ||a||^2.
# Var(a_e): mgcv lpmatrix with the unconditional covariance Vc (the discovery GAM also used it); discovery from its 95% CIs.
suppressPackageStartupMessages({library(mgcv); library(data.table)})
HB <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'; OUT <- file.path(HB, 'within_age_direction')
E7 <- '/mnt/HDD_1/HDD2_users/hanfei/age/sensitivity_extreme_scans/runs/33be5720fd2d'
ax <- fread(file.path(HB, 'results/A78_axis.csv')); EDGE <- ax$edge_id
fz <- fread(file.path(E7, '03_R5/E7/02_age_axis/frozen_age_axis.csv'))[match(EDGE, edge_id)]
SIG <- fz$sigma
st <- fread(file.path(E7, '02_fig1_edge_gam/E7/edge_age_effects_gam.csv'))[, edge_id := paste(roi_i, roi_j, sep = '__')][match(EDGE, edge_id)]
stopifnot(!anyNA(st$delta_std), max(abs(st$delta_std - fz$a)) < 1e-12)
a_d <- st$delta_std; v_d <- ((st$delta_ci_high - st$delta_ci_low) / (2 * qnorm(.975)))^2
sc <- fread(file.path(E7, '03_R5/E7/01_inputs/subjects_PETCT.csv'), colClasses = list(character = 'PID'))
H <- fread(file.path(HB, 'amendment2_reseg/results/intermediate/partB_healthy_W.csv')); H[, scanner := factor(sc$scanner)]
dat <- list(HFrEF = fread(file.path(HB, 'nicms/results/hf_W.csv')), NICMS = fread(file.path(HB, 'nicms/results/nicms_W.csv')), healthy = H)
fit_var <- function(d, coh) {
  rhs <- paste0('s(age, bs = "cr", k = 6) + male', if (coh == 'healthy') ' + scanner' else '')
  nd <- data.frame(age = c(41, 68), male = 0); if (coh == 'healthy') nd$scanner <- factor(levels(d$scanner)[1], levels = levels(d$scanner))
  t(sapply(seq_along(EDGE), function(i) {
    df <- data.frame(d[, c('age', 'male', if (coh == 'healthy') 'scanner'), with = FALSE], y = d[[EDGE[i]]])
    f <- gam(as.formula(paste('y ~', rhs)), data = df, method = 'REML'); X <- predict(f, nd, type = 'lpmatrix'); x <- X[2, ] - X[1, ]
    c(a = sum(x * coef(f)) / SIG[i], v = drop(t(x) %*% vcov(f, unconditional = TRUE) %*% x) / SIG[i]^2) }))
}
R_d <- 1 - sum(v_d) / sum(a_d^2)
res <- rbindlist(lapply(names(dat), function(k) {
  m <- fit_var(dat[[k]], k); a <- m[, 'a']; v <- m[, 'v']; R_c <- 1 - sum(v) / sum(a^2)
  data.table(cohort = k, n = nrow(dat[[k]]), norm_a = sqrt(sum(a^2)), noise_sq = sum(v), signal_share_R = R_c,
             cos_obs = sum(ax$A * a) / sqrt(sum(a^2)), cos_ceiling_if_identical = sqrt(R_d * R_c),
             cos_noise_corrected = sum(a_d * a) / sqrt((sum(a_d^2) - sum(v_d)) * (sum(a^2) - sum(v)))) }))
res[, discovery_R := R_d]
fwrite(res, file.path(OUT, 'results/posthoc_noise_ceiling.csv')); print(res, digits = 3)
cat('discovery (PET/MRI, n = 863): ||a|| =', round(sqrt(sum(a_d^2)), 3), '; noise sum =', round(sum(v_d), 3), '; R =', round(R_d, 3), '\n')
