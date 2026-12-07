# DESCRIPTIVE display for Figure 5f (user 2026-11-24: the figure must reflect the Cox HRs for age and log BNP). No new model, no test:
# the locked amendment-1 main model coxph(Surv(time, MACE) ~ age10 + b) is refitted in each of the m = 100 saved imputations and
# the predicted cumulative hazard is pooled on the log scale by Rubin's rules (as 05_mi_cox_curves.R) for 4 profiles chosen one
# model unit apart: age 55 vs 65 y (10 y = HR for age) x log BNP mean -0.5 SD vs +0.5 SD (1 SD = HR for BNP).
suppressPackageStartupMessages({library(survival); library(data.table)})
HB <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'; RS <- file.path(HB, 'two_burden_bnp/results')
o <- fread(file.path(HB, 'amendment2_reseg/results/intermediate/az_outcomes.csv'))
m <- fread(file.path(HB, 'hf_ageing_branches/results/hf_measures.csv'))[, .(id, age)]
cv <- fread(file.path(HB, 'two_burden_bnp/data/clinical_verified.csv'))[, .(id, BNP)]
a <- merge(merge(m, cv, by = 'id'), o, by.x = 'id', by.y = 'AZ_ID'); stopifnot(nrow(a) == 122, sum(a$MACE) == 16)
a[, `:=`(log_BNP = log(BNP), age10 = age / 10)]
imp <- readRDS(file.path(RS, 'mi_imputed_matrix.rds')); stopifnot(identical(rownames(imp), a[is.na(log_BNP), id]))
mu <- mean(a$log_BNP, na.rm = TRUE); sdv <- sd(a$log_BNP, na.rm = TRUE); M <- ncol(imp); grid <- 1:600
nd <- data.frame(age10 = c(5.5, 5.5, 6.5, 6.5), b = c(-0.5, 0.5, -0.5, 0.5))
prof <- data.table(profile = 1:4, age = nd$age10 * 10, bnp_sd = nd$b, BNP_pgml = round(exp(mu + nd$b * sdv)))
Q <- U <- array(NA_real_, c(M, 4, length(grid))); cf <- matrix(NA_real_, M, 2)
for (k in seq_len(M)) {
  d <- copy(a); d[is.na(log_BNP), log_BNP := imp[, k]]; d[, b := (log_BNP - mu) / sdv]
  f <- coxph(Surv(time, MACE) ~ age10 + b, data = d); cf[k, ] <- coef(f)
  s <- survfit(f, newdata = nd)
  for (j in 1:4) {
    H <- stepfun(s$time, c(0, s$cumhaz[, j]))(grid); se <- stepfun(s$time, c(NA, s$std.err[, j]))(grid)
    ok <- H > 0; Q[k, j, ok] <- log(H[ok]); U[k, j, ok] <- (se[ok] / H[ok])^2
  }
}
pm <- fread(file.path(RS, 'mi_cox_pooled.csv'))[model == 'main']
stopifnot(abs(exp(colMeans(cf)) - pm[match(c('age10', 'b'), term), HR]) < 1e-8)
out <- rbindlist(lapply(1:4, function(j) {
  qb <- colMeans(Q[, j, ]); tt <- colMeans(U[, j, ]) + (1 + 1 / M) * apply(Q[, j, ], 2, var)
  data.table(profile = j, time = grid, cum_mace = 1 - exp(-exp(qb)), lo = 1 - exp(-exp(qb - 1.96 * sqrt(tt))), hi = 1 - exp(-exp(qb + 1.96 * sqrt(tt))))
}))
out <- merge(prof, rbind(data.table(profile = 1:4, time = 0, cum_mace = 0, lo = 0, hi = 0), out), by = 'profile')
fwrite(out, file.path(RS, 'mi_cox_profiles.csv'))
nr <- data.table(time = c(0, 200, 400, 600)); nr[, n_risk := sapply(time, function(t) sum(a$time >= t))]; fwrite(nr, file.path(RS, 'cohort_risk.csv'))
print(prof); print(out[time %in% c(365, 600), .(profile, age, BNP_pgml, time, cum_mace = round(cum_mace, 3))]); print(nr); cat('done\n')
