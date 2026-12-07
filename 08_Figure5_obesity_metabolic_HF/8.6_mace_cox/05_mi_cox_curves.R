# DESCRIPTIVE display for Figure 5f (user request 2026-11-24: "f图能直接做成cox吗？"). No new model, no new test:
# the locked amendment-1 model coxph(Surv(time, MACE) ~ burden) (burden linear) is refitted in each of the m = 100 saved
# imputations, and the model-predicted cumulative hazard H_b(t) for burden = 0, 1, 2 is pooled on the log scale by Rubin's rules
# (within variance from survfit.coxph std.err: var(log H) = (se_H / H)^2). Cumulative MACE = 1 - exp(-H), 95% CI back-transformed.
suppressPackageStartupMessages({library(survival); library(data.table)})
HB <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'; RS <- file.path(HB, 'two_burden_bnp/results')
o <- fread(file.path(HB, 'amendment2_reseg/results/intermediate/az_outcomes.csv'))
m <- fread(file.path(HB, 'hf_ageing_branches/results/hf_measures.csv'))[, .(id, age)]
cv <- fread(file.path(HB, 'two_burden_bnp/data/clinical_verified.csv'))[, .(id, BNP)]
a <- merge(merge(m, cv, by = 'id'), o, by.x = 'id', by.y = 'AZ_ID'); stopifnot(nrow(a) == 122, sum(a$MACE) == 16)
a[, `:=`(log_BNP = log(BNP), old = as.integer(age >= 60))]
imp <- readRDS(file.path(RS, 'mi_imputed_matrix.rds')); stopifnot(identical(rownames(imp), a[is.na(log_BNP), id]))
med <- median(a$log_BNP, na.rm = TRUE); M <- ncol(imp); grid <- 1:600
nd <- data.frame(burden = 0:2)
Q <- U <- array(NA_real_, c(M, 3, length(grid))); beta <- numeric(M)
for (k in seq_len(M)) {
  d <- copy(a); d[is.na(log_BNP), log_BNP := imp[, k]]; d[, burden := old + as.integer(log_BNP >= med)]
  f <- coxph(Surv(time, MACE) ~ burden, data = d); beta[k] <- coef(f)
  s <- survfit(f, newdata = nd)
  for (b in 1:3) {
    H <- stepfun(s$time, c(0, s$cumhaz[, b]))(grid); se <- stepfun(s$time, c(NA, s$std.err[, b]))(grid)
    ok <- H > 0; Q[k, b, ok] <- log(H[ok]); U[k, b, ok] <- (se[ok] / H[ok])^2
  }
}
stopifnot(abs(exp(mean(beta)) - fread(file.path(RS, 'mi_cox_pooled.csv'))[model == 'burden', HR]) < 1e-8)
out <- rbindlist(lapply(1:3, function(b) {
  qb <- colMeans(Q[, b, ]); ub <- colMeans(U[, b, ]); bb <- apply(Q[, b, ], 2, var); tt <- ub + (1 + 1 / M) * bb
  data.table(burden = b - 1, time = grid, cum_mace = 1 - exp(-exp(qb)),
             lo = 1 - exp(-exp(qb - 1.96 * sqrt(tt))), hi = 1 - exp(-exp(qb + 1.96 * sqrt(tt))))
}))
out <- rbind(data.table(burden = 0:2, time = 0, cum_mace = 0, lo = 0, hi = 0), out)
fwrite(out, file.path(RS, 'mi_cox_curves_burden.csv'))
print(out[time %in% c(30, 180, 365, 600)], digits = 3); cat('done\n')
