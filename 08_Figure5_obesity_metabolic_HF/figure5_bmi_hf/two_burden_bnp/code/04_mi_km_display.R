# DESCRIPTIVE display for Figure 5f (user request 2026-11-24: "panel f shows the re-run multiple-imputation results").
# No new inference: uses the m = 100 imputations saved by 02_mi_bnp.R (amendment 1). For each imputation, burden = (age >= 60) +
# (log BNP >= observed median, as in amendment 1), KM cumulative MACE per burden group on a daily grid; curves and numbers at risk
# are averaged over imputations. Curves stop when the mean number at risk falls below 5.
suppressPackageStartupMessages({library(survival); library(data.table)})
HB <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'; RS <- file.path(HB, 'two_burden_bnp/results')
o <- fread(file.path(HB, 'amendment2_reseg/results/intermediate/az_outcomes.csv'))
m <- fread(file.path(HB, 'hf_ageing_branches/results/hf_measures.csv'))[, .(id, age)]
cv <- fread(file.path(HB, 'two_burden_bnp/data/clinical_verified.csv'))[, .(id, BNP)]
a <- merge(merge(m, cv, by = 'id'), o, by.x = 'id', by.y = 'AZ_ID'); stopifnot(nrow(a) == 122, sum(a$MACE) == 16)
a[, `:=`(log_BNP = log(BNP), old = as.integer(age >= 60))]
imp <- readRDS(file.path(RS, 'mi_imputed_matrix.rds')); stopifnot(identical(rownames(imp), a[is.na(log_BNP), id]))
med <- median(a$log_BNP, na.rm = TRUE); grid <- 0:max(a$time); M <- ncol(imp)
cum <- array(NA_real_, c(M, 3, length(grid))); nr <- cum
for (k in seq_len(M)) {
  d <- copy(a); d[is.na(log_BNP), log_BNP := imp[, k]]; d[, burden := old + as.integer(log_BNP >= med)]
  for (b in 0:2) {
    s <- survfit(Surv(time, MACE) ~ 1, data = d[burden == b])
    cum[k, b + 1, ] <- 1 - stepfun(s$time, c(1, s$surv))(grid)
    nr[k, b + 1, ] <- sapply(grid, function(t) sum(d[burden == b]$time >= t))
  }
}
out <- rbindlist(lapply(0:2, function(b) data.table(burden = b, time = grid, cum_mace = colMeans(cum[, b + 1, ]), n_risk_mean = colMeans(nr[, b + 1, ]))))
fwrite(out, file.path(RS, 'mi_km_burden.csv'))
rk <- out[time %in% c(0, 200, 400, 600), .(burden, time, n_risk = round(n_risk_mean))]; print(rk); fwrite(rk, file.path(RS, 'mi_km_burden_risk.csv'))
print(out[time %in% c(30, 180, 365, 600)], digits = 3); cat('done\n')
