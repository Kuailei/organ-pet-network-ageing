# DESCRIPTIVE restatement for Figure 5f bar display (user 2026-11-24). No new model: a linear combination of the locked amendment-1
# main model coxph(Surv(time, MACE) ~ age10 + b): "both" = age +10 y AND log BNP +1 SD, log HR = b_age + b_bnp,
# var = v_age + v_bnp + 2 cov, pooled over the m = 100 saved imputations by Rubin's rules (Barnard-Rubin df, dfcom = 122 - 2).
suppressPackageStartupMessages({library(survival); library(data.table)})
HB <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'; RS <- file.path(HB, 'two_burden_bnp/results')
o <- fread(file.path(HB, 'amendment2_reseg/results/intermediate/az_outcomes.csv'))
m <- fread(file.path(HB, 'hf_ageing_branches/results/hf_measures.csv'))[, .(id, age)]
cv <- fread(file.path(HB, 'two_burden_bnp/data/clinical_verified.csv'))[, .(id, BNP)]
a <- merge(merge(m, cv, by = 'id'), o, by.x = 'id', by.y = 'AZ_ID'); stopifnot(nrow(a) == 122, sum(a$MACE) == 16)
a[, `:=`(log_BNP = log(BNP), age10 = age / 10)]
imp <- readRDS(file.path(RS, 'mi_imputed_matrix.rds')); stopifnot(identical(rownames(imp), a[is.na(log_BNP), id]))
mu <- mean(a$log_BNP, na.rm = TRUE); sdv <- sd(a$log_BNP, na.rm = TRUE); M <- ncol(imp)
L <- list(age = c(1, 0), bnp = c(0, 1), both = c(1, 1))
est <- rbindlist(lapply(seq_len(M), function(k) {
  d <- copy(a); d[is.na(log_BNP), log_BNP := imp[, k]]; d[, b := (log_BNP - mu) / sdv]
  f <- coxph(Surv(time, MACE) ~ age10 + b, data = d); V <- vcov(f); cf <- coef(f)
  rbindlist(lapply(names(L), function(nm) data.table(contrast = nm, k = k, q = sum(L[[nm]] * cf), u = drop(t(L[[nm]]) %*% V %*% L[[nm]]))))
}))
pool <- est[, {
  qb <- mean(q); ub <- mean(u); bb <- var(q); tt <- ub + (1 + 1 / M) * bb; lam <- (1 + 1 / M) * bb / tt
  dfcom <- 120; nu_old <- (M - 1) / lam^2; nu_obs <- (dfcom + 1) / (dfcom + 3) * dfcom * (1 - lam); nu <- nu_old * nu_obs / (nu_old + nu_obs)
  se <- sqrt(tt); tq <- qt(.975, nu)
  .(HR = exp(qb), lo = exp(qb - tq * se), hi = exp(qb + tq * se), P = 2 * pt(-abs(qb / se), nu), df = nu)
}, by = contrast]
pm <- fread(file.path(RS, 'mi_cox_pooled.csv'))[model == 'main']
stopifnot(abs(pool[contrast == 'age', HR] - pm[term == 'age10', HR]) < 1e-8, abs(pool[contrast == 'bnp', lo] - pm[term == 'b', lo]) < 1e-8)
print(pool, digits = 4); fwrite(pool, file.path(RS, 'mi_combined_hr.csv')); cat('done\n')
