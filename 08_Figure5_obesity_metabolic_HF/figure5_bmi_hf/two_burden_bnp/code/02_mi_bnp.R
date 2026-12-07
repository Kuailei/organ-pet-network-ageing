# Amendment 1 (PLAN_amendment1.md, locked 2026-11-24; sha256 in PLAN.lock). missing-data handling; MAIN analysis (user decision 2026-11-24), complete cases = sensitivity:
# multiple imputation of log BNP for 6 HFrEF patients (Bayesian normal regression, as mice 'norm'), m = 100, Rubin's rules.
suppressPackageStartupMessages({library(survival); library(data.table)})
HB <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'; OUT <- file.path(HB, 'two_burden_bnp'); RS <- file.path(OUT, 'results')
SEED <- 20261124; M <- 100
o <- fread(file.path(HB, 'amendment2_reseg/results/intermediate/az_outcomes.csv'))
m <- fread(file.path(HB, 'hf_ageing_branches/results/hf_measures.csv'))
# data revision 2026-11-24: clinical values from the user-verified 心衰安贞.xlsx (code/00_clinical_verified.py); BNP changed for AZ075 (184 -> 284) and AZ025 (87 -> 287); upload of 15:32
cv <- fread(file.path(HB, 'two_burden_bnp/data/clinical_verified.csv'))
m <- merge(m[, !c('BNP', 'NYHA', 'hsCRP', 'monocytes', 'eGFR', 'albumin', 'log_BNP', 'log_hsCRP')], cv[, .(id, BNP, NYHA, hsCRP, monocytes, eGFR, albumin)], by = 'id')
m[, `:=`(log_BNP = log(BNP), log_hsCRP = log(hsCRP))]; stopifnot(nrow(m) == 122)
a <- merge(m[, .(id, age, male, BNP, log_BNP, NYHA, log_hsCRP)], o, by.x = 'id', by.y = 'AZ_ID')
stopifnot(nrow(a) == 122, sum(a$MACE) == 16, sum(is.na(a$log_BNP)) == 6,
          !anyNA(a[, .(age, male, NYHA, log_hsCRP, MACE, time)]))
# Nelson-Aalen cumulative hazard at each person's own time
na <- survfit(Surv(time, MACE) ~ 1, data = a)
a[, H := stepfun(na$time, c(0, na$cumhaz))(time)]
a[, `:=`(age10 = age / 10, old = as.integer(age >= 60))]
obs <- !is.na(a$log_BNP); mu <- mean(a$log_BNP[obs]); sdv <- sd(a$log_BNP[obs]); med <- median(a$log_BNP[obs])
X <- model.matrix(~ age + male + NYHA + log_hsCRP + MACE + H, data = a)
Xo <- X[obs, ]; yo <- a$log_BNP[obs]; Xm <- X[!obs, , drop = FALSE]
fit <- lm.fit(Xo, yo); bhat <- fit$coefficients; df_res <- nrow(Xo) - ncol(Xo); rss <- sum(fit$residuals^2)
XtXi <- chol2inv(qr.R(qr(Xo)))
cat('imputation model R2', 1 - rss / sum((yo - mean(yo))^2), '\n'); print(round(bhat, 3))
set.seed(SEED)
imp <- matrix(NA_real_, sum(!obs), M, dimnames = list(a$id[!obs], NULL))
for (k in seq_len(M)) {
  s2 <- rss / rchisq(1, df_res)
  bs <- bhat + drop(t(chol(s2 * XtXi)) %*% rnorm(length(bhat)))
  imp[, k] <- drop(Xm %*% bs) + rnorm(nrow(Xm), 0, sqrt(s2))
}
# per-imputation analysis
fm <- list(main = Surv(time, MACE) ~ age10 + b, burden = Surv(time, MACE) ~ burden, interaction = Surv(time, MACE) ~ age10 * b)
est <- list(); rates <- list(); cvals <- numeric(M)
for (k in seq_len(M)) {
  d <- copy(a); d[!obs, log_BNP := imp[, k]]
  d[, b := (log_BNP - mu) / sdv][, highB := as.integer(log_BNP >= med)][, burden := old + highB]
  for (nm in names(fm)) {
    f <- coxph(fm[[nm]], data = d)
    est[[length(est) + 1]] <- data.table(model = nm, term = names(coef(f)), k = k, q = coef(f), u = diag(vcov(f)), p = length(coef(f)))
    if (nm == 'main') cvals[k] <- f$concordance[['concordance']]
  }
  d[, grp := paste0(ifelse(old == 1, 'age >=60', 'age <60'), ' / ', ifelse(highB == 1, 'BNP high', 'BNP low'))]
  rates[[k]] <- rbind(d[, .(display = '2x2', group = grp, n = 1, events = MACE, py = time / 365.25)],
                      d[, .(display = 'burden', group = as.character(burden), n = 1, events = MACE, py = time / 365.25)])[
    , .(n = sum(n), events = sum(events), py = sum(py)), by = .(display, group)][, k := k]
}
est <- rbindlist(est)
pool <- est[, {
  qb <- mean(q); ub <- mean(u); bb <- var(q); tt <- ub + (1 + 1 / M) * bb
  lam <- (1 + 1 / M) * bb / tt; r <- (1 + 1 / M) * bb / ub
  dfcom <- 122 - p[1]; nu_old <- (M - 1) / lam^2; nu_obs <- (dfcom + 1) / (dfcom + 3) * dfcom * (1 - lam)
  nu <- nu_old * nu_obs / (nu_old + nu_obs); se <- sqrt(tt); tq <- qt(.975, nu)
  .(n = 122L, events = 16L, HR = exp(qb), lo = exp(qb - tq * se), hi = exp(qb + tq * se), P = 2 * pt(-abs(qb / se), nu),
    df = nu, fmi = (r + 2 / (nu + 3)) / (r + 1), between_var = bb, within_var = ub)
}, by = .(model, term)]
print(pool, digits = 3); fwrite(pool, file.path(RS, 'mi_cox_pooled.csv'))
rt <- rbindlist(rates)[, .(n = mean(n), events = mean(events), person_years = mean(py)), by = .(display, group)][
  , rate_per100py := 100 * events / person_years][order(display, group)]
rt <- rbind(rt, data.table(display = 'C (main, apparent, mean over imputations)', group = '', rate_per100py = mean(cvals)), fill = TRUE)
print(rt, digits = 3); fwrite(rt, file.path(RS, 'mi_rates.csv'))
iv <- data.table(id = rownames(imp), age = a$age[!obs], NYHA = a$NYHA[!obs], MACE = a$MACE[!obs],
                 BNP_imp_median = apply(exp(imp), 1, median), BNP_imp_q025 = apply(exp(imp), 1, quantile, .025),
                 BNP_imp_q975 = apply(exp(imp), 1, quantile, .975), share_highB = rowMeans(imp >= med))
print(iv, digits = 3); fwrite(iv, file.path(RS, 'mi_imputed_values.csv'))
saveRDS(imp, file.path(RS, 'mi_imputed_matrix.rds'))   # full m = 100 draws (AZ IDs only), for the descriptive panel f display
pm <- pool[model == 'main']; pb <- pool[model == 'burden']
h_a <- pm[term == 'age10', lo > 1]; h_b <- pm[term == 'b', lo > 1]; h_c <- h_a & h_b & pb$lo > 1
jd <- data.table(item = c('H14a-MI', 'H14b-MI', 'H14c-MI', 'H14a-c (PLAN.md, complete case)', 'wording', 'panel f'),
                 result = c(h_a, h_b, h_c, 'unchanged: not supported',
                            if (h_a) 'report complete-case AND MI results together; label MI as post hoc sensitivity' else 'keep PLAN.md wording',
                            'Extended Data per PLAN.md section 5 unless the user decides otherwise (record deviation)'))
print(jd); fwrite(jd, file.path(RS, 'mi_judgements.csv')); cat('done\n')
