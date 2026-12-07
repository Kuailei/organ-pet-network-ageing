# Amendment 2 (PLAN_amendment2.md, locked 2026-11-24; sha256 in PLAN.lock). POST HOC robustness of amendment 1:
# A) chained-equation (FCS) imputation with HF-related clinical variables; B) Monte Carlo (seed) error of amendment 1.
# Judgements stay with amendment 1.
suppressPackageStartupMessages({library(survival); library(data.table)})
HB <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'; RS <- file.path(HB, 'two_burden_bnp/results'); M <- 100
o <- fread(file.path(HB, 'amendment2_reseg/results/intermediate/az_outcomes.csv'))
m <- fread(file.path(HB, 'hf_ageing_branches/results/hf_measures.csv'))
# data revision 2026-11-24: clinical values from the user-verified 心衰安贞.xlsx (code/00_clinical_verified.py); BNP changed for AZ075 (184 -> 284) and AZ025 (87 -> 287); upload of 15:32
cv <- fread(file.path(HB, 'two_burden_bnp/data/clinical_verified.csv'))
m <- merge(m[, !c('BNP', 'NYHA', 'hsCRP', 'monocytes', 'eGFR', 'albumin', 'log_BNP', 'log_hsCRP')], cv[, .(id, BNP, NYHA, hsCRP, monocytes, eGFR, albumin)], by = 'id')
m[, `:=`(log_BNP = log(BNP), log_hsCRP = log(hsCRP))]; stopifnot(nrow(m) == 122)
a <- merge(m[, .(id, age, male, log_BNP, NYHA, log_hsCRP, eGFR, albumin, monocytes)], o, by.x = 'id', by.y = 'AZ_ID')
stopifnot(nrow(a) == 122, sum(a$MACE) == 16)
na <- survfit(Surv(time, MACE) ~ 1, data = a); a[, H := stepfun(na$time, c(0, na$cumhaz))(time)]
a[, `:=`(age10 = age / 10, old = as.integer(age >= 60))]
obsB <- !is.na(a$log_BNP); mu <- mean(a$log_BNP[obsB]); sdv <- sd(a$log_BNP[obsB]); med <- median(a$log_BNP[obsB])
print(sapply(a, function(v) sum(is.na(v)))[c('log_BNP', 'eGFR', 'albumin', 'monocytes')])
norm_draw <- function(y, X, obs) {  # Bayesian normal regression draw for the missing rows (as mice 'norm')
  Xo <- X[obs, , drop = FALSE]; f <- lm.fit(Xo, y[obs]); dfr <- nrow(Xo) - ncol(Xo)
  s2 <- sum(f$residuals^2) / rchisq(1, dfr); V <- chol2inv(qr.R(qr(Xo)))
  bs <- f$coefficients + drop(t(chol(s2 * V)) %*% rnorm(ncol(Xo)))
  drop(X[!obs, , drop = FALSE] %*% bs) + rnorm(sum(!obs), 0, sqrt(s2))
}
analyse <- function(lb) {  # per-imputation Cox fits on n = 122
  d <- copy(a); d[, log_BNP := lb]; d[, b := (log_BNP - mu) / sdv][, burden := old + as.integer(log_BNP >= med)]
  f1 <- coxph(Surv(time, MACE) ~ age10 + b, data = d); f2 <- coxph(Surv(time, MACE) ~ burden, data = d)
  rbind(data.table(model = 'main', term = c('age10', 'b'), q = unname(coef(f1)), u = unname(diag(vcov(f1))), p = 2),
        data.table(model = 'burden', term = 'burden', q = unname(coef(f2)), u = unname(diag(vcov(f2))), p = 1))
}
rubin <- function(est) est[, {
  qb <- mean(q); ub <- mean(u); bb <- var(q); tt <- ub + (1 + 1 / M) * bb; lam <- (1 + 1 / M) * bb / tt; r <- (1 + 1 / M) * bb / ub
  dfcom <- 122 - p[1]; nu_old <- (M - 1) / lam^2; nu_obs <- (dfcom + 1) / (dfcom + 3) * dfcom * (1 - lam)
  nu <- nu_old * nu_obs / (nu_old + nu_obs); se <- sqrt(tt); tq <- qt(.975, nu)
  .(HR = exp(qb), lo = exp(qb - tq * se), hi = exp(qb + tq * se), P = 2 * pt(-abs(qb / se), nu), df = nu, fmi = (r + 2 / (nu + 3)) / (r + 1))
}, by = .(model, term)]
# ---- A: FCS
vars <- c('log_BNP', 'eGFR', 'albumin', 'monocytes'); fixed <- c('age', 'male', 'NYHA', 'log_hsCRP', 'MACE', 'H')
miss <- lapply(setNames(vars, vars), function(v) is.na(a[[v]]))
set.seed(20261125); estA <- list(); ivA <- matrix(NA, sum(!obsB), M, dimnames = list(a$id[!obsB], NULL))
for (k in seq_len(M)) {
  d <- as.data.frame(a[, c(vars, fixed), with = FALSE])
  for (v in vars) { ob <- d[[v]][!miss[[v]]]; d[[v]][miss[[v]]] <- mean(ob) + sample(ob - mean(ob), sum(miss[[v]]), replace = TRUE) }
  for (it in 1:20) for (v in vars) {
    X <- cbind(1, as.matrix(d[, setdiff(c(vars, fixed), v)])); d[[v]][miss[[v]]] <- norm_draw(d[[v]], X, !miss[[v]])
  }
  ivA[, k] <- d$log_BNP[!obsB]; estA[[k]] <- analyse(d$log_BNP)
}
poolA <- rubin(rbindlist(estA))[, analysis := 'A: FCS, HF-related clinical variables']
cat('\nA (FCS)\n'); print(poolA, digits = 3)
cat('imputed BNP (median over chains):\n'); print(round(apply(exp(ivA), 1, median)))
# ---- B: seed check of amendment 1
X1 <- model.matrix(~ age + male + NYHA + log_hsCRP + MACE + H, data = a)
seedB <- rbindlist(lapply(20261201:20261210, function(sd) {
  set.seed(sd)
  est <- rbindlist(lapply(seq_len(M), function(k) { lb <- a$log_BNP; lb[!obsB] <- norm_draw(a$log_BNP, X1, obsB); analyse(lb) }))
  rubin(est)[, seed := sd]
}))
fwrite(seedB, file.path(RS, 'mi2_seed_check.csv'))
sB <- seedB[, .(HR_min = min(HR), HR_max = max(HR), lo_min = min(lo), lo_max = max(lo), n_lo_gt1 = sum(lo > 1)), by = .(model, term)]
cat('\nB (seed check of amendment 1, 10 seeds)\n'); print(sB, digits = 3)
a1 <- fread(file.path(RS, 'mi_cox_pooled.csv'))[model %in% c('main', 'burden')]
fwrite(rbind(a1[, .(analysis = 'amendment 1 (reference)', model, term, HR, lo, hi, P, df, fmi)], poolA, fill = TRUE), file.path(RS, 'mi2_cox_pooled.csv'))
side <- merge(a1[, .(model, term, ref = lo > 1)], poolA[, .(model, term, A = lo > 1)], by = c('model', 'term'))
side <- merge(side, sB[, .(model, term, B_all_same = n_lo_gt1 %in% c(0, 10), n_lo_gt1)], by = c('model', 'term'))
side[, robust := (A == ref) & B_all_same & ((n_lo_gt1 == 10) == ref)]
print(side)
jd <- data.table(item = c(paste0('robust: ', side$model, ' ', side$term), 'judgements', 'wording'),
                 result = c(as.character(side$robust), 'H14a-MI / H14b-MI / H14c-MI unchanged (amendment 1)',
                            if (all(side$robust)) 'results robust to imputation model and seed' else 'conclusion depends on imputation model/seed; evidence is borderline'))
print(jd); fwrite(jd, file.path(RS, 'mi2_judgements.csv')); cat('done\n')
