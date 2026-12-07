# Ageing burden (age) and heart-failure severity (BNP) for MACE in HFrEF (PLAN.md v1, locked 2026-11-24; sha256 in PLAN.lock).
suppressPackageStartupMessages({library(survival); library(data.table)})
HB <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'; OUT <- file.path(HB, 'two_burden_bnp'); RS <- file.path(OUT, 'results')
SEED <- 20261124; B <- 2000
o <- fread(file.path(HB, 'amendment2_reseg/results/intermediate/az_outcomes.csv'))
m <- fread(file.path(HB, 'hf_ageing_branches/results/hf_measures.csv'))
# data revision 2026-11-24: clinical values from the user-verified 心衰安贞.xlsx (code/00_clinical_verified.py); BNP changed for AZ075 (184 -> 284) and AZ025 (87 -> 287); upload of 15:32
cv <- fread(file.path(HB, 'two_burden_bnp/data/clinical_verified.csv'))
m <- merge(m[, !c('BNP', 'NYHA', 'hsCRP', 'monocytes', 'eGFR', 'albumin', 'log_BNP', 'log_hsCRP')], cv[, .(id, BNP, NYHA, hsCRP, monocytes, eGFR, albumin)], by = 'id')
m[, `:=`(log_BNP = log(BNP), log_hsCRP = log(hsCRP))]; stopifnot(nrow(m) == 122)
u <- fread(file.path(HB, 'hf_ageing_branches/results/uptake.csv'))[cohort == 'HFrEF', .(id, uptake_min)]
all <- merge(merge(m[, .(id, age, male, BNP, log_BNP, NYHA, lr_skeletal_muscle)], u, by = 'id'), o, by.x = 'id', by.y = 'AZ_ID')
stopifnot(nrow(all) == 122, sum(all$MACE) == 16, sum(all$DEATH) == 9)
z <- function(v) (v - mean(v)) / sd(v)
all[, `:=`(age10 = age / 10, old = as.integer(age >= 60), NYHA34 = as.integer(NYHA >= 3))]
a <- all[!is.na(log_BNP)]
a[, `:=`(b = z(log_BNP), xr = z(lr_skeletal_muscle))]
a[, highB := as.integer(log_BNP >= median(log_BNP))][, burden := old + highB]
a[, grp := factor(paste0(ifelse(old == 1, 'age >=60', 'age <60'), ' / ', ifelse(highB == 1, 'BNP high', 'BNP low')),
                  levels = c('age <60 / BNP low', 'age <60 / BNP high', 'age >=60 / BNP low', 'age >=60 / BNP high'))]
cat('n', nrow(a), '; MACE', sum(a$MACE), '; deaths', sum(a$DEATH), '; BNP median', median(a$BNP), '; burden', table(a$burden), '\n')
tidy <- function(f, model) {
  s <- summary(f); ci <- s$conf.int; p <- s$coefficients
  data.table(model = model, term = rownames(ci), n = f$n, events = f$nevent, HR = ci[, 1], lo = ci[, 3], hi = ci[, 4], P = p[, 'Pr(>|z|)'],
             C = f$concordance[['concordance']])
}
# 2.1 main model
f1 <- coxph(Surv(time, MACE) ~ age10 + b, data = a)
main <- tidy(f1, 'MACE ~ age10 + z(log BNP)'); print(main, digits = 3); fwrite(main, file.path(RS, 'cox_main.csv'))
# 2.2 joint display
rate <- function(d, by, endpoint, tcol) {
  d[, .(n = .N, events = sum(get(endpoint)), person_years = sum(get(tcol)) / 365.25), by = by][order(get(by))][
    , c('rate_per100py', 'lo', 'hi') := {
      r <- mapply(function(e, py) { t <- poisson.test(e, py); c(e / py, t$conf.int) * 100 }, events, person_years); as.data.table(t(r)) }][
    , endpoint := endpoint][]
}
inc <- rbind(rate(a, 'grp', 'MACE', 'time'), rate(a, 'grp', 'DEATH', 'death_day')); print(inc, digits = 3); fwrite(inc, file.path(RS, 'incidence_2x2.csv'))
bur <- rbind(rate(a, 'burden', 'MACE', 'time'), rate(a, 'burden', 'DEATH', 'death_day')); print(bur, digits = 3); fwrite(bur, file.path(RS, 'burden_rates.csv'))
fb <- tidy(coxph(Surv(time, MACE) ~ burden, data = a), 'MACE ~ burden (0/1/2, linear)'); print(fb, digits = 3); fwrite(fb, file.path(RS, 'burden_cox.csv'))
sk <- survfit(Surv(time, MACE) ~ burden, data = a); s <- summary(sk, censored = TRUE)
fwrite(data.table(burden = as.integer(sub('burden=', '', s$strata)), time = s$time, n_risk = s$n.risk, n_event = s$n.event,
                  n_censor = s$n.censor, surv = s$surv, lower = s$lower, upper = s$upper), file.path(RS, 'km_burden.csv'))
r <- summary(sk, times = c(0, 200, 400, 600), extend = TRUE)
fwrite(data.table(burden = as.integer(sub('burden=', '', r$strata)), time = r$time, n_risk = r$n.risk), file.path(RS, 'km_burden_risk.csv'))
nd <- CJ(age = c(50, 70), b = c(-1, 1))[, age10 := age / 10]
s365 <- summary(survfit(f1, newdata = nd), times = 365)
ar <- cbind(nd, risk_1y = 1 - as.numeric(s365$surv), lo = 1 - as.numeric(s365$upper), hi = 1 - as.numeric(s365$lower))
print(ar, digits = 3); fwrite(ar, file.path(RS, 'abs_risk.csv'))
# 2.3 optimism-corrected C; dC = both - BNP alone
fm <- list(age = Surv(time, MACE) ~ age10, bnp = Surv(time, MACE) ~ b, both = Surv(time, MACE) ~ age10 + b)
app <- sapply(fm, function(f) coxph(f, data = a)$concordance[['concordance']])
set.seed(SEED); opt <- matrix(NA, B, 3, dimnames = list(NULL, names(fm))); appb <- opt
for (k in seq_len(B)) {
  d <- a[sample.int(nrow(a), replace = TRUE)]
  for (nm in names(fm)) {
    fbt <- tryCatch(coxph(fm[[nm]], data = d), error = function(e) NULL); if (is.null(fbt)) next
    appb[k, nm] <- fbt$concordance[['concordance']]; opt[k, nm] <- appb[k, nm] - concordance(fbt, newdata = a)$concordance
  }
}
ok <- complete.cases(opt); corr <- app - colMeans(opt[ok, ])
dC_app <- app['both'] - app['bnp']; dC_opt <- mean(opt[ok, 'both'] - opt[ok, 'bnp']); dC_boot <- (appb[ok, 'both'] - appb[ok, 'bnp']) - dC_opt
cind <- rbind(data.table(model = names(fm), C_apparent = app, optimism = colMeans(opt[ok, ]), C_corrected = corr, B_ok = sum(ok)),
              data.table(model = 'dC (both - BNP)', C_apparent = dC_app, optimism = dC_opt, C_corrected = dC_app - dC_opt, B_ok = sum(ok),
                         lo = quantile(dC_boot, .025), hi = quantile(dC_boot, .975)), fill = TRUE)
print(cind, digits = 3); fwrite(cind, file.path(RS, 'cindex.csv'))
# 2.4 interaction (descriptive)
ix <- tidy(coxph(Surv(time, MACE) ~ age10 * b, data = a), 'MACE ~ age10 * z(log BNP)'); print(ix, digits = 3); fwrite(ix, file.path(RS, 'interaction.csv'))
# 2.5 proportional hazards
zp <- cox.zph(f1)$table; zph <- data.table(term = rownames(zp), chisq = zp[, 'chisq'], P = zp[, 'p']); print(zph); fwrite(zph, file.path(RS, 'zph.csv'))
# 3 sensitivity
l <- a[time > 30][, time30 := time - 30]
sens <- rbindlist(list(
  tidy(coxph(Surv(time, MACE) ~ age10 + NYHA34, data = all), 'NYHA III-IV instead of BNP (n = 122)'),
  tidy(coxph(Surv(time30, MACE) ~ age10 + b, data = l), '30-day landmark'),
  tidy(coxph(Surv(time, MACE) ~ age10 + b + uptake_min, data = a), '+ uptake time'),
  tidy(coxph(Surv(death_day, DEATH) ~ age10, data = a), 'death ~ age10 (univariable)'),
  tidy(coxph(Surv(death_day, DEATH) ~ b, data = a), 'death ~ z(log BNP) (univariable)')))
print(sens, digits = 3); fwrite(sens, file.path(RS, 'sensitivity.csv'))
# 4 exploratory
ex <- tidy(coxph(Surv(time, MACE) ~ age10 + b + xr, data = a), 'MACE ~ age10 + z(log BNP) + z(muscle/blood-pool)'); print(ex, digits = 3)
fwrite(ex, file.path(RS, 'exploratory.csv'))
# 5 judgements
h14a <- main[term == 'age10', lo > 1]; h14b <- main[term == 'b', lo > 1]; h14c <- h14a & h14b & fb$lo > 1
wording <- if (h14a & h14c) 'ageing burden carries risk independently of HF severity, and the two add up' else
  if (h14a) 'ageing burden carries risk independently of HF severity (do not write "add up")' else
    'could not show that the ageing burden is independent of HF severity; move panel f to Extended Data'
jd <- data.table(item = c('H14a', 'H14b', 'H14c', 'wording', 'interaction', 'PH age'),
                 result = c(h14a, h14b, h14c, wording,
                            if (ix[term == 'age10:b', lo <= 1 & hi >= 1]) 'CI includes 1: no amplification of the age effect by BNP observed' else 'CI excludes 1: report direction',
                            if (zph[term == 'age10', P] < 0.05) 'violated: risk of age concentrated in early events; see landmark' else 'not violated'))
print(jd); fwrite(jd, file.path(RS, 'judgements.csv')); cat('done\n')
