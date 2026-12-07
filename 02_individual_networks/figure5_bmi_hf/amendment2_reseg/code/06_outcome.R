# Amendment 2: copy of code/run_partB_outcome.R (results/log paths -> amendment2_reseg). Original:
# Part B outcome phase (§3.6). Runs only after features_locked.csv exists and its sha256 matches the recorded value.
# First (and only) read of the outcome columns MACE, time, DEATH, 全因死亡_day; logged.
suppressPackageStartupMessages({library(survival); library(readxl); library(data.table); library(digest)})
OUT <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'; RES <- file.path(OUT, 'amendment2_reseg/results')
logf <- file.path(OUT, 'amendment2_reseg/logs/partB_amend2.log')
lg <- function(...) { m <- paste0(format(Sys.time(), '%F %T'), '  ', ...); cat(m, '\n'); cat(m, '\n', file = logf, append = TRUE) }
rec <- strsplit(readLines(file.path(RES, 'features_locked.csv.sha256')), ' +')[[1]][1]
now <- digest(file = file.path(RES, 'features_locked.csv'), algo = 'sha256')
stopifnot(identical(rec, now))
lg('outcome phase: features_locked.csv sha256 verified (', now, ')')
F <- fread(file.path(RES, 'features_locked.csv'))
X <- read_excel(file.path(OUT, 'input/anzhen_os.xlsx'), sheet = 'anzhen_observation')
names(X) <- trimws(names(X))
lg('outcome phase: read of outcome columns (amendment 2) MACE, time, DEATH, 全因死亡_day')
O <- data.table(AZ_ID = sprintf('AZ%03d', seq_len(nrow(X))), age_x = X$age, gender_x = X$gender, MACE = X$MACE, time = X$time,
                DEATH = X$DEATH, death_day = X[['全因死亡_day']])
d <- merge(F, O, by = 'AZ_ID'); stopifnot(all(d$age == d$age_x), all(d$gender == d$gender_x))
fwrite(O[, .(AZ_ID, MACE, time, DEATH, death_day)], file.path(RES, 'intermediate/az_outcomes.csv'))
tot <- c(n = nrow(O), MACE = sum(O$MACE), DEATH = sum(O$DEATH), death_not_mace = sum(O$DEATH == 1 & O$MACE == 0))
excl <- d[qc_exclude == TRUE | is.na(s)]
fwrite(excl[, .(AZ_ID, qc_reason, MACE, DEATH, time)], file.path(RES, 'partB_excluded_events.csv'))
a <- d[qc_exclude == FALSE & !is.na(s)]
z <- function(v) (v - mean(v)) / sd(v)
for (v in c('s', 'r', 'cos', 'normz', 's_91nb', 's_scaled')) a[[paste0(v, '_std')]] <- z(a[[v]])
lg(sprintf('analysis sample n = %d, MACE = %d, deaths = %d (table: n %d, MACE %d, deaths %d)', nrow(a), sum(a$MACE), sum(a$DEATH), tot['n'], tot['MACE'], tot['DEATH']))

hr <- function(f, term, label, data) {
  m <- coxph(f, data = data); s <- summary(m)$coefficients; ci <- summary(m)$conf.int
  data.table(model = label, term = term, n = m$n, events = m$nevent, HR = ci[term, 'exp(coef)'], ci_low = ci[term, 'lower .95'],
             ci_high = ci[term, 'upper .95'], P = s[term, 'Pr(>|z|)'], C_harrell = m$concordance[['concordance']])
}
res <- list()
res[[1]] <- hr(Surv(time, MACE) ~ s_std + age, 's_std', 'Main: s_i (78 edges) + age', a)
lab <- c(r_std = 'r_i (disease-specific) + age', cos_std = 'cos theta_i + age', normz_std = '||z_i|| + age',
         s_91nb_std = 's_i, 91 edges (heart kept, brain-free) + age', s_scaled_std = 's_i, scale-normalised + age')
for (v in names(lab)) res[[length(res) + 1]] <- hr(as.formula(paste('Surv(time, MACE) ~', v, '+ age')), v, lab[[v]], a)
# 30-day landmark
lm30 <- a[time > 30]; lm30$t30 <- lm30$time - 30
res[[length(res) + 1]] <- hr(Surv(t30, MACE) ~ s_std + age, 's_std', '30-day landmark: s_i + age', lm30)
# Firth
firth <- if (requireNamespace('coxphf', quietly = TRUE)) 'run' else 'skipped: package coxphf not installed (no new packages per §0.8)'
# all-cause death (univariable only)
res[[length(res) + 1]] <- hr(Surv(death_day, DEATH) ~ s_std, 's_std', 'All-cause death: s_i (univariable)', a)
cox <- rbindlist(res, fill = TRUE); cox$firth <- firth
fwrite(cox, file.path(RES, 'partB_cox.csv')); print(cox)
# Schoenfeld
m0 <- coxph(Surv(time, MACE) ~ s_std + age, data = a); zph <- cox.zph(m0)
fwrite(data.table(term = rownames(zph$table), chisq = zph$table[, 'chisq'], df = zph$table[, 'df'], P = zph$table[, 'p']),
       file.path(RES, 'partB_schoenfeld.csv'))
# C index: age vs age + s, optimism-corrected (Harrell bootstrap, B = 2000)
cfun <- function(m, data) concordance(m, newdata = data)$concordance
ma <- coxph(Surv(time, MACE) ~ age, data = a); mb <- coxph(Surv(time, MACE) ~ age + s_std, data = a)
app <- c(age = cfun(ma, a), age_s = cfun(mb, a))
set.seed(20261122); opt <- matrix(NA, 2000, 2)
for (b in 1:2000) {
  bb <- a[sample.int(nrow(a), replace = TRUE)]
  if (sum(bb$MACE) < 2) next
  fa <- tryCatch(coxph(Surv(time, MACE) ~ age, data = bb), error = function(e) NULL)
  fb <- tryCatch(coxph(Surv(time, MACE) ~ age + s_std, data = bb), error = function(e) NULL)
  if (is.null(fa) || is.null(fb)) next
  opt[b, ] <- c(cfun(fa, bb) - cfun(fa, a), cfun(fb, bb) - cfun(fb, a))
}
o <- colMeans(opt, na.rm = TRUE); dC <- (app[2] - o[2]) - (app[1] - o[1])
cidx <- data.table(model = c('age', 'age + s_i'), C_apparent = app, optimism = o, C_corrected = app - o,
                   delta_C_corrected = c(NA, dC), B_valid = sum(complete.cases(opt)))
fwrite(cidx, file.path(RES, 'partB_cindex.csv')); print(cidx)
# KM by s median
a$grp <- ifelse(a$s >= median(a$s), 'high', 'low')
km_out <- function(tt, ev, label) {
  f <- survfit(Surv(tt, ev) ~ grp, data = a); lr <- survdiff(Surv(tt, ev) ~ grp, data = a)
  p <- 1 - pchisq(lr$chisq, length(lr$n) - 1)
  s <- summary(f, censored = TRUE)
  k <- data.table(endpoint = label, grp = sub('grp=', '', s$strata), time = s$time, surv = s$surv, lower = s$lower, upper = s$upper,
                  n_risk = s$n.risk, n_event = s$n.event, n_censor = s$n.censor)
  tk <- seq(0, max(tt), by = 200)
  rk <- summary(f, times = tk, extend = TRUE)
  r <- data.table(endpoint = label, grp = sub('grp=', '', rk$strata), time = rk$time, n_risk = rk$n.risk)
  list(k = k, r = r, p = p, n = table(a$grp))
}
k1 <- km_out(a$time, a$MACE, 'MACE'); k2 <- km_out(a$death_day, a$DEATH, 'death')
fwrite(rbind(k1$k, k2$k), file.path(RES, 'partB_km.csv')); fwrite(rbind(k1$r, k2$r), file.path(RES, 'partB_km_risk.csv'))
fwrite(data.table(endpoint = c('MACE', 'death'), logrank_P = c(k1$p, k2$p), n_low = as.integer(k1$n['low']), n_high = as.integer(k1$n['high']),
                  events_low = c(sum(a$MACE[a$grp == 'low']), sum(a$DEATH[a$grp == 'low'])),
                  events_high = c(sum(a$MACE[a$grp == 'high']), sum(a$DEATH[a$grp == 'high'])),
                  median_event_time_MACE = median(a$time[a$MACE == 1]), max_followup = max(a$time)),
       file.path(RES, 'partB_km_summary.csv'))
fwrite(data.table(t(tot)), file.path(RES, 'partB_event_totals.csv'))
lg('outcome phase done')
