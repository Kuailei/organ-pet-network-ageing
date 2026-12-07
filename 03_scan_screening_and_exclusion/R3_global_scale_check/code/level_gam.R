# Global uptake level m_i vs age/sex/BMI: m ~ s(age,bs='cr',k=6) + male + BMI_c (Gaussian, REML), per cohort and sample.
# Usage: Rscript level_gam.R <level.csv> <out_prefix> <seed>
suppressPackageStartupMessages(library(mgcv))
a <- commandArgs(TRUE); d <- read.csv(a[1], colClasses = c(PID = 'character')); out <- a[2]; set.seed(as.integer(a[3]))
d$BMI_c <- d$BMI - mean(d$BMI)
rows <- list(); curves <- list()
for (smp in c('all', 'nonreference')) {
  dd <- if (smp == 'all') d else d[!as.logical(d$is_ref), ]
  dd$BMI_c <- dd$BMI - mean(dd$BMI)
  for (v in c('m_median', 'm_mean', 'log_m_median')) {
    dd$y <- if (v == 'log_m_median') log(dd$m_median) else dd[[v]]
    f <- gam(y ~ s(age, bs = 'cr', k = 6) + male + BMI_c, data = dd, method = 'REML')
    s <- summary(f); pt <- s$p.table
    lin <- lm(y ~ age + male + BMI_c, data = dd); lt <- summary(lin)$coefficients
    rows[[paste(smp, v)]] <- data.frame(sample = smp, outcome = v, n = nrow(dd), edf_age = s$s.table[1, 'edf'], p_age = s$s.table[1, 'p-value'],
      beta_male = pt['male', 1], p_male = pt['male', 4], beta_BMI = pt['BMI_c', 1], p_BMI = pt['BMI_c', 4], r_squared = s$r.sq,
      linear_age_slope_per_10y = 10 * lt['age', 1], linear_age_p = lt['age', 4],
      spearman_age = cor(dd$y, dd$age, method = 'spearman'), spearman_BMI = cor(dd$y, dd$BMI, method = 'spearman'),
      mean_F = mean(dd$y[dd$male == 0]), mean_M = mean(dd$y[dd$male == 1]))
    g <- data.frame(age = seq(min(dd$age), max(dd$age), length.out = 150), male = mean(dd$male), BMI_c = 0)
    p <- predict(f, g, se.fit = TRUE)
    curves[[paste(smp, v)]] <- data.frame(sample = smp, outcome = v, age = g$age, fit = p$fit, ci_low = p$fit - 1.96 * p$se.fit, ci_high = p$fit + 1.96 * p$se.fit)
  }
}
write.csv(do.call(rbind, rows), paste0(out, '_stats.csv'), row.names = FALSE)
write.csv(do.call(rbind, curves), paste0(out, '_curves.csv'), row.names = FALSE)
