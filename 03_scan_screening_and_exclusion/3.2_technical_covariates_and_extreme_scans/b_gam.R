# R3b organ GAMs: frozen base model  y ~ s(age,bs='cr',k=6) + male + BMI_c  (Gaussian, REML; as organ_aging_gam.R)
# plus optional technical covariates given as a formula fragment (args[4]; 'none' = base model).
# Usage: Rscript b_gam.R subjects.csv outcomes.csv out_dir "<extra terms|none>" k
suppressPackageStartupMessages(library(mgcv))
args <- commandArgs(TRUE)
d <- read.csv(args[1], check.names = FALSE, colClasses = c(PID = 'character'))
Y <- read.csv(args[2], check.names = FALSE)
out <- args[3]; extra <- args[4]; k <- as.integer(args[5])
dir.create(out, showWarnings = FALSE, recursive = TRUE)
d$male <- as.numeric(d$gender == 'M'); d$BMI_c <- d$BMI - mean(d$BMI)
if (any(!is.finite(as.matrix(Y)))) stop('Nonfinite outcomes')
fml <- if (extra == 'none') y ~ s(age, bs = 'cr', k = k) + male + BMI_c else
  as.formula(paste("y ~ s(age, bs = 'cr', k = k) + male + BMI_c +", extra))
lin <- all.vars(fml)
if (any(!sapply(lin[lin != 'y'], function(v) all(is.finite(d[[v]]))))) stop('Nonfinite covariates')
rows <- list(); terms <- list()
res <- data.frame(PID = d$PID)
for (roi in names(Y)) {
  d$y <- Y[[roi]]
  f <- gam(fml, data = d, method = 'REML', family = gaussian())
  if (!isTRUE(f$converged) || any(!is.finite(coef(f)))) stop(paste('Nonconvergent GAM:', roi))
  s <- summary(f)
  rows[[roi]] <- data.frame(roi = roi, n = nrow(d), formula = paste(deparse(fml, width.cutoff = 500), collapse = ''),
                            edf_age = s$s.table[1, 'edf'], p_age = s$s.table[1, 'p-value'], r_squared = s$r.sq,
                            deviance_explained = s$dev.expl, converged = TRUE)
  st <- as.data.frame(s$s.table); st$term <- rownames(st); st$roi <- roi; st$type <- 'smooth'
  names(st)[names(st) == 'p-value'] <- 'p'
  pt <- as.data.frame(s$p.table); pt$term <- rownames(pt); pt$roi <- roi; pt$type <- 'parametric'
  names(pt)[names(pt) == 'Pr(>|t|)'] <- 'p'
  terms[[roi]] <- rbind(data.frame(roi = roi, type = 'smooth', term = st$term, estimate_or_edf = st$edf, p = st$p),
                        data.frame(roi = roi, type = 'parametric', term = pt$term, estimate_or_edf = pt$Estimate, p = pt$p))
  res[[roi]] <- residuals(f, type = 'response')
}
write.csv(do.call(rbind, rows), file.path(out, 'organ_gam_statistics.csv'), row.names = FALSE)
write.csv(do.call(rbind, terms), file.path(out, 'organ_gam_terms.csv'), row.names = FALSE)
write.csv(res, file.path(out, 'organ_gam_residuals.csv'), row.names = FALSE)
writeLines(capture.output(sessionInfo()), file.path(out, 'R_sessionInfo.txt'))
