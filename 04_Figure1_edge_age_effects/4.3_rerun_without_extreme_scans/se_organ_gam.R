# sensitivity_extreme_scans: copy of organ_aging_gam.R; only change = optional extra linear covariates (args[8], comma list; 'none' = identical model)
# Shared Stage 04/05 backend: Stage 05 refits the same model in its selected cohort.
# Response residuals are exported unchanged; co-aging inference is performed in Python.
suppressPackageStartupMessages(library(mgcv))
args <- commandArgs(TRUE)
d <- read.csv(args[1],check.names=FALSE,colClasses=c(PID='character'))
Y <- read.csv(args[2],check.names=FALSE)
out <- args[3]; k <- as.integer(args[4]); low <- as.numeric(args[5]); high <- as.numeric(args[6])
set.seed(as.integer(args[7]))
extra <- if (length(args) >= 8 && args[8] != 'none') strsplit(args[8], ',')[[1]] else character(0)
fx <- if (length(extra)) paste0('+', paste(extra, collapse = '+')) else ''
em <- function(n) { x <- data.frame(age = rep(0, n)); for (v in extra) x[[v]] <- mean(d[[v]]); x[, extra, drop = FALSE] }
d$male <- as.numeric(d$gender=='M'); d$BMI_c <- d$BMI-mean(d$BMI)
if(qr(model.matrix(as.formula(paste0('~age+male+BMI_c', fx)),d))$rank != 4+length(extra)) stop('Rank deficient age/sex/BMI design')
if(any(!is.finite(as.matrix(Y)))) stop('Nonfinite outcomes')
ref <- data.frame(age=seq(min(d$age),max(d$age),length.out=150),male=mean(d$male),BMI_c=0)
if (length(extra)) ref <- cbind(ref, em(150))
do_contrast <- is.finite(low) && is.finite(high)
if(do_contrast && (low<min(d$age) || high>max(d$age))) stop('No age extrapolation allowed')
rows <- list(); curves <- list(); models <- list()
res <- data.frame(PID=d$PID); fitted_values <- res; adjusted <- res
for(roi in names(Y)) {
 d$y <- Y[[roi]]; sdy <- sd(d$y)
 row <- data.frame(roi=roi,n=nrow(d),status='constant_organ',outcome_sd=sdy,edf=NA_real_,p_age=NA_real_,
   r_squared=NA_real_,deviance_explained=NA_real_,V_PET=NA_real_,contrast_raw=NA_real_,
   contrast_se_raw=NA_real_,ci_low=NA_real_,ci_high=NA_real_,p_contrast=NA_real_,
   k_index=NA_real_,k_p=NA_real_,covariance_unconditional=FALSE,converged=FALSE,
   beta_year=NA_real_,beta_std=NA_real_,p_age_linear=NA_real_)
 res[[roi]] <- NA_real_; fitted_values[[roi]] <- mean(d$y); adjusted[[roi]] <- d$y
 if(sdy>1e-12) {
  f <- gam(as.formula(paste0("y~s(age,bs='cr',k=k)+male+BMI_c", fx)),data=d,method='REML',family=gaussian())
  if(!isTRUE(f$converged) || any(!is.finite(coef(f))))stop(paste('Nonconvergent GAM:',roi))
  s <- summary(f); V <- vcov(f,unconditional=TRUE); xp <- predict(f,ref,type='lpmatrix')
  mu <- as.vector(xp%*%coef(f));se <- sqrt(pmax(0,rowSums((xp%*%V)*xp)))
  row$status <- 'ok';row$edf <- s$s.table[1,'edf'];row$p_age <- s$s.table[1,'p-value']
  row$r_squared <- s$r.sq;row$deviance_explained <- s$dev.expl
  row$covariance_unconditional <- !is.null(f$Vc);row$converged <- TRUE
  if(do_contrast) {
   ep <- predict(f,{e2 <- data.frame(age=c(low,high),male=mean(d$male),BMI_c=0); if (length(extra)) e2 <- cbind(e2, em(2)); e2},type='lpmatrix')
   L <- ep[2,]-ep[1,];delta <- as.numeric(L%*%coef(f)); ds <- sqrt(max(0,as.numeric(t(L)%*%V%*%L)))
   row$contrast_raw <- delta; row$contrast_se_raw <- ds; row$V_PET <- delta/sdy
   row$ci_low <- (delta-1.96*ds)/sdy;row$ci_high <- (delta+1.96*ds)/sdy
   row$p_contrast <- if(ds>0) 2*pnorm(-abs(delta/ds)) else NA_real_
  }
  kc <- k.check(f,n.rep=200);row$k_index <- kc[1,'k-index'];row$k_p <- kc[1,'p-value']
  res[[roi]] <- residuals(f,type='response');fitted_values[[roi]] <- fitted(f)
  adjusted[[roi]] <- d$y-coef(f)['male']*(d$male-mean(d$male))-coef(f)['BMI_c']*d$BMI_c
  curves[[roi]] <- data.frame(roi=roi,age=ref$age,predicted=mu,se=se,ci_low=mu-1.96*se,ci_high=mu+1.96*se)
  models[[roi]] <- f
 }
 rows[[roi]] <- row
}
write.csv(do.call(rbind,rows),file.path(out,'organ_gam_statistics.csv'),row.names=FALSE)
curve <- if(length(curves)) do.call(rbind,curves) else data.frame(roi=character(),age=numeric(),predicted=numeric(),se=numeric(),ci_low=numeric(),ci_high=numeric())
write.csv(curve,file.path(out,'organ_gam_predictions.csv'),row.names=FALSE)
write.csv(res,file.path(out,'organ_gam_residuals.csv'),row.names=FALSE)
write.csv(fitted_values,file.path(out,'organ_gam_fitted.csv'),row.names=FALSE)
write.csv(adjusted,file.path(out,'organ_gam_adjusted.csv'),row.names=FALSE)
saveRDS(models,file.path(out,'organ_gam_models.rds'))
writeLines(capture.output(sessionInfo()),file.path(out,'R_sessionInfo.txt'))
