# sensitivity_extreme_scans: verbatim copy of age_effects_gam_backend.R; only change = optional fixed P10/P90 endpoints (args 5, 6)
suppressPackageStartupMessages(library(mgcv))
args <- commandArgs(TRUE)
d <- read.csv(args[1], check.names=FALSE)
Y <- as.matrix(read.csv(args[2], check.names=FALSE))
out <- args[3]; k <- as.integer(args[4])
set.seed(20260917)
d$male <- as.numeric(d$gender == 'M'); d$BMI_c <- d$BMI-mean(d$BMI)
if (length(unique(d$age)) < k || nrow(d) <= k+4) stop('Insufficient age support/sample size for k')
if (qr(model.matrix(~age+male+BMI_c,d))$rank != 4) stop('Rank deficient covariates')
ages <- seq(min(d$age),max(d$age),length.out=150)
ref <- data.frame(age=ages,male=mean(d$male),BMI_c=0)
ep_fix <- if (length(args) >= 6) as.numeric(args[5:6]) else c(NA, NA)
ep_age <- if (all(is.finite(ep_fix))) ep_fix else as.numeric(quantile(d$age,c(.1,.9)))
if (ep_age[1] < min(d$age) || ep_age[2] > max(d$age)) stop('Endpoint outside observed ages')
endpoints <- data.frame(age=ep_age,male=mean(d$male),BMI_c=0)
rows <- list(); curves <- list(); points <- list(); models <- list()
for (e in seq_len(ncol(Y))) {
  d$y <- Y[,e]; sdy <- sd(d$y)
  row <- data.frame(edge_index=e-1,status='constant_edge',edf=NA_real_,p_age=NA_real_,
    r_squared=NA_real_,deviance_explained=NA_real_,delta_raw=NA_real_,delta_std=NA_real_,
    delta_ci_low=NA_real_,delta_ci_high=NA_real_,age_low=endpoints$age[1],age_high=endpoints$age[2],
    k_index=NA_real_,k_p=NA_real_,aic_gam=NA_real_,aic_linear=NA_real_,
    covariance_unconditional=FALSE,converged=FALSE)
  if (sdy > 1e-12) {
    f <- gam(y~s(age,bs='cr',k=k)+male+BMI_c,data=d,method='REML',family=gaussian())
    if (!isTRUE(f$converged) || any(!is.finite(coef(f)))) stop(paste('Failed fit',e))
    ss <- summary(f); V <- vcov(f,unconditional=TRUE)
    xp <- predict(f,ref,type='lpmatrix'); mu <- as.vector(xp%*%coef(f))
    se <- sqrt(pmax(0,rowSums((xp%*%V)*xp)))
    ep <- predict(f,endpoints,type='lpmatrix'); L <- ep[2,]-ep[1,]
    delta <- as.numeric(L%*%coef(f)); ds <- sqrt(as.numeric(t(L)%*%V%*%L))
    kc <- k.check(f,n.rep=200)
    row$status <- 'ok'; row$edf <- ss$s.table[1,'edf']; row$p_age <- ss$s.table[1,'p-value']
    row$r_squared <- ss$r.sq; row$deviance_explained <- ss$dev.expl
    row$delta_raw <- delta; row$delta_std <- delta/sdy
    row$delta_ci_low <- (delta-1.96*ds)/sdy; row$delta_ci_high <- (delta+1.96*ds)/sdy
    row$k_index <- kc[1,'k-index']; row$k_p <- kc[1,'p-value']
    row$aic_gam <- AIC(f); row$aic_linear <- AIC(lm(y~age+male+BMI_c,d))
    row$covariance_unconditional <- !is.null(f$Vc); row$converged <- TRUE
    curves[[length(curves)+1]] <- data.frame(edge_index=e-1,age=ages,predicted=mu,se=se,
      ci_low=mu-1.96*se,ci_high=mu+1.96*se)
    adjusted <- d$y-coef(f)['male']*(d$male-mean(d$male))-coef(f)['BMI_c']*d$BMI_c
    points[[length(points)+1]] <- data.frame(edge_index=e-1,PID=d$PID,age=d$age,adjusted=adjusted,
      fitted=fitted(f),residual=residuals(f))
    models[[as.character(e-1)]] <- f
  }
  rows[[e]] <- row
}
tab <- do.call(rbind,rows)
tab$q_age <- p.adjust(ifelse(is.na(tab$p_age),1,tab$p_age),'BH')
tab$q_age[tab$status!='ok'] <- NA_real_
write.csv(tab,file.path(out,'gam_statistics.csv'),row.names=FALSE)
curve <- if(length(curves)) do.call(rbind,curves) else data.frame(edge_index=integer(),age=numeric(),predicted=numeric(),se=numeric(),ci_low=numeric(),ci_high=numeric())
point <- if(length(points)) do.call(rbind,points) else data.frame(edge_index=integer(),PID=character(),age=numeric(),adjusted=numeric(),fitted=numeric(),residual=numeric())
write.csv(curve,file.path(out,'gam_predictions.csv'),row.names=FALSE)
write.csv(point,file.path(out,'gam_adjusted_points.csv'),row.names=FALSE)
saveRDS(models,file.path(out,'gam_models.rds'))
writeLines(capture.output(sessionInfo()),file.path(out,'R_sessionInfo.txt'))
