# NICMS reference, step 5: predictions of the locked healthy PET/CT norm (per edge W ~ s(age, cr, k = 6) + male, REML; identical
# to code/partB_norm.R, healthy inputs from amendment2_reseg/results/intermediate) for the NICMS patients, raw and scale-normalised
# (healthy m_ref). Used only to decompose the HFrEF-vs-healthy deviation into NICMS-vs-healthy + HFrEF-vs-NICMS.
suppressPackageStartupMessages({library(mgcv); library(data.table)})
I <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf/amendment2_reseg/results/intermediate'
RS <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf/nicms/results'
for (ver in c('raw', 'scaled')) {
  H <- fread(file.path(I, if (ver == 'raw') 'partB_healthy_W.csv' else 'partB_healthy_Wscaled.csv'))
  P <- fread(file.path(RS, if (ver == 'raw') 'nicms_W.csv' else 'nicms_W_healthyframe_scaled.csv'))
  P$age <- pmin(pmax(P$age, min(H$age)), max(H$age))
  edges <- setdiff(names(P), c('id', 'age', 'male', 'm'))
  pred <- data.table(id = P$id)
  for (e in edges) {
    f <- gam(y ~ s(age, bs = 'cr', k = 6) + male, data = data.frame(age = H$age, male = H$male, y = H[[e]]), method = 'REML')
    pred[[e]] <- as.numeric(predict(f, data.frame(age = P$age, male = P$male)))
  }
  fwrite(pred, file.path(RS, paste0('nicms_healthy_norm_pred_', ver, '.csv'))); cat(ver, 'done\n')
}
