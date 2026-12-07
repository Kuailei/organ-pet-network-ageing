# Amendment 2: copy of code/partB_norm.R with I = amendment2_reseg/results/intermediate. Original:
# Part B healthy norm (§3.4.1): per edge W_e ~ s(age, bs='cr', k=6) + male (REML) in PET/CT healthy (n = 220),
# no scanner, no BMI; predictions for patients (age already clamped to the healthy range). raw and scale-normalised W'.
suppressPackageStartupMessages({library(mgcv); library(data.table)})
I <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf/amendment2_reseg/results/intermediate'
for (ver in c('raw', 'scaled')) {
  sfx <- if (ver == 'raw') '' else 'scaled'
  H <- fread(file.path(I, paste0('partB_healthy_W', sfx, '.csv'))); P <- fread(file.path(I, paste0('partB_patients_W', sfx, '.csv')))
  edges <- setdiff(names(H), c('id', 'age', 'male', 'm'))
  pred <- data.table(id = P$id); edf <- numeric(length(edges))
  for (k in seq_along(edges)) {
    e <- edges[k]; d <- data.frame(age = H$age, male = H$male, y = H[[e]])
    f <- gam(y ~ s(age, bs = 'cr', k = 6) + male, data = d, method = 'REML')
    pred[[e]] <- as.numeric(predict(f, data.frame(age = P$age, male = P$male))); edf[k] <- sum(f$edf) - 2
  }
  fwrite(pred, file.path(I, paste0('partB_norm_pred_', ver, '.csv')))
  fwrite(data.table(edge = edges, edf_age = edf), file.path(I, paste0('partB_norm_edf_', ver, '.csv')))
  cat(ver, 'done', length(edges), 'edges\n')
}
