# Stage 07: check figures (R, ggplot2 / patchwork, vector PDF). Usage: Rscript s07_figures.R <run_dir>
suppressMessages({library(ggplot2); library(patchwork)})
args <- commandArgs(TRUE); run <- args[1]; fd <- file.path(run, '07_figures')
rd <- function(...) read.csv(file.path(run, ...), stringsAsFactors = FALSE)
sets <- c('C0', 'P0', 'P1', 'P2', 'P3', 'P4', 'P0s')
lab_set <- c(C0 = 'C0 covariates', P0 = 'P0 ED network', P1 = 'P1 |mean diff| network', P2 = 'P2 organ SUVmean',
             P3 = 'P3 SUVmean + ED', P4 = 'P4 first-order (8x15)', P0s = 'P0s ED strength')
col_set <- c(C0 = 'grey60', P0 = '#2a6fb0', P1 = '#7aa6d6', P2 = '#c0392b', P3 = '#6c3483', P4 = '#d68910', P0s = '#1e8449')
unit <- c(age = 'MAE (years)', bmi = 'MAE (kg/m2)')
th <- theme_bw(base_size = 9) + theme(panel.grid.minor = element_blank())
save <- function(p, f, w = 180, h = 110) ggsave(file.path(fd, f), p, width = w, height = h, units = 'mm', device = cairo_pdf)

# 1 setting A MAE per feature set (age and BMI)
A <- rd('02_external', 'A_mae.csv'); A$feature_set <- factor(A$feature_set, sets)
for (tg in c('age', 'bmi')) {
  d <- A[A$target == tg, ]
  p <- ggplot(d, aes(feature_set, mae, colour = feature_set)) + geom_pointrange(aes(ymin = mae_ci_low, ymax = mae_ci_high)) +
    geom_hline(yintercept = d$mae[d$feature_set == 'P2'], linetype = 2, colour = col_set['P2']) +
    scale_colour_manual(values = col_set, labels = lab_set) + scale_x_discrete(labels = lab_set) +
    labs(x = NULL, y = unit[tg], title = sprintf('Setting A (train PET/MRI, test PET/CT): %s', toupper(tg)), colour = NULL) +
    th + theme(axis.text.x = element_text(angle = 30, hjust = 1), legend.position = 'none')
  save(p, sprintf('Check1%s_A_mae_%s.pdf', ifelse(tg == 'age', 'a', 'b'), tg), 120, 90)
}

# 2 setting A gains H1-H5
G <- rd('02_external', 'A_gains.csv'); G <- G[G$primary %in% c('True', 'TRUE', TRUE), ]
G$lab <- sprintf('%s: %s vs %s', G$comparison, G$set_x, G$set_ref); G$lab <- factor(G$lab, rev(unique(G$lab)))
p <- ggplot(G, aes(gain, lab)) + geom_vline(xintercept = 0, linetype = 2) +
  geom_pointrange(aes(xmin = gain_ci_low, xmax = gain_ci_high, colour = gain_ci_low > 0 | gain_ci_high < 0)) +
  geom_text(aes(label = sprintf('q = %.3f', q)), vjust = -0.9, size = 2.4) +
  scale_colour_manual(values = c(`FALSE` = 'grey40', `TRUE` = '#c0392b'), guide = 'none') +
  facet_wrap(~target, scales = 'free_x', labeller = labeller(target = c(age = 'Age (years)', bmi = 'BMI (kg/m2)'))) +
  labs(x = 'Gain = MAE(reference) - MAE(comparison)  (> 0: comparison better)', y = NULL, title = 'Setting A paired gains (bootstrap 95% CI)') + th
save(p, 'Check2_A_gains.pdf', 180, 90)

# 3 settings B, C fold MAE distributions
FB <- rbind(rd('03_cv_mri', 'B_fold_mae.csv')[, c('target', 'setting', 'feature_set', 'mae')],
            rd('04_cv_ct', 'C_fold_mae.csv')[, c('target', 'setting', 'feature_set', 'mae')])
FB$feature_set <- factor(FB$feature_set, sets)
p <- ggplot(FB, aes(feature_set, mae, fill = feature_set)) + geom_boxplot(outlier.size = .4, linewidth = .3) +
  scale_fill_manual(values = col_set, guide = 'none') +
  facet_grid(target ~ setting, scales = 'free_y', labeller = labeller(setting = c(B = 'B: PET/MRI nested CV', C = 'C: PET/CT nested CV'))) +
  labs(x = NULL, y = 'Fold MAE', title = 'Repeated nested CV (10 folds x repeats)') + th + theme(axis.text.x = element_text(angle = 30, hjust = 1))
save(p, 'Check3_BC_mae_boxplots.pdf', 180, 120)

# 4 predicted vs true, P2 and P3, PET/CT
P <- rd('02_external', 'A_predictions.csv')
L <- do.call(rbind, lapply(c('P2', 'P3'), function(s) data.frame(target = P$target, true = P$true_value, pred = P[[paste0('pred_', s)]], set = s)))
mk <- function(tg) {
  d <- L[L$target == tg, ]
  ggplot(d, aes(true, pred, colour = set)) + geom_abline(linetype = 2) + geom_point(size = .6, alpha = .6) +
    geom_smooth(method = 'lm', se = FALSE, linewidth = .5, formula = y ~ x) + scale_colour_manual(values = col_set[c('P2', 'P3')], labels = lab_set) +
    coord_equal() + labs(x = paste('True', tg), y = paste('Predicted', tg), colour = NULL, title = sprintf('PET/CT test: %s', toupper(tg))) + th
}
save(mk('age') + mk('bmi') + plot_layout(guides = 'collect'), 'Check4_pred_vs_true.pdf', 180, 90)

# 5 learning curves
LC <- rd('06_supplementary', 'learning_curve.csv')
p <- ggplot(LC, aes(n_train, mae_mean, colour = feature_set)) + geom_line() + geom_point() +
  geom_errorbar(aes(ymin = mae_mean - ifelse(is.na(mae_sd), 0, mae_sd), ymax = mae_mean + ifelse(is.na(mae_sd), 0, mae_sd)), width = 8) +
  scale_colour_manual(values = col_set, labels = lab_set) + facet_wrap(~target, scales = 'free_y') +
  labs(x = 'PET/MRI training size', y = 'PET/CT MAE (mean +- SD over draws)', colour = NULL, title = 'Learning curves (setting A)') + th
save(p, 'Check5_learning_curves.pdf', 180, 85)

# 6 sensitivity summary
S <- rd('05_sensitivity', 'sensitivity_gains.csv'); S <- S[S$primary %in% c('True', 'TRUE', TRUE), ]
M <- G[, names(G) %in% names(S)]; M$variant <- 'main (ridge)'
S <- rbind(M[, intersect(names(M), names(S))], S[, intersect(names(M), names(S))])
S$variant <- factor(S$variant, c('main (ridge)', 'elastic_net', 'gbm', 'platform_std', 'EX'))
p <- ggplot(S, aes(gain, comparison, colour = variant)) + geom_vline(xintercept = 0, linetype = 2) +
  geom_pointrange(aes(xmin = gain_ci_low, xmax = gain_ci_high), position = position_dodge(width = .6), size = .2) +
  facet_wrap(~target, scales = 'free_x') + scale_y_discrete(limits = rev(paste0('H', 1:5))) +
  labs(x = 'Gain (95% bootstrap CI)', y = NULL, colour = NULL, title = 'Setting A sensitivity analyses') + th
save(p, 'Check6_sensitivity.pdf', 180, 100)
cat('figures done\n')
