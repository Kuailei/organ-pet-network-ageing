# R7 check figures (vector PDF). Usage: Rscript s09_figures.R <run_dir>
run <- commandArgs(TRUE)[1]
suppressPackageStartupMessages({library(ggplot2); library(patchwork)})
sd <- file.path(run, '14_source_data'); fd <- file.path(run, '13_figures')
dir.create(fd, showWarnings = FALSE)
rd <- function(f) read.csv(file.path(sd, f), stringsAsFactors = FALSE, check.names = FALSE)
FONT <- 'Arial'; DARK <- '#262626'; GREY <- '#9A9A9A'; RED <- '#B2182B'; BLUE <- '#2166AC'; ORANGE <- '#C0651A'
th <- theme_classic(base_size = 6.5, base_family = FONT) +
  theme(axis.line = element_line(linewidth = .25, colour = DARK), axis.ticks = element_line(linewidth = .25, colour = DARK),
        axis.text = element_text(size = 5.8, colour = DARK), strip.background = element_blank(), strip.text = element_text(size = 6.3, face = 'bold'),
        legend.text = element_text(size = 5.8), legend.key.size = unit(3, 'mm'), plot.title = element_text(size = 6.8, face = 'bold'),
        plot.subtitle = element_text(size = 5.6), plot.margin = margin(2, 3, 2, 2, 'mm'))
save_pdf <- function(p, f, w, h) ggsave(file.path(fd, f), p, width = w, height = h, units = 'mm', device = cairo_pdf, bg = 'white')
excl0 <- function(lo, hi) is.finite(lo) & is.finite(hi) & (lo > 0 | hi < 0)
M <- rd('check1_metric_criteria.csv')
mlab <- setNames(paste0(M$metric, ' ', M$label), M$metric)
lev <- rev(M$metric)

# 1 ---- metric x criterion heatmap
cr <- list(
  list(k = 'C1 ICC (R1)', v = M$icc_median, lo = M$icc_diff_ci_low, hi = M$icc_diff_ci_high, better = 1),
  list(k = 'C3 rho', v = M$rho, lo = M$rho_diff_ci_low, hi = M$rho_diff_ci_high, better = 1),
  list(k = 'C4 cos A (MRI)', v = M$C4_cos_A_vs_M0_MRI, lo = NA, hi = NA, better = 1),
  list(k = 'C4 cos A (CT)', v = M$C4_cos_A_vs_M0_CT, lo = NA, hi = NA, better = 1),
  list(k = 'C5 score (CT)', v = M$C5_score_CT, lo = M$C5_diff_CT_ci_low, hi = M$C5_diff_CT_ci_high, better = 1),
  list(k = 'C6 cosine (MRI)', v = M$C6_cosine_MRI, lo = M$C6_cosine_diff_MRI_ci_low, hi = M$C6_cosine_diff_MRI_ci_high, better = 1),
  list(k = 'C6 cosine (CT)', v = M$C6_cosine_CT, lo = M$C6_cosine_diff_CT_ci_low, hi = M$C6_cosine_diff_CT_ci_high, better = 1),
  list(k = 'C7 |r| log m (MRI)', v = M$C7_median_abs_r_MRI, lo = M$C7_diff_MRI_ci_low, hi = M$C7_diff_MRI_ci_high, better = -1),
  list(k = 'C7 |r| log m (CT)', v = M$C7_median_abs_r_CT, lo = M$C7_diff_CT_ci_low, hi = M$C7_diff_CT_ci_high, better = -1))
H <- do.call(rbind, lapply(cr, function(z) {
  s <- z$better * z$v; s <- (s - min(s, na.rm = TRUE)) / max(1e-12, diff(range(s, na.rm = TRUE)))
  data.frame(metric = M$metric, criterion = z$k, value = z$v, scaled = s, star = ifelse(M$metric != 'M0' & excl0(z$lo, z$hi), '*', ''))
}))
H$metric <- factor(H$metric, lev); H$criterion <- factor(H$criterion, sapply(cr, `[[`, 'k'))
p1 <- ggplot(H, aes(criterion, metric, fill = scaled)) + geom_tile(colour = 'white', linewidth = .3) +
  geom_text(aes(label = paste0(sprintf('%.2f', value), star)), size = 1.9, family = FONT) +
  scale_fill_gradient(low = '#F7F7F7', high = '#4393C3', na.value = 'grey90', name = 'better\n(column-scaled)') +
  scale_y_discrete(labels = mlab) + labs(x = NULL, y = NULL, title = 'Metric benchmark: criteria C1-C7',
  subtitle = '* = 95% CI of the paired difference vs M0 excludes 0 (C4: no CI). C7 lower = better.') + th +
  theme(axis.text.x = element_text(angle = 35, hjust = 1))
save_pdf(p1, 'Check1_metric_criteria_heatmap.pdf', 183, 95)

# 2 ---- pairwise cosine of ageing directions
C <- rd('check2_direction_cosine.csv')
C$metric_a <- factor(C$metric_a, M$metric[M$metric %in% C$metric_a]); C$metric_b <- factor(C$metric_b, rev(levels(C$metric_a)))
p2 <- ggplot(C, aes(metric_a, metric_b, fill = cosine)) + geom_tile(colour = 'white', linewidth = .2) +
  geom_text(aes(label = sprintf('%.2f', cosine)), size = 1.5, family = FONT) +
  scale_fill_gradient2(low = BLUE, mid = 'white', high = RED, limits = c(-1, 1), name = 'cosine') +
  facet_wrap(~cohort) + labs(x = NULL, y = NULL, title = 'Cosine between ageing directions of all metrics (105 standardized age effects)') + th +
  theme(axis.text.x = element_text(angle = 90, hjust = 1, vjust = .5)) + coord_equal()
save_pdf(p2, 'Check2_direction_cosine.pdf', 183, 95)

# 3 ---- C3 rho and C1 ICC
R <- rd('check3_rho_icc.csv'); R$metric <- factor(R$metric, lev)
m0 <- R[R$metric == 'M0', ]
p3a <- ggplot(R, aes(rho, metric)) + geom_vline(xintercept = m0$rho, linetype = 2, colour = GREY, linewidth = .3) +
  geom_vline(xintercept = 0, colour = GREY, linewidth = .2) +
  geom_errorbar(aes(xmin = rho_ci_low, xmax = rho_ci_high), width = 0, orientation = 'y', linewidth = .35) + geom_point(size = 1.2, colour = RED) +
  scale_y_discrete(labels = mlab) + labs(x = 'C3 cross-platform Spearman rho (bootstrap 95% CI)', y = NULL, title = 'Replication (C3)') + th
p3b <- ggplot(R, aes(icc_median, metric)) + geom_vline(xintercept = m0$icc_median, linetype = 2, colour = GREY, linewidth = .3) +
  geom_errorbar(aes(xmin = icc_median_ci_low, xmax = icc_median_ci_high), width = 0, orientation = 'y', linewidth = .35) + geom_point(size = 1.2, colour = BLUE) +
  labs(x = 'C1 median edge ICC(2,1) (bootstrap 95% CI)', y = NULL, title = 'Test-retest (C1)') + th + theme(axis.text.y = element_blank())
save_pdf(p3a | p3b, 'Check3_C3_rho_C1_icc.pdf', 183, 75)

# 4 ---- decompositions
D <- rd('check4_decomposition.csv')
DL <- rbind(data.frame(D[, c('cohort', 'edge_id', 'group')], part = 'between (-2 dC)', value = D$between),
            data.frame(D[, c('cohort', 'edge_id', 'group')], part = 'within (dW_A + dW_B)', value = D$within))
DL$edge_id <- gsub('__', '–', DL$edge_id); DL$cohort <- factor(DL$cohort, c('PETMRI', 'PETCT')); D$cohort <- factor(D$cohort, c('PETMRI', 'PETCT'))
p4a <- ggplot(DL, aes(value, edge_id, fill = part)) + geom_col(width = .7) + geom_vline(xintercept = 0, linewidth = .2) +
  geom_point(data = transform(D, edge_id = gsub('__', '–', edge_id)), aes(total, edge_id), inherit.aes = FALSE, size = .9) +
  scale_fill_manual(values = c('between (-2 dC)' = ORANGE, 'within (dW_A + dW_B)' = '#5AAE61'), name = NULL) +
  facet_grid(group ~ cohort, scales = 'free_y', space = 'free_y') + labs(x = 'Age effect of -ED (41->68, / SD of ED); dot = total', y = NULL,
  title = 'Between- vs within-organ decomposition (top 5 convergent / divergent edges)') + th + theme(legend.position = 'bottom')
S4 <- unique(D[D$cohort == 'PETMRI', c('edge_id', 'group', 'shape_share_MRI', 'shape_share_CT')])
S4L <- rbind(data.frame(edge_id = S4$edge_id, group = S4$group, cohort = 'PETMRI', share = S4$shape_share_MRI),
             data.frame(edge_id = S4$edge_id, group = S4$group, cohort = 'PETCT', share = S4$shape_share_CT))
S4L$edge_id <- gsub('__', '–', S4L$edge_id)
p4b <- ggplot(S4L, aes(share, edge_id, colour = cohort)) + geom_vline(xintercept = c(0, 1), colour = GREY, linewidth = .2) + geom_point(size = 1.2) +
  scale_colour_manual(values = c(PETMRI = RED, PETCT = BLUE), name = NULL) + facet_grid(group ~ ., scales = 'free_y', space = 'free_y') +
  labs(x = 'Shape share = contrast(M5) / contrast(M1)', y = NULL, title = 'Location vs shape') + th + theme(legend.position = 'bottom')
save_pdf(p4a + p4b + plot_layout(widths = c(2.2, 1)), 'Check4_decomposition.pdf', 183, 95)

# 5 ---- band low share, convergent vs divergent
B <- rd('check5_band_contrasts.csv'); B <- B[B$sig_direction != 'ns' & is.finite(B$low_share), ]
B$cohort <- factor(B$cohort, c('PETMRI', 'PETCT'))
p5a <- ggplot(B, aes(sig_direction, low_share, colour = sig_direction)) + geom_hline(yintercept = 0, colour = GREY, linewidth = .2) +
  geom_boxplot(outlier.shape = NA, width = .5, linewidth = .3) + geom_jitter(width = .12, size = .6, alpha = .7) +
  scale_colour_manual(values = c(convergent = RED, divergent = BLUE), guide = 'none') + facet_wrap(~cohort) +
  labs(x = NULL, y = 'Low-band share of the ED age effect', title = 'SUV-band decomposition: low-band (fat-like) share',
       subtitle = 'Figure 1 significant edges (E7 PET/MRI); |total| >= 0.1 SD') + th
BS <- rd('check5_band_sensitivity.csv'); BS$cohort <- factor(BS$cohort, c('PETMRI', 'PETCT'))
p5b <- ggplot(BS, aes(difference, version, colour = cohort)) + geom_vline(xintercept = 0, colour = GREY, linewidth = .2) + geom_point(size = 1.3) +
  scale_colour_manual(values = c(PETMRI = RED, PETCT = BLUE), name = NULL) +
  labs(x = 'Median low share: convergent - divergent', y = NULL, title = 'Cut-point sensitivity') + th + theme(legend.position = 'bottom')
save_pdf(p5a + p5b + plot_layout(widths = c(1.6, 1)), 'Check5_band_low_share.pdf', 183, 75)

# 6 ---- fat-like fraction curves and sensitivity
FC <- rd('check6_fat_curves.csv'); FC$cohort <- factor(FC$cohort, c('PETMRI', 'PETCT'))
p6a <- ggplot(FC, aes(age, fit, colour = cohort, fill = cohort)) + geom_ribbon(aes(ymin = ci_low, ymax = ci_high), alpha = .18, colour = NA) +
  geom_line(linewidth = .4) + scale_colour_manual(values = c(PETMRI = RED, PETCT = BLUE), name = NULL) +
  scale_fill_manual(values = c(PETMRI = RED, PETCT = BLUE), name = NULL) + facet_wrap(~organ, scales = 'free_y', ncol = 5) +
  labs(x = 'Age (years)', y = 'Fat-like fraction (SUV < own subcutaneous P90)', title = 'Fat-like tissue fraction by organ and age') + th +
  theme(legend.position = 'bottom')
FS <- rd('check6_fat_contrasts_sensitivity.csv'); FS <- FS[is.finite(FS$contrast_std), ]
FS$cohort <- factor(FS$cohort, c('PETMRI', 'PETCT'))
p6b <- ggplot(FS, aes(contrast_std, organ, colour = version)) + geom_vline(xintercept = 0, colour = GREY, linewidth = .2) +
  geom_point(size = 1, position = position_dodge(width = .6)) + facet_wrap(~cohort) +
  labs(x = 'Standardized contrast 41->68 (/ organ SD)', y = NULL, title = 'Threshold sensitivity', colour = NULL) + th + theme(legend.position = 'bottom')
save_pdf(p6a / p6b + plot_layout(heights = c(1.6, 1)), 'Check6_fat_fraction.pdf', 183, 210)

# 7 ---- mechanism score and BMI projection
K <- rd('check7_mechanism_bmi.csv'); K <- K[!is.na(K$C5_score_CT_ci_low), ]
K$metric <- factor(K$metric, lev)
KL <- rbind(data.frame(metric = K$metric, cohort = 'PETMRI (descriptive)', v = K$C5_score_MRI, lo = K$C5_score_MRI_ci_low, hi = K$C5_score_MRI_ci_high),
            data.frame(metric = K$metric, cohort = 'PETCT (test)', v = K$C5_score_CT, lo = K$C5_score_CT_ci_low, hi = K$C5_score_CT_ci_high))
p7a <- ggplot(KL, aes(v, metric, colour = cohort)) + geom_vline(xintercept = 0, colour = GREY, linewidth = .2) +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0, orientation = 'y', linewidth = .35, position = position_dodge(width = .5)) +
  geom_point(size = 1.1, position = position_dodge(width = .5)) + scale_colour_manual(values = c('PETMRI (descriptive)' = RED, 'PETCT (test)' = BLUE), name = NULL) +
  scale_y_discrete(labels = mlab) + labs(x = 'C5 mechanism score (convergent - divergent contrast)', y = NULL, title = 'Mechanism (C5)') + th +
  theme(legend.position = 'bottom')
BL <- rbind(data.frame(metric = K$metric, cohort = 'PETMRI', v = K$C6_cosine_MRI, lo = K$C6_cosine_MRI_ci_low, hi = K$C6_cosine_MRI_ci_high),
            data.frame(metric = K$metric, cohort = 'PETCT', v = K$C6_cosine_CT, lo = K$C6_cosine_CT_ci_low, hi = K$C6_cosine_CT_ci_high))
p7b <- ggplot(BL, aes(v, metric, colour = cohort)) + geom_vline(xintercept = 0, colour = GREY, linewidth = .2) +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0, orientation = 'y', linewidth = .35, position = position_dodge(width = .5)) +
  geom_point(size = 1.1, position = position_dodge(width = .5)) + scale_colour_manual(values = c(PETMRI = RED, PETCT = BLUE), name = NULL) +
  labs(x = 'C6 BMI effect: cosine with own ageing direction', y = NULL, title = 'BMI projection (C6)') + th +
  theme(axis.text.y = element_blank(), legend.position = 'bottom')
save_pdf(p7a | p7b, 'Check7_mechanism_bmi.pdf', 183, 85)
cat('figures done\n')
