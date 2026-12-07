# R8 check figures (vector PDF). Usage: Rscript s06_figures.R <run_dir>
run <- commandArgs(TRUE)[1]
suppressPackageStartupMessages({library(ggplot2); library(patchwork)})
sd <- file.path(run, '07_source_data'); fd <- file.path(run, '06_figures'); dir.create(fd, showWarnings = FALSE)
rd <- function(f) read.csv(file.path(sd, f), stringsAsFactors = FALSE, check.names = FALSE)
FONT <- 'Arial'; DARK <- '#262626'; GREY <- '#9A9A9A'; RED <- '#B2182B'; BLUE <- '#2166AC'
th <- theme_classic(base_size = 6.5, base_family = FONT) +
  theme(axis.line = element_line(linewidth = .25, colour = DARK), axis.ticks = element_line(linewidth = .25, colour = DARK),
        axis.text = element_text(size = 5.8, colour = DARK), strip.background = element_blank(), strip.text = element_text(size = 6.3, face = 'bold'),
        legend.text = element_text(size = 5.8), legend.key.size = unit(3, 'mm'), plot.title = element_text(size = 6.8, face = 'bold'),
        plot.subtitle = element_text(size = 5.6), plot.margin = margin(2, 3, 2, 2, 'mm'))
save_pdf <- function(p, f, w, h) ggsave(file.path(fd, f), p, width = w, height = h, units = 'mm', device = cairo_pdf, bg = 'white')
ORG <- c('pancreas', 'adrenal_glands', 'vertebrae', 'skeletal_muscle', 'liver', 'spleen')
CO <- c(PETMRI = 'PET/MRI: Dixon FF (%)', PETCT = 'PET/CT: CT fat index (-HU)')

# 1 ---- fat-index age curves
C <- rd('check1_fat_index_curves.csv'); C <- C[C$organ %in% ORG, ]; C$organ <- factor(C$organ, ORG); C$cohort <- factor(CO[C$cohort], CO)
p1 <- ggplot(C, aes(age, fit)) + geom_ribbon(aes(ymin = ci_low, ymax = ci_high), fill = GREY, alpha = .3) + geom_line(linewidth = .4, colour = RED) +
  facet_wrap(cohort ~ organ, scales = 'free_y', ncol = 6) + labs(x = 'Age (years)', y = 'Fat index (adjusted for sex, BMI; PET/CT scanner)',
  title = 'Organ fat indices by age', subtitle = 'Dixon FF = signal fat fraction fat/(fat+water), not quantitative PDFF; CT fat index = -HU') + th
save_pdf(p1, 'Check1_fat_index_age_curves.pdf', 183, 80)

# 2 ---- key edges: total vs adjusted
P <- rd('check2_3_mediation_105.csv')
key <- c('pancreas__skeletal_muscle', 'skeletal_muscle__vertebrae', 'pancreas__subcutaneous_fat', 'pancreas__torso_fat', 'spleen__pancreas', 'spleen__vertebrae')
K <- P[P$edge_id %in% key, ]
KL <- rbind(data.frame(K[, c('cohort', 'edge_id', 'group')], model = 'total', v = K$a_total, lo = K$a_total_ci_low, hi = K$a_total_ci_high),
            data.frame(K[, c('cohort', 'edge_id', 'group')], model = 'adjusted for fat indices', v = K$a_adj, lo = K$a_adj_ci_low, hi = K$a_adj_ci_high))
KL$edge_id <- factor(gsub('__', '–', KL$edge_id), rev(gsub('__', '–', key))); KL$cohort <- factor(KL$cohort, c('PETMRI', 'PETCT'))
p2 <- ggplot(KL, aes(v, edge_id, colour = model)) + geom_vline(xintercept = 0, colour = GREY, linewidth = .2) +
  geom_errorbar(aes(xmin = lo, xmax = hi), width = 0, orientation = 'y', linewidth = .35, position = position_dodge(width = .5)) +
  geom_point(size = 1.1, position = position_dodge(width = .5)) + scale_colour_manual(values = c(total = DARK, 'adjusted for fat indices' = RED), name = NULL) +
  facet_wrap(~cohort) + labs(x = 'Edge age contrast 41->68 (/ E7 PET/MRI SD), bootstrap 95% CI', y = NULL, title = 'Pre-specified edges: total vs adjusted') +
  th + theme(legend.position = 'bottom')
save_pdf(p2, 'Check2_key_edges_total_vs_adjusted.pdf', 140, 75)

# 3 ---- proportion explained, convergent vs divergent
Q <- P[P$group != 'other' & is.finite(P$proportion), ]; Q$cohort <- factor(Q$cohort, c('PETMRI', 'PETCT'))
p3 <- ggplot(Q, aes(group, proportion, colour = group)) + geom_hline(yintercept = 0, colour = GREY, linewidth = .2) +
  geom_boxplot(outlier.shape = NA, width = .5, linewidth = .3) + geom_jitter(width = .12, size = .7, alpha = .7) +
  scale_colour_manual(values = c(convergent = RED, divergent = BLUE), guide = 'none') + facet_wrap(~cohort) + coord_cartesian(ylim = c(-1.5, 1.5)) +
  labs(x = NULL, y = 'Proportion of age contrast explained', title = 'Figure 1 significant edges with total CI excluding 0',
       subtitle = 'y axis clipped to [-1.5, 1.5]') + th
save_pdf(p3, 'Check3_proportion_convergent_vs_divergent.pdf', 110, 70)

# 4 ---- fat index vs R7 fat-like fraction
if (file.exists(file.path(sd, 'check4_fat_index_vs_R7.csv'))) {
  R <- rd('check4_fat_index_vs_R7.csv'); R <- R[is.finite(R$fat_index) & is.finite(R$R7_fatlike), ]
  R$organ <- factor(R$organ, ORG); R$cohort <- factor(CO[R$cohort], CO)
  p4 <- ggplot(R, aes(fat_index, R7_fatlike)) + geom_point(size = .3, alpha = .35) + geom_smooth(method = 'loess', formula = y ~ x, se = FALSE, colour = RED, linewidth = .4) +
    facet_wrap(cohort ~ organ, scales = 'free', ncol = 6) + labs(x = 'Fat index (Dixon FF % / -HU)', y = 'R7 PET fat-like fraction', title = 'Fat index vs PET fat-like fraction') + th
  save_pdf(p4, 'Check4_fat_index_vs_R7.pdf', 183, 80)
}

# 5 ---- Dixon QC
Dq <- rd('check5_dixon_qc.csv')
DL <- rbind(data.frame(what = 'Subcutaneous fat FF median', v = Dq$sat_median, flag = Dq$global_swap),
            data.frame(what = 'Brain FF median (noise floor)', v = Dq$brain_median, flag = Dq$global_swap))
DL$flag <- ifelse(DL$flag %in% c(TRUE, 'True'), 'excluded (global swap)', 'included')
p5 <- ggplot(DL[is.finite(DL$v), ], aes(v, fill = flag)) + geom_histogram(bins = 60, colour = NA) + facet_wrap(~what, scales = 'free') +
  scale_fill_manual(values = c('included' = GREY, 'excluded (global swap)' = RED), name = NULL) +
  labs(x = 'Dixon FF (%)', y = 'Subjects', title = 'Dixon QC', subtitle = sprintf('local swaps (z-band voxels removed) in %d subjects', sum(Dq$local_swap %in% c(TRUE, 'True')))) +
  th + theme(legend.position = 'bottom')
save_pdf(p5, 'Check5_dixon_qc.pdf', 120, 65)
cat('figures done\n')
