# R3 global-scale check figures; vector PDF only (cairo_pdf, Arial). Usage: Rscript 04_figures.R <run_dir>
run <- commandArgs(TRUE)[1]
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(ggrepel)})
fd <- file.path(run, '07_figures'); sd <- file.path(run, '08_source_data')
rd <- function(...) read.csv(file.path(run, ...), stringsAsFactors = FALSE, check.names = FALSE)
wsrc <- function(df, f) write.csv(df, file.path(sd, f), row.names = FALSE)
BLUE <- '#2B6CB0'; ORANGE <- '#C0651A'; GREY <- '#8C8C8C'; DARK <- '#262626'; RED <- '#B2182B'; FONT <- 'Arial'
th <- theme_classic(base_size = 6.5, base_family = FONT) +
  theme(axis.line = element_line(linewidth = .25, colour = DARK), axis.ticks = element_line(linewidth = .25, colour = DARK),
        axis.text = element_text(size = 6, colour = DARK), strip.background = element_blank(), strip.text = element_text(size = 6.3, face = 'bold'),
        legend.text = element_text(size = 5.8), legend.title = element_text(size = 6), legend.key.size = unit(3, 'mm'),
        plot.title = element_text(size = 6.8, face = 'bold'), plot.subtitle = element_text(size = 5.8), plot.margin = margin(2, 3, 2, 2, 'mm'))
COH <- c(PETMRI = 'PET/MRI (discovery)', PETCT = 'PET/CT (validation)')
VL <- c(V0 = 'V0 original', V1 = 'V1 ÷ median (primary)', V2 = 'V2 ÷ mean', V3 = 'V3 SUL', V4 = 'V4 GAM + log m', V5_V0 = 'V5 V0 − PC1', V5_V1 = 'V5 V1 − PC1')
NAMES <- c('brain','spleen','kidney','liver','stomach','pancreas','adrenal_glands','lung','thyroid_gland','intestine','heart','subcutaneous_fat','torso_fat','skeletal_muscle','vertebrae')
DISP <- c(brain='Brain',spleen='Spleen',kidney='Kidneys',liver='Liver',stomach='Stomach',pancreas='Pancreas',adrenal_glands='Adrenal glands',lung='Lungs',
          thyroid_gland='Thyroid',intestine='Intestine',heart='Heart',subcutaneous_fat='Subcutaneous adipose tissue',torso_fat='Visceral adipose tissue',
          skeletal_muscle='Skeletal muscle',vertebrae='Vertebrae')
ord <- tryCatch(read.csv('/mnt/HDD_1/HDD2_users/hanfei/age/age_pet_connectomes/coaging_results/coaging_246be65e8a64/heatmap_cluster_order.csv')$roi, error = function(e) NAMES)
pos <- setNames(seq_along(ord), ord)
fmt <- function(x, d = 2) formatC(as.numeric(x), format = 'f', digits = d)
fp <- function(p) ifelse(is.na(p), 'NA', ifelse(p < 0.001, formatC(p, format = 'e', digits = 1), formatC(p, format = 'f', digits = 3)))
save_pdf <- function(p, f, w, h) ggsave(file.path(fd, f), p, width = w, height = h, units = 'mm', device = cairo_pdf, bg = 'white')
met <- rd('05_coaging', 'variant_metrics.csv'); ed <- rd('05_coaging', 'edges_all_variants.csv')

# ---- Fig a: m_i vs age
lv <- do.call(rbind, lapply(names(COH), function(co) cbind(rd('02_global_level', paste0('global_level_', co, '.csv')), cohort = co)))
cv <- do.call(rbind, lapply(names(COH), function(co) cbind(rd('02_global_level', paste0('level_gam_', co, '_curves.csv')), cohort = co)))
st <- do.call(rbind, lapply(names(COH), function(co) cbind(rd('02_global_level', paste0('level_gam_', co, '_stats.csv')), cohort = co)))
cv <- cv[cv$sample == 'all' & cv$outcome == 'm_median', ]; s1 <- st[st$sample == 'all' & st$outcome == 'm_median', ]
lv$cohort_l <- factor(COH[lv$cohort], COH); cv$cohort_l <- factor(COH[cv$cohort], COH); s1$cohort_l <- factor(COH[s1$cohort], COH)
lv$group <- ifelse(lv$is_ref %in% c(TRUE, 'True'), 'Young reference (<45 y)', 'Non-reference')
pa <- ggplot(lv, aes(age, m_median)) + geom_point(aes(colour = group), size = .5, alpha = .55) +
  geom_ribbon(data = cv, aes(x = age, ymin = ci_low, ymax = ci_high), inherit.aes = FALSE, fill = ORANGE, alpha = .2) +
  geom_line(data = cv, aes(age, fit), colour = ORANGE, linewidth = .5) +
  geom_text(data = s1, aes(x = -Inf, y = Inf, label = sprintf('n = %d; GAM age P = %s (edf %s)\nmale β = %s (P = %s); BMI β = %s/unit (P = %s)', n, fp(p_age), fmt(edf_age, 1),
                                                              fmt(beta_male, 3), fp(p_male), fmt(beta_BMI, 3), fp(p_BMI))), hjust = -.03, vjust = 1.1, size = 1.8, family = FONT) +
  scale_colour_manual(values = c('Young reference (<45 y)' = GREY, 'Non-reference' = BLUE), name = NULL) +
  facet_wrap(~cohort_l, scales = 'free_y') + labs(x = 'Age (years)', y = 'Global uptake level m (weighted median SUV, 15-organ union)',
  title = 'Global uptake level versus age', subtitle = 'GAM: m ~ s(age, k = 6) + male + BMI (curve at mean sex, centred BMI; 95% CI)') + th + theme(legend.position = 'bottom')
save_pdf(pa, 'Fig_a_global_level_vs_age.pdf', 170, 85)
wsrc(lv, 'Fig_a_global_level_points.csv'); wsrc(cv, 'Fig_a_global_level_curves.csv'); wsrc(st, 'Fig_a_global_level_stats.csv')

# ---- Fig b: V0 vs V1 matrices
mat <- function(co, v) { x <- ed[ed$cohort == co & ed$variant == v, ]
  rbind(data.frame(i = unname(pos[x$roi_i]), j = unname(pos[x$roi_j]), r = x$r), data.frame(i = unname(pos[x$roi_j]), j = unname(pos[x$roi_i]), r = x$r)) }
mb <- do.call(rbind, lapply(names(COH), function(co) do.call(rbind, lapply(c('V0', 'V1'), function(v) cbind(mat(co, v), cohort = unname(COH[co]), variant = unname(VL[v]))))))
mb$cohort <- factor(mb$cohort, COH); mb$variant <- factor(mb$variant, VL); lim <- max(abs(mb$r))
pb <- ggplot(mb, aes(j, i, fill = r)) + geom_tile(colour = 'white', linewidth = .15) +
  scale_fill_gradient2(low = '#2166AC', mid = 'white', high = RED, midpoint = 0, limits = c(-lim, lim), name = 'Residual r') +
  scale_x_continuous(breaks = 1:15, labels = DISP[ord], expand = c(0, 0)) + scale_y_reverse(breaks = 1:15, labels = DISP[ord], expand = c(0, 0)) +
  facet_grid(cohort ~ variant) + coord_fixed() + labs(x = NULL, y = NULL, title = 'Residual co-ageing before (V0) and after (V1) dividing by each person\'s global median SUV',
  subtitle = 'Same colour scale and organ order (R3 heatmap order); diagonal blank') +
  th + theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x = element_text(angle = 90, hjust = 1, vjust = .5, size = 4.8), axis.text.y = element_text(size = 4.8))
save_pdf(pb, 'Fig_b_matrices_V0_V1.pdf', 170, 165); wsrc(mb, 'Fig_b_matrices.csv')

# ---- Fig c: distribution of 105 r by variant
ed$variant_l <- factor(VL[ed$variant], VL); ed$cohort_l <- factor(COH[ed$cohort], COH)
met$variant_l <- factor(VL[met$variant], VL); met$cohort_l <- factor(COH[met$cohort], COH)
set.seed(1)
pc <- ggplot(ed, aes(variant_l, r)) + geom_hline(yintercept = 0, colour = GREY, linewidth = .25) +
  geom_jitter(aes(colour = significant %in% c(TRUE, 'True')), width = .18, size = .45, alpha = .7) +
  geom_errorbar(data = met, aes(x = variant_l, ymin = median_r_boot_low, ymax = median_r_boot_high), inherit.aes = FALSE, width = .25, linewidth = .45, colour = DARK) +
  geom_point(data = met, aes(variant_l, median_r), inherit.aes = FALSE, shape = 23, size = 1.6, fill = ORANGE, colour = DARK, stroke = .25) +
  scale_colour_manual(values = c(`TRUE` = BLUE, `FALSE` = GREY), labels = c(`TRUE` = 'BH q < 0.05', `FALSE` = 'q ≥ 0.05'), name = NULL) +
  facet_wrap(~cohort_l, ncol = 1) + labs(x = NULL, y = 'Residual co-ageing r (105 organ pairs)', title = 'Residual co-ageing across global-scale variants',
  subtitle = 'Diamond = median r with 95% subject-bootstrap CI; inference: 4,999 within-stratum permutations, BH over 105 edges') +
  th + theme(axis.text.x = element_text(angle = 30, hjust = 1), legend.position = 'bottom')
save_pdf(pc, 'Fig_c_variant_distributions.pdf', 150, 120); wsrc(ed, 'Fig_c_edges_all_variants.csv'); wsrc(met, 'Fig_c_variant_metrics.csv')

# ---- Fig d: V1 vs V0 scatter
d1 <- ed[ed$variant == 'V1', ]; d1$pair <- paste(DISP[d1$roi_i], DISP[d1$roi_j], sep = '–')
top <- do.call(rbind, lapply(split(d1, d1$cohort), function(x) x[order(-x$r_V0), ][1:5, ]))
ann <- met[met$variant == 'V1', ]; ann$lab <- sprintf('Spearman ρ = %s\nQAP P = %s', fmt(ann$spearman_vs_V0), fp(ann$qap_p_vs_V0))
lim2 <- range(c(d1$r, d1$r_V0))
pd_ <- ggplot(d1, aes(r_V0, r)) + geom_abline(linetype = 2, colour = GREY, linewidth = .25) + geom_hline(yintercept = 0, colour = GREY, linewidth = .2) +
  geom_point(size = .8, colour = BLUE, alpha = .8) + geom_point(data = top, size = 1, colour = ORANGE) +
  geom_text_repel(data = top, aes(label = pair), size = 1.8, family = FONT, segment.size = .2, min.segment.length = 0, seed = 1, max.overlaps = Inf) +
  geom_text(data = ann, aes(x = -Inf, y = Inf, label = lab), hjust = -.05, vjust = 1.1, size = 1.9, family = FONT, inherit.aes = FALSE) +
  facet_wrap(~cohort_l) + coord_equal(xlim = lim2, ylim = lim2) + labs(x = 'V0 residual r (original SUV)', y = 'V1 residual r (SUV ÷ global median)',
  title = 'Structure retained after global-median normalisation?', subtitle = 'Orange: five strongest V0 pairs; dashed: identity') + th
save_pdf(pd_, 'Fig_d_V1_vs_V0_scatter.pdf', 160, 85); wsrc(d1, 'Fig_d_V1_vs_V0.csv')

# ---- Fig e: organ participation ranks
nd <- rd('05_coaging', 'organ_participation.csv'); nd$variant_l <- factor(VL[nd$variant], VL); nd$cohort_l <- factor(COH[nd$cohort], COH)
nd$organ_l <- factor(DISP[nd$organ], DISP[ord])
pe <- ggplot(nd, aes(variant_l, organ_l, fill = mean_r)) + geom_tile(colour = 'white', linewidth = .2) +
  geom_text(aes(label = rank), size = 1.8, family = FONT) +
  scale_fill_gradient2(low = '#2166AC', mid = 'white', high = RED, midpoint = 0, name = 'Mean r with\nother 14 organs') +
  facet_wrap(~cohort_l) + labs(x = NULL, y = NULL, title = 'Organ participation (mean residual r with the other 14 organs)', subtitle = 'Numbers = rank within variant (1 = strongest)') +
  th + theme(axis.text.x = element_text(angle = 35, hjust = 1), axis.line = element_blank(), axis.ticks = element_blank())
save_pdf(pe, 'Fig_e_organ_participation.pdf', 170, 90); wsrc(nd, 'Fig_e_organ_participation.csv')

# ---- Fig f: PCA
pcs <- rd('06_pca', 'pca_summary.csv')
ld <- do.call(rbind, lapply(names(COH), function(co) do.call(rbind, lapply(c('V5_V0', 'V5_V1'), function(v) rd('06_pca', sprintf('%s_%s_pc1_loadings.csv', co, v))))))
ld$organ_l <- factor(DISP[ld$organ], rev(DISP[ord])); ld$cohort_l <- factor(COH[ld$cohort], COH); ld$base <- ifelse(ld$variant == 'V5_V0', 'V0 residuals', 'V1 residuals')
pcs$cohort_l <- factor(COH[pcs$cohort], COH); pcs$base <- ifelse(pcs$variant == 'V5_V0', 'V0 residuals', 'V1 residuals')
pcs$lab <- sprintf('PC1 %s%% var; cos(loadings, V_PET) = %s\nρ(PC1, m) = %s; ρ(PC1, age) = %s', fmt(100 * pcs$pc1_var_fraction, 1), fmt(pcs$cosine_loading_vs_signed_V_PET),
                   fmt(pcs$spearman_pc1_m_median), fmt(pcs$spearman_pc1_age))
pf1 <- ggplot(ld, aes(loading, organ_l, fill = base)) + geom_col(position = position_dodge(.75), width = .7) + geom_vline(xintercept = 0, linewidth = .25) +
  scale_fill_manual(values = c('V0 residuals' = GREY, 'V1 residuals' = BLUE), name = NULL) + facet_wrap(~cohort_l) +
  labs(x = 'PC1 loading (sign oriented to positive sum)', y = NULL, title = 'First principal component of organ residuals') + th + theme(legend.position = 'bottom')
pf2 <- ggplot(pcs) + geom_text(aes(x = 0, y = 0, label = lab), size = 1.9, family = FONT) + facet_grid(base ~ cohort_l) + theme_void(base_family = FONT) +
  theme(strip.text = element_text(size = 6, face = 'bold'))
mf <- do.call(rbind, lapply(names(COH), function(co) cbind(mat(co, 'V5_V1'), cohort = unname(COH[co])))); mf$cohort <- factor(mf$cohort, COH)
pf3 <- ggplot(mf, aes(j, i, fill = r)) + geom_tile(colour = 'white', linewidth = .15) +
  scale_fill_gradient2(low = '#2166AC', mid = 'white', high = RED, midpoint = 0, limits = c(-1, 1), name = 'r after\nPC1 removal') +
  scale_x_continuous(breaks = 1:15, labels = DISP[ord], expand = c(0, 0)) + scale_y_reverse(breaks = 1:15, labels = DISP[ord], expand = c(0, 0)) +
  facet_wrap(~cohort) + coord_fixed() + labs(x = NULL, y = NULL, title = 'Residual correlations after removing PC1 (V1 residuals)',
  subtitle = 'Removing a common component forces the remaining correlations to average slightly below zero') +
  th + theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x = element_text(angle = 90, hjust = 1, vjust = .5, size = 4.6), axis.text.y = element_text(size = 4.6))
pf <- (pf1 / pf2 / pf3) + plot_layout(heights = c(1.1, .35, 1.2))
save_pdf(pf, 'Fig_f_PCA.pdf', 170, 230); wsrc(ld, 'Fig_f_pc1_loadings.csv'); wsrc(pcs, 'Fig_f_pca_summary.csv'); wsrc(mf, 'Fig_f_matrix_V5_V1.csv')
cat('figures done\n')
