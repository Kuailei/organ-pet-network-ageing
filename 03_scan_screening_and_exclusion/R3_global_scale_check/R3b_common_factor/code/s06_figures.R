# R3b figures (vector PDF only, cairo_pdf). Usage: Rscript s06_figures.R <run_dir>
run <- commandArgs(TRUE)[1]
suppressPackageStartupMessages({library(ggplot2); library(patchwork)})
fd <- file.path(run, '07_figures'); sd <- file.path(run, '08_source_data')
rd <- function(...) read.csv(file.path(run, ...), stringsAsFactors = FALSE, check.names = FALSE)
wsrc <- function(df, f) write.csv(df, file.path(sd, f), row.names = FALSE)
FONT <- 'Arial'; DARK <- '#262626'; GREY <- '#9A9A9A'; RED <- '#B2182B'; BLUE <- '#2166AC'; ORANGE <- '#C0651A'
th <- theme_classic(base_size = 6.5, base_family = FONT) +
  theme(axis.line = element_line(linewidth = .25, colour = DARK), axis.ticks = element_line(linewidth = .25, colour = DARK),
        axis.text = element_text(size = 5.8, colour = DARK), strip.background = element_blank(), strip.text = element_text(size = 6.3, face = 'bold'),
        legend.text = element_text(size = 5.8), legend.title = element_text(size = 6), legend.key.size = unit(3, 'mm'),
        plot.title = element_text(size = 6.8, face = 'bold'), plot.subtitle = element_text(size = 5.6), plot.margin = margin(2, 3, 2, 2, 'mm'))
COH <- c(PETMRI = 'PET/MRI (discovery)', PETCT = 'PET/CT (validation)')
NAMES <- c('brain','spleen','kidney','liver','stomach','pancreas','adrenal_glands','lung','thyroid_gland','intestine','heart','subcutaneous_fat','torso_fat','skeletal_muscle','vertebrae')
DISP <- c(brain='Brain',spleen='Spleen',kidney='Kidneys',liver='Liver',stomach='Stomach',pancreas='Pancreas',adrenal_glands='Adrenal glands',lung='Lungs',
          thyroid_gland='Thyroid',intestine='Intestine',heart='Heart',subcutaneous_fat='Subcutaneous fat',torso_fat='Visceral fat',
          skeletal_muscle='Skeletal muscle',vertebrae='Vertebrae')
COVL <- c(m_median = 'Global uptake m', log_m_median = 'log m', dose_MBq = 'Dose (MBq)', dose_MBq_per_kg = 'Dose per kg', uptake_min = 'Uptake time',
          glucose = 'Blood glucose', scan_date = 'Scan date', age = 'Age', male = 'Male sex', BMI = 'BMI')
VL <- c(T0 = 'T0 base', T1 = 'T1 + log m', T2 = 'T2 + measured technical', T3 = 'T3 all (primary)', T4 = 'T4 T3 − extreme scans', T5 = 'T5 T3 − PC1',
        T0_noglucose = 'T0 (no-glucose sample)', T3_noglucose = 'T3 without glucose')
ML <- c(pearson = 'Pearson', spearman = 'Spearman')
save_pdf <- function(p, f, w, h) ggsave(file.path(fd, f), p, width = w, height = h, units = 'mm', device = cairo_pdf, bg = 'white')
fp <- function(p) ifelse(is.na(p), 'NA', ifelse(p < 0.001, '< 0.001', paste('=', formatC(p, format = 'f', digits = 3))))

# ---------------------------------------------------------------- Fig b1
eig <- do.call(rbind, lapply(names(COH), function(co) cbind(read.csv(file.path(sd, sprintf('fig2_b1_eigen_%s.csv', co))), cohort = co)))
ld <- do.call(rbind, lapply(names(COH), function(co) cbind(read.csv(file.path(sd, sprintf('fig2_b1_loadings_%s.csv', co))), cohort = co)))
cv <- do.call(rbind, lapply(names(COH), function(co) cbind(read.csv(file.path(sd, sprintf('fig2_b1_covariate_cor_%s.csv', co))), cohort = co)))
eig$component <- as.integer(eig$component); e5 <- eig[eig$component <= 5, ]
for (d in c('e5', 'ld', 'cv')) { x <- get(d); x$cohort_l <- factor(COH[x$cohort], COH); assign(d, x) }
ord_l <- ld[ld$cohort == 'PETMRI', ]; ord_l <- ord_l$organ[order(ord_l$loading)]
ld$organ_l <- factor(DISP[ld$organ], DISP[ord_l])
p_e <- ggplot(e5, aes(factor(component), var_fraction)) + geom_col(fill = GREY, width = .7) +
  geom_text(aes(label = sprintf('%.0f%%', 100 * var_fraction)), vjust = -.3, size = 1.8, family = FONT) +
  facet_wrap(~cohort_l, nrow = 1) + scale_y_continuous(labels = function(x) paste0(100 * x, '%'), expand = expansion(c(0, .15))) +
  labs(x = 'Principal component', y = 'Residual variance explained', title = 'Common component of organ residuals') + th
p_l <- ggplot(ld, aes(loading, organ_l)) + geom_vline(xintercept = 0, linewidth = .25, colour = GREY) +
  geom_segment(aes(x = ci_low, xend = ci_high, yend = organ_l), linewidth = .3, colour = DARK) + geom_point(size = .9, colour = RED) +
  facet_wrap(~cohort_l, nrow = 1) + labs(x = 'PC1 loading (bootstrap 95% CI)', y = NULL) + th
cv$sig <- ifelse(!is.na(cv$q) & cv$q < 0.05, 'BH q < 0.05', 'q ≥ 0.05')
cv$cov_l <- factor(COVL[cv$covariate], rev(COVL))
p_c <- ggplot(cv, aes(rho, cov_l)) + geom_vline(xintercept = 0, linewidth = .25, colour = GREY) +
  geom_segment(aes(x = ci_low, xend = ci_high, yend = cov_l), linewidth = .3, colour = DARK) +
  geom_point(aes(shape = sig), size = 1.1, colour = BLUE, fill = BLUE) + scale_shape_manual(values = c('BH q < 0.05' = 16, 'q ≥ 0.05' = 1), name = NULL) +
  geom_text(aes(x = 1.02, label = paste0('n=', n)), hjust = 0, size = 1.6, family = FONT, colour = GREY) +
  facet_wrap(~cohort_l, nrow = 1) + coord_cartesian(xlim = c(-1, 1.18), clip = 'off') +
  labs(x = 'Spearman ρ with PC1 score (bootstrap 95% CI)', y = NULL, title = 'PC1 score vs technical and biological covariates') + th + theme(legend.position = 'bottom')
pb1 <- ((p_e / p_l) + plot_layout(heights = c(1, 2.2))) | p_c
save_pdf(pb1 + plot_layout(widths = c(1, 1.1)), 'Fig2_b1_common_component.pdf', 183, 105)

# ---------------------------------------------------------------- Fig b2 (T3 matrix, clustered, dendrogram)
dendro_segments <- function(hc) {
  n <- length(hc$order); xpos <- numeric(n); xpos[hc$order] <- seq_len(n)
  node_x <- numeric(nrow(hc$merge)); node_h <- hc$height; segs <- list()
  getx <- function(i) if (i < 0) xpos[-i] else node_x[i]
  geth <- function(i) if (i < 0) 0 else node_h[i]
  for (k in seq_len(nrow(hc$merge))) {
    a <- hc$merge[k, 1]; b <- hc$merge[k, 2]; xa <- getx(a); xb <- getx(b); node_x[k] <- (xa + xb) / 2
    segs[[length(segs) + 1]] <- data.frame(x = c(xa, xb, xa), xend = c(xa, xb, xb), y = c(geth(a), geth(b), node_h[k]), yend = c(node_h[k], node_h[k], node_h[k]))
  }
  do.call(rbind, segs)
}
mat_panel <- function(co, method, version = 'T3') {
  f <- file.path(sd, sprintf('fig2_b2_pairs_%s_%s_%s.csv', co, version, method))
  e <- read.csv(f, stringsAsFactors = FALSE)
  R <- diag(15); dimnames(R) <- list(NAMES, NAMES); Q <- matrix(NA, 15, 15, dimnames = list(NAMES, NAMES))
  for (i in seq_len(nrow(e))) { R[e$o1[i], e$o2[i]] <- R[e$o2[i], e$o1[i]] <- e$r[i]; Q[e$o1[i], e$o2[i]] <- Q[e$o2[i], e$o1[i]] <- e$q[i] }
  hc <- hclust(as.dist(1 - R), method = 'average'); o <- NAMES[hc$order]
  long <- expand.grid(i = NAMES, j = NAMES, stringsAsFactors = FALSE)
  long$r <- R[cbind(long$i, long$j)]; long$q <- Q[cbind(long$i, long$j)]
  long$x <- match(long$j, o); long$y <- match(long$i, o); long$diag <- long$i == long$j
  long$ns <- !long$diag & !is.na(long$q) & long$q >= 0.05
  lim <- max(abs(long$r[!long$diag]), 0.2)
  seg <- dendro_segments(hc); H <- 3.2; mh <- max(seg$y, seg$yend)
  seg$y <- 0.5 - seg$y / mh * H; seg$yend <- 0.5 - seg$yend / mh * H
  pm <- ggplot(long, aes(x, y)) + geom_tile(aes(fill = ifelse(diag, NA, r)), colour = 'white', linewidth = .2) +
    geom_point(data = long[long$ns, ], shape = 4, size = .9, stroke = .3, colour = '#555555') +
    geom_segment(data = seg, aes(x = x, xend = xend, y = y, yend = yend), linewidth = .25, colour = DARK, inherit.aes = FALSE) +
    scale_fill_gradient2(low = BLUE, mid = 'white', high = RED, midpoint = 0, limits = c(-lim, lim), na.value = '#EDEDED',
                         name = paste(ML[method], 'r')) +
    scale_x_continuous(breaks = 1:15, labels = DISP[o], expand = c(0, 0), limits = c(.5, 15.5)) +
    scale_y_reverse(breaks = 1:15, labels = DISP[o], expand = c(0, 0), limits = c(15.5, 0.5 - H - .1)) +
    coord_fixed() + labs(x = NULL, y = NULL, title = sprintf('%s · %s · %s (n = %d)', COH[co], ML[method], VL[version], e$n[1]),
                         subtitle = '× BH q ≥ 0.05; average-linkage clustering on 1 − r') +
    th + theme(axis.text.x = element_text(angle = 50, hjust = 1), axis.line = element_blank(), axis.ticks = element_blank(), legend.position = 'right')
  list(plot = pm, data = cbind(long[, c('i', 'j', 'r', 'q', 'x', 'y')], cohort = co, method = method, version = version),
       order = data.frame(cohort = co, method = method, position = 1:15, organ = o))
}
b2src <- list(); b2ord <- list()
for (m in c('pearson', 'spearman')) {
  ps <- lapply(names(COH), function(co) mat_panel(co, m))
  save_pdf(wrap_plots(lapply(ps, `[[`, 'plot'), nrow = 1), sprintf('Fig2_b2_T3_matrix_%s.pdf', m), 183, 100)
  b2src <- c(b2src, lapply(ps, `[[`, 'data')); b2ord <- c(b2ord, lapply(ps, `[[`, 'order'))
}
wsrc(do.call(rbind, b2src), 'Fig2_b2_matrix_long.csv'); wsrc(do.call(rbind, b2ord), 'Fig2_b2_cluster_order.csv')

# ---------------------------------------------------------------- Fig s1 versions
met <- rd('05_adjusted_coaging', 'version_metrics.csv')
met$cohort_l <- factor(COH[met$cohort], COH); met$method_l <- factor(ML[met$method], ML)
met$version_l <- factor(VL[met$version], rev(VL[VL %in% VL[unique(met$version)]]))
s1a <- ggplot(met, aes(median_r, version_l)) + geom_vline(xintercept = 0, linewidth = .25, colour = GREY) +
  geom_segment(aes(x = median_r_boot_low, xend = median_r_boot_high, yend = version_l), linewidth = .3) +
  geom_point(aes(colour = method_l), size = 1.1) + scale_colour_manual(values = c(Pearson = ORANGE, Spearman = BLUE), name = NULL) +
  facet_grid(method_l ~ cohort_l) + labs(x = 'Median of 105 residual correlations (bootstrap 95% CI)', y = NULL, title = 'Co-ageing after technical adjustment') +
  th + theme(legend.position = 'none')
s1b <- ggplot(met, aes(n_positive, version_l)) + geom_col(aes(fill = method_l), width = .65) +
  geom_text(aes(label = sprintf('%d (q<.05: %d)', n_positive, n_q05)), hjust = -.05, size = 1.7, family = FONT) +
  scale_fill_manual(values = c(Pearson = ORANGE, Spearman = BLUE), name = NULL) + scale_x_continuous(limits = c(0, 140), breaks = c(0, 50, 105)) +
  facet_grid(method_l ~ cohort_l) + labs(x = 'Positive edges of 105', y = NULL) + th + theme(legend.position = 'none', axis.text.y = element_blank())
save_pdf(s1a | s1b, 'Fig_s1_versions.pdf', 183, 110)
wsrc(met, 'Fig_s1_version_metrics.csv')

# ---------------------------------------------------------------- Fig s2 PC1 vs covariates
sc <- rd('04_common_component', 'scores_with_covariates.csv'); sc <- sc[sc$version == 'all', ]
vars <- c(logm = 'log m (global uptake)', dose_MBq_per_kg = 'Dose per kg (MBq/kg)', uptake_min = 'Uptake time (min)', glucose = 'Blood glucose (mmol/L)')
long <- do.call(rbind, lapply(names(vars), function(v) data.frame(cohort = sc$cohort, PID = sc$PID, extreme = sc$extreme %in% c(TRUE, 'True'),
                                                                   pc1 = sc$pc1_score, variable = vars[v], value = sc[[v]])))
long <- long[is.finite(long$value), ]
long$cohort_l <- factor(COH[long$cohort], COH); long$variable <- factor(long$variable, vars)
s2 <- ggplot(long, aes(value, pc1)) + geom_point(data = long[!long$extreme, ], size = .35, alpha = .45, colour = DARK) +
  geom_smooth(method = 'loess', formula = y ~ x, se = FALSE, linewidth = .4, colour = ORANGE, span = .9) +
  geom_point(data = long[long$extreme, ], size = 1.3, shape = 21, fill = RED, colour = 'white', stroke = .2) +
  facet_grid(cohort_l ~ variable, scales = 'free') + labs(x = NULL, y = 'PC1 score', title = 'PC1 score versus technical variables',
                                                           subtitle = 'Red: extreme scans (any organ |z| > 10); orange: LOESS (descriptive)') + th
save_pdf(s2, 'Fig_s2_PC1_vs_technical.pdf', 183, 85)
wsrc(long[, c('cohort', 'PID', 'extreme', 'variable', 'value', 'pc1')], 'Fig_s2_PC1_vs_technical.csv')

# ---------------------------------------------------------------- Fig s3 T3 vs T0
ed <- rd('05_adjusted_coaging', 'edges_all_versions.csv'); ed <- ed[ed$version == 'T3', ]
ed$cohort_l <- factor(COH[ed$cohort], COH); ed$method_l <- factor(ML[ed$method], ML)
lab <- met[met$version == 'T3', c('cohort_l', 'method_l', 'spearman_vs_T0', 'qap_p_vs_T0', 'median_r', 'relative_median_vs_T0')]
lab$txt <- sprintf('Spearman = %.2f, QAP P %s\nmedian r T3 = %.2f (%.0f%% of T0)', lab$spearman_vs_T0, fp(lab$qap_p_vs_T0), lab$median_r, 100 * lab$relative_median_vs_T0)
s3 <- ggplot(ed, aes(r_T0, r)) + geom_abline(slope = 1, intercept = 0, linetype = 2, linewidth = .25, colour = GREY) +
  geom_hline(yintercept = 0, linewidth = .2, colour = GREY) + geom_vline(xintercept = 0, linewidth = .2, colour = GREY) +
  geom_point(aes(colour = significant %in% c(TRUE, 'True')), size = .8, alpha = .8) +
  scale_colour_manual(values = c(`TRUE` = RED, `FALSE` = GREY), labels = c(`TRUE` = 'T3 q < 0.05', `FALSE` = 'T3 q ≥ 0.05'), name = NULL) +
  geom_text(data = lab, aes(x = -Inf, y = Inf, label = txt), hjust = -.04, vjust = 1.15, size = 1.8, family = FONT, inherit.aes = FALSE) +
  facet_grid(method_l ~ cohort_l) + coord_equal() + labs(x = 'T0 residual correlation (same sample)', y = 'T3 residual correlation', title = 'Structure retained after full technical adjustment') +
  th + theme(legend.position = 'bottom')
save_pdf(s3, 'Fig_s3_T3_vs_T0.pdf', 120, 125)
wsrc(ed[, c('cohort', 'method', 'roi_i', 'roi_j', 'r_T0', 'r', 'q_fdr', 'significant')], 'Fig_s3_T3_vs_T0.csv')
cat('figures done\n')
