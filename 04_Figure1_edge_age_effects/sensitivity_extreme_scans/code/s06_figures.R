# Check figures (vector PDF). Usage: Rscript s06_figures.R <run_dir>
run <- commandArgs(TRUE)[1]
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(ggrepel)})
fd <- file.path(run, '06_figures'); sd <- file.path(run, '07_source_data')
rd <- function(...) read.csv(file.path(run, ...), stringsAsFactors = FALSE, check.names = FALSE)
wsrc <- function(df, f) write.csv(df, file.path(sd, f), row.names = FALSE)
FONT <- 'Arial'; DARK <- '#262626'; GREY <- '#9A9A9A'; RED <- '#B2182B'; BLUE <- '#2166AC'; ORANGE <- '#C0651A'
th <- theme_classic(base_size = 6.5, base_family = FONT) +
  theme(axis.line = element_line(linewidth = .25, colour = DARK), axis.ticks = element_line(linewidth = .25, colour = DARK),
        axis.text = element_text(size = 5.8, colour = DARK), strip.background = element_blank(), strip.text = element_text(size = 6.3, face = 'bold'),
        legend.text = element_text(size = 5.8), legend.key.size = unit(3, 'mm'), plot.title = element_text(size = 6.8, face = 'bold'),
        plot.subtitle = element_text(size = 5.6), plot.margin = margin(2, 3, 2, 2, 'mm'))
save_pdf <- function(p, f, w, h) ggsave(file.path(fd, f), p, width = w, height = h, units = 'mm', device = cairo_pdf, bg = 'white')

# 1 ---- Figure 1: original vs E7 delta
ec <- rd('02_fig1_edge_gam', 'E7_edge_comparison.csv')
rho <- cor(ec$delta_orig, ec$delta_new, method = 'spearman')
ec$label <- ifelse(rank(-abs(ec$change)) <= 6, gsub('__', '–', ec$edge_id), '')
ec$sig <- ifelse(ec$q_new < .05, 'E7 q < 0.05', 'E7 q ≥ 0.05')
p1 <- ggplot(ec, aes(delta_orig, delta_new)) + geom_abline(slope = 1, intercept = 0, linetype = 2, linewidth = .25, colour = GREY) +
  geom_hline(yintercept = 0, linewidth = .2, colour = GREY) + geom_vline(xintercept = 0, linewidth = .2, colour = GREY) +
  geom_point(aes(colour = sig), size = .9) + scale_colour_manual(values = c('E7 q < 0.05' = RED, 'E7 q ≥ 0.05' = GREY), name = NULL) +
  geom_text_repel(aes(label = label), size = 1.8, family = FONT, min.segment.length = 0, segment.size = .2, max.overlaps = 30) +
  annotate('text', x = -Inf, y = Inf, hjust = -.05, vjust = 1.3, size = 2, family = FONT,
           label = sprintf('Spearman = %.3f\nmax |change| = %.3f SD', rho, max(abs(ec$change)))) +
  coord_equal() + labs(x = 'Original Δ (SD), n = 870', y = 'E7 Δ (SD), n = 863', title = 'Figure 1 edge age contrasts: original vs E7') + th +
  theme(legend.position = 'bottom')
save_pdf(p1, 'Check1_fig1_delta_orig_vs_E7.pdf', 95, 100)
wsrc(ec, 'Check1_fig1_delta_orig_vs_E7.csv')

# 2 ---- R5 projection
pr <- do.call(rbind, lapply(c('E7', 'EX'), function(S) { x <- rd('03_R5', S, 'comparison_projection.csv'); x$sample <- S; x }))
pr <- pr[pr$metric %in% c('c', 'cosine'), ]
pr$sample_l <- ifelse(pr$version == 'orig', 'Original (n = 870)', paste0(pr$sample, ' re-run'))
pr <- unique(pr[, c('cohort', 'metric', 'sample_l', 'point', 'ci_low', 'ci_high')])
pr$sample_l <- factor(pr$sample_l, rev(c('Original (n = 870)', 'E7 re-run', 'EX re-run')))
p2 <- ggplot(pr, aes(point, sample_l)) + geom_vline(xintercept = 0, linewidth = .25, colour = GREY) +
  geom_segment(aes(x = ci_low, xend = ci_high, yend = sample_l), linewidth = .35) + geom_point(aes(colour = sample_l), size = 1.4) +
  scale_colour_manual(values = c('Original (n = 870)' = GREY, 'E7 re-run' = RED, 'EX re-run' = ORANGE), guide = 'none') +
  facet_grid(cohort ~ metric, scales = 'free_x') + labs(x = 'Projection of BMI effect on the ageing direction (fixed-axis bootstrap 95% CI)', y = NULL,
  title = 'R5 projection c and cosine') + th
save_pdf(p2, 'Check2_R5_projection.pdf', 120, 70)
wsrc(pr, 'Check2_R5_projection.csv')

# 3 ---- Figure 2 co-ageing
vm <- rd('04_fig2_coaging', 'version_metrics.csv')
vm$version <- factor(vm$version, rev(unique(vm$version)))
p3a <- ggplot(vm, aes(median_r, version)) + geom_vline(xintercept = 0, linewidth = .25, colour = GREY) +
  geom_segment(aes(x = median_r_boot_low, xend = median_r_boot_high, yend = version), linewidth = .35) +
  geom_point(aes(colour = cohort), size = 1.3) + scale_colour_manual(values = c(PETMRI = RED, PETCT = BLUE), name = NULL) +
  facet_wrap(~method, nrow = 1) + labs(x = 'Median of 105 residual correlations (bootstrap 95% CI)', y = NULL, title = 'Figure 2 residual co-ageing by version') + th +
  theme(legend.position = 'none')
sg <- rbind(data.frame(version = vm$version, method = vm$method, sign = 'positive', n = vm$n_q05_positive),
            data.frame(version = vm$version, method = vm$method, sign = 'negative', n = vm$n_q05_negative))
p3b <- ggplot(sg, aes(n, version, fill = sign)) + geom_col(width = .65) + scale_fill_manual(values = c(positive = RED, negative = BLUE), name = 'q < 0.05') +
  facet_wrap(~method, nrow = 1) + labs(x = 'Significant edges of 105', y = NULL) + th + theme(axis.text.y = element_blank(), legend.position = 'bottom')
save_pdf(p3a | p3b, 'Check3_fig2_coaging_versions.pdf', 183, 75)
wsrc(vm, 'Check3_fig2_coaging_versions.csv')

# 4 ---- m vs scan date
mb <- rd('01_screening', 'm_by_date_PETMRI.csv'); fl <- rd('01_screening', 'flagged_subjects.csv'); fl <- fl[fl$cohort == 'PETMRI', ]
mb$date <- as.Date(mb$scan_date_iso); mb <- mb[!is.na(mb$date), ]
mb$group <- ifelse(mb$PID %in% fl$PID[fl$E7 %in% c(TRUE, 'True')], 'E7',
             ifelse(mb$PID %in% fl$PID[fl$in_EX %in% c(TRUE, 'True')], 'EX added', 'other'))
wk <- rd('01_screening', 'weekly_m_PETMRI.csv'); wk$date <- as.Date(wk$week_start); wk <- wk[!is.na(wk$date), ]
p4 <- ggplot(mb, aes(date, m_median)) +
  annotate('rect', xmin = as.Date('2023-07-01'), xmax = as.Date('2023-09-30'), ymin = -Inf, ymax = Inf, fill = '#FCE8D5') +
  geom_linerange(data = wk, aes(x = date, ymin = q25, ymax = q75), inherit.aes = FALSE, colour = '#B9C7D6', linewidth = .4) +
  geom_point(data = wk, aes(x = date, y = median), inherit.aes = FALSE, colour = BLUE, size = .5) +
  geom_point(data = mb[mb$group == 'other', ], size = .25, alpha = .35, colour = DARK) +
  geom_point(data = mb[mb$group != 'other', ], aes(colour = group), size = 1.4) +
  geom_text_repel(data = mb[mb$group != 'other', ], aes(label = sub('_PM.*', '', PID), colour = group), size = 1.6, family = FONT, segment.size = .2, show.legend = FALSE) +
  scale_colour_manual(values = c(E7 = RED, 'EX added' = ORANGE), name = NULL) +
  labs(x = 'Scan date', y = 'Global uptake level m (weighted median SUV)', title = 'PET/MRI global uptake level over time (C6 batch check)',
       subtitle = 'Blue: weekly median (IQR); shaded: 2023-07 to 2023-09') + th + theme(legend.position = 'bottom')
save_pdf(p4, 'Check4_m_by_scan_date.pdf', 183, 80)
wsrc(mb[, c('PID', 'scan_date_iso', 'm_median', 'group')], 'Check4_m_by_scan_date.csv')
cat('figures done\n')
