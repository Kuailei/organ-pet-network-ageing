# R1 figures: vector PDF only (cairo_pdf, Arial). Usage: Rscript 03_figures.R <run_dir>
args <- commandArgs(TRUE); run <- args[1]
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(grid); library(ggnewscale); library(jsonlite)})
fd <- file.path(run, '07_figures'); sd <- file.path(run, '08_source_data')
rs <- function(f) read.csv(file.path(sd, f), stringsAsFactors = FALSE, check.names = FALSE)
res <- fromJSON(file.path(run, '09_report', 'results.json'))
BLUE <- '#2B6CB0'; ORANGE <- '#C0651A'; GREY <- '#8C8C8C'; DARK <- '#262626'; RED <- '#B2182B'
FONT <- 'Arial'; BASE <- 6.5
th <- theme_classic(base_size = BASE, base_family = FONT) +
  theme(axis.line = element_line(linewidth = 0.25, colour = DARK), axis.ticks = element_line(linewidth = 0.25, colour = DARK),
        axis.text = element_text(size = 6, colour = DARK), axis.title = element_text(size = 6.5, colour = DARK),
        strip.background = element_blank(), strip.text = element_text(size = 6.2, face = 'bold', colour = DARK),
        legend.text = element_text(size = 5.8), legend.title = element_text(size = 6), legend.key.size = unit(3, 'mm'),
        plot.title = element_text(size = 6.8, face = 'bold', colour = DARK), plot.subtitle = element_text(size = 6, colour = DARK),
        plot.tag = element_text(size = 8, face = 'bold'), plot.margin = margin(2, 3, 2, 2, 'mm'),
        panel.background = element_rect(fill = 'white', colour = NA), plot.background = element_rect(fill = 'white', colour = NA))
thm <- th + theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x = element_text(angle = 45, hjust = 1, size = 5.6),
                  axis.text.y = element_text(size = 5.6), legend.key.width = unit(2, 'mm'), legend.key.height = unit(5, 'mm'))
TYPE <- 'test–retest reproducibility (separate days, separate injections)'
fmt <- function(x, d = 2) formatC(as.numeric(x), format = 'f', digits = d)
fp <- function(p) ifelse(p < 0.001, formatC(p, format = 'e', digits = 1), formatC(p, format = 'f', digits = 3))
save_pdf <- function(p, f, w, h) ggsave(file.path(fd, f), p, width = w, height = h, units = 'mm', device = cairo_pdf, bg = 'white')
ord <- rs('organ_order_R3.csv'); lv <- ord$organ; disp <- setNames(ord$display, ord$organ)
n_main <- res$n_main

# ---------------------------------------------------------------- Fig R1-a: ICC (lower) / wSD (upper)
m <- rs('FigR1a_edge_reliability_W.csv')
pos <- setNames(seq_along(lv), lv)
m$pi <- pos[m$organ_i]; m$pj <- pos[m$organ_j]
lo <- data.frame(x = pmin(m$pi, m$pj), y = pmax(m$pi, m$pj), v = m$ICC21)   # lower triangle in display order
up <- data.frame(x = pmax(m$pi, m$pj), y = pmin(m$pi, m$pj), v = m$wSD)
pa <- ggplot() +
  geom_tile(data = lo, aes(x, y, fill = v), colour = 'white', linewidth = 0.2) +
  scale_fill_gradientn(colours = c('#F7FBFF', '#9ECAE1', '#2171B5', '#08306B'), limits = c(0, 1), oob = scales::squish,
                       name = 'ICC(2,1)\n(lower; <0 shown as 0,\nvalue printed)', breaks = c(0, .5, .75, .9, 1)) +
  geom_text(data = lo, aes(x, y, label = sub('^0', '', fmt(v))), size = 1.45, family = FONT,
            colour = ifelse(lo$v > .6, 'white', DARK)) +
  new_scale_fill() +
  geom_tile(data = up, aes(x, y, fill = v), colour = 'white', linewidth = 0.2) +
  scale_fill_gradientn(colours = c('#FFF5EB', '#FDAE6B', '#D94801', '#7F2704'), name = 'wSD of W\n(upper)') +
  geom_tile(data = data.frame(x = 1:15, y = 1:15), aes(x, y), fill = 'grey92', colour = 'white') +
  scale_x_continuous(breaks = 1:15, labels = disp[lv], expand = c(0, 0)) +
  scale_y_reverse(breaks = 1:15, labels = disp[lv], expand = c(0, 0)) + coord_fixed() +
  labs(x = NULL, y = NULL, title = 'Edge-level reliability of W = exp(−D)',
       subtitle = sprintf('n = %d participants; %s\nmedian ICC(2,1) = %s (IQR %s–%s); W is unitless (0–1)', n_main, TYPE,
                          fmt(res$edge_W$median), fmt(res$edge_W$q25), fmt(res$edge_W$q75))) + thm
save_pdf(pa, 'FigR1a_edge_ICC_wSD_matrix.pdf', 150, 135)

# ---------------------------------------------------------------- Fig R1-b: ICC distributions vs comparators
b <- rs('FigR1b_icc_distributions.csv')
keep <- c('Energy-distance edges (W)', 'Mean-difference edges |ΔSUVmean|', 'Organ SUVmean')
bb <- b[b$group %in% keep, ]
bb$group <- factor(bb$group, keep)
bb <- do.call(rbind, lapply(split(bb, bb$group), function(d) { d <- d[order(d$ICC21), ]; d$rank <- (seq_len(nrow(d)) - .5) / nrow(d); d }))
bands <- data.frame(ymin = c(-Inf, .5, .75, .9), ymax = c(.5, .75, .9, 1), lab = c('poor', 'moderate', 'good', 'excellent'))
med <- aggregate(ICC21 ~ group, bb, median)
nlab <- aggregate(n ~ group, bb, function(x) x[1]); nlab$k <- aggregate(ICC21 ~ group, bb, length)$ICC21
pb <- ggplot(bb, aes(rank, ICC21)) +
  geom_rect(data = bands, aes(xmin = -Inf, xmax = Inf, ymin = ymin, ymax = ymax, fill = lab), inherit.aes = FALSE, alpha = .35) +
  scale_fill_manual(values = c(poor = '#F2F2F2', moderate = '#E3EDF7', good = '#C6DBEF', excellent = '#9ECAE1'), name = 'Koo & Li') +
  geom_linerange(aes(ymin = ICC21_boot_low, ymax = ICC21_boot_high), linewidth = .25, colour = GREY) +
  geom_point(size = .7, colour = BLUE) +
  geom_hline(data = med, aes(yintercept = ICC21), linetype = 2, linewidth = .3, colour = ORANGE) +
  geom_text(data = nlab, aes(x = .02, y = -Inf, label = sprintf('%d measures, n = %d', k, n)), hjust = 0, vjust = -.6, size = 1.9, family = FONT, inherit.aes = FALSE) +
  facet_wrap(~group, nrow = 1) + scale_x_continuous(breaks = NULL) +
  labs(x = 'Measures ranked by ICC(2,1)', y = 'ICC(2,1) with 95% bootstrap CI',
       title = 'Reliability of network edges versus conventional uptake measures',
       subtitle = sprintf('%s; dashed line = median', TYPE)) + th + theme(legend.position = 'bottom')
save_pdf(pb, 'FigR1b_ICC_distributions.pdf', 170, 85)

# ---------------------------------------------------------------- Fig R1-c: projection s
s <- rs('FigR1c_projection_s.csv'); sr <- rs('FigR1c_s_reliability.csv')
lim <- range(c(s$s_Test, s$s_Retest))
pc1 <- ggplot(s, aes(s_Test, s_Retest)) + geom_abline(slope = 1, intercept = 0, linewidth = .3, colour = GREY, linetype = 2) +
  geom_point(size = 1, colour = BLUE, alpha = .85) + coord_equal(xlim = lim, ylim = lim) +
  annotate('text', x = lim[1], y = lim[2], hjust = 0, vjust = 1, size = 2.1, family = FONT,
           label = sprintf('ICC(2,1) = %s [%s, %s]\nwSD = %s; MDC95 = %s', fmt(sr$ICC21, 3), fmt(sr$ICC21_boot_low, 3), fmt(sr$ICC21_boot_high, 3),
                           fmt(sr$wSD, 3), fmt(sr$MDC95, 3))) +
  labs(x = 'Test s (projection units)', y = 'Retest s (projection units)') + th
pc2 <- ggplot(s, aes(mean, diff)) +
  geom_hline(yintercept = 0, colour = GREY, linewidth = .25) +
  annotate('rect', xmin = -Inf, xmax = Inf, ymin = -sr$MDC95, ymax = sr$MDC95, fill = ORANGE, alpha = .08) +
  geom_hline(yintercept = c(-sr$MDC95, sr$MDC95), colour = ORANGE, linetype = 3, linewidth = .3) +
  geom_hline(yintercept = sr$bias, colour = DARK, linewidth = .3) +
  geom_hline(yintercept = c(sr$LoA_low, sr$LoA_high), colour = DARK, linetype = 2, linewidth = .3) +
  geom_point(size = 1, colour = BLUE, alpha = .85) +
  annotate('text', x = max(s$mean), y = c(sr$bias, sr$LoA_low, sr$LoA_high, sr$MDC95), hjust = 1, vjust = -.4, size = 1.9, family = FONT,
           label = c(sprintf('bias %s', fmt(sr$bias, 3)), sprintf('−1.96 SD %s', fmt(sr$LoA_low, 3)), sprintf('+1.96 SD %s', fmt(sr$LoA_high, 3)),
                     sprintf('±MDC95 %s', fmt(sr$MDC95, 3))), colour = c(DARK, DARK, DARK, ORANGE)) +
  labs(x = 'Mean of Test and Retest s', y = 'Retest − Test s') + th
pc <- (pc1 | pc2) + plot_annotation(title = 'Reliability of the projection onto the frozen PET/MRI ageing axis (s = Σ A·W/σ)',
  subtitle = sprintf('n = %d; %s; units: discovery-cohort edge-SD projection units (same coordinate as R5 c); not years', n_main, TYPE),
  theme = theme(plot.title = element_text(size = 6.8, face = 'bold', family = FONT), plot.subtitle = element_text(size = 6, family = FONT)))
save_pdf(pc, 'FigR1c_projection_s_reliability.pdf', 170, 78)

# ---------------------------------------------------------------- Fig R1-d: fingerprint matrix
fm <- read.csv(file.path(sd, 'FigR1d_fingerprint_matrix.csv'), row.names = 1, check.names = FALSE); fs <- rs('FigR1d_fingerprint_summary.csv')
ids <- rownames(fm); k <- length(ids)
fl <- data.frame(i = rep(seq_len(k), k), j = rep(seq_len(k), each = k), r = as.vector(as.matrix(fm)))
pd_ <- ggplot(fl, aes(j, i, fill = r)) + geom_raster() +
  geom_tile(data = data.frame(i = 1:k, j = 1:k), aes(j, i), fill = NA, colour = DARK, linewidth = .25, inherit.aes = FALSE) +
  scale_fill_gradient2(low = '#2166AC', mid = 'white', high = RED, midpoint = 0, limits = c(-1, 1), name = 'Pearson r') +
  scale_y_reverse(expand = c(0, 0)) + scale_x_continuous(expand = c(0, 0)) + coord_fixed() +
  labs(x = 'Retest participant', y = 'Test participant', title = 'Connectome fingerprinting (105 W edges, z-scored within session)',
       subtitle = sprintf('n = %d; %s\nIdentification: Test→Retest %s%%, Retest→Test %s%% (P = %s, %s); Idiff = %s (P = %s; %d permutations)',
                          fs$n, TYPE, fmt(100 * fs$id_rate_test_to_retest, 1), fmt(100 * fs$id_rate_retest_to_test, 1),
                          fp(fs$p_id_test_to_retest), fp(fs$p_id_retest_to_test), fmt(fs$Idiff, 1), fp(fs$p_Idiff), fs$n_perm)) +
  thm + theme(axis.text = element_blank())
save_pdf(pd_, 'FigR1d_fingerprint.pdf', 120, 125)

# ---------------------------------------------------------------- Fig R1-e: noise correlation vs R3
mats <- rs('FigR1e_matrices.csv'); cmp <- rs('FigR1e_comparison.csv'); scd <- rs('FigR1e_scatter.csv')
ABB <- c(brain = 'BRN', spleen = 'SPL', kidney = 'KID', liver = 'LIV', stomach = 'STO', pancreas = 'PAN', adrenal_glands = 'ADR', lung = 'LNG',
         thyroid_gland = 'THY', intestine = 'INT', heart = 'HRT', subcutaneous_fat = 'SAT', torso_fat = 'VAT', skeletal_muscle = 'SKM', vertebrae = 'VRT')
mat_plot <- function(name, title, ylab = TRUE) {
  d <- mats[mats$matrix == name, ]; d$x <- pos[d$organ_j]; d$y <- pos[d$organ_i]; d$value[d$x == d$y] <- NA
  ggplot(d, aes(x, y, fill = value)) + geom_tile(colour = 'white', linewidth = .15) +
    scale_fill_gradient2(low = '#2166AC', mid = 'white', high = RED, midpoint = 0, limits = c(-1, 1), na.value = 'grey92', name = 'r') +
    scale_x_continuous(breaks = 1:15, labels = ABB[lv], expand = c(0, 0)) +
    scale_y_reverse(breaks = 1:15, labels = if (ylab) ABB[lv] else NULL, expand = c(0, 0)) +
    coord_fixed() + labs(x = NULL, y = NULL, title = title) + thm +
    theme(axis.text.x = element_text(size = 4.8, angle = 90, hjust = 1, vjust = .5), axis.text.y = element_text(size = 4.8),
          plot.title = element_text(size = 6, face = 'bold'))
}
sc_plot <- function(v) {
  d <- scd[scd$variant == v, ]
  dd <- rbind(data.frame(noise = d$noise_r, r3 = d$R3_PETMRI, coh = 'R3 PET/MRI'), data.frame(noise = d$noise_r, r3 = d$R3_PETCT, coh = 'R3 PET/CT'))
  c1 <- cmp[cmp$variant == v & cmp$noise_matrix == 'pearson', ]
  lab <- sprintf('vs PET/MRI: ρ = %s, QAP P = %s\nvs PET/CT: ρ = %s, QAP P = %s', fmt(c1$spearman[c1$R3 == 'R3_PETMRI']), fp(c1$p_qap[c1$R3 == 'R3_PETMRI']),
                 fmt(c1$spearman[c1$R3 == 'R3_PETCT']), fp(c1$p_qap[c1$R3 == 'R3_PETCT']))
  ggplot(dd, aes(r3, noise, colour = coh)) + geom_hline(yintercept = 0, colour = GREY, linewidth = .2) + geom_vline(xintercept = 0, colour = GREY, linewidth = .2) +
    geom_point(size = .6, alpha = .8) + scale_colour_manual(values = c('R3 PET/MRI' = BLUE, 'R3 PET/CT' = ORANGE), name = NULL) +
    scale_y_continuous(limits = c(-1, 1)) +
    labs(x = 'R3 residual co-ageing r', y = 'Noise r (Δ Retest − Test)', subtitle = lab) + th +
    theme(legend.position = 'bottom', plot.subtitle = element_text(size = 5, lineheight = 1.05), legend.margin = margin(0, 0, 0, 0))
}
nn <- cmp$n[cmp$variant == 'PETCT_ref'][1]
row1 <- mat_plot('noise_pearson_PETCT_ref', 'Noise r, raw SUV') | mat_plot('R3_PETMRI', 'R3 PET/MRI residual co-ageing', FALSE) |
  mat_plot('R3_PETCT', 'R3 PET/CT residual co-ageing', FALSE) | sc_plot('PETCT_ref')
row2 <- mat_plot('noise_pearson_PETCT_ref_globalnorm', 'Noise r, global-median normalised') | mat_plot('R3_PETMRI', 'R3 PET/MRI residual co-ageing', FALSE) |
  mat_plot('R3_PETCT', 'R3 PET/CT residual co-ageing', FALSE) | sc_plot('PETCT_ref_globalnorm')
pe <- (row1 / row2) + plot_layout(guides = 'collect', widths = c(1, 1, 1, 1.1)) + plot_annotation(
  title = 'Is the R3 residual co-ageing structure reproduced by measurement noise?',
  subtitle = sprintf('Organ score = mean energy distance to PET/CT young reference (age < 45); n = %d; %s; QAP: %d synchronous organ-label permutations\n%s',
                     nn, TYPE, cmp$n_perm[1], paste(strwrap(paste(sprintf('%s %s', ABB[lv], disp[lv]), collapse = '; '), 190), collapse = '\n')),
  theme = theme(plot.title = element_text(size = 6.8, face = 'bold', family = FONT), plot.subtitle = element_text(size = 5.2, family = FONT)))
save_pdf(pe, 'FigR1e_noise_vs_R3.pdf', 200, 125)

# ---------------------------------------------------------------- Supplementary
sc <- rs('FigS_scan_conditions.csv')
cl <- rbind(data.frame(v = sc$interval_scan_d, k = 'Test–Retest interval (days)'),
            data.frame(v = sc$delta_uptake_min, k = 'Δ uptake time (min, Retest − Test)'),
            data.frame(v = sc$delta_dose_MBq, k = 'Δ injected activity (MBq)'),
            data.frame(v = sc$delta_weight_kg, k = 'Δ body weight (kg)'))
ps1 <- ggplot(cl, aes(v)) + geom_histogram(bins = 20, fill = BLUE, colour = 'white', linewidth = .1) + facet_wrap(~k, scales = 'free', nrow = 1) +
  labs(x = NULL, y = 'Participants', title = 'Scan conditions', subtitle = sprintf('n = %d; separate injections on separate days; scanner/reconstruction and glucose not recorded in local files', nrow(sc))) + th
save_pdf(ps1, 'FigS1_scan_conditions.pdf', 180, 55)

ba <- rs('FigS_organ_BA.csv'); ba$display <- factor(disp[ba$organ], disp[lv])
mkba <- function(a, b, unit, title, f) {
  d <- data.frame(display = ba$display, m = (ba[[a]] + ba[[b]]) / 2, df = ba[[b]] - ba[[a]]); d <- d[is.finite(d$df), ]
  st <- do.call(rbind, lapply(split(d, d$display), function(x) data.frame(display = x$display[1], bias = mean(x$df), lo = mean(x$df) - 1.96 * sd(x$df), hi = mean(x$df) + 1.96 * sd(x$df))))
  p <- ggplot(d, aes(m, df)) + geom_hline(yintercept = 0, colour = GREY, linewidth = .2) +
    geom_hline(data = st, aes(yintercept = bias), linewidth = .3) + geom_hline(data = st, aes(yintercept = lo), linetype = 2, linewidth = .25) +
    geom_hline(data = st, aes(yintercept = hi), linetype = 2, linewidth = .25) + geom_point(size = .5, colour = BLUE, alpha = .8) +
    facet_wrap(~display, scales = 'free', ncol = 5) + labs(x = paste0('Mean of Test and Retest (', unit, ')'), y = paste0('Retest − Test (', unit, ')'),
    title = title, subtitle = sprintf('%s; solid = bias, dashed = 95%% limits of agreement', TYPE)) + th
  save_pdf(p, f, 180, 120)
}
mkba('SUV_Test', 'SUV_Retest', 'SUVbw', 'Bland–Altman: organ SUVmean', 'FigS2_BA_organ_SUVmean.pdf')
mkba('VOL_Test', 'VOL_Retest', 'mL', 'Bland–Altman: organ volume', 'FigS3_BA_organ_volume.pdf')

oi <- rs('FigS_organ_score_icc.csv'); oi$display <- factor(disp[oi$measure], rev(disp[lv]))
oi$family <- factor(oi$family, c('organ_score_PETCT_ref', 'organ_score_LOO', 'organ_score_PETCT_ref_gmednorm'),
                    c('PET/CT young reference', 'Leave-one-out typicality', 'PET/CT reference, global-median normalised'))
ps4 <- ggplot(oi, aes(ICC21, display, colour = family)) + geom_vline(xintercept = c(.5, .75, .9), colour = GREY, linetype = 3, linewidth = .25) +
  geom_errorbar(aes(xmin = ICC21_boot_low, xmax = ICC21_boot_high), width = 0, orientation = 'y', linewidth = .3, position = position_dodge(.6)) +
  geom_point(size = .9, position = position_dodge(.6)) + scale_colour_manual(values = c(BLUE, ORANGE, GREY), name = NULL) +
  labs(x = 'ICC(2,1) with 95% bootstrap CI', y = NULL, title = 'Organ-score reliability (mean energy distance)', subtitle = TYPE) + th + theme(legend.position = 'bottom')
save_pdf(ps4, 'FigS4_organ_score_ICC.pdf', 120, 110)

ss <- rs('FigS_sample_size.csv')
ss$cell <- sprintf('%d', ss$n_per_arm); ss$pw <- paste0(100 * ss$power, '% power')
ss$delta_label <- factor(ss$delta_label, unique(ss$delta_label))
ps5 <- ggplot(ss, aes(pw, delta_label)) + geom_tile(fill = 'white', colour = GREY, linewidth = .2) + geom_text(aes(label = cell), size = 2.4, family = FONT) +
  labs(x = NULL, y = 'Δ in s (projection units)', title = 'Participants per arm to detect a between-arm difference in change of s',
       subtitle = sprintf('Two-arm parallel design, α = 0.05 two-sided; σΔ² = 2·wSD² (wSD = %s). LOWER BOUND: excludes between-person variability of true change', fmt(ss$wSD[1], 3))) +
  th + theme(axis.line = element_blank(), axis.ticks = element_blank())
save_pdf(ps5, 'FigS5_sample_size.pdf', 140, 50)

eD <- read.csv(file.path(run, '04_reliability', 'edge_reliability_D.csv'))
ps6 <- ggplot(data.frame(W = m$ICC21, D = eD$ICC21), aes(D, W)) + geom_abline(linetype = 2, colour = GREY, linewidth = .25) + geom_point(size = .8, colour = BLUE) +
  labs(x = 'ICC(2,1) of D (energy distance)', y = 'ICC(2,1) of W = exp(−D)', title = 'Edge ICC: W versus D', subtitle = sprintf('105 edges, n = %d; %s', n_main, TYPE)) + th + coord_equal()
save_pdf(ps6, 'FigS6_edge_ICC_W_vs_D.pdf', 80, 80)
cat('figures done\n')
