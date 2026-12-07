# R5 figures (main + supplementary), vector PDF only (cairo_pdf, Arial embedded). Usage: Rscript plot_R5_main.R <run_dir>
args <- commandArgs(TRUE); run <- args[1]
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(grid); library(ggrepel); library(jsonlite)})
cfg <- fromJSON(file.path(run, '01_inputs', 'config_locked_resolved.json'))
fd <- file.path(run, '07_figures'); sd <- file.path(run, '08_source_data')
rd <- function(...) read.csv(file.path(run, ...), stringsAsFactors = FALSE)
BLUE <- '#2B6CB0'; ORANGE <- '#C0651A'; GREY <- '#8C8C8C'; DARK <- '#262626'; LIGHT <- '#F2F2F2'
FONT <- 'Arial'; BASE <- 6.5
th <- theme_classic(base_size = BASE, base_family = FONT) +
  theme(axis.line = element_line(linewidth = 0.25, colour = DARK), axis.ticks = element_line(linewidth = 0.25, colour = DARK),
        axis.text = element_text(size = 6, colour = DARK), axis.title = element_text(size = 6.5, colour = DARK),
        strip.background = element_blank(), strip.text = element_text(size = 6.5, face = 'bold', colour = DARK),
        legend.text = element_text(size = 6), legend.title = element_text(size = 6), legend.key.size = unit(3, 'mm'),
        plot.title = element_text(size = 6.5, face = 'plain', colour = DARK), plot.tag = element_text(size = 8, face = 'bold'),
        plot.margin = margin(2, 3, 2, 2, 'mm'), panel.background = element_rect(fill = 'white', colour = NA),
        plot.background = element_rect(fill = 'white', colour = NA))
COH <- c(PETMRI = 'PET/MRI (discovery)', PETCT = 'PET/CT (validation)')
disp <- unlist(cfg$display_names); nodes <- cfg$nodes
fmt <- function(x, d = 2) formatC(x, format = 'f', digits = d)
fp <- function(p) ifelse(p < 0.001, formatC(p, format = 'e', digits = 1), formatC(p, format = 'f', digits = 3))
save_pdf <- function(p, f, w, h) { ggsave(file.path(fd, f), p, width = w, height = h, units = 'mm', device = cairo_pdf, bg = 'white') }
src <- function(df, f, desc) { write.csv(df, file.path(sd, f), row.names = FALSE); data.frame(file = f, description = desc) }
srcs <- list()

ax <- rd('02_age_axis', 'frozen_age_axis.csv'); em <- rd('03_edge_effects', 'edge_effects_PETMRI.csv'); ec <- rd('03_edge_effects', 'edge_effects_PETCT.csv')
ps <- rd('04_projection', 'projection_summary.csv'); qap <- rd('04_projection', 'qap_results.csv')
ivf <- rd('05_bootstrap', 'intervals_fixed_axis.csv'); ivp <- rd('05_bootstrap', 'intervals_full_pipeline.csv')
oc <- rd('04_projection', 'organ_contributions.csv'); oci <- rd('05_bootstrap', 'intervals_organ_contributions_fixed_axis.csv')
sr <- rd('06_sensitivity', 'sensitivity_results.csv'); sav <- rd('06_sensitivity', 'sensitivity_availability.csv')
bsum <- rd('05_bootstrap', 'bootstrap_run_summary.csv')
Bm <- bsum$used[bsum$branch == 'main']
n <- c(PETMRI = ps$n[ps$cohort == 'PETMRI'], PETCT = ps$n[ps$cohort == 'PETCT'])
getiv <- function(tab, co, m) tab[tab$cohort == co & tab$metric == m, ][1, ]
lo <- ax$age_low[1]; hi <- ax$age_high[1]

# ---------------- a: conceptual decomposition ----------------
th_a <- 0.95; Lc <- 1
pa <- ggplot() + coord_equal(xlim = c(-0.1, 1.35), ylim = c(-0.62, 1.0), clip = 'off') +
  annotate('text', x = 1.35, y = 1.0, label = 'Conceptual; not to scale', hjust = 1, vjust = 1, size = 2.05, family = FONT, colour = GREY, fontface = 'italic') +
  annotate('segment', x = 0, y = 0, xend = 1.25, yend = 0, arrow = arrow(length = unit(1.4, 'mm'), type = 'closed'), colour = BLUE, linewidth = 0.5) +
  annotate('text', x = 1.27, y = 0.06, label = 'A', hjust = 0.5, vjust = 0, size = 2.3, family = FONT, colour = BLUE, fontface = 'bold') +
  annotate('segment', x = 0, y = 0, xend = 0.75, yend = 0.75, arrow = arrow(length = unit(1.4, 'mm'), type = 'closed'), colour = DARK, linewidth = 0.5) +
  annotate('text', x = 0.70, y = 0.80, label = 'D', hjust = 0.5, vjust = 0, size = 2.3, family = FONT, colour = DARK, fontface = 'bold') +
  annotate('segment', x = 0, y = -0.03, xend = 0.75, yend = -0.03, colour = BLUE, linewidth = 1.3, alpha = 0.45) +
  annotate('text', x = 0.375, y = -0.09, label = 'cA', vjust = 1, size = 2.1, family = FONT, colour = BLUE, fontface = 'italic') +
  annotate('segment', x = 0.75, y = 0, xend = 0.75, yend = 0.75, linetype = '22', colour = GREY, linewidth = 0.4) +
  annotate('text', x = 0.79, y = 0.37, label = 'R', hjust = 0, size = 2.3, family = FONT, colour = GREY, fontface = 'bold') +
  annotate('text', x = -0.08, y = -0.28, hjust = 0, vjust = 1, size = 2.05, family = FONT, colour = DARK, lineheight = 1.2,
           label = 'A: frozen ageing axis (younger \u2192 older)\nD: BMI effect per 5 kg m\u207b\u00b2\nR: orthogonal component\nc = A\u00b7D; c > 0 along, c < 0 opposite\ncosine = c / ||D||') +
  theme_void(base_family = FONT) + theme(plot.tag = element_text(size = 8, face = 'bold'), plot.margin = margin(1, 1, 1, 1, 'mm'))

# ---------------- b: edge-level a vs D ----------------
bd <- rbind(data.frame(cohort = 'PETMRI', edge_id = ax$edge_id, display = ax$display, a = ax$a, D = em$D_std, q_BMI = em$q_BMI),
            data.frame(cohort = 'PETCT', edge_id = ax$edge_id, display = ax$display, a = ax$a, D = ec$D_std, q_BMI = ec$q_BMI))
bd$contrib <- bd$a / ax$norm_a[1] * bd$D
bd$direction <- ifelse(bd$contrib >= 0, 'Same direction as ageing (AₑDₑ ≥ 0)', 'Opposite direction (AₑDₑ < 0)')
# pre-specified label rule: 3 edges with largest |A_e D_e| in the discovery cohort, labelled in both panels
top <- bd[bd$cohort == 'PETMRI', ]; top <- top$edge_id[order(-abs(top$contrib))][1:3]
bd$label <- ifelse(bd$edge_id %in% top, bd$display, '')
bd$cohort_lab <- factor(COH[bd$cohort], levels = COH)
ann <- do.call(rbind, lapply(names(COH), function(co) {
  iv <- getiv(ivf, co, 'cosine'); q <- qap[qap$cohort == co & grepl('BMI', qap$family), ]
  data.frame(cohort_lab = COH[[co]], txt = sprintf('n = %d subjects; 105 points = edges\ncosine = %s (95%% CI %s to %s)\nQAP P = %s, q = %s', n[[co]], fmt(ps$cosine[ps$cohort == co]), fmt(iv$ci_low), fmt(iv$ci_high), fp(q$p_two_sided), fp(q$q_BH)))
}))
strip_lab <- setNames(sprintf('%s, n = %d\ncosine %s (95%% CI %s to %s)\nQAP P = %s, q = %s', COH, n[names(COH)],
  sapply(names(COH), function(co) fmt(ps$cosine[ps$cohort == co])), sapply(names(COH), function(co) fmt(getiv(ivf, co, 'cosine')$ci_low)),
  sapply(names(COH), function(co) fmt(getiv(ivf, co, 'cosine')$ci_high)), sapply(names(COH), function(co) fp(qap$p_two_sided[qap$cohort == co & grepl('BMI', qap$family)])),
  sapply(names(COH), function(co) fp(qap$q_BH[qap$cohort == co & grepl('BMI', qap$family)]))), COH)
bd$cohort_lab <- factor(strip_lab[as.character(bd$cohort_lab)], levels = strip_lab)
xr <- range(bd$a); yr <- range(bd$D); ymax <- yr[2] + 0.42 * diff(yr)
pb <- ggplot(bd, aes(a, D)) +
  annotate('rect', xmin = 0, xmax = Inf, ymin = 0, ymax = Inf, fill = BLUE, alpha = 0.06) +
  annotate('rect', xmin = -Inf, xmax = 0, ymin = -Inf, ymax = 0, fill = BLUE, alpha = 0.06) +
  annotate('rect', xmin = 0, xmax = Inf, ymin = -Inf, ymax = 0, fill = ORANGE, alpha = 0.06) +
  annotate('rect', xmin = -Inf, xmax = 0, ymin = 0, ymax = Inf, fill = ORANGE, alpha = 0.06) +
  geom_hline(yintercept = 0, linetype = '22', linewidth = 0.25, colour = GREY) + geom_vline(xintercept = 0, linetype = '22', linewidth = 0.25, colour = GREY) +
  geom_point(aes(colour = direction, shape = direction), size = 1.1, stroke = 0.3, alpha = 0.9) +
  geom_text_repel(aes(label = label), size = 2.05, family = FONT, colour = DARK, min.segment.length = 0, segment.size = 0.2, box.padding = 0.25, max.overlaps = Inf, seed = 1) +
  facet_wrap(~cohort_lab, nrow = 1) +
  scale_colour_manual(values = setNames(c(BLUE, ORANGE), c('Same direction as ageing (AₑDₑ ≥ 0)', 'Opposite direction (AₑDₑ < 0)')), name = NULL) +
  scale_shape_manual(values = setNames(c(16, 17), c('Same direction as ageing (AₑDₑ ≥ 0)', 'Opposite direction (AₑDₑ < 0)')), name = NULL) +
  labs(x = sprintf('Discovery age effect a\u2091 (%g \u2192 %g y, discovery SD units); 105 points = edges', lo, hi), y = 'BMI effect D\u2091 (per 5 kg m\u207b\u00b2, SD units)') +
  th + theme(strip.text = element_text(size = 6, face = 'plain', lineheight = 1.05), legend.position = 'bottom', legend.margin = margin(0, 0, 0, 0), legend.box.spacing = unit(1, 'mm'))
srcs$b <- src(bd, 'Fig_main_b_edges.csv', 'Panel b: per-edge discovery age effect a (SD units), BMI effect D per 5 kg/m2 (discovery SD units), contribution A_e*D_e, BH q for BMI; 105 rows per cohort = edges, not subjects')

# ---------------- c: forest c and cosine ----------------
cf <- do.call(rbind, lapply(names(COH), function(co) do.call(rbind, lapply(c('c', 'cosine'), function(m) {
  f1 <- getiv(ivf, co, m); f2 <- getiv(ivp, co, m)
  rbind(data.frame(cohort = co, metric = m, interval = 'Fixed axis (subject bootstrap)', point = f1$point, lo = f1$ci_low, hi = f1$ci_high, B = f1$B_used),
        data.frame(cohort = co, metric = m, interval = 'Axis re-estimated (full-pipeline bootstrap)', point = f2$point, lo = f2$ci_low, hi = f2$ci_high, B = f2$B_used)) }))))
cf$ylab <- factor(sprintf('%s\nn = %d', COH[cf$cohort], n[cf$cohort]), levels = rev(sprintf('%s\nn = %d', COH, n)))
cf$interval <- factor(cf$interval, levels = c('Fixed axis (subject bootstrap)', 'Axis re-estimated (full-pipeline bootstrap)'))
mkforest <- function(m, xlab) {
  ggplot(cf[cf$metric == m, ], aes(point, ylab, xmin = lo, xmax = hi, shape = interval)) +
    geom_vline(xintercept = 0, linewidth = 0.25, colour = GREY, linetype = '22') +
    geom_errorbarh(height = 0, linewidth = 0.4, colour = DARK, position = position_dodge(width = 0.55)) +
    geom_point(size = 1.4, fill = 'white', colour = DARK, stroke = 0.4, position = position_dodge(width = 0.55)) +
    scale_shape_manual(values = c(16, 21), name = NULL) + labs(x = xlab, y = NULL) + th + theme(legend.position = 'none')
}
pc1 <- mkforest('c', 'Projection c (SD units per 5 kg m⁻²)')
pc2 <- mkforest('cosine', 'Cosine(A, D)') + theme(axis.text.y = element_blank(), axis.ticks.y = element_blank(), legend.position = 'bottom')
srcs$c <- src(cf, 'Fig_main_c_forest.csv', 'Panel c: projection c and cosine with 95% percentile intervals; fixed axis = A and sigma frozen; full pipeline = axis and sigma re-estimated per replicate with fixed 41/68 endpoints')

# ---------------- d: organ contribution heatmap ----------------
od <- merge(oc, oci[, c('cohort', 'organ', 'ci_low', 'ci_high')], by = c('cohort', 'organ'))
od$organ_lab <- factor(disp[od$organ], levels = rev(disp[nodes])); od$coh <- factor(c(PETMRI = 'PET/MRI', PETCT = 'PET/CT')[od$cohort], levels = c('PET/MRI', 'PET/CT'))
lim <- max(abs(od$organ_contribution))
pd <- ggplot(od, aes(coh, organ_lab, fill = organ_contribution)) + geom_tile(colour = 'white', linewidth = 0.4) +
  scale_fill_gradient2(low = ORANGE, mid = LIGHT, high = BLUE, midpoint = 0, limits = c(-lim, lim), name = 'Organ\ncontribution\nCⱼ', guide = guide_colourbar(display = 'rectangles', nbin = 60)) +
  labs(x = NULL, y = NULL) + scale_x_discrete(position = 'top') + th +
  theme(axis.line = element_blank(), axis.ticks = element_blank(), legend.key.width = unit(2.2, 'mm'), legend.key.height = unit(5, 'mm'))
srcs$d <- src(od, 'Fig_main_d_organ_contributions.csv', 'Panel d: organ contribution C_j = 0.5*sum of A_e*D_e over edges incident to organ j (sums to c); 95% fixed-axis subject-bootstrap percentile CI')

# ---------------- e: robustness (cosine as shared axis) ----------------
rows <- c(main = 'Full network (main)', S1_no_fat_unit = 'No adipose nodes (78 edges)', S2_SUL = 'SUL scaling (own SUL axis)',
          S4a_uptake_dose = '+ uptake time & dose', S4b_reconstruction = 'Reconstruction, not scanner', S4c_same_day = 'Same-day clinical subset', S3_bloodpool = 'Blood-pool normalisation')
ed <- sr[sr$metric == 'cosine' & sr$branch %in% names(rows), c('branch', 'cohort', 'n', 'point', 'ci_low', 'ci_high', 'B')]
miss <- expand.grid(branch = names(rows), cohort = names(COH), stringsAsFactors = FALSE)
miss <- miss[!paste(miss$branch, miss$cohort) %in% paste(ed$branch, ed$cohort), ]
miss$why <- ifelse(miss$branch == 'S3_bloodpool', 'Not available (no verified blood-pool SUV)', 'Not applicable (PET/CT-only check)')
ed$row <- factor(rows[ed$branch], levels = rev(rows)); miss$row <- factor(rows[miss$branch], levels = rev(rows))
ed$coh <- factor(COH[ed$cohort], levels = COH); miss$coh <- factor(COH[miss$cohort], levels = COH)
xr_e <- range(c(ed$ci_low, ed$ci_high, 0), na.rm = TRUE)
pe <- ggplot(ed, aes(point, row)) + geom_vline(xintercept = 0, linewidth = 0.25, colour = GREY, linetype = '22') +
  geom_errorbarh(aes(xmin = ci_low, xmax = ci_high), height = 0, linewidth = 0.4, colour = DARK) +
  geom_point(size = 1.3, colour = DARK) +
  geom_text(data = miss, aes(x = mean(xr_e), y = row, label = why), size = 2.05, family = FONT, colour = GREY, fontface = 'italic', inherit.aes = FALSE) +
  facet_wrap(~coh, nrow = 1) + scale_y_discrete(limits = unname(rev(rows)), drop = FALSE) + scale_x_continuous(limits = xr_e) + labs(x = 'Cosine(A, D) with 95% CI (fixed axis of each representation)', y = NULL) + th
srcs$e <- src(rbind(transform(ed[, c('branch', 'cohort', 'n', 'point', 'ci_low', 'ci_high', 'B')], status = 'estimated'),
                    data.frame(branch = miss$branch, cohort = miss$cohort, n = NA, point = NA, ci_low = NA, ci_high = NA, B = NA, status = miss$why)),
              'Fig_main_e_robustness.csv', 'Panel e: cosine(A,D) per sensitivity branch; SUL uses its own discovery SUL axis; no-fat uses unit-renormalised 78-edge A; NA = not available/not applicable (never 0)')

# ---------------- assemble main ----------------
top_row <- (pa | pb) + plot_layout(widths = c(0.9, 2.1))
pcc <- wrap_elements(full = (pc1 | pc2) + plot_layout(widths = c(1.3, 0.9), guides = 'collect') & theme(legend.position = 'bottom', legend.direction = 'horizontal'))
mid <- (pcc | pd) + plot_layout(widths = c(2.2, 0.8))
fig <- top_row / mid / pe + plot_layout(heights = c(1.2, 1.15, 0.95)) + plot_annotation(tag_levels = 'a', title = 'Alignment of BMI-associated network changes with ageing',
  theme = theme(plot.title = element_text(size = 7, family = FONT, face = 'bold'))) & theme(plot.tag = element_text(size = 8, face = 'bold', family = FONT))
save_pdf(fig, 'Figure_R5_main.pdf', 183, 172)

# ---------------- Supplementary ----------------
sm <- read.csv(file.path(run, '01_inputs', 'subjects_PETMRI.csv')); sc <- read.csv(file.path(run, '01_inputs', 'subjects_PETCT.csv'))
cov <- rbind(data.frame(cohort = COH[['PETMRI']], age = sm$age, BMI = sm$BMI, sex = sm$sex, scanner = sm$scanner),
             data.frame(cohort = COH[['PETCT']], age = sc$age, BMI = sc$BMI, sex = sc$sex, scanner = sc$scanner))
cov$cohort <- factor(cov$cohort, levels = COH)
s1 <- (ggplot(cov, aes(age)) + geom_histogram(binwidth = 2, fill = GREY, colour = 'white', linewidth = 0.15) + geom_vline(xintercept = c(lo, hi), linetype = '22', linewidth = 0.3, colour = BLUE) +
         facet_wrap(~cohort, ncol = 1, scales = 'free_y') + labs(x = 'Age (years); dashed: frozen endpoints', y = 'Subjects') + th) |
  (ggplot(cov, aes(BMI)) + geom_histogram(binwidth = 1, fill = GREY, colour = 'white', linewidth = 0.15) + facet_wrap(~cohort, ncol = 1, scales = 'free_y') + labs(x = 'BMI (kg m⁻²)', y = 'Subjects') + th) |
  (ggplot(cov, aes(age, BMI, shape = sex)) + geom_point(size = 0.6, alpha = 0.6, colour = DARK) + scale_shape_manual(values = c(F = 1, M = 16)) + facet_wrap(~cohort, ncol = 1) + labs(x = 'Age (years)', y = 'BMI (kg m⁻²)', shape = 'Sex') + th)
s1 <- s1 + plot_annotation(tag_levels = 'a', title = 'Cohort age and BMI coverage') & theme(plot.tag = element_text(size = 8, face = 'bold', family = FONT))
save_pdf(s1, 'Supplement_R5_S1_cohort_coverage.pdf', 183, 100)
srcs$s1 <- src(cov, 'Supp_S1_coverage.csv', 'Supplement S1: per-subject age, BMI, sex, scanner (no identifiers)')

ei <- rd('05_bootstrap', 'intervals_edge_D_fixed_axis.csv')
e2 <- rbind(transform(em[, c('edge_id', 'display', 'D_std', 'D_ci_low', 'D_ci_high', 'q_BMI')], cohort = 'PETMRI'), transform(ec[, c('edge_id', 'display', 'D_std', 'D_ci_low', 'D_ci_high', 'q_BMI')], cohort = 'PETCT'))
ord <- em$display[order(em$D_std)]; e2$display <- factor(e2$display, levels = ord); e2$coh <- factor(COH[e2$cohort], levels = COH)
e2$sig <- ifelse(e2$q_BMI < 0.05, 'BH q < 0.05', 'q ≥ 0.05')
s2 <- ggplot(e2, aes(D_std, display, xmin = D_ci_low, xmax = D_ci_high)) + geom_vline(xintercept = 0, linewidth = 0.25, colour = GREY) +
  geom_errorbarh(height = 0, linewidth = 0.25, colour = GREY) + geom_point(aes(shape = sig), size = 0.9, colour = DARK) + scale_shape_manual(values = c(16, 1), name = NULL) +
  facet_wrap(~coh, nrow = 1) + labs(x = 'BMI effect per 5 kg m⁻² (discovery SD units), 95% model CI', y = NULL, title = 'Edge-level BMI effects (BH-FDR over 105 edges per cohort); order fixed by discovery estimate') +
  th + theme(axis.text.y = element_text(size = 5.5), legend.position = 'bottom')
save_pdf(s2, 'Supplement_R5_S2_edge_BMI_effects.pdf', 183, 265)
srcs$s2 <- src(e2, 'Supp_S2_edge_BMI_effects.csv', 'Supplement S2: per-edge D with 95% GAM model CI and BH q (BMI family, 105 per cohort)')

cc <- rd('04_projection', 'age_axis_crossplatform.csv'); ac <- data.frame(edge_id = ax$edge_id, a_MRI = ax$a, a_CT = ec$age_contrast_std)
civ <- ivf[ivf$metric == 'cosine_aCT_aMRI', ][1, ]; qa <- qap[grepl('Age-axis', qap$family), ]
s3 <- ggplot(ac, aes(a_MRI, a_CT)) + geom_hline(yintercept = 0, linewidth = 0.25, colour = GREY, linetype = '22') + geom_vline(xintercept = 0, linewidth = 0.25, colour = GREY, linetype = '22') +
  geom_point(size = 0.9, colour = DARK) +
  annotate('text', x = -Inf, y = Inf, hjust = -0.05, vjust = 1.2, size = 2, family = FONT, label = sprintf('105 points = edges\ncosine = %s (95%% CI %s to %s; PET/CT resampled)\nPearson r = %s, Spearman = %s\nQAP P = %s (separate family)', fmt(cc$cosine), fmt(civ$ci_low), fmt(civ$ci_high), fmt(cc$pearson), fmt(cc$spearman), fp(qa$p_two_sided))) +
  labs(x = sprintf('PET/MRI age effect a (%g → %g y, discovery SD)', lo, hi), y = sprintf('PET/CT age effect (%g → %g y, discovery SD)', lo, hi), title = 'Cross-platform correspondence of the 105-edge age direction') + th
save_pdf(s3, 'Supplement_R5_S3_age_axis_crossplatform.pdf', 89, 85)
srcs$s3 <- src(ac, 'Supp_S3_age_axis.csv', 'Supplement S3: per-edge age contrasts in both cohorts (discovery sigma)')

rf <- rd('05_bootstrap', 'replicates_fixed_axis_main.csv'); rp <- rd('05_bootstrap', 'replicates_full_pipeline_main.csv')
rr <- rbind(data.frame(cohort = rf$cohort, type = 'Fixed axis', c = rf$c, cosine = rf$cosine), data.frame(cohort = rp$cohort, type = 'Axis re-estimated', c = rp$c, cosine = rp$cosine))
rr$coh <- factor(COH[rr$cohort], levels = COH); rl <- reshape(rr, direction = 'long', varying = c('c', 'cosine'), v.names = 'value', timevar = 'metric', times = c('Projection c', 'Cosine'))
pts <- data.frame(coh = factor(COH[ps$cohort], levels = COH), c = ps$c, cosine = ps$cosine)
pl <- rbind(data.frame(coh = pts$coh, metric = 'Projection c', value = pts$c), data.frame(coh = pts$coh, metric = 'Cosine', value = pts$cosine))
s4 <- ggplot(rl, aes(value, linetype = type)) + geom_vline(xintercept = 0, linewidth = 0.25, colour = GREY) + geom_density(linewidth = 0.35, colour = DARK) +
  geom_vline(data = pl, aes(xintercept = value), colour = BLUE, linewidth = 0.35) +
  facet_grid(coh ~ metric, scales = 'free') + labs(x = 'Bootstrap replicate value (blue line: point estimate)', y = 'Density', linetype = NULL,
  title = sprintf('Subject-bootstrap distributions (B = %d valid replicates per type)', Bm)) + th + theme(legend.position = 'bottom')
save_pdf(s4, 'Supplement_R5_S4_bootstrap_distributions.pdf', 140, 100)
srcs$s4 <- src(rr, 'Supp_S4_bootstrap_replicates.csv', 'Supplement S4: per-replicate c and cosine for fixed-axis and full-pipeline bootstrap')

qn <- rd('04_projection', 'qap_null_distributions.csv')
ql <- rbind(data.frame(test = 'PET/MRI: D vs A', v = qn$PETMRI_BMI), data.frame(test = 'PET/CT: D vs A', v = qn$PETCT_BMI), data.frame(test = 'Age axis: a(PET/CT) vs A', v = qn$age_axis_crossplatform))
qo <- data.frame(test = c('PET/MRI: D vs A', 'PET/CT: D vs A', 'Age axis: a(PET/CT) vs A'), v = qap$observed_cosine,
                 lab = sprintf('obs = %s\nP = %s, q = %s', fmt(qap$observed_cosine), fp(qap$p_two_sided), fp(qap$q_BH)))
ql$test <- factor(ql$test, levels = qo$test); qo$test <- factor(qo$test, levels = qo$test)
s5 <- ggplot(ql, aes(v)) + geom_histogram(bins = 50, fill = GREY, colour = 'white', linewidth = 0.1) + geom_vline(data = qo, aes(xintercept = v), colour = BLUE, linewidth = 0.4) +
  geom_text(data = qo, aes(x = -Inf, y = Inf, label = lab), hjust = -0.05, vjust = 1.2, size = 2.05, family = FONT) +
  facet_wrap(~test, nrow = 1) + labs(x = 'Signed cosine under synchronous organ-label permutation (4,999 permutations)', y = 'Permutations',
  title = 'QAP null distributions (BMI–age family: 2 tests, BH; age-axis test separate)') + th
save_pdf(s5, 'Supplement_R5_S5_QAP_null.pdf', 183, 65)
srcs$s5 <- src(ql, 'Supp_S5_QAP_null.csv', 'Supplement S5: QAP null cosines')

od$coh2 <- factor(COH[od$cohort], levels = COH)
s6 <- ggplot(od, aes(organ_contribution, organ_lab, xmin = ci_low, xmax = ci_high)) + geom_vline(xintercept = 0, linewidth = 0.25, colour = GREY, linetype = '22') +
  geom_errorbarh(height = 0, linewidth = 0.35, colour = DARK) + geom_point(aes(colour = organ_contribution >= 0, shape = organ_contribution >= 0), size = 1.3) +
  scale_colour_manual(values = c(`TRUE` = BLUE, `FALSE` = ORANGE), labels = c(`TRUE` = 'Same direction', `FALSE` = 'Opposite direction'), name = NULL) +
  scale_shape_manual(values = c(`TRUE` = 16, `FALSE` = 17), labels = c(`TRUE` = 'Same direction', `FALSE` = 'Opposite direction'), name = NULL) +
  facet_wrap(~coh2, nrow = 1) + labs(x = 'Organ contribution Cⱼ (shared edges split equally; sums to c), 95% fixed-axis bootstrap CI', y = NULL,
  title = 'Organ-level apportionment of the projection (not organ-specific mechanism)') + th + theme(legend.position = 'bottom')
save_pdf(s6, 'Supplement_R5_S6_organ_contributions.pdf', 150, 95)

sr2 <- sr[sr$metric == 'c', ]
labs_c <- c(main = 'Full network (main)', S1_no_fat_restricted = 'Non-adipose edges, original A\n(additive part of c)', S4a_uptake_dose = '+ uptake time & dose',
            S4b_reconstruction = 'Reconstruction instead of scanner', S4c_same_day = 'Same-day subset', S1_no_fat_unit = 'No adipose nodes, renormalised A', S2_SUL = 'SUL (own SUL axis)', S5_axis_30_70 = '30 → 70 y axis')
sr2$grp <- ifelse(sr2$scale_comparable_to_main_c %in% c(TRUE, 'True', 'TRUE'), 'Same coordinate\nsystem as main c', 'Different axis or\nrepresentation:\nnot directly\ncomparable')
sr2$lab <- factor(labs_c[sr2$branch], levels = rev(labs_c)); sr2$coh <- factor(COH[sr2$cohort], levels = COH)
sr2$nlab <- sprintf('n=%d', sr2$n)
s7 <- ggplot(sr2, aes(point, lab, xmin = ci_low, xmax = ci_high)) + geom_vline(xintercept = 0, linewidth = 0.25, colour = GREY, linetype = '22') +
  geom_errorbarh(height = 0, linewidth = 0.35, colour = DARK) + geom_point(size = 1.2, colour = DARK) +
  geom_text(aes(x = -Inf, label = nlab), hjust = -0.15, vjust = -0.5, size = 2.05, family = FONT, colour = GREY) +
  facet_grid(grp ~ coh, scales = 'free_y', space = 'free_y') + labs(x = 'Projection c (per 5 kg m⁻²), 95% fixed-axis bootstrap CI', y = NULL, title = 'Sensitivity analyses on the projection scale') +
  th + theme(strip.text.y = element_text(size = 5.5, angle = 0, hjust = 0))
save_pdf(s7, 'Supplement_R5_S7_sensitivity_projection.pdf', 183, 105)
srcs$s7 <- src(sr, 'Supp_S7_sensitivity.csv', 'Supplement S7 / panel e: sensitivity results (c and cosine) with fixed-axis bootstrap CIs, n and B')

nl <- rd('06_sensitivity', 'S5_exploratory_BMI_nonlinearity_ageXBMI.csv')
nl2 <- rbind(data.frame(cohort = nl$cohort, test = 'BMI spline vs linear (F test)', p = nl$p_BMI_nonlinear, q = nl$q_BMI_nonlinear),
             data.frame(cohort = nl$cohort, test = 'Age × BMI linear interaction', p = nl$ageXBMI5_p, q = nl$q_ageXBMI5))
nl2$coh <- factor(COH[nl2$cohort], levels = COH)
cnt <- aggregate(q ~ coh + test, nl2, function(x) sum(x < 0.05)); cnt$lab <- sprintf('q < 0.05: %d / 105', cnt$q)
s8 <- ggplot(nl2, aes(p)) + geom_histogram(breaks = seq(0, 1, 0.05), fill = GREY, colour = 'white', linewidth = 0.1) +
  geom_text(data = cnt, aes(x = 0.5, y = Inf, label = lab), vjust = 1.3, size = 2.05, family = FONT) +
  facet_grid(coh ~ test) + labs(x = 'Per-edge P value (exploratory)', y = 'Edges', title = 'Exploratory BMI non-linearity and age × BMI interaction (BH within cohort × test)') + th
save_pdf(s8, 'Supplement_R5_S8_nonlinearity_interaction.pdf', 140, 90)
srcs$s8 <- src(nl, 'Supp_S8_nonlinearity_interaction.csv', 'Supplement S8: per-edge exploratory tests')
srcs$a <- data.frame(file = '(none)', description = 'Panel a is a conceptual schematic; it contains no data')
write.csv(do.call(rbind, srcs), file.path(sd, 'README_source_data.csv'), row.names = FALSE)
cat('figures written\n')
