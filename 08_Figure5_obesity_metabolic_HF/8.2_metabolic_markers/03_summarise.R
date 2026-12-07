# metabolic_upstream step 3: CIs, judgements (PLAN §4), organ enrichment, figure. Reads results of 02_models.R.
suppressPackageStartupMessages({library(data.table); library(ggplot2); library(patchwork)})
AGE <- '/mnt/HDD_1/HDD2_users/hanfei/age'; MU <- file.path(AGE, 'figure5_bmi_hf/metabolic_upstream'); RS <- file.path(MU, 'results')
E7 <- file.path(AGE, 'sensitivity_extreme_scans/runs/33be5720fd2d/03_R5/E7')
ax <- read.csv(file.path(E7, '02_age_axis/frozen_age_axis.csv')); A <- ax$A
pt <- readRDS(file.path(RS, 'main_point.rds'))$point; bt <- fread(file.path(RS, 'boot_main.csv')); qap <- fread(file.path(RS, 'qap.csv'))
ci <- function(v) quantile(bt[[v]], c(.025, .975), na.rm = TRUE)
pv <- function(v) { b <- bt[[v]]; min(1, 2 * min(mean(b <= 0, na.rm = TRUE), mean(b >= 0, na.rm = TRUE))) }
row <- function(v, label = v) data.table(stat = label, est = pt[[v]], lo = ci(v)[1], hi = ci(v)[2], P_boot = pv(v))
EXPO <- c('log_TG_HDL', 'eGFR', 'uric_acid', 'log_ALT', 'log_CRP')
proj <- rbindlist(lapply(EXPO, function(x) {
  r <- rbind(row(paste0(x, '_c'), 'c'), row(paste0(x, '_cos'), 'cos'), row(paste0(x, '_c78'), 'c (A78)'), row(paste0(x, '_cS1'), 'c (no fat nodes)'))
  r[, exposure := x][] }))
proj <- merge(proj, qap[, .(exposure, P_QAP)], by = 'exposure', all.x = TRUE)[stat != 'c', P_QAP := NA]
sec <- proj[stat == 'c' & exposure %in% c('eGFR', 'uric_acid', 'log_ALT', 'log_CRP')][, q_BH := p.adjust(P_boot, 'BH')]
proj <- merge(proj, sec[, .(exposure, stat, q_BH)], by = c('exposure', 'stat'), all.x = TRUE)
fwrite(proj, file.path(RS, 'projection.csv')); print(proj, digits = 3)
share <- rbindlist(list(row('B0_c', 'c_BMI M0'), row('Bmet_c', 'c_BMI M_met'), row('expl_met', 'share explained M_met'),
  row('B0_c78', 'c_BMI M0 (A78)'), row('Bmet_c78', 'c_BMI M_met (A78)'), row('expl_met78', 'share M_met (A78)'),
  row('B0_cS1', 'c_BMI M0 (no fat nodes)'), row('Bmet_cS1', 'c_BMI M_met (no fat nodes)'), row('expl_metS1', 'share M_met (no fat nodes)'),
  row('B0f_c', 'fat set: c_BMI M0'), row('Bfat_c', 'fat set: c_BMI M_fat'), row('Bmetf_c', 'fat set: c_BMI M_met'), row('Bboth_c', 'fat set: c_BMI M_both'),
  row('expl_fat_f', 'fat set: share M_fat'), row('expl_met_f', 'fat set: share M_met'), row('expl_both_f', 'fat set: share M_both')))
fwrite(share, file.path(RS, 'share_explained.csv')); print(share, digits = 3)
phen <- rbindlist(lapply(c('G_NW:MU', 'G_OW:MH', 'G_OW:MU'), function(g) rbind(row(paste0(g, '_c'), 'c'), row(paste0(g, '_cos'), 'cos'))[, group := sub('G_', '', g)][]))
x <- fread(file.path(RS, 'inputs_HC.csv'))[complete.cases(log_TG_HDL, eGFR, uric_acid, log_ALT, BMI, risk_count)]
ng <- x[, .N, by = .(group = paste(ifelse(BMI >= 24, 'OW', 'NW'), ifelse(risk_count >= 2, 'MU', 'MH'), sep = ':'))]
phen <- merge(phen, ng, by = 'group', all.x = TRUE); fwrite(phen, file.path(RS, 'phenotype.csv')); print(phen, digits = 3); print(ng)
ORG <- sub('C_', '', grep('^C_', names(pt), value = TRUE))
w <- sapply(ORG, function(o) .5 * sum(A[ax$organ_1 == o | ax$organ_2 == o]^2))
oc <- rbindlist(lapply(ORG, function(o) { Cb <- bt[[paste0('C_', o)]]; Eb <- Cb / (bt$log_TG_HDL_c * w[[o]])
  data.table(organ = o, C = pt[[paste0('C_', o)]], C_lo = quantile(Cb, .025), C_hi = quantile(Cb, .975), w = w[[o]],
             E = pt[[paste0('C_', o)]] / (pt[['log_TG_HDL_c']] * w[[o]]), E_lo = quantile(Eb, .025, na.rm = TRUE), E_hi = quantile(Eb, .975, na.rm = TRUE)) }))
oc[, star := E_lo > 1]; setorder(oc, -C); fwrite(oc, file.path(RS, 'organ_contrib.csv')); print(oc, digits = 3)
# judgements (PLAN §4)
h9 <- proj[exposure == 'log_TG_HDL' & stat == 'c', lo > 0]
h9s <- sec[, .(exposure, q_BH, holds = q_BH < 0.05)]
r1 <- share[stat == 'c_BMI M_met']; r2 <- share[stat == 'share explained M_met']
h10 <- if (r2$lo <= 0 & r2$hi >= 0) 'not carried by these metabolic indices' else if (r1$lo <= 0 & r1$hi >= 0) 'mainly carried by metabolic disturbance' else 'partly carried by metabolic disturbance'
jd <- data.table(item = c('H9', paste('H9s', h9s$exposure), 'H10'), result = c(h9, h9s$holds, h10))
fwrite(jd, file.path(RS, 'judgements.csv')); print(jd)
# figure
th <- theme_classic(base_size = 8)
pa <- ggplot(proj[stat == 'c'], aes(est, factor(exposure, rev(EXPO)))) + geom_vline(xintercept = 0, linetype = 2, colour = 'grey50') +
  geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0) + geom_point(size = 2, colour = '#B5402D') + labs(x = 'c per 1 SD (BMI-adjusted)', y = NULL, title = 'a  Projection on ageing axis') + th
sb <- share[grepl('^fat set: c_BMI', stat)][, m := factor(sub('fat set: c_BMI ', '', stat), c('M0', 'M_fat', 'M_met', 'M_both'))]
pb <- ggplot(sb, aes(m, est)) + geom_hline(yintercept = 0, linetype = 2, colour = 'grey50') + geom_errorbar(aes(ymin = lo, ymax = hi), width = 0) +
  geom_point(size = 2, colour = '#5C8DAA') + labs(x = NULL, y = 'c of BMI per 5 kg/m2', title = 'b  BMI projection after adjustment') + th
pc <- ggplot(phen[stat == 'c'], aes(est, paste0(group, ' (n=', N, ')'))) + geom_vline(xintercept = 0, linetype = 2, colour = 'grey50') + geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0) +
  geom_point(size = 2) + labs(x = 'c vs NW:MH (n=68)', y = NULL, title = 'c  Phenotypes (descriptive)') + th
pd <- ggplot(oc, aes(C, factor(organ, rev(organ)))) + geom_vline(xintercept = 0, linetype = 2, colour = 'grey50') + geom_errorbarh(aes(xmin = C_lo, xmax = C_hi), height = 0) +
  geom_point(aes(colour = star), size = 2) + scale_colour_manual(values = c(`FALSE` = 'grey40', `TRUE` = '#B5402D'), guide = 'none') +
  labs(x = 'Organ contribution C_j (TG/HDL)', y = NULL, title = 'd  Organ contributions (red: E_j CI > 1)') + th
p <- (pa | pb) / (pc | pd)
ggsave(file.path(MU, 'figures/metabolic_upstream.pdf'), p, width = 180, height = 130, units = 'mm')
ggsave(file.path(MU, 'figures/metabolic_upstream.png'), p, width = 180, height = 130, units = 'mm', dpi = 300)
cat('done\n')
