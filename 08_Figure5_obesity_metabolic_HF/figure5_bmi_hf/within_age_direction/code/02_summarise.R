# Within-cohort age direction: judgements (PLAN §3) and compass figure. Reads results of 01_age_direction.R.
suppressPackageStartupMessages({library(data.table); library(ggplot2)})
HB <- '/mnt/HDD_1/HDD2_users/hanfei/age/figure5_bmi_hf'; OUT <- file.path(HB, 'within_age_direction'); RS <- file.path(OUT, 'results')
dir <- fread(file.path(RS, 'direction.csv')); con <- fread(file.path(RS, 'contrast.csv'))[version == 'primary']
cs <- fread(file.path(HB, 'nicms/results/cross_sectional.csv'))
h13a <- dir[cohort == 'HFrEF', c_lo > 0]
p <- con[contrast == 'HFrEF - NICMS']; h13b <- !(p$dc_lo <= 0 & p$dc_hi >= 0)
jd <- data.table(item = c('H13a', 'H13b'), holds = c(h13a, h13b),
                 detail = c(sprintf('c_HF = %.2f (%.2f to %.2f)', dir[cohort == 'HFrEF', c], dir[cohort == 'HFrEF', c_lo], dir[cohort == 'HFrEF', c_hi]),
                            sprintf('dc HF - NICMS = %.2f (%.2f to %.2f)', p$dc, p$dc_lo, p$dc_hi)))
fwrite(jd, file.path(RS, 'judgements.csv')); print(jd)
# compass: x = along A, y = orthogonal; arrow angle arccos(cos), length ||a|| (age 41 -> 68) or ||D|| (HF vs NICMS)
hv <- cs[comparison == 'HFrEF vs NICMS' & sigma == 'frozen sigma']
pts <- rbind(dir[, .(label = paste0(cohort, ': age 41 -> 68'), cos, len = norm_a, kind = 'age within cohort')],
             hv[, .(label = paste0('HFrEF vs NICMS (', version, ')'), cos = cosine, len = norm_D, kind = 'disease vs same-scanner reference')])
pts[, `:=`(x = len * cos, y = len * sqrt(1 - cos^2), hj = ifelse(kind == 'age within cohort', -0.08, 1.08))]
pal <- c('age within cohort' = '#5C8DAA', 'disease vs same-scanner reference' = '#B5402D')
g <- ggplot(pts) + geom_hline(yintercept = 0, colour = 'grey70') + geom_vline(xintercept = 0, colour = 'grey70') +
  annotate('segment', x = 0, y = 0, xend = 6, yend = 0, arrow = arrow(length = unit(2, 'mm')), colour = 'black') +
  annotate('text', x = 6, y = -0.25, label = 'healthy ageing direction A', hjust = 1, size = 2.5) +
  geom_segment(aes(x = 0, y = 0, xend = x, yend = y, colour = kind), arrow = arrow(length = unit(2, 'mm'))) +
  geom_text(aes(x, y, label = sprintf('%s\ncos %.2f', label, cos), colour = kind, hjust = hj), size = 2.2, vjust = 0.5, show.legend = FALSE) +
  scale_colour_manual(values = pal, name = NULL) + coord_equal(xlim = c(-3, 7), ylim = c(-0.5, 6)) +
  labs(x = 'Along ageing direction (SD units)', y = 'Orthogonal to ageing direction') + theme_classic(base_size = 8) + theme(legend.position = 'bottom')
ggsave(file.path(OUT, 'figures/within_age_compass.pdf'), g, width = 120, height = 110, units = 'mm')
ggsave(file.path(OUT, 'figures/within_age_compass.png'), g, width = 120, height = 110, units = 'mm', dpi = 300)
cat('done\n')
