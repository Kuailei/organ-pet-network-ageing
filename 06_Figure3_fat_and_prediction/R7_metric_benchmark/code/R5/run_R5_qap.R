# R5 QAP: synchronous organ-label permutation of the D matrix (rows and columns together), fixed A.
# Usage: Rscript run_R5_qap.R <run_dir>
args <- commandArgs(TRUE); run <- args[1]
code_dir <- dirname(sub('--file=', '', grep('--file=', commandArgs(FALSE), value = TRUE)))
source(file.path(code_dir, 'R5_lib.R'))
cfg <- r5_paths(run)$cfg; E <- read.csv(file.path(run, '01_inputs', 'edges.csv'))
ax <- read.csv(file.path(run, '02_age_axis', 'frozen_age_axis.csv'))
em <- read.csv(file.path(run, '03_edge_effects', 'edge_effects_PETMRI.csv')); ec <- read.csv(file.path(run, '03_edge_effects', 'edge_effects_PETCT.csv'))
B <- cfg$qap$n_perm; p <- 15; ii <- E$i + 1; jj <- E$j + 1
to_mat <- function(v) { M <- matrix(0, p, p); M[cbind(ii, jj)] <- v; M[cbind(jj, ii)] <- v; M }
from_mat <- function(M) M[cbind(ii, jj)]
cosv <- function(a, b) sum(a * b) / sqrt(sum(a^2) * sum(b^2))
RNGkind('Mersenne-Twister'); set.seed(cfg$qap$seed)
perms <- t(replicate(B, sample.int(p)))   # same permutation set reused for every test
# guard: a permutation acts on organ labels; it must preserve the multiset of edge values (no independent edge shuffling)
stopifnot(all(apply(perms[1:20, ], 1, function(pp) { M <- to_mat(em$D_std); isTRUE(all.equal(sort(from_mat(M[pp, pp])), sort(em$D_std))) })))
qap <- function(Avec, Dvec, label) {
  Dm <- to_mat(Dvec); obs <- cosv(Avec, Dvec)
  null <- apply(perms, 1, function(pp) cosv(Avec, from_mat(Dm[pp, pp])))
  list(row = data.frame(test = label, n_perm = B, observed_cosine = obs, observed_sign = sign(obs),
    p_two_sided = (1 + sum(abs(null) >= abs(obs))) / (B + 1), null_mean = mean(null), null_sd = sd(null),
    null_q025 = quantile(null, .025), null_q975 = quantile(null, .975), norm_A = sqrt(sum(Avec^2)), norm_D = sqrt(sum(Dvec^2)), seed = cfg$qap$seed),
    null = null)
}
r1 <- qap(ax$A, em$D_std, 'PETMRI: BMI effect D vs frozen A'); r2 <- qap(ax$A, ec$D_std, 'PETCT: BMI effect D vs frozen A')
r3 <- qap(ax$A, ec$age_contrast_std, 'Age-axis correspondence: a_PETCT vs frozen A')
tab <- rbind(r1$row, r2$row); tab$family <- 'BMI-age QAP (2 tests)'; tab$q_BH <- p.adjust(tab$p_two_sided, 'BH')
r3r <- r3$row; r3r$family <- 'Age-axis cross-platform QAP (separate, 1 test)'; r3r$q_BH <- r3r$p_two_sided
tab <- rbind(tab, r3r); rownames(tab) <- NULL
tab$cohort <- c('PETMRI', 'PETCT', 'PETCT')
write.csv(tab, file.path(run, '04_projection', 'qap_results.csv'), row.names = FALSE)
nulls <- data.frame(perm = seq_len(B), PETMRI_BMI = r1$null, PETCT_BMI = r2$null, age_axis_crossplatform = r3$null)
write.csv(nulls, file.path(run, '04_projection', 'qap_null_distributions.csv'), row.names = FALSE)
pm <- as.data.frame(perms); names(pm) <- paste0('pos', 1:p); pm$perm <- seq_len(B)
con <- gzfile(file.path(run, '04_projection', 'qap_permutation_maps.csv.gz'), 'w'); write.csv(pm, con, row.names = FALSE); close(con)
print(tab[, c('test', 'observed_cosine', 'p_two_sided', 'q_BH', 'family')])
