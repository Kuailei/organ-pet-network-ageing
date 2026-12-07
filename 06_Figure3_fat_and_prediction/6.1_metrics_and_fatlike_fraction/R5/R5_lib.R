# Shared R5 functions (sourced; performs no computation or file writes on load)
suppressPackageStartupMessages({library(mgcv); library(jsonlite); library(parallel)})

r5_paths <- function(run) {
  list(run = run, cfg = fromJSON(file.path(run, '01_inputs', 'config_locked_resolved.json'), simplifyVector = TRUE))
}

read_inputs <- function(run) {
  i <- file.path(run, '01_inputs')
  sm <- read.csv(file.path(i, 'subjects_PETMRI.csv'), colClasses = c(PID = 'character'))
  sc <- read.csv(file.path(i, 'subjects_PETCT.csv'), colClasses = c(PID = 'character', clinical_pid = 'character'))
  rd <- function(f, s) {
    w <- read.csv(file.path(i, f), colClasses = c(PID = 'character'), check.names = FALSE)
    stopifnot(identical(w$PID, s$PID)); as.matrix(w[, -1])
  }
  edges <- read.csv(file.path(i, 'edges.csv')); edges$involves_fat <- as.logical(toupper(as.character(edges$involves_fat)))
  sm$SUL_available <- as.logical(toupper(as.character(sm$SUL_available))); sc$SUL_available <- as.logical(toupper(as.character(sc$SUL_available)))
  list(sm = sm, sc = sc, Wm = rd('W_PETMRI.csv', sm), Wc = rd('W_PETCT.csv', sc),
       Wm_SUL = rd('W_SUL_PETMRI.csv', sm), Wc_SUL = rd('W_SUL_PETCT.csv', sc), edges = edges)
}

# rhs strings
RHS <- list(
  PETMRI = "s(age, bs='cr', k=6) + male + BMI5",
  PETCT = "s(age, bs='cr', k=6) + male + BMI5 + factor(scanner)",
  PETMRI_tech = "s(age, bs='cr', k=6) + male + BMI5 + uptake_min + dose_MBq",
  PETCT_tech = "s(age, bs='cr', k=6) + male + BMI5 + factor(scanner) + uptake_min + dose_MBq",
  PETCT_recon = "s(age, bs='cr', k=6) + male + BMI5 + factor(recon)"
)

add_bmi5 <- function(d, bmi_mean) { d$BMI5 <- (d$BMI - bmi_mean) / 5; d }

ref_rows <- function(d, ages) {
  nd <- d[rep(1, length(ages)), , drop = FALSE]
  nd$age <- ages; nd$male <- 0; nd$BMI5 <- 0
  for (v in c('uptake_min', 'dose_MBq')) if (v %in% names(nd)) nd[[v]] <- mean(d[[v]])
  nd
}

# Fit one edge; returns model
fit_one <- function(d, y, rhs) {
  d$y <- y
  gam(as.formula(paste('y ~', rhs)), data = d, method = 'REML', family = gaussian())
}

# Fit all edges, light output (used in bootstrap). endpoints: named list of c(low, high)
fit_edges_light <- function(d, Y, rhs, endpoints) {
  ne <- ncol(Y); bmi <- rep(NA_real_, ne); sdv <- apply(Y, 2, sd)
  con <- matrix(NA_real_, ne, length(endpoints), dimnames = list(NULL, names(endpoints)))
  ok <- logical(ne); msg <- character(ne)
  allages <- unlist(endpoints)
  nd <- NULL; Lm <- NULL
  for (e in seq_len(ne)) {
    f <- tryCatch(fit_one(d, Y[, e], rhs), error = function(err) err)
    if (inherits(f, 'error')) { msg[e] <- conditionMessage(f); next }
    b <- coef(f)
    if (!isTRUE(f$converged) || any(!is.finite(b))) { msg[e] <- 'not_converged_or_nonfinite'; next }
    if (is.null(Lm)) {
      nd <- ref_rows(d, allages)
      Xp <- predict(f, nd, type = 'lpmatrix')
      Lm <- t(sapply(seq_along(endpoints), function(k) Xp[2 * k, ] - Xp[2 * k - 1, ]))
      if (length(endpoints) == 1) Lm <- matrix(Lm, nrow = 1)
    }
    bmi[e] <- b[['BMI5']]  # BMI5 = (BMI-mean)/5, so this is already per 5 kg/m2; no extra x5
    con[e, ] <- as.vector(Lm %*% b)
    ok[e] <- TRUE
  }
  list(bmi = bmi, contrast = con, sd = sdv, ok = ok, msg = msg)
}

# Fit all edges with full diagnostics (point estimates)
fit_edges_full <- function(d, Y, rhs, endpoints, edge_ids, kcheck = TRUE, seed = 20261109) {
  rows <- list(); models <- list(); allages <- unlist(endpoints)
  for (e in seq_len(ncol(Y))) {
    f <- fit_one(d, Y[, e], rhs)
    if (!isTRUE(f$converged) || any(!is.finite(coef(f)))) stop('fit failed edge ', e)
    ss <- summary(f); V <- vcov(f, unconditional = TRUE); b <- coef(f)
    nd <- ref_rows(d, allages); Xp <- predict(f, nd, type = 'lpmatrix')
    r <- data.frame(edge_index = e - 1, edge_id = edge_ids[e], n = nrow(d),
      bmi5_raw = b[['BMI5']], bmi5_se = ss$se[['BMI5']], p_BMI = ss$p.table['BMI5', 'Pr(>|t|)'],
      bmi5_ci_low_raw = b[['BMI5']] - 1.96 * ss$se[['BMI5']], bmi5_ci_high_raw = b[['BMI5']] + 1.96 * ss$se[['BMI5']],
      edf = ss$s.table[1, 'edf'], p_age = ss$s.table[1, 'p-value'], r_squared = ss$r.sq,
      dev_expl = ss$dev.expl, sd_y = sd(Y[, e]), converged = isTRUE(f$converged),
      outer_conv = if (is.null(f$outer.info$conv)) NA_character_ else as.character(f$outer.info$conv),
      stringsAsFactors = FALSE)
    for (k in seq_along(endpoints)) {
      L <- Xp[2 * k, ] - Xp[2 * k - 1, ]; nm <- names(endpoints)[k]
      r[[paste0('contrast_raw_', nm)]] <- sum(L * b)
      r[[paste0('contrast_se_', nm)]] <- sqrt(as.numeric(t(L) %*% V %*% L))
    }
    X <- model.matrix(f)
    r$design_rank <- qr(X)$rank; r$design_cols <- ncol(X)
    cc <- tryCatch(concurvity(f, full = TRUE), error = function(e) NULL)
    r$concurvity_age_worst <- if (is.null(cc)) NA_real_ else cc['worst', grep('s\\(age', colnames(cc))[1]]
    cd <- tryCatch(cooks.distance(f), error = function(e) rep(NA_real_, nrow(d)))
    r$cooks_max <- max(cd, na.rm = TRUE); r$n_cooks_gt_4_over_n <- sum(cd > 4 / nrow(d), na.rm = TRUE)
    r$hat_max <- max(f$hat)
    res <- residuals(f); r$resid_skew <- mean((res - mean(res))^3) / sd(res)^3
    r$resid_exkurt <- mean((res - mean(res))^4) / sd(res)^4 - 3
    if (kcheck) { set.seed(seed + e); kc <- k.check(f, n.rep = 200); r$k_index <- kc[1, 'k-index']; r$k_p <- kc[1, 'p-value'] }
    rows[[e]] <- r; models[[as.character(e - 1)]] <- f
  }
  tab <- do.call(rbind, rows)
  tab$q_BMI <- p.adjust(tab$p_BMI, 'BH'); tab$q_age <- p.adjust(tab$p_age, 'BH')
  list(tab = tab, models = models)
}

# ---------- geometry ----------
unitv <- function(a) a / sqrt(sum(a^2))
decompose <- function(A, D, nodes_i, nodes_j, n_nodes = 15) {
  c <- sum(A * D); R <- D - c * A; nD <- sqrt(sum(D^2))
  contrib <- A * D
  org <- numeric(n_nodes)
  for (e in seq_along(D)) { org[nodes_i[e]] <- org[nodes_i[e]] + 0.5 * contrib[e]; org[nodes_j[e]] <- org[nodes_j[e]] + 0.5 * contrib[e] }
  list(c = c, cosine = c / nD, fraction = (c / nD)^2, normD = nD, normR = sqrt(sum(R^2)), R = R,
       edge_contrib = contrib, organ_contrib = org,
       checks = c(normA = sqrt(sum(A^2)), dotAR = sum(A * R), recon = max(abs(D - (c * A + R))),
                  energy = nD^2 - (c^2 + sum(R^2)), sum_edge = sum(contrib) - c, sum_organ = sum(org) - c))
}

# ---------- bootstrap helpers ----------
rep_seeds <- function(seed, n) {
  RNGkind("L'Ecuyer-CMRG"); set.seed(seed); s <- .Random.seed
  out <- vector('list', n); for (r in seq_len(n)) { s <- nextRNGStream(s); out[[r]] <- s }
  out
}
strat_sample <- function(strata) {
  idx <- integer(0)
  for (g in sort(unique(strata))) { w <- which(strata == g); idx <- c(idx, w[sample.int(length(w), length(w), replace = TRUE)]) }
  idx
}
atomic_saveRDS <- function(x, f) { tmp <- paste0(f, '.tmp', Sys.getpid()); saveRDS(x, tmp); file.rename(tmp, f) }
pct_ci <- function(x) { x <- x[is.finite(x)]; if (!length(x)) return(c(NA, NA)); as.numeric(quantile(x, c(.025, .975), type = 7)) }
