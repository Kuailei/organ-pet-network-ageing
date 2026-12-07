# R7 GAM engine built on the frozen R5 library (R5/R5_lib.R: RHS, add_bmi5, ref_rows, fit_one, rep_seeds, strat_sample).
# Usage: Rscript r7_fit.R <spec.json>
# spec: mode = 'contrasts' | 'fixedsp' | 'boot'; see r7_lib.py for the fields.
suppressPackageStartupMessages({library(jsonlite); library(mgcv); library(parallel)})
code_dir <- dirname(sub('--file=', '', grep('--file=', commandArgs(FALSE), value = TRUE)))
source(file.path(code_dir, 'R5', 'R5_lib.R'))
S <- fromJSON(commandArgs(TRUE)[1], simplifyVector = TRUE)
workers <- min(12L, as.integer(Sys.getenv('R7_WORKERS', '12')))
rdm <- function(f) as.matrix(read.csv(f, check.names = FALSE))
prep <- function(f) {
  d <- read.csv(f, colClasses = c(PID = 'character'))
  d <- add_bmi5(d, S$bmi_mean)
  d
}
EP <- c(41, 68)

contrast_vec <- function(f, d) {
  nd <- ref_rows(d, EP); Xp <- predict(f, nd, type = 'lpmatrix'); L <- Xp[2, ] - Xp[1, ]
  V <- vcov(f, unconditional = TRUE)
  c(est = sum(L * coef(f)), se = sqrt(max(0, as.numeric(t(L) %*% V %*% L))))
}

fit_cols <- function(d, Y, rhs, extra = NULL, curves = FALSE) {
  rows <- list(); cur <- list()
  for (e in seq_len(ncol(Y))) {
    dd <- d; if (!is.null(extra)) for (v in names(extra)) dd[[v]] <- extra[[v]][, e]
    r <- if (!is.null(extra)) paste(rhs, '+', paste(names(extra), collapse = ' + ')) else rhs
    if (sd(Y[, e]) < 1e-12) {
      rows[[e]] <- data.frame(outcome = colnames(Y)[e], n = nrow(d), contrast_raw = NA_real_, contrast_se = NA_real_, p_contrast_one_sided = NA_real_,
        p_contrast_two_sided = NA_real_, p_age = NA_real_, edf = NA_real_, sd_y = sd(Y[, e]), sp = NA_real_, status = 'constant')
      next
    }
    f <- fit_one(dd, Y[, e], r)
    if (!isTRUE(f$converged) || any(!is.finite(coef(f)))) stop('fit failed ', colnames(Y)[e])
    ss <- summary(f); cv <- contrast_vec(f, dd)
    rows[[e]] <- data.frame(outcome = colnames(Y)[e], n = nrow(d), contrast_raw = cv[['est']], contrast_se = cv[['se']],
      p_contrast_one_sided = pnorm(-cv[['est']] / cv[['se']]), p_contrast_two_sided = 2 * pnorm(-abs(cv[['est']] / cv[['se']])),
      p_age = ss$s.table[1, 'p-value'], edf = ss$s.table[1, 'edf'], sd_y = sd(Y[, e]), sp = f$sp[1], status = 'ok')
    if (curves) {
      g <- S$grid; g <- g[g >= min(d$age) & g <= max(d$age)]
      nd <- ref_rows(dd, g); if (!is.null(extra)) for (v in names(extra)) nd[[v]] <- mean(dd[[v]])
      if ('scanner' %in% names(nd)) nd$scanner <- d$scanner[1]
      Xp <- predict(f, nd, type = 'lpmatrix'); V <- vcov(f, unconditional = TRUE); mu <- as.vector(Xp %*% coef(f))
      se <- sqrt(pmax(0, rowSums((Xp %*% V) * Xp)))
      cur[[e]] <- data.frame(outcome = colnames(Y)[e], age = g, fit = mu, ci_low = mu - 1.96 * se, ci_high = mu + 1.96 * se)
    }
  }
  list(tab = do.call(rbind, rows), curves = if (curves) do.call(rbind, cur) else NULL)
}

# total fitted by REML; each component refitted with the total's smoothing parameter fixed (linear smoother -> additive contrasts)
fixedsp_one <- function(d, y, comps, rhs) {
  d$y <- y; f <- gam(as.formula(paste('y ~', rhs)), data = d, method = 'REML', family = gaussian())
  nd <- ref_rows(d, EP); Xp <- predict(f, nd, type = 'lpmatrix'); L <- Xp[2, ] - Xp[1, ]
  out <- c(total = sum(L * coef(f)))
  for (k in seq_along(comps)) {
    d$y <- comps[[k]]; g <- gam(as.formula(paste('y ~', rhs)), data = d, sp = f$sp, family = gaussian())
    out[[names(comps)[k]]] <- sum(L * coef(g))
  }
  out
}

fixedsp_all <- function(d, Ytot, C, rhs) {
  # C: named list of matrices (same dims as Ytot)
  t(sapply(seq_len(ncol(Ytot)), function(e) fixedsp_one(d, Ytot[, e], lapply(C, function(M) M[, e]), rhs)))
}

if (S$mode == 'contrasts') {
  d <- prep(S$subjects); Y <- rdm(S$Y)
  extra <- NULL
  if (!is.null(S$extra)) { extra <- lapply(S$extra, rdm) }
  r <- fit_cols(d, Y, RHS[[S$rhs]], extra, curves = isTRUE(S$curves))
  write.csv(r$tab, S$out, row.names = FALSE)
  if (!is.null(r$curves)) write.csv(r$curves, S$out_curves, row.names = FALSE)
}

if (S$mode == 'fixedsp') {
  d <- prep(S$subjects); Ytot <- rdm(S$Y)
  C <- lapply(S$components, rdm)
  M <- fixedsp_all(d, Ytot, C, RHS[[S$rhs]])
  write.csv(data.frame(outcome = colnames(Ytot), M, check.names = FALSE), S$out, row.names = FALSE)
}

if (S$mode == 'boot') {
  # identical subject draws to R5 bootstrap_R5.R (seed stream, strata rule) for replicate r
  d0 <- prep(S$subjects)
  choose_strata <- function(d, vars) {
    while (length(vars)) {
      s <- interaction(d[, vars, drop = FALSE], drop = TRUE)
      if (min(table(s)) >= S$min_stratum_n) return(as.character(s))
      vars <- vars[-length(vars)]
    }
    rep('all', nrow(d))
  }
  st <- choose_strata(d0, S$strata)
  seeds <- rep_seeds(S$seed, S$B)
  tasks <- S$tasks
  mats <- list(); for (nm in names(S$matrices)) mats[[nm]] <- rdm(S$matrices[[nm]])
  rhs <- RHS[[S$rhs]]
  one <- function(r) {
    seed <- if (S$cohort == 'PETMRI') seeds[[r]] else nextRNGSubStream(seeds[[r]])
    assign('.Random.seed', seed, envir = .GlobalEnv)
    idx <- strat_sample(st)
    d <- d0[idx, , drop = FALSE]; rownames(d) <- NULL
    if (grepl('scanner', rhs) && length(unique(d$scanner)) < length(unique(d0$scanner))) return(NULL)
    out <- list(rep = r)
    tryCatch({
      for (tk in names(tasks)) {
        T <- tasks[[tk]]
        if (T$type == 'fixedsp') {
          M <- fixedsp_all(d, mats[[T$total]][idx, , drop = FALSE], lapply(setNames(T$components, T$components), function(k) mats[[k]][idx, , drop = FALSE]), rhs)
          out[[tk]] <- M
        } else if (T$type == 'contrast') {
          Y <- mats[[T$Y]][idx, , drop = FALSE]
          out[[tk]] <- sapply(seq_len(ncol(Y)), function(e) { if (sd(Y[, e]) < 1e-12) return(NA_real_); dd <- d; f <- fit_one(dd, Y[, e], rhs); contrast_vec(f, dd)[['est']] })
        } else if (T$type == 'mediation') {
          Y <- mats[[T$Y]][idx, , drop = FALSE]; ca <- mats[[T$cov_a]][idx, , drop = FALSE]; cb <- mats[[T$cov_b]][idx, , drop = FALSE]
          out[[tk]] <- t(sapply(seq_len(ncol(Y)), function(e) {
            dd <- d; f0 <- fit_one(dd, Y[, e], rhs); a0 <- contrast_vec(f0, dd)[['est']]
            dd$fa <- ca[, e]; dd$fb <- cb[, e]
            r2 <- paste(rhs, '+ fa', if (T$has_b[e]) '+ fb' else '')
            f1 <- fit_one(dd, Y[, e], r2); c(a0, contrast_vec(f1, dd)[['est']])
          }))
        }
      }
      out
    }, error = function(e) NULL)
  }
  res <- mclapply(seq_len(S$B), one, mc.cores = workers, mc.preschedule = FALSE)
  ok <- !sapply(res, function(z) is.null(z) || inherits(z, 'try-error'))
  for (tk in names(tasks)) {
    T <- tasks[[tk]]
    rows <- lapply(res[ok], function(z) {
      M <- z[[tk]]
      if (is.null(dim(M))) data.frame(rep = z$rep, col = seq_along(M), value = M)
      else data.frame(rep = z$rep, col = seq_len(nrow(M)), M, check.names = FALSE)
    })
    write.csv(do.call(rbind, rows), file.path(S$outdir, paste0(tk, '.csv')), row.names = FALSE)
  }
  write_json(list(B = S$B, valid = sum(ok), strata = names(table(st)), sizes = as.vector(table(st))), file.path(S$outdir, 'boot_meta.json'), auto_unbox = TRUE)
}
