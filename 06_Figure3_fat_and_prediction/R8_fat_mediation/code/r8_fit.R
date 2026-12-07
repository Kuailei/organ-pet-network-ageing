# R8 GAM engine on the frozen R5 library (R5/R5_lib.R: RHS, add_bmi5, ref_rows, rep_seeds, strat_sample).
# Usage: Rscript r8_fit.R <spec.json>; mode 'organ' (fat-index age models) or 'mediation' (total vs adjusted edge age contrasts, bootstrap).
suppressPackageStartupMessages({library(jsonlite); library(mgcv); library(parallel)})
code_dir <- dirname(sub('--file=', '', grep('--file=', commandArgs(FALSE), value = TRUE)))
source(file.path(code_dir, 'R5', 'R5_lib.R'))
S <- fromJSON(commandArgs(TRUE)[1], simplifyVector = TRUE)
workers <- min(12L, as.integer(Sys.getenv('R8_WORKERS', '12')))
EP <- c(41, 68)
d0 <- read.csv(S$subjects, colClasses = c(PID = 'character')); d0 <- add_bmi5(d0, S$bmi_mean)
rhs <- RHS[[S$rhs]]
rdm <- function(f) { x <- read.csv(f, check.names = FALSE, colClasses = c(PID = 'character')); stopifnot(identical(x$PID, d0$PID)); as.matrix(x[, -1, drop = FALSE]) }

gfit <- function(d, form) gam(as.formula(form), data = d, method = 'REML', family = gaussian())
contrast <- function(f, d) {
  nd <- ref_rows(d, EP); for (v in c('Fi', 'Fj')) if (v %in% names(d)) nd[[v]] <- d[[v]][1]
  Xp <- predict(f, nd, type = 'lpmatrix'); L <- Xp[2, ] - Xp[1, ]; V <- vcov(f, unconditional = TRUE)
  c(est = sum(L * coef(f)), se = sqrt(max(0, as.numeric(t(L) %*% V %*% L))))
}

if (S$mode == 'organ') {
  Y <- rdm(S$Y); rows <- list(); cur <- list()
  for (k in seq_len(ncol(Y))) {
    ok <- is.finite(Y[, k]); d <- d0[ok, , drop = FALSE]; d$y <- Y[ok, k]
    if (sum(ok) < 15 || sd(d$y) < 1e-12) { rows[[k]] <- data.frame(organ = colnames(Y)[k], n = sum(ok), contrast = NA, se = NA, p_age = NA, sd = NA); next }
    if (grepl('scanner', rhs) && length(unique(d$scanner)) < 2) stop('one scanner only')
    f <- gfit(d, paste('y ~', rhs)); cv <- contrast(f, d)
    rows[[k]] <- data.frame(organ = colnames(Y)[k], n = sum(ok), contrast = cv[['est']], se = cv[['se']], p_age = summary(f)$s.table[1, 'p-value'], sd = sd(d$y))
    g <- S$grid; g <- g[g >= min(d$age) & g <= max(d$age)]
    nd <- ref_rows(d, g); Xp <- predict(f, nd, type = 'lpmatrix'); V <- vcov(f, unconditional = TRUE); mu <- as.vector(Xp %*% coef(f))
    se <- sqrt(pmax(0, rowSums((Xp %*% V) * Xp)))
    cur[[k]] <- data.frame(organ = colnames(Y)[k], age = g, fit = mu, ci_low = mu - 1.96 * se, ci_high = mu + 1.96 * se)
  }
  write.csv(do.call(rbind, rows), S$out, row.names = FALSE); write.csv(do.call(rbind, cur), S$out_curves, row.names = FALSE)
}

if (S$mode == 'mediation') {
  W <- rdm(S$W); F <- rdm(S$F)
  E <- S$edges   # data.frame: edge, wcol, fi, fj (NA allowed), form ('smooth'|'linear')
  term <- function(v, form) if (form == 'smooth') sprintf("s(%s, bs='cr', k=4)", v) else v
  fit_edge <- function(d, e, sub_only = TRUE) {
    w <- W[, E$wcol[e]]; fi <- if (!is.na(E$fi[e])) F[, E$fi[e]] else NULL; fj <- if (!is.na(E$fj[e])) F[, E$fj[e]] else NULL
    out <- list()
    d$y <- w[d$.row]; ok <- rep(TRUE, nrow(d))
    if (!is.null(fi)) { d$Fi <- fi[d$.row]; ok <- ok & is.finite(d$Fi) }
    if (!is.null(fj)) { d$Fj <- fj[d$.row]; ok <- ok & is.finite(d$Fj) }
    ds <- d[ok, , drop = FALSE]
    f0 <- gfit(ds, paste('y ~', rhs)); c0 <- contrast(f0, ds)
    extra <- c(if (!is.null(fi)) term('Fi', E$form[e]), if (!is.null(fj)) term('Fj', E$form[e]))
    f1 <- gfit(ds, paste('y ~', rhs, '+', paste(extra, collapse = ' + '))); c1 <- contrast(f1, ds)
    c(n = nrow(ds), total = c0[['est']], total_se = c0[['se']], adj = c1[['est']], adj_se = c1[['se']])
  }
  d0$.row <- seq_len(nrow(d0))
  # point estimates (+ full-sample total and b paths from a linear-mediator model)
  pts <- lapply(seq_len(nrow(E)), function(e) {
    r <- fit_edge(d0, e)
    dd <- d0; dd$y <- W[, E$wcol[e]]; fa <- gfit(dd, paste('y ~', rhs)); ca <- contrast(fa, dd)
    bl <- c(b_i = NA, b_i_p = NA, b_j = NA, b_j_p = NA)
    fi <- if (!is.na(E$fi[e])) F[, E$fi[e]] else NULL; fj <- if (!is.na(E$fj[e])) F[, E$fj[e]] else NULL
    db <- d0; db$y <- W[, E$wcol[e]]; ok <- rep(TRUE, nrow(db)); ex <- character(0)
    if (!is.null(fi)) { db$Fi <- fi; ok <- ok & is.finite(fi); ex <- c(ex, 'Fi') }
    if (!is.null(fj)) { db$Fj <- fj; ok <- ok & is.finite(fj); ex <- c(ex, 'Fj') }
    fb <- gfit(db[ok, ], paste('y ~', rhs, '+', paste(ex, collapse = ' + '))); pt <- summary(fb)$p.table
    if ('Fi' %in% ex) bl[c('b_i', 'b_i_p')] <- pt['Fi', c(1, 4)]
    if ('Fj' %in% ex) bl[c('b_j', 'b_j_p')] <- pt['Fj', c(1, 4)]
    data.frame(edge = E$edge[e], form = E$form[e], t(r), total_fullsample = ca[['est']], n_fullsample = nrow(dd), t(bl))
  })
  write.csv(do.call(rbind, pts), S$out, row.names = FALSE)
  if (S$B > 0) {
    st <- if (S$cohort == 'PETMRI') as.character(d0$sex) else as.character(interaction(d0$sex, d0$scanner, drop = TRUE))
    if (min(table(st)) < 10) st <- as.character(d0$sex)
    seeds <- rep_seeds(S$seed, S$B)
    one <- function(r) {
      assign('.Random.seed', seeds[[r]], envir = .GlobalEnv)
      idx <- strat_sample(st); d <- d0[idx, , drop = FALSE]; rownames(d) <- NULL
      if (grepl('scanner', rhs) && length(unique(d$scanner)) < 2) return(NULL)
      res <- tryCatch(t(sapply(seq_len(nrow(E)), function(e) fit_edge(d, e)[c('total', 'adj')])), error = function(err) NULL)
      if (is.null(res)) return(NULL)
      data.frame(rep = r, edge = E$edge, total = res[, 1], adj = res[, 2])
    }
    out <- mclapply(seq_len(S$B), one, mc.cores = workers, mc.preschedule = FALSE)
    ok <- !sapply(out, function(z) is.null(z) || inherits(z, 'try-error'))
    con <- gzfile(S$out_boot, 'w'); write.csv(do.call(rbind, out[ok]), con, row.names = FALSE); close(con)
    write_json(list(B = S$B, valid = sum(ok), strata = names(table(st))), paste0(S$out_boot, '.meta.json'), auto_unbox = TRUE)
  }
}
