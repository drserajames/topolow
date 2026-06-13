# tests/testthat/test-scalable-kernel.R
# Tests for the scalable (O(E + N*k)) optimizer backend, seed support, and
# its wiring into the parameter search.

# Build a sparse, symmetric dissimilarity matrix with low-dimensional structure
make_sparse_dm <- function(n = 60, ndim = 3, missing_frac = 0.85, seed = 1) {
  set.seed(seed)
  pos <- matrix(rnorm(n * ndim, sd = 4), n, ndim)
  D <- as.matrix(stats::dist(pos))
  ut <- which(upper.tri(D))
  D[sample(ut, floor(length(ut) * missing_frac))] <- NA
  D[lower.tri(D)] <- t(D)[lower.tri(D)]
  diag(D) <- NA
  rownames(D) <- colnames(D) <- paste0("p", seq_len(n))
  D
}

emb <- function(D, method, seed = 1L, neg = 10, iters = 150) {
  euclidean_embedding(D, ndim = 3, mapping_max_iter = iters, k0 = 5,
    cooling_rate = 0.02, c_repulsion = 0.01, convergence_counter = 5,
    method = method, neg_samples = neg, seed = seed, verbose = FALSE)
}

test_that("scalable kernel returns a valid topolow object", {
  D <- make_sparse_dm()
  res <- emb(D, "scalable")
  expect_s3_class(res, "topolow")
  expect_true(all(c("positions", "est_distances", "mae", "iter") %in% names(res)))
  expect_equal(dim(res$positions), c(nrow(D), 3))
  expect_true(is.finite(res$mae) && res$mae > 0)
  expect_true(all(is.finite(res$positions)))
  expect_identical(res$parameters$method, "cpp_scalable_two_phase")
})

test_that("both kernels are reproducible for a fixed seed", {
  D <- make_sparse_dm()
  for (m in c("exact", "scalable")) {
    a <- emb(D, m, seed = 42L)
    b <- emb(D, m, seed = 42L)
    expect_equal(a$positions, b$positions)
    expect_equal(a$mae, b$mae)
  }
  # Different seeds give different trajectories
  expect_false(isTRUE(all.equal(emb(D, "scalable", seed = 1L)$mae,
                                emb(D, "scalable", seed = 2L)$mae)))
})

test_that("scalable produces a sane fit in the same ballpark as exact", {
  # NB: this is a sanity bound, not a tight equivalence check. On the small
  # synthetic matrices used here the optimization is multimodal (the exact kernel
  # itself has high run-to-run MAE variance), so a tight tolerance would be flaky.
  # Rigorous +/-1% equivalence is validated on real antigenic data in the
  # validation harness (see SCALABLE_KERNEL_DESIGN.md 5a/5b), not the unit suite.
  # Best-of-3 (matched inits) stabilizes both kernels before comparing.
  D <- make_sparse_dm(n = 80, missing_frac = 0.85, seed = 3)
  n <- nrow(D)
  best <- function(m) {
    v <- vapply(1:3, function(s) {
      set.seed(100 + s)
      init <- rbind(matrix(0, 1, 3),
                    apply(matrix(runif((n - 1) * 3, 0, 2 * max(D, na.rm = TRUE) / n), n - 1, 3), 2, cumsum))
      rownames(init) <- rownames(D)
      euclidean_embedding(D, ndim = 3, mapping_max_iter = 250, k0 = 5,
        cooling_rate = 0.02, c_repulsion = 0.01, initial_positions = init,
        preserve_order = TRUE, method = m, neg_samples = 20, seed = 11, verbose = FALSE)$mae
    }, numeric(1))
    min(v)
  }
  ex <- best("exact"); sc <- best("scalable")
  ratio <- sc / ex
  expect_gt(ratio, 0.5)   # not collapsed
  expect_lt(ratio, 2.0)   # not diverged
})

test_that("scalable path handles threshold-censored entries", {
  D <- make_sparse_dm(n = 50, seed = 5)
  # Censor some measured entries as ">" thresholds (character matrix)
  Dc <- matrix(as.character(round(D, 3)), nrow(D), ncol(D), dimnames = dimnames(D))
  present <- which(!is.na(D) & upper.tri(D))
  cens <- sample(present, floor(length(present) * 0.2))
  for (idx in cens) {
    r <- (idx - 1) %% nrow(D) + 1; cc <- (idx - 1) %/% nrow(D) + 1
    v <- paste0(">", round(D[r, cc], 3)); Dc[r, cc] <- v; Dc[cc, r] <- v
  }
  res <- emb(Dc, "scalable")
  expect_s3_class(res, "topolow")
  expect_true(is.finite(res$mae))
})

test_that("neg_samples is validated", {
  D <- make_sparse_dm(n = 30)
  expect_error(emb(D, "scalable", neg = 0), "neg_samples must be >= 1")
})

test_that("Euclidify(seed=) makes a full search reproducible", {
  skip_on_cran()
  D <- make_sparse_dm(n = 45, missing_frac = 0.8, seed = 9)
  run <- function() {
    td <- tempfile("eu"); dir.create(td)
    r <- Euclidify(D, output_dir = td, ndim_range = c(2, 5),
      n_initial_samples = 8, n_adaptive_samples = 8, folds = 4,
      mapping_max_iter = 60, max_cores = 2, search_method = "scalable",
      neg_samples = 10, seed = 123, verbose = "off", fallback_to_defaults = TRUE)
    p <- r$optimal_params
    c(p$ndim, round(p$k0, 4), round(p$cooling_rate, 5), round(p$c_repulsion, 5))
  }
  expect_equal(run(), run())
})
