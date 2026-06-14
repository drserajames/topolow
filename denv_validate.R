suppressMessages(pkgload::load_all(".", quiet = TRUE))
suppressMessages(library(vegan))

data(denv_data, package = "topolow")
D <- process_antigenic_data(denv_data, antigen_col = "virus_strain",
       serum_col = "serum_strain", value_col = "titer", is_similarity = TRUE)$matrix
n <- nrow(D); maxd <- max(suppressWarnings(as.numeric(as.character(D))), na.rm = TRUE)
cat(sprintf("DENV: n=%d, %.1f%% missing, dist range [0, %.2f]\n\n",
            n, mean(is.na(D[upper.tri(D)]))*100, maxd))

# End-to-end: exact-search vs scalable-search (seeded => reproducible operating point)
run <- function(sm) {
  td <- tempfile("eu"); dir.create(td)
  t <- system.time(r <- Euclidify(D, output_dir = td, ndim_range = c(2, 8),
        n_initial_samples = 20, n_adaptive_samples = 30, folds = 10,
        mapping_max_iter = 200, max_cores = 4, search_method = sm, neg_samples = 10,
        seed = 100, verbose = "off", fallback_to_defaults = TRUE))[["elapsed"]]
  list(t = t, p = r$optimal_params, mae = r$mae %||% r$embedding$mae)
}
ex <- run("exact"); sc <- run("scalable")
cat(sprintf("END-TO-END: exact-search %.0fs (ndim=%d, MAE=%.4f) | scalable-search %.0fs (ndim=%d, MAE=%.4f) | %.1fx\n",
            ex$t, ex$p$ndim, ex$mae, sc$t, sc$p$ndim, sc$mae, ex$t/sc$t))

# Paired per-embedding equivalence AT the exact-tuned params (the real operating point)
p <- ex$p
mk_init <- function(s){ set.seed(s); m<-rbind(matrix(0,1,p$ndim),
  apply(matrix(runif((n-1)*p$ndim,0,2*maxd/n),n-1,p$ndim),2,cumsum)); rownames(m)<-rownames(D); m }
E <- function(method,init,ks) euclidean_embedding(D, ndim=p$ndim, mapping_max_iter=400,
  k0=p$k0, cooling_rate=p$cooling_rate, c_repulsion=p$c_repulsion, initial_positions=init,
  preserve_order=TRUE, method=method, neg_samples=10, seed=ks, verbose=FALSE)
exm <- scm <- numeric(8)
for (r in 1:8){ i<-mk_init(200+r); exm[r]<-E("exact",i,300+r)$mae; scm[r]<-E("scalable",i,300+r)$mae }
cat(sprintf("\nPAIRED @ tuned params (ndim=%d,k0=%.2f): exact med=%.4f scal med=%.4f paired med rel=%+.2f%% (exactCV=%.1f%%)\n",
            p$ndim, p$k0, median(exm), median(scm), median((scm-exm)/exm)*100, sd(exm)/mean(exm)*100))
cat("DONE\n")
