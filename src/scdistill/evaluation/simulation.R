#!/usr/bin/env Rscript
# scDistill Simulation Data Generation using scDesign3
#
# Usage:
#   Rscript simulation.R --output_dir <path> [options]
#
# Required:
#   --output_dir      Output directory for data.h5ad
#
# Optional:
#   --n_cells         Number of cells (default: 5000)
#   --n_genes         Number of genes (default: 2000)
#   --n_batches       Number of batches (default: 2)
#   --n_celltypes     Number of cell types (default: 3)
#   --conditions      Comma-separated condition names (default: "control,treated")
#   --design_type     Design type: balanced, weakly_confounded, strongly_confounded (default: balanced)
#   --batch_strength  Batch effect strength: weak, medium, strong (default: medium)
#   --bio_strength    Biological effect strength: weak, medium, strong (default: strong)
#   --de_fraction     Fraction of DE genes (default: 0.2)
#   --seed            Random seed (default: 42)
#
# Output:
#   - data.h5ad: AnnData with X (counts with batch), layers: counts, counts_no_batch
#   - scenario_info.json: Metadata about the generated data

suppressPackageStartupMessages({
  library(scDesign3)
  library(SingleCellExperiment)
  library(SummarizedExperiment)
  library(Matrix)
  library(anndata)
  library(jsonlite)
})

# ==================== Parse command line arguments ====================
parse_args <- function() {
  args <- commandArgs(trailingOnly = TRUE)

  # Default values
  params <- list(
    output_dir = NULL,
    n_cells = 5000,
    n_genes = 2000,
    n_batches = 2,
    n_celltypes = 3,
    conditions = c("control", "treated"),
    design_type = "balanced",
    batch_strength = "medium",
    bio_strength = "strong",
    de_fraction = 0.2,
    seed = 42
  )

  i <- 1
  while (i <= length(args)) {
    arg <- args[i]
    if (arg == "--output_dir") {
      params$output_dir <- args[i + 1]
      i <- i + 2
    } else if (arg == "--n_cells") {
      params$n_cells <- as.integer(args[i + 1])
      i <- i + 2
    } else if (arg == "--n_genes") {
      params$n_genes <- as.integer(args[i + 1])
      i <- i + 2
    } else if (arg == "--n_batches") {
      params$n_batches <- as.integer(args[i + 1])
      i <- i + 2
    } else if (arg == "--n_celltypes") {
      params$n_celltypes <- as.integer(args[i + 1])
      i <- i + 2
    } else if (arg == "--conditions") {
      params$conditions <- strsplit(args[i + 1], ",")[[1]]
      i <- i + 2
    } else if (arg == "--design_type") {
      params$design_type <- args[i + 1]
      i <- i + 2
    } else if (arg == "--batch_strength") {
      params$batch_strength <- args[i + 1]
      i <- i + 2
    } else if (arg == "--bio_strength") {
      params$bio_strength <- args[i + 1]
      i <- i + 2
    } else if (arg == "--de_fraction") {
      params$de_fraction <- as.numeric(args[i + 1])
      i <- i + 2
    } else if (arg == "--seed") {
      params$seed <- as.integer(args[i + 1])
      i <- i + 2
    } else {
      i <- i + 1
    }
  }

  if (is.null(params$output_dir)) {
    stop("--output_dir is required")
  }

  return(params)
}

# ==================== Main generation function ====================
generate_simulation_data <- function(params) {
  set.seed(params$seed)

  cat("\n========================================\n")
  cat("scDistill Simulation Data Generation\n")
  cat("========================================\n\n")

  cat(sprintf("Parameters:\n"))
  cat(sprintf("  Cells: %d, Genes: %d, Batches: %d, Cell types: %d\n",
              params$n_cells, params$n_genes, params$n_batches, params$n_celltypes))
  cat(sprintf("  Conditions: %s\n", paste(params$conditions, collapse = ", ")))
  cat(sprintf("  Design: %s\n", params$design_type))
  cat(sprintf("  Batch strength: %s, Bio strength: %s\n",
              params$batch_strength, params$bio_strength))
  cat(sprintf("  DE fraction: %.1f%%\n", params$de_fraction * 100))
  cat(sprintf("  Output: %s\n\n", params$output_dir))

  # ==================== Step 1: Create reference data ====================
  cat("[Step 1] Creating reference data...\n")

  n_ref_cells <- min(2000, params$n_cells)
  cell_type_names <- paste0("Type", LETTERS[1:params$n_celltypes])
  ref_celltypes <- rep(cell_type_names, length.out = n_ref_cells)

  # Generate reference counts with cell type effects
  ref_counts <- matrix(0, nrow = params$n_genes, ncol = n_ref_cells)
  for (i in 1:n_ref_cells) {
    ct_idx <- which(cell_type_names == ref_celltypes[i])
    # Different gamma parameters for each cell type
    shape <- 1.5 + (ct_idx - 1) * 0.5
    rate <- 0.3 + (ct_idx - 1) * 0.1
    lambda <- rgamma(params$n_genes, shape = shape, rate = rate)
    ref_counts[, i] <- rnbinom(params$n_genes, mu = lambda * 100, size = 10)
  }

  ref_sce <- SingleCellExperiment(
    assays = list(counts = ref_counts),
    colData = data.frame(
      celltype = ref_celltypes,
      row.names = paste0("Cell_", 1:n_ref_cells)
    ),
    rowData = data.frame(
      gene = paste0("Gene_", 1:params$n_genes),
      row.names = paste0("Gene_", 1:params$n_genes)
    )
  )

  cat(sprintf("  Reference: %d cells, %d genes, %d cell types\n",
              ncol(ref_sce), nrow(ref_sce), params$n_celltypes))

  # ==================== Step 2: Fit scDesign3 model ====================
  cat("\n[Step 2] Fitting scDesign3 model...\n")

  model_fit <- tryCatch({
    scdesign3(
      sce = ref_sce,
      assay_use = "counts",
      celltype = "celltype",
      pseudotime = NULL,
      spatial = NULL,
      other_covariates = NULL,
      mu_formula = "celltype",
      sigma_formula = "1",
      corr_formula = "1",
      family_use = "nb",
      n_cores = 4,
      copula = "gaussian",
      DT = TRUE,
      pseudo_obs = FALSE,
      return_model = TRUE,
      nonzerovar = FALSE
    )
  }, error = function(e) {
    cat(sprintf("  Error fitting scDesign3: %s\n", e$message))
    NULL
  })

  if (is.null(model_fit)) {
    stop("scDesign3 fitting failed")
  }

  cat("  Model fitted successfully\n")

  # ==================== Step 3: Design covariate structure ====================
  cat("\n[Step 3] Designing covariate structure...\n")

  n_cells <- params$n_cells
  n_batches <- params$n_batches

  # Initialize covariate data frame
  new_covariates <- data.frame(
    celltype = sample(cell_type_names, n_cells, replace = TRUE),
    condition = NA_character_
  )

  # Balanced batch sizes
  cells_per_batch <- n_cells %/% n_batches
  remainder <- n_cells %% n_batches
  batch_sizes <- rep(cells_per_batch, n_batches)
  if (remainder > 0) {
    batch_sizes[1:remainder] <- batch_sizes[1:remainder] + 1
  }
  new_covariates$batch <- rep(1:n_batches, times = batch_sizes)

  # Assign conditions based on design type
  conditions <- params$conditions

  if (params$design_type == "balanced") {
    # Balanced: equal representation in each batch
    for (b in 1:n_batches) {
      batch_idx <- which(new_covariates$batch == b)
      new_covariates$condition[batch_idx] <- rep(conditions, length.out = length(batch_idx))
    }
  } else if (params$design_type == "weakly_confounded") {
    # Partial correlation: 70/30 split
    condition_ratios <- seq(0.7, 0.3, length.out = n_batches)
    for (b in 1:n_batches) {
      batch_idx <- which(new_covariates$batch == b)
      n_batch <- length(batch_idx)
      n_first <- round(n_batch * condition_ratios[b])
      new_covariates$condition[batch_idx] <- c(
        rep(conditions[1], n_first),
        rep(conditions[2], n_batch - n_first)
      )
    }
  } else if (params$design_type == "strongly_confounded") {
    # Strong correlation: 90/10 split
    condition_ratios <- seq(0.9, 0.1, length.out = n_batches)
    for (b in 1:n_batches) {
      batch_idx <- which(new_covariates$batch == b)
      n_batch <- length(batch_idx)
      n_first <- round(n_batch * condition_ratios[b])
      new_covariates$condition[batch_idx] <- c(
        rep(conditions[1], n_first),
        rep(conditions[2], n_batch - n_first)
      )
    }
  }

  new_covariates$batch <- factor(new_covariates$batch)

  cat(sprintf("  Batches: %s\n", paste(table(new_covariates$batch), collapse = ", ")))
  cat(sprintf("  Conditions: %s\n", paste(names(table(new_covariates$condition)),
                                          table(new_covariates$condition), sep = "=", collapse = ", ")))

  # ==================== Step 4: Generate synthetic counts ====================
  cat("\n[Step 4] Generating synthetic counts...\n")

  # Sample from fitted model
  new_counts <- model_fit$new_count[, sample(1:ncol(model_fit$new_count),
                                              n_cells, replace = TRUE)]

  # ==================== Step 4a: Inject BIOLOGICAL effects FIRST ====================
  cat("  Injecting biological effects...\n")

  bio_effect_multiplier <- switch(
    params$bio_strength,
    "weak" = 0.2,
    "medium" = 0.5,
    "strong" = 1.0,
    0.5
  )

  # Select DE genes
  n_de_genes <- round(nrow(new_counts) * params$de_fraction)
  de_genes <- sample(1:nrow(new_counts), n_de_genes)

  # Generate DE factors
  de_factors_applied <- rep(1, nrow(new_counts))
  de_factors_applied[de_genes] <- exp(rnorm(n_de_genes, mean = bio_effect_multiplier, sd = 0.3))

  # Apply condition effects (first condition is baseline)
  for (cond in conditions[-1]) {
    cond_idx <- which(new_covariates$condition == cond)
    de_factors <- rep(1, nrow(new_counts))
    de_factors[de_genes] <- de_factors_applied[de_genes]
    new_counts[, cond_idx] <- sweep(new_counts[, cond_idx], 1, de_factors, "*")
  }

  cat(sprintf("    DE genes: %d (%.1f%%)\n", n_de_genes, 100 * params$de_fraction))
  cat(sprintf("    Mean log2 FC: %.2f\n", mean(log2(de_factors_applied[de_genes]))))

  # Inject cell type-specific effects
  cat("  Injecting cell type effects...\n")

  n_genes_total <- nrow(new_counts)
  n_celltype_genes <- round(n_genes_total * 0.3)
  celltype_effect_strength <- 0.8

  celltype_genes <- list()
  for (ct in cell_type_names) {
    celltype_genes[[ct]] <- sample(1:n_genes_total, n_celltype_genes)
    ct_idx <- which(new_covariates$celltype == ct)

    celltype_factors <- rep(1, n_genes_total)
    celltype_factors[celltype_genes[[ct]]] <- exp(rnorm(n_celltype_genes,
                                                         mean = celltype_effect_strength, sd = 0.2))
    new_counts[, ct_idx] <- sweep(new_counts[, ct_idx], 1, celltype_factors, "*")
  }

  # Round to integers
  new_counts <- round(new_counts)
  new_counts[new_counts < 0] <- 0

  cat(sprintf("    Cell type markers: %d genes per type\n", n_celltype_genes))

  # ==================== Step 4b: Save counts_no_batch (ground truth) ====================
  cat("\n[Step 4b] Saving counts_no_batch (ground truth)...\n")

  # IMPORTANT: Save AFTER biological effects, BEFORE batch effects
  counts_no_batch <- new_counts

  cat("  Saved counts_no_batch as ground truth\n")

  # ==================== Step 4c: Inject batch effects ====================
  cat("\n[Step 4c] Injecting batch effects...\n")

  batch_effect_multiplier <- switch(
    params$batch_strength,
    "weak" = 0.1,
    "medium" = 0.3,
    "strong" = 0.5,
    0.3
  )

  # Generate and apply batch-specific factors
  batch_factors_list <- list()
  for (b in 1:n_batches) {
    batch_factors_list[[b]] <- exp(rnorm(nrow(new_counts), mean = 0, sd = batch_effect_multiplier))
    batch_idx <- which(as.numeric(new_covariates$batch) == b)
    new_counts[, batch_idx] <- sweep(new_counts[, batch_idx], 1, batch_factors_list[[b]], "*")
  }

  # Round again
  new_counts <- round(new_counts)
  new_counts[new_counts < 0] <- 0

  cat(sprintf("  Batch effect strength: %s (sd=%.2f)\n",
              params$batch_strength, batch_effect_multiplier))
  cat(sprintf("  Mean absolute log2 batch factor: %.2f\n",
              mean(abs(log2(batch_factors_list[[1]])))))

  # ==================== Step 5: Create AnnData and save ====================
  cat("\n[Step 5] Creating AnnData and saving...\n")

  # Create output directory
  dir.create(params$output_dir, showWarnings = FALSE, recursive = TRUE)

  # Gene metadata
  gene_metadata <- data.frame(
    gene_name = paste0("Gene_", 1:nrow(new_counts)),
    is_de_gene = 1:nrow(new_counts) %in% de_genes,
    de_log2fc = ifelse(1:nrow(new_counts) %in% de_genes,
                       log2(de_factors_applied), 0),
    row.names = paste0("Gene_", 1:nrow(new_counts))
  )

  # Add cell type marker indicators
  for (ct in cell_type_names) {
    col_name <- paste0("is_", ct, "_marker")
    gene_metadata[[col_name]] <- 1:nrow(new_counts) %in% celltype_genes[[ct]]
  }

  # Create AnnData
  adata <- AnnData(
    X = t(new_counts),  # cells x genes (with batch effects)
    obs = new_covariates,
    var = gene_metadata
  )

  # Add layers
  adata$layers[["counts"]] <- t(new_counts)
  adata$layers[["counts_no_batch"]] <- t(counts_no_batch)

  cat("  Layers: counts, counts_no_batch\n")

  # Save
  output_file <- file.path(params$output_dir, "data.h5ad")
  write_h5ad(adata, output_file)

  cat(sprintf("  Saved: %s\n", output_file))

  # Save scenario info
  scenario_info <- list(
    n_cells = n_cells,
    n_genes = nrow(new_counts),
    n_batches = n_batches,
    n_celltypes = params$n_celltypes,
    conditions = params$conditions,
    design_type = params$design_type,
    batch_effect_strength = params$batch_strength,
    batch_effect_multiplier = batch_effect_multiplier,
    biological_effect_strength = params$bio_strength,
    n_de_genes = n_de_genes,
    de_fraction = params$de_fraction,
    random_seed = params$seed,
    has_counts_no_batch = TRUE
  )

  write_json(
    scenario_info,
    file.path(params$output_dir, "scenario_info.json"),
    auto_unbox = TRUE,
    pretty = TRUE
  )

  cat("\n========================================\n")
  cat("Data generation complete!\n")
  cat("========================================\n\n")
}

# ==================== Run ====================
params <- parse_args()
generate_simulation_data(params)
