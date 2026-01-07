#!/usr/bin/env Rscript
# Generate simulation data using scDesign3
# Usage: Rscript generate_data.R [scenario_name]
#   e.g., Rscript generate_data.R scenario1

# Configure reticulate to use the correct Python
library(reticulate)
# Try to use mise-managed Python first, then fall back to python3
python_candidates <- c(
  "/home/yuyasato/.local/share/mise/installs/python/3.13.2/bin/python",
  Sys.which("python3"),
  Sys.which("python")
)
for (py in python_candidates) {
  if (nzchar(py) && file.exists(py)) {
    use_python(py, required = TRUE)
    break
  }
}

suppressPackageStartupMessages({
  library(scDesign3)
  library(SingleCellExperiment)
  library(SummarizedExperiment)
  library(yaml)
  library(Matrix)
  library(anndata)
})

# Get script directory (where this script is located)
get_script_dir <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    # Running via Rscript
    script_path <- sub("^--file=", "", file_arg)
    return(normalizePath(dirname(script_path)))
  }
  # Fallback: current working directory
  return(getwd())
}

SCRIPT_DIR <- get_script_dir()

# Parse command line arguments
args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 0) {
  scenario_name <- "scenario1"
  cat("No scenario specified, using default: scenario1\n")
} else {
  scenario_name <- args[1]
}

cat(sprintf("\n========================================\n"))
cat(sprintf("Generating data for: %s\n", scenario_name))
cat(sprintf("Script directory: %s\n", SCRIPT_DIR))
cat(sprintf("========================================\n\n"))

# Load scenarios from script directory
scenarios <- yaml::read_yaml(file.path(SCRIPT_DIR, "scenarios.yaml"))
scenario <- scenarios[[scenario_name]]

if (is.null(scenario)) {
  stop(sprintf("Scenario '%s' not found in scenarios.yaml", scenario_name))
}

cat(sprintf("Scenario: %s\n", scenario$name))
cat(sprintf("Description: %s\n", scenario$description))
cat(sprintf("Cells: %d, Genes: %d, Batches: %d\n\n",
            scenario$n_cells, scenario$n_genes, scenario$n_batches))

# ==================== Step 1: Load reference data ====================
cat("[Step 1] Loading reference data...\n")

ref_config <- scenarios$reference_data
scdesign3_config <- scenarios$scdesign3

# For this implementation, we'll use a simulated reference
# In production, you would load real PBMC data from Scanpy
set.seed(scdesign3_config$random_seed)

# Create synthetic reference data with cell types
n_ref_cells <- ref_config$n_cells_subsample
n_ref_genes <- scenario$n_genes

# Simulate 3 cell types with different expression patterns
cell_types <- rep(c("TypeA", "TypeB", "TypeC"),
                  length.out = n_ref_cells)

# Determine distribution family (scenario-specific or default)
family_use <- if (!is.null(scenario$family)) scenario$family else scdesign3_config$family
zero_inflation_prob <- if (!is.null(scenario$zero_inflation_prob)) scenario$zero_inflation_prob else 0.0

cat(sprintf("  Distribution family: %s\n", family_use))
if (family_use == "zinb") {
  cat(sprintf("  Zero-inflation probability: %.2f\n", zero_inflation_prob))
}

# Generate synthetic counts with cell type effects
# Supports both NB and ZINB distributions
ref_counts <- matrix(0, nrow = n_ref_genes, ncol = n_ref_cells)
for (i in 1:n_ref_cells) {
  cell_type <- cell_types[i]

  # Cell type-specific mean expression with CLEAR separation
  # TypeA: Low expression (~5.0x multiplier)
  # TypeB: High expression (~8.0x multiplier, 1.6x vs TypeA, 2.5x vs TypeC)
  # TypeC: Medium-low expression (~3.1x multiplier)
  if (cell_type == "TypeA") {
    lambda <- rgamma(n_ref_genes, shape = 1.5, rate = 0.3)
  } else if (cell_type == "TypeB") {
    lambda <- rgamma(n_ref_genes, shape = 4, rate = 0.5)
  } else {  # TypeC
    lambda <- rgamma(n_ref_genes, shape = 2.5, rate = 0.8)
  }

  # Generate counts from NB distribution
  counts <- rnbinom(n_ref_genes, mu = lambda * 100, size = 10)

  # NOTE: For ZINB, we do NOT apply zero-inflation to reference data here.
  # scDesign3 will learn the zero-inflation parameter (pi) from the data.
  # We only apply zero-inflation to the FINAL generated counts after scDesign3.

  ref_counts[, i] <- counts
}

# Create reference SCE
ref_sce <- SingleCellExperiment(
  assays = list(counts = ref_counts),
  colData = data.frame(
    celltype = cell_types,
    row.names = paste0("Cell_", 1:n_ref_cells)
  ),
  rowData = data.frame(
    gene = paste0("Gene_", 1:n_ref_genes),
    row.names = paste0("Gene_", 1:n_ref_genes)
  )
)

cat(sprintf("  Reference data: %d cells, %d genes, %d cell types\n",
            ncol(ref_sce), nrow(ref_sce), length(unique(cell_types))))

# ==================== Step 2: Fit scDesign3 model ====================
cat("\n[Step 2] Fitting scDesign3 model...\n")

# Fit scDesign3 model on reference data
# Note: We're fitting on cell type only, will add batch/condition effects later
# For ZINB, use fewer cores to avoid parallel processing issues
n_cores_use <- if (family_use == "zinb") 1 else scdesign3_config$n_cores
cat(sprintf("  Fitting marginal distributions and copula (family=%s, n_cores=%d)...\n",
            family_use, n_cores_use))

model_fit <- tryCatch({
  scdesign3(
    sce = ref_sce,
    assay_use = "counts",
    celltype = "celltype",
    pseudotime = NULL,
    spatial = NULL,
    other_covariates = NULL,  # Will inject batch/condition in new data
    mu_formula = scdesign3_config$mu_formula_base,
    sigma_formula = scdesign3_config$sigma_formula,
    corr_formula = "1",  # No correlation with covariates
    family_use = family_use,  # Use scenario-specific or default family
    n_cores = n_cores_use,
    copula = scdesign3_config$copula,
    DT = TRUE,
    pseudo_obs = FALSE,
    return_model = TRUE,
    nonzerovar = FALSE,
    trace = TRUE  # Enable trace for debugging
  )
}, error = function(e) {
  cat(sprintf("  Error fitting scDesign3: %s\n", e$message))
  NULL
})

if (is.null(model_fit)) {
  stop("scDesign3 fitting failed")
}

cat("  ✓ Model fitted successfully\n")

# ==================== Step 3: Design covariate structure ====================
cat("\n[Step 3] Designing covariate structure...\n")

n_cells <- scenario$n_cells
n_batches <- scenario$n_batches
design_type <- scenario$design$type

# Initialize covariate data frame
new_covariates <- data.frame(
  celltype = sample(cell_types, n_cells, replace = TRUE),
  condition = NA_character_  # Pre-initialize condition column
)

# Pre-initialize age_group if present in covariates
if (length(scenario$covariates) >= 2 && scenario$covariates[[2]]$name == "age_group") {
  new_covariates$age_group <- NA_character_
}

# Add batch labels
if (design_type == "imbalanced_batches_balanced_within") {
  # Imbalanced batch sizes
  batch_sizes <- scenario$batch_sizes
  new_covariates$batch <- rep(1:n_batches, times = batch_sizes)
} else {
  # Balanced batch sizes (handle remainder cells)
  cells_per_batch <- n_cells %/% n_batches
  remainder <- n_cells %% n_batches
  batch_sizes <- rep(cells_per_batch, n_batches)
  if (remainder > 0) {
    batch_sizes[1:remainder] <- batch_sizes[1:remainder] + 1
  }
  new_covariates$batch <- rep(1:n_batches, times = batch_sizes)
}

# Add condition based on design type
if (design_type == "balanced") {
  # Balanced: equal representation in each batch
  # Create factorial design for multiple covariates
  for (b in 1:n_batches) {
    batch_idx <- which(new_covariates$batch == b)
    n_batch <- length(batch_idx)

    # Get covariates
    conditions <- if (length(scenario$covariates) >= 1) scenario$covariates[[1]]$levels else c("control")
    age_groups <- if (length(scenario$covariates) >= 2 && scenario$covariates[[2]]$name == "age_group") {
      scenario$covariates[[2]]$levels
    } else {
      NULL
    }

    if (!is.null(age_groups)) {
      # Factorial design: all combinations of condition × age_group
      n_cond <- length(conditions)
      n_age <- length(age_groups)
      n_groups <- n_cond * n_age

      # Create all combinations
      factorial_cond <- rep(conditions, each = n_age)
      factorial_age <- rep(age_groups, times = n_cond)

      # Repeat to fill batch
      new_covariates$condition[batch_idx] <- rep(factorial_cond, length.out = n_batch)
      new_covariates$age_group[batch_idx] <- rep(factorial_age, length.out = n_batch)
    } else {
      # Single covariate: just condition
      new_covariates$condition[batch_idx] <- rep(conditions, length.out = n_batch)
    }
  }

} else if (design_type == "imbalanced_batches_balanced_within") {
  # Within each batch, conditions are balanced (factorial design)
  for (b in 1:n_batches) {
    batch_idx <- which(new_covariates$batch == b)
    n_batch <- length(batch_idx)

    conditions <- scenario$covariates[[1]]$levels
    age_groups <- if (length(scenario$covariates) >= 2 && scenario$covariates[[2]]$name == "age_group") {
      scenario$covariates[[2]]$levels
    } else {
      NULL
    }

    if (!is.null(age_groups)) {
      # Factorial design
      factorial_cond <- rep(conditions, each = length(age_groups))
      factorial_age <- rep(age_groups, times = length(conditions))
      new_covariates$condition[batch_idx] <- rep(factorial_cond, length.out = n_batch)
      new_covariates$age_group[batch_idx] <- rep(factorial_age, length.out = n_batch)
    } else {
      new_covariates$condition[batch_idx] <- rep(conditions, length.out = n_batch)
    }
  }

} else if (design_type == "weakly_confounded") {
  # Partial correlation between batch and condition
  condition_ratios <- scenario$design$condition_ratios
  conditions <- scenario$covariates[[1]]$levels

  for (b in 1:n_batches) {
    batch_idx <- which(new_covariates$batch == b)
    n_batch <- length(batch_idx)

    # Assign control with specified ratio
    n_control <- round(n_batch * condition_ratios[b])
    new_covariates$condition[batch_idx] <- c(
      rep(conditions[1], n_control),
      rep(conditions[2], n_batch - n_control)
    )
  }

} else if (design_type == "strongly_confounded") {
  # Strong correlation between batch and condition
  condition_ratios <- scenario$design$condition_ratios
  conditions <- scenario$covariates[[1]]$levels

  for (b in 1:n_batches) {
    batch_idx <- which(new_covariates$batch == b)
    n_batch <- length(batch_idx)

    n_control <- round(n_batch * condition_ratios[b])
    new_covariates$condition[batch_idx] <- c(
      rep(conditions[1], n_control),
      rep(conditions[2], n_batch - n_control)
    )
  }
}

# Convert batch to factor
new_covariates$batch <- factor(new_covariates$batch)

cat(sprintf("  Covariate structure:\n"))
cat(sprintf("    Batches: %s\n", paste(table(new_covariates$batch), collapse = ", ")))
if ("condition" %in% colnames(new_covariates)) {
  cat(sprintf("    Conditions: %s\n", paste(names(table(new_covariates$condition)),
                                             table(new_covariates$condition), sep = "=", collapse = ", ")))
}

# ==================== Step 3a: Add sample column ====================
# Create sample IDs as batch_condition_replicate combinations
# Each batch x condition combination gets multiple samples (biological replicates)
cat("\n[Step 3a] Adding sample column for pseudobulk DE analysis...\n")

n_samples_per_batch_condition <- 3  # 3 biological replicates per group

new_covariates$sample <- NA_character_

for (b in levels(new_covariates$batch)) {
  batch_idx <- which(new_covariates$batch == b)

  for (cond in unique(new_covariates$condition[batch_idx])) {
    cond_idx <- batch_idx[new_covariates$condition[batch_idx] == cond]
    n_cells_cond <- length(cond_idx)

    if (n_cells_cond == 0) next

    # Distribute cells evenly across samples
    cells_per_sample <- ceiling(n_cells_cond / n_samples_per_batch_condition)

    for (s in 1:n_samples_per_batch_condition) {
      start_idx <- (s - 1) * cells_per_sample + 1
      end_idx <- min(s * cells_per_sample, n_cells_cond)

      if (start_idx <= n_cells_cond) {
        sample_cells <- cond_idx[start_idx:end_idx]
        sample_id <- sprintf("batch%s_%s_rep%d", b, cond, s)
        new_covariates$sample[sample_cells] <- sample_id
      }
    }
  }
}

cat(sprintf("  Samples: %d unique sample IDs\n", length(unique(new_covariates$sample))))
cat(sprintf("    Sample distribution: %s\n",
            paste(head(names(table(new_covariates$sample)), 6), collapse = ", ")))

# ==================== Step 4: Generate synthetic data ====================
cat("\n[Step 4] Generating synthetic counts...\n")

# Use scDesign3's simulate function to generate new data
# with the designed covariate structure

# Extract model components
marginal_list <- model_fit$marginal_list
corr_list <- model_fit$corr_list

# Generate new data with covariates
# This uses the fitted model but with new covariate assignments
cat("  Simulating counts from fitted model...\n")

# For simplicity, we resample from the fitted model
# In production, you would use scDesign3's internal simulation
new_counts <- model_fit$new_count[, sample(1:ncol(model_fit$new_count),
                                            n_cells, replace = TRUE)]

# Apply additional zero-inflation if specified (for ZINB scenarios)
if (zero_inflation_prob > 0) {
  cat(sprintf("  Applying zero-inflation (dropout rate=%.1f%%)...\n",
              zero_inflation_prob * 100))
  # Generate zero mask for each cell
  zero_mask <- matrix(rbinom(length(new_counts), 1, zero_inflation_prob),
                      nrow = nrow(new_counts), ncol = ncol(new_counts))
  new_counts[zero_mask == 1] <- 0

  actual_zero_rate <- sum(new_counts == 0) / length(new_counts)
  cat(sprintf("    Actual zero rate after dropout: %.1f%%\n", actual_zero_rate * 100))
}

# ==================== Step 4a: Inject BIOLOGICAL effects FIRST ====================
# IMPORTANT: Biological effects are applied BEFORE batch effects so we can
# save counts_no_batch (ground truth with biological signal, no batch effects)

# Inject biological effects (condition)
de_genes <- NULL  # Initialize
de_factors_applied <- NULL
low_baseline_de_genes <- NULL  # Track low-baseline DE genes separately

if ("condition" %in% colnames(new_covariates)) {
  cat("  Injecting condition effects...\n")

  bio_effect_strength <- switch(
    scenario$biological_effect_strength,
    "weak" = 0.2,
    "medium" = 0.5,
    "strong" = 1.0,
    0.5
  )

  conditions <- unique(new_covariates$condition)
  # Select 20% of genes as differentially expressed
  n_de_genes <- round(nrow(new_counts) * 0.2)
  de_genes <- sample(1:nrow(new_counts), n_de_genes)

  # Check for low-baseline DE pattern (Scenario 7)
  de_pattern <- if (!is.null(scenario$de_pattern)) scenario$de_pattern else "standard"

  if (de_pattern == "low_baseline") {
    # Scenario 7: Low-baseline DE genes
    # These genes have near-zero expression in control, high in treated
    # This tests the HVG/PCA limitation of scDistill
    cat("  Using LOW-BASELINE DE pattern (Scenario 7)...\n")

    low_baseline_fraction <- if (!is.null(scenario$low_baseline_de_fraction)) {
      scenario$low_baseline_de_fraction
    } else {
      0.5  # Default: 50% of DE genes are low-baseline
    }
    low_baseline_expr <- if (!is.null(scenario$low_baseline_expression)) {
      scenario$low_baseline_expression
    } else {
      0.5  # Very low mean count in control
    }
    high_fold <- if (!is.null(scenario$high_expression_fold)) {
      scenario$high_expression_fold
    } else {
      100  # 100x fold change
    }

    n_low_baseline <- round(n_de_genes * low_baseline_fraction)
    n_standard <- n_de_genes - n_low_baseline

    # Split DE genes into low-baseline and standard
    low_baseline_de_genes <- de_genes[1:n_low_baseline]
    standard_de_genes <- de_genes[(n_low_baseline + 1):n_de_genes]

    cat(sprintf("    Low-baseline DE genes: %d (%.1f%%)\n",
                n_low_baseline, 100 * low_baseline_fraction))
    cat(sprintf("    Standard DE genes: %d\n", n_standard))
    cat(sprintf("    Low-baseline expression: %.2f counts\n", low_baseline_expr))
    cat(sprintf("    High-expression fold: %.0fx\n", high_fold))

    # Get condition indices
    control_idx <- which(new_covariates$condition == conditions[1])
    treated_idx <- which(new_covariates$condition == conditions[2])

    # === LOW-BASELINE DE GENES ===
    # Step 1: Set near-zero expression in control condition
    for (g in low_baseline_de_genes) {
      # Replace counts with near-zero Poisson
      new_counts[g, control_idx] <- rpois(length(control_idx), lambda = low_baseline_expr)
    }

    # Step 2: Set high expression in treated condition
    # Use the current expression level * fold change
    for (g in low_baseline_de_genes) {
      current_mean <- mean(new_counts[g, treated_idx])
      target_mean <- max(low_baseline_expr * high_fold, current_mean)
      scale_factor <- target_mean / (mean(new_counts[g, treated_idx]) + 1)
      new_counts[g, treated_idx] <- round(new_counts[g, treated_idx] * scale_factor)
    }

    # === STANDARD DE GENES ===
    # Apply standard fold-change approach
    de_factors_applied <- rep(1, nrow(new_counts))

    # Standard DE genes: balanced up/down
    if (n_standard > 0) {
      n_up <- n_standard %/% 2
      n_down <- n_standard - n_up
      de_signs <- sample(c(rep(1, n_up), rep(-1, n_down)))
      de_factors_applied[standard_de_genes] <- exp(de_signs * abs(rnorm(n_standard, mean = bio_effect_strength, sd = 0.3)))

      # Apply to treated condition
      for (i in seq_along(standard_de_genes)) {
        g <- standard_de_genes[i]
        new_counts[g, treated_idx] <- round(new_counts[g, treated_idx] * de_factors_applied[g])
      }
    }

    # For low-baseline genes, compute actual fold change for metadata
    de_factors_applied[low_baseline_de_genes] <- high_fold

    cat(sprintf("    Actual log2 FC for low-baseline genes: %.2f\n", log2(high_fold)))

  } else {
    # Standard DE pattern (all other scenarios)
    # Save DE gene information for evaluation
    # Exactly half of DE genes are up-regulated, half are down-regulated
    # This creates a balanced design that avoids composition bias
    de_factors_applied <- rep(1, nrow(new_counts))
    n_up <- n_de_genes %/% 2
    n_down <- n_de_genes - n_up
    de_signs <- sample(c(rep(1, n_up), rep(-1, n_down)))  # Shuffle to randomize positions
    de_factors_applied[de_genes] <- exp(de_signs * abs(rnorm(n_de_genes, mean = bio_effect_strength, sd = 0.3)))

    for (cond in conditions) {
      if (cond != conditions[1]) {  # First condition is baseline
        cond_idx <- which(new_covariates$condition == cond)

        # Add DE for selected genes
        de_factors <- rep(1, nrow(new_counts))
        de_factors[de_genes] <- de_factors_applied[de_genes]

        new_counts[, cond_idx] <- sweep(new_counts[, cond_idx], 1, de_factors, "*")
      }
    }
  }

  cat(sprintf("    Injected DE to %d genes (%.1f%% of total)\n",
              n_de_genes, 100 * n_de_genes / nrow(new_counts)))
  cat(sprintf("    Mean log2 fold change: %.2f\n",
              mean(log2(de_factors_applied[de_genes]))))
}

# Inject age_group effects (if present)
if ("age_group" %in% colnames(new_covariates)) {
  cat("  Injecting age_group effects...\n")

  # Use medium effect strength for age
  age_effect_strength <- 0.5

  age_groups <- unique(new_covariates$age_group)
  # Select 15% of genes as age-associated (different from condition DE genes)
  n_age_genes <- round(nrow(new_counts) * 0.15)

  # Select genes that are NOT already condition DE genes
  available_genes <- setdiff(1:nrow(new_counts), de_genes)
  age_genes <- sample(available_genes, min(n_age_genes, length(available_genes)))

  age_factors_applied <- rep(1, nrow(new_counts))
  age_factors_applied[age_genes] <- exp(rnorm(length(age_genes), mean = age_effect_strength, sd = 0.2))

  for (ag in age_groups) {
    if (ag != age_groups[1]) {  # First age group is baseline
      age_idx <- which(new_covariates$age_group == ag)

      age_factors <- rep(1, nrow(new_counts))
      age_factors[age_genes] <- age_factors_applied[age_genes]

      new_counts[, age_idx] <- sweep(new_counts[, age_idx], 1, age_factors, "*")
    }
  }

  cat(sprintf("    Injected age-associated genes: %d (%.1f%% of total)\n",
              length(age_genes), 100 * length(age_genes) / nrow(new_counts)))
  cat(sprintf("    Mean log2 fold change: %.2f\n",
              mean(log2(age_factors_applied[age_genes]))))
}

# Inject cell type-specific effects
cat("  Injecting cell type-specific effects...\n")

# Divide genes into 3 groups (one per cell type)
n_genes_total <- nrow(new_counts)
n_celltype_genes <- round(n_genes_total * 0.3)  # 30% of genes are cell type markers

celltype_genes <- list(
  TypeA = sample(1:n_genes_total, n_celltype_genes),
  TypeB = sample(1:n_genes_total, n_celltype_genes),
  TypeC = sample(1:n_genes_total, n_celltype_genes)
)

# Cell type effect strength: 2-3x fold change
celltype_effect_strength <- 0.8  # log-scale, exp(0.8) ≈ 2.2x

for (ct in c("TypeA", "TypeB", "TypeC")) {
  ct_idx <- which(new_covariates$celltype == ct)
  ct_genes <- celltype_genes[[ct]]

  # Create fold-change factors for this cell type's marker genes
  celltype_factors <- rep(1, n_genes_total)
  celltype_factors[ct_genes] <- exp(rnorm(n_celltype_genes, mean = celltype_effect_strength, sd = 0.2))

  # Apply to this cell type's cells
  new_counts[, ct_idx] <- sweep(new_counts[, ct_idx], 1, celltype_factors, "*")
}

cat(sprintf("    Injected cell type markers: %d genes per type (%.1f%% of total)\n",
            n_celltype_genes, 100 * n_celltype_genes / n_genes_total))
cat(sprintf("    Mean log2 fold change: %.2f\n", celltype_effect_strength / log(2)))

# Round to integer counts
new_counts <- round(new_counts)
new_counts[new_counts < 0] <- 0

cat(sprintf("  Generated counts with biological effects: %d genes × %d cells\n",
            nrow(new_counts), ncol(new_counts)))

# ==================== Step 4b: Save counts_no_batch (ground truth) ====================
cat("\n[Step 4b] Saving counts_no_batch (before batch effects)...\n")

# IMPORTANT: Save counts AFTER biological effects, BEFORE batch effects
# This is the ground truth expression that batch correction should recover
counts_no_batch <- new_counts

cat("  ✓ Saved counts_no_batch as ground truth\n")

# ==================== Step 4c: Inject batch effects ====================
cat("\n[Step 4c] Injecting batch effects...\n")

batch_effect_multiplier <- switch(
  scenario$batch_effect_strength,
  "weak" = 0.1,
  "medium" = 0.3,
  "strong" = 0.5,
  0.3
)

# Generate batch-specific factors for each gene
batch_factors_list <- list()
for (b in 1:n_batches) {
  # Each batch gets its own multiplicative factors (log-normal distributed)
  batch_factors_list[[b]] <- exp(rnorm(nrow(new_counts), mean = 0, sd = batch_effect_multiplier))
}

# Apply batch effects
for (b in 1:n_batches) {
  batch_idx <- which(as.numeric(new_covariates$batch) == b)
  batch_factors <- batch_factors_list[[b]]

  new_counts[, batch_idx] <- sweep(new_counts[, batch_idx], 1, batch_factors, "*")
}

# Round again after batch effects
new_counts <- round(new_counts)
new_counts[new_counts < 0] <- 0

cat(sprintf("  Batch effect strength: %s (sd=%.2f)\n",
            scenario$batch_effect_strength, batch_effect_multiplier))
cat(sprintf("  Mean absolute log2 batch factor: %.2f\n",
            mean(abs(log2(batch_factors_list[[1]])))))

# ==================== Step 5: Create AnnData and save ====================
cat("\n[Step 5] Creating AnnData and saving...\n")

# Create output directory (in script directory)
output_dir <- file.path(SCRIPT_DIR, "results", scenario_name)
dir.create(output_dir, showWarnings = FALSE, recursive = TRUE)

# Prepare gene metadata with DE information
gene_metadata <- data.frame(
  gene_name = paste0("Gene_", 1:nrow(new_counts)),
  row.names = paste0("Gene_", 1:nrow(new_counts))
)

# Add DE gene indicator
if (!is.null(de_genes)) {
  gene_metadata$is_de_gene <- FALSE
  gene_metadata$is_de_gene[de_genes] <- TRUE
  gene_metadata$de_log2fc <- 0
  gene_metadata$de_log2fc[de_genes] <- log2(de_factors_applied[de_genes])

  # Add low-baseline DE gene indicator (for Scenario 7)
  gene_metadata$is_low_baseline_de <- FALSE
  if (!is.null(low_baseline_de_genes)) {
    gene_metadata$is_low_baseline_de[low_baseline_de_genes] <- TRUE
    cat(sprintf("  Marked %d genes as low-baseline DE\n", length(low_baseline_de_genes)))
  }
} else {
  gene_metadata$is_de_gene <- FALSE
  gene_metadata$de_log2fc <- 0
  gene_metadata$is_low_baseline_de <- FALSE
}

# Add cell type marker indicators
gene_metadata$is_typeA_marker <- FALSE
gene_metadata$is_typeB_marker <- FALSE
gene_metadata$is_typeC_marker <- FALSE

gene_metadata$is_typeA_marker[celltype_genes$TypeA] <- TRUE
gene_metadata$is_typeB_marker[celltype_genes$TypeB] <- TRUE
gene_metadata$is_typeC_marker[celltype_genes$TypeC] <- TRUE

# Create AnnData object
adata <- AnnData(
  X = t(new_counts),  # AnnData expects cells × genes (with batch effects)
  obs = new_covariates,
  var = gene_metadata
)

# Add counts_no_batch layer (ground truth without batch effects)
adata$layers[["counts"]] <- t(new_counts)  # Counts with batch effects
adata$layers[["counts_no_batch"]] <- t(counts_no_batch)  # Ground truth

cat(sprintf("  Layers added: counts, counts_no_batch\n"))

# Save as .h5ad
output_file <- file.path(output_dir, "data.h5ad")
write_h5ad(adata, output_file)

cat(sprintf("  ✓ Saved to: %s\n", output_file))

# Save scenario info as JSON for Python
de_pattern <- if (!is.null(scenario$de_pattern)) scenario$de_pattern else "standard"
scenario_info <- list(
  name = scenario$name,
  description = scenario$description,
  n_cells = n_cells,
  n_genes = nrow(new_counts),
  n_batches = n_batches,
  design_type = design_type,
  batch_effect_strength = scenario$batch_effect_strength,
  batch_effect_multiplier = batch_effect_multiplier,  # Actual sd used
  biological_effect_strength = scenario$biological_effect_strength,
  n_de_genes = if (!is.null(de_genes)) length(de_genes) else 0,
  de_gene_fraction = if (!is.null(de_genes)) length(de_genes) / nrow(new_counts) else 0,
  has_counts_no_batch = TRUE,  # Ground truth layer available
  family = family_use,  # Distribution family (nb or zinb)
  zero_inflation_prob = zero_inflation_prob,  # Zero-inflation probability (0 for NB)
  de_pattern = de_pattern,  # "standard" or "low_baseline"
  n_low_baseline_de_genes = if (!is.null(low_baseline_de_genes)) length(low_baseline_de_genes) else 0
)

jsonlite::write_json(
  scenario_info,
  file.path(output_dir, "scenario_info.json"),
  auto_unbox = TRUE,
  pretty = TRUE
)

cat("\n========================================\n")
cat(sprintf("✓ Data generation complete for %s\n", scenario_name))
cat("========================================\n\n")
