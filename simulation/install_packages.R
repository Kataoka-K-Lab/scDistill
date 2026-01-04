#!/usr/bin/env Rscript
# Install required R packages using pak

cat("Installing R packages for scDesign3 simulation...\n")

# Install pak if not already installed
if (!requireNamespace("pak", quietly = TRUE)) {
  install.packages("pak", repos = "https://cloud.r-project.org/")
}

# Required packages
packages <- c(
  "SONGDONGYUAN1994/scDesign3",  # scDesign3 from GitHub
  "SingleCellExperiment",
  "SummarizedExperiment",
  "BiocGenerics",
  "anndata",  # For writing .h5ad files
  "yaml",
  "Matrix"
)

cat("Installing packages:\n")
cat(paste("  -", packages, collapse = "\n"), "\n\n")

# Install using pak
pak::pak(packages)

cat("\nVerifying installations...\n")

# Verify each package
success <- TRUE
for (pkg_spec in packages) {
  # Extract package name (handle GitHub repos)
  pkg_name <- if (grepl("/", pkg_spec)) {
    strsplit(pkg_spec, "/")[[1]][2]
  } else {
    pkg_spec
  }

  if (requireNamespace(pkg_name, quietly = TRUE)) {
    cat(sprintf("  ✓ %s installed\n", pkg_name))
  } else {
    cat(sprintf("  ✗ %s FAILED\n", pkg_name))
    success <- FALSE
  }
}

if (success) {
  cat("\n✓ All packages installed successfully!\n")
} else {
  cat("\n✗ Some packages failed to install.\n")
  quit(status = 1)
}
