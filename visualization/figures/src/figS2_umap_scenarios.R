#!/usr/bin/env Rscript
# ==============================================================================
# Figure S2: UMAP per simulation scenario (scenarios 1-6)
# Copy existing supplementary UMAPs into combined panel
# ==============================================================================

library(tidyverse)
library(patchwork)

OUTPUT_DIR <- here::here("visualization/figures/supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

SUPP_DIR <- here::here("benchmarks/1_Method_Comparison/figures/supplementary")

# Check which scenario PNGs exist
existing <- list()
for (s in 1:6) {
  f <- file.path(SUPP_DIR, sprintf("fig04_umap_scenario%d.png", s))
  if (file.exists(f)) existing[[as.character(s)]] <- f
}

if (length(existing) == 0) {
  message("No UMAP scenario PNGs found, skipping figS2")
  quit(save = "no")
}

# Simply copy individual files
for (s in names(existing)) {
  src <- existing[[s]]
  dst_png <- file.path(OUTPUT_DIR, sprintf("figS2_umap_scenario%s.png", s))
  dst_pdf <- sub("\\.png$", ".pdf", src)
  dst_pdf_out <- file.path(OUTPUT_DIR, sprintf("figS2_umap_scenario%s.pdf", s))
  file.copy(src, dst_png, overwrite = TRUE)
  if (file.exists(dst_pdf)) file.copy(dst_pdf, dst_pdf_out, overwrite = TRUE)
  message(sprintf("Copied: figS2_umap_scenario%s", s))
}

message("Saved: figS2_umap_scenario*.png/pdf")
