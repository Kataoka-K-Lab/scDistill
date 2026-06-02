# ==============================================================================
# 00_setup.R - Common setup for aging atlas supplementary figures
#
# NOTE: This file is a TEMPLATE. It will not run until the raw aging atlas
# CSV outputs (see ../INSTRUCTIONS.md) are placed under data/aging/.
# Fill in the data-loading helpers when porting the analysis here.
# ==============================================================================

library(tidyverse)
library(patchwork)

BASE_DIR    <- here::here("benchmarks/4_Aging")
DATA_DIR    <- file.path(BASE_DIR, "data/aging")
RESULTS_DIR <- file.path(BASE_DIR, "results")
FIGURES_DIR <- file.path(BASE_DIR, "figures")
OUTPUT_DIR  <- file.path(FIGURES_DIR, "supplementary")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

BASE_SIZE <- 16

METHODS <- c("raw", "scdistill", "scvi", "scanvi", "scdisinfact")
METHOD_LABELS <- c(
  raw = "Raw", scdistill = "scDistill", scvi = "scVI",
  scanvi = "scANVI", scdisinfact = "scDisInFact"
)
METHOD_COLORS <- c(
  Raw         = "#808080",
  scDistill   = "#E64B35",
  scVI        = "#4DBBD5",
  scANVI      = "#00A087",
  scDisInFact = "#3C5488"
)

AGE_COLORS <- c(young = "#1F77B4", old = "#D62728")

theme_aging <- function(base_size = BASE_SIZE) {
  theme_bw(base_size = base_size) +
    theme(
      panel.grid.minor = element_blank(),
      strip.background = element_rect(fill = "grey92", color = NA),
      strip.text = element_text(face = "bold", size = base_size - 1),
      plot.title = element_text(face = "bold", size = base_size + 1, hjust = 0.5),
      plot.subtitle = element_text(size = base_size - 2, hjust = 0.5, color = "grey30"),
      legend.position = "bottom",
      legend.title = element_text(face = "bold", size = base_size - 1),
      legend.text = element_text(size = base_size - 2),
      axis.title = element_text(size = base_size - 1),
      axis.text = element_text(size = base_size - 2)
    )
}

save_panel <- function(p, stem, width, height) {
  ggsave(file.path(OUTPUT_DIR, paste0(stem, ".pdf")), p,
         width = width, height = height)
  ggsave(file.path(OUTPUT_DIR, paste0(stem, ".png")), p,
         width = width, height = height, dpi = 300)
  message("Saved: ", stem, ".pdf/png")
}

# ------------------------------------------------------------------------------
# Loaders - all stubbed. Implement when the data arrives.
# ------------------------------------------------------------------------------
load_meta_markers <- function() {
  stop("load_meta_markers(): not implemented. ",
       "Drop meta_aging_markers.csv into ", DATA_DIR, " and wire up.")
}

load_forest_extra <- function() {
  stop("load_forest_extra(): not implemented.")
}

load_umap_methods <- function() {
  stop("load_umap_methods(): not implemented.")
}

load_composition <- function() {
  stop("load_composition(): not implemented.")
}

load_pathway_counts <- function() {
  stop("load_pathway_counts(): not implemented.")
}

load_de_per_study <- function() {
  stop("load_de_per_study(): not implemented.")
}

message("[4_Aging] setup template loaded; data loaders are stubs.")
