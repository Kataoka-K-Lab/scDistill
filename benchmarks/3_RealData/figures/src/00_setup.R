# ==============================================================================
# 00_setup.R - Common setup for COVID Real Data benchmark figures
# ==============================================================================

library(tidyverse)
library(gt)
library(patchwork)
source(here::here("benchmarks/figure_config.R"))

# ------------------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------------------
BASE_DIR <- here::here("benchmarks/3_RealData")
RESULTS_DIR <- file.path(BASE_DIR, "results/covid")
FIGURES_DIR <- file.path(BASE_DIR, "figures")
GSEA_DIR <- file.path(RESULTS_DIR, "gsea_results")

dir.create(FIGURES_DIR, showWarnings = FALSE, recursive = TRUE)

# ------------------------------------------------------------------------------
# Method definitions
# ------------------------------------------------------------------------------
METHODS <- c("raw", "scdistill_pearson", "scvi", "scanvi", "scdisinfact", "scgen")

METHOD_LABELS <- c(
  "raw" = "Raw",
  "scdistill_pearson" = "scDistill",
  "scvi" = "scVI",
  "scanvi" = "scANVI",
  "scdisinfact" = "scDisInFact",
  "scgen" = "scGen"
)

METHOD_COLORS <- c(
  "Raw" = "#808080",
  "scDistill" = "#E64B35",
  "scVI" = "#4DBBD5",
  "scANVI" = "#00A087",
  "scDisInFact" = "#8491B4",
  "scGen" = "#7E6148"
)

# Cell types
CELLTYPES <- c("Monocyte", "CD8_T", "CD4_T", "B", "NK")

CELLTYPE_LABELS <- c(
  "Monocyte" = "Monocyte",
  "CD8_T" = "CD8+ T",
  "CD4_T" = "CD4+ T",
  "B" = "B cell",
  "NK" = "NK cell"
)

# ------------------------------------------------------------------------------
# COVID gene definitions
# ------------------------------------------------------------------------------
COVID_GENES_ISG <- c(
  "IFI27", "IFI44L", "IFI44", "IFIT1", "IFIT2", "IFIT3",
  "ISG15", "ISG20", "MX1", "MX2", "OAS1", "OAS2", "OAS3",
  "RSAD2", "SIGLEC1", "EPSTI1", "LY6E", "USP18"
)

COVID_GENES_INFLAMMATORY <- c("S100A8", "S100A9", "S100A12")

COVID_GENES_CYTOKINE <- c("IL1B", "CXCL10", "CCL2", "CCL7")

COVID_GENES_MONOCYTE <- c("CD14", "FCGR1A", "FCGR1B")

ALL_COVID_GENES <- c(COVID_GENES_ISG, COVID_GENES_INFLAMMATORY,
                     COVID_GENES_CYTOKINE, COVID_GENES_MONOCYTE)

# ------------------------------------------------------------------------------
# Data loading functions
# ------------------------------------------------------------------------------
load_de_results <- function(method, celltype) {
  de_path <- file.path(RESULTS_DIR, method, "de_per_celltype",
                       paste0("de_", celltype, ".csv"))

  if (!file.exists(de_path)) return(NULL)

  df <- read_csv(de_path, show_col_types = FALSE)

  # Standardize LFC column
  if ("lfc_mean" %in% names(df) && !"lfc" %in% names(df)) {
    df <- df %>% rename(lfc = lfc_mean)
  }

  # Derive FDR for methods that don't have it natively
  if (method %in% c("scvi", "scanvi")) {
    if ("proba_not_de" %in% names(df) && !"fdr" %in% names(df)) {
      df <- df %>% mutate(fdr = proba_not_de)
    } else if ("proba_de" %in% names(df) && !"fdr" %in% names(df)) {
      df <- df %>% mutate(fdr = 1 - proba_de)
    }
  } else if (method == "scdisinfact") {
    if ("gene_score" %in% names(df) && !"fdr" %in% names(df)) {
      df <- df %>% mutate(fdr = 1 / (gene_score + 1))
    }
  }

  if (method == "raw") {
    df <- df %>%
      mutate(
        is_de = !is.na(fdr) & fdr < 0.05 & abs(lfc) >= 0.2,
        direction = case_when(
          is_de & lfc > 0 ~ "up",
          is_de & lfc < 0 ~ "down",
          TRUE ~ "ns"
        )
      )
  } else if (!"direction" %in% names(df)) {
    df <- df %>%
      mutate(
        direction = case_when(
          is_de & lfc > 0 ~ "up",
          is_de & lfc < 0 ~ "down",
          TRUE ~ "ns"
        )
      )
  }

  df %>% mutate(method = method, celltype = celltype)
}

load_all_de <- function() {
  records <- list()
  for (method in METHODS) {
    for (celltype in CELLTYPES) {
      de <- load_de_results(method, celltype)
      if (!is.null(de)) records[[length(records) + 1]] <- de
    }
  }
  bind_rows(records) %>%
    mutate(
      method_label = METHOD_LABELS[method],
      method_label = factor(method_label, levels = METHOD_LABELS),
      celltype_label = CELLTYPE_LABELS[celltype],
      celltype_label = factor(celltype_label, levels = CELLTYPE_LABELS)
    )
}

load_gsea_results <- function() {
  gsea_path <- file.path(GSEA_DIR, "gsea_combined.csv")
  if (!file.exists(gsea_path)) return(NULL)
  read_csv(gsea_path, show_col_types = FALSE) %>%
    mutate(
      method_label = METHOD_LABELS[method],
      method_label = factor(method_label, levels = METHOD_LABELS)
    )
}

# ------------------------------------------------------------------------------
# Plotting theme
# ------------------------------------------------------------------------------
theme_covid <- function(base_size = 11) {
  theme_bw(base_size = base_size) +
    theme(
      panel.grid.minor = element_blank(),
      strip.background = element_rect(fill = "grey95", color = NA),
      strip.text = element_text(face = "bold"),
      legend.position = "bottom",
      plot.title = element_text(face = "bold", hjust = 0.5)
    )
}

save_plot <- function(p, filename, width = 10, height = 8) {
  ggsave(file.path(FIGURES_DIR, paste0(filename, ".pdf")),
         p, width = width, height = height)
  ggsave(file.path(FIGURES_DIR, paste0(filename, ".png")),
         p, width = width, height = height, dpi = 300)
  message("Saved: ", filename, ".pdf/png")
}

message("Setup complete.")
