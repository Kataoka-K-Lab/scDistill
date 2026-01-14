# ==============================================================================
# 07_volcano_grid.R - Volcano plots for grid scenarios (8-16)
# X: LFC, Y: -log10(FDR) for scDistill/scVI/scANVI, gene_score for scDisInFact
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

message("Creating volcano plots for grid scenarios...")

# Grid scenarios to plot
GRID_ALL_SCENARIOS <- c(8, 9, 10, 11, 12, 13, 14, 15, 16)

# Color palette for gene classes
class_colors <- c(
  "True Positive" = "#E41A1C",   # Red
  "False Positive" = "#FF7F00",  # Orange
  "False Negative" = "#377EB8",  # Blue
  "True Negative" = "grey70"     # Grey
)

# Load ground truth for a scenario
load_ground_truth_scenario <- function(scenario) {
  py_script <- sprintf('
import scanpy as sc
import pandas as pd
adata = sc.read_h5ad("%s/scenario%d/data.h5ad")
gt = pd.DataFrame({
    "gene": adata.var_names.values,
    "gt_is_de": adata.var["is_de_gene"].values,
    "gt_lfc": adata.var["de_log2fc"].values
})
gt.to_csv("/tmp/gt_scenario%d.csv", index=False)
', DATA_DIR, scenario, scenario)

  system(paste("PYTHONPATH=/mnt/work3/yuyasato/libs/scDistill uv run python -c", shQuote(py_script)),
         intern = TRUE, ignore.stdout = TRUE, ignore.stderr = TRUE)
  read_csv(sprintf("/tmp/gt_scenario%d.csv", scenario), show_col_types = FALSE)
}

# Load DE results for all methods in a scenario
load_de_scenario <- function(scenario) {
  gt <- load_ground_truth_scenario(scenario)

  records <- list()
  for (method in DE_METHODS) {
    de_path <- file.path(RESULTS_DIR, sprintf("scenario%d", scenario), method, "de_results.csv")
    if (!file.exists(de_path)) next

    de <- read_csv(de_path, show_col_types = FALSE)

    merged <- gt %>%
      left_join(de, by = "gene") %>%
      mutate(
        scenario = scenario,
        method = method,
        method_label = METHOD_LABELS[method]
      )

    # Compute -log10(FDR) based on method
    # scDistill: has 'fdr' column from DESeq2
    # scVI/scANVI: has 'proba_de' column (probability of DE, higher = more likely DE)
    #             FDR ~ (1 - proba_de), so use -log10(1 - proba_de)
    # scDisInFact: has 'gene_score' column (no FDR)
    if ("fdr" %in% names(merged)) {
      # scDistill: -log10(fdr)
      merged$neg_log_fdr <- -log10(pmax(merged$fdr, 1e-300))
      merged$y_axis <- "neg_log_fdr"
    } else if ("proba_de" %in% names(merged)) {
      # scVI/scANVI: proba_de = P(DE), so FDR ~ (1 - proba_de)
      # -log10(1 - proba_de) gives higher values for more confident DE calls
      merged$neg_log_fdr <- -log10(pmax(1 - merged$proba_de, 1e-300))
      merged$y_axis <- "neg_log_fdr"
    } else if ("gene_score" %in% names(merged)) {
      # scDisInFact: use gene_score directly (different scale)
      merged$neg_log_fdr <- merged$gene_score
      merged$y_axis <- "gene_score"
    } else {
      merged$neg_log_fdr <- NA_real_
      merged$y_axis <- "unknown"
    }

    records[[length(records) + 1]] <- merged
  }

  bind_rows(records)
}

# Create volcano plot for a single scenario
create_volcano_plot <- function(scenario, scenario_label = NULL) {
  de_data <- load_de_scenario(scenario)

  if (nrow(de_data) == 0) {
    message(sprintf("  No data for scenario %d", scenario))
    return(NULL)
  }

  # Classify genes
  de_data_volcano <- de_data %>%
    filter(!is.na(lfc_mean), !is.na(neg_log_fdr)) %>%
    mutate(
      is_tp = gt_is_de & is_de,
      is_fp = !gt_is_de & is_de,
      is_fn = gt_is_de & !is_de,
      is_tn = !gt_is_de & !is_de,
      gene_class = case_when(
        is_tp ~ "True Positive",
        is_fp ~ "False Positive",
        is_fn ~ "False Negative",
        TRUE ~ "True Negative"
      ),
      gene_class = factor(gene_class, levels = c("True Positive", "False Positive", "False Negative", "True Negative"))
    )

  # Panel A: FDR-based methods (ordered)
  # Panel B: Gene score-based methods
  fdr_methods <- c("raw", "scdistill", "scdistill_fastmnn", "scvi", "scanvi")
  non_fdr_methods <- c("scdisinfact")

  # Set factor levels for ordering in facets
  method_order <- c("raw", "scdistill", "scdistill_fastmnn", "scvi", "scanvi", "scdisinfact")

  data_fdr <- de_data_volcano %>%
    filter(method %in% fdr_methods) %>%
    mutate(method_label = factor(method_label,
                                  levels = METHOD_LABELS[method_order[method_order %in% fdr_methods]]))
  data_non_fdr <- de_data_volcano %>%
    filter(method %in% non_fdr_methods) %>%
    mutate(method_label = factor(method_label,
                                  levels = METHOD_LABELS[method_order[method_order %in% non_fdr_methods]]))

  # Get scenario info for title
  if (is.null(scenario_label)) {
    scenario_info <- GRID_SCENARIO_INFO %>% filter(scenario == !!scenario)
    if (nrow(scenario_info) > 0) {
      scenario_label <- sprintf("Batch=%s, Bio=%s",
                                scenario_info$batch_strength,
                                scenario_info$bio_strength)
    } else {
      scenario_label <- sprintf("Scenario %d", scenario)
    }
  }

  # Create FDR-based plot (scDistill, scVI, scANVI)
  p_fdr <- NULL
  if (nrow(data_fdr) > 0) {
    # Cap -log10(FDR) at 50 for visualization
    data_fdr <- data_fdr %>% mutate(neg_log_fdr = pmin(neg_log_fdr, 50))

    p_fdr <- ggplot(data_fdr, aes(x = lfc_mean, y = neg_log_fdr, color = gene_class)) +
      geom_point(data = . %>% filter(gene_class == "True Negative"), size = 0.5, alpha = 0.3) +
      geom_point(data = . %>% filter(gene_class == "False Negative"), size = 1, alpha = 0.6) +
      geom_point(data = . %>% filter(gene_class == "False Positive"), size = 1, alpha = 0.6) +
      geom_point(data = . %>% filter(gene_class == "True Positive"), size = 1.5, alpha = 0.8) +
      geom_vline(xintercept = 0, linetype = "dashed", color = "grey50") +
      geom_hline(yintercept = -log10(0.05), linetype = "dotted", color = "red", alpha = 0.5) +
      facet_wrap(~ method_label, ncol = 3, scales = "fixed") +
      scale_color_manual(values = class_colors) +
      labs(
        x = "log2 Fold Change",
        y = "-log10(FDR)",
        color = "Classification"
      ) +
      theme_benchmark() +
      theme(legend.position = "none")
  }

  # Create non-FDR plot (scDisInFact)
  p_non_fdr <- NULL
  if (nrow(data_non_fdr) > 0) {
    p_non_fdr <- ggplot(data_non_fdr, aes(x = lfc_mean, y = neg_log_fdr, color = gene_class)) +
      geom_point(data = . %>% filter(gene_class == "True Negative"), size = 0.5, alpha = 0.3) +
      geom_point(data = . %>% filter(gene_class == "False Negative"), size = 1, alpha = 0.6) +
      geom_point(data = . %>% filter(gene_class == "False Positive"), size = 1, alpha = 0.6) +
      geom_point(data = . %>% filter(gene_class == "True Positive"), size = 1.5, alpha = 0.8) +
      geom_vline(xintercept = 0, linetype = "dashed", color = "grey50") +
      facet_wrap(~ method_label, ncol = 1) +
      scale_color_manual(values = class_colors) +
      labs(
        x = "log2 Fold Change",
        y = "Gene Score",
        color = "Classification"
      ) +
      theme_benchmark() +
      theme(legend.position = "none")
  }

  # Combine plots
  if (!is.null(p_fdr) && !is.null(p_non_fdr)) {
    # Create a shared legend
    legend <- cowplot::get_legend(
      p_fdr +
        theme(legend.position = "bottom") +
        guides(color = guide_legend(override.aes = list(size = 3, alpha = 1)))
    )

    p_combined <- cowplot::plot_grid(
      p_fdr, p_non_fdr,
      ncol = 2,
      rel_widths = c(2, 1),
      labels = c("A", "B")
    )

    p_final <- cowplot::plot_grid(
      p_combined,
      legend,
      ncol = 1,
      rel_heights = c(1, 0.1)
    )

    p <- p_final +
      patchwork::plot_annotation(
        title = sprintf("Volcano Plots - Scenario %d (%s)", scenario, scenario_label),
        subtitle = "A: -log10(FDR), B: Gene Score. Red line: FDR = 0.05",
        caption = DE_THRESHOLD_CAPTION
      )
  } else if (!is.null(p_fdr)) {
    p <- p_fdr +
      labs(title = sprintf("Volcano Plots - Scenario %d (%s)", scenario, scenario_label)) +
      theme(legend.position = "bottom") +
      guides(color = guide_legend(override.aes = list(size = 3, alpha = 1)))
  } else {
    p <- NULL
  }

  return(p)
}

# Generate volcano plots for all grid scenarios
for (scenario in GRID_ALL_SCENARIOS) {
  message(sprintf("Creating volcano for scenario %d...", scenario))

  p <- create_volcano_plot(scenario)

  if (!is.null(p)) {
    save_plot(p, sprintf("fig07_volcano_scenario%d", scenario), width = 12, height = 8)
  }
}

message("Done!")
