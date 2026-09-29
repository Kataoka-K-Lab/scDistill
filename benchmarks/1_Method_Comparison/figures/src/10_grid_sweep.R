# ==============================================================================
# 10_grid_sweep.R - Batch/Bio strength sweep visualizations
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

# Strength factor levels (shared convention; mirrors 2_Teachers/figures/src/00_setup.R).
# Defined defensively here because 1_Method_Comparison/00_setup.R does not set them.
if (!exists("BATCH_LEVELS")) BATCH_LEVELS <- c("weak", "medium", "strong")
if (!exists("BIO_LEVELS"))   BIO_LEVELS   <- c("weak", "medium", "strong")

# theme_benchmark / save_plot are defined in 2_Teachers/figures/src/00_setup.R but
# not in this benchmark's setup; replicate them defensively so the script is
# self-contained.
if (!exists("theme_benchmark")) {
  theme_benchmark <- function(base_size = 11) {
    theme_bw(base_size = base_size) +
      theme(
        panel.grid.minor = element_blank(),
        strip.background = element_rect(fill = "grey95", color = NA),
        strip.text = element_text(face = "bold"),
        legend.position = "bottom",
        plot.title = element_text(face = "bold", hjust = 0.5)
      )
  }
}
if (!exists("save_plot")) {
  save_plot <- function(p, filename, width = 10, height = 8, subdir = NULL) {
    outdir <- if (!is.null(subdir)) file.path(FIGURES_DIR, subdir) else FIGURES_DIR
    dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
    ggsave(file.path(outdir, paste0(filename, ".pdf")), p, width = width, height = height)
    ggsave(file.path(outdir, paste0(filename, ".png")), p, width = width, height = height, dpi = 600)
    message("Saved: ", filename, ".pdf/png")
  }
}

# ------------------------------------------------------------------------------
# Strength definitions for figure captions
# ------------------------------------------------------------------------------
STRENGTH_CAPTION <- paste0(
  "Batch effect strength: Weak (sd=0.15), Medium (sd=0.30), Strong (sd=0.50). ",
  "Biological signal strength: Weak (x0.2), Medium (x0.5), Strong (x1.0)."
)

DE_THRESHOLD_CAPTION <- "DE detection: FDR < 0.05, |LFC| >= 0.2"

FULL_CAPTION <- paste0(STRENGTH_CAPTION, "\n", DE_THRESHOLD_CAPTION)

# ------------------------------------------------------------------------------
# Load grid scenario metrics
# ------------------------------------------------------------------------------
load_grid_metrics <- function() {
  records <- list()

  # Load from all grid scenarios (8-16)
  all_scenarios <- c(8, GRID_SCENARIOS)

  for (scenario in all_scenarios) {
    for (method in METHODS) {
      metrics_path <- file.path(
        RESULTS_DIR,
        paste0("scenario", scenario),
        method,
        "metrics",
        "metrics.json"
      )

      if (file.exists(metrics_path)) {
        data <- fromJSON(metrics_path)
        metrics <- data$metrics
        # Convert NULL values to NA (for proper bind_rows handling)
        metrics <- lapply(metrics, function(x) if (is.null(x)) NA else x)
        metrics$scenario <- scenario
        metrics$method <- method
        metrics$method_label <- METHOD_LABELS[method]
        records[[length(records) + 1]] <- as_tibble(metrics)
      }
    }
  }

  df <- bind_rows(records)

  # Join with grid scenario info
  df <- df %>%
    left_join(GRID_SCENARIO_INFO, by = "scenario") %>%
    mutate(
      batch_strength = factor(batch_strength, levels = BATCH_LEVELS),
      bio_strength = factor(bio_strength, levels = BIO_LEVELS)
    )

  df
}

grid_metrics <- load_grid_metrics()

message("Loaded ", nrow(grid_metrics), " records from grid scenarios")

# ------------------------------------------------------------------------------
# Load DESeq2-based DE comparison data
# ------------------------------------------------------------------------------
de_comparison_path <- file.path(FIGURES_DIR, "data", "de_comparison.csv")

if (file.exists(de_comparison_path)) {
  de_comparison <- read_csv(de_comparison_path, show_col_types = FALSE) %>%
    filter(scenario %in% c(8, GRID_SCENARIOS)) %>%
    select(scenario, method, de_method, de_f1_deseq2 = de_f1)

  # Add DESeq2 DE F1 to grid_metrics (for Native vs DESeq2 comparison)
  # Native DE is already in grid_metrics as de_f1
  grid_metrics <- grid_metrics %>%
    rename(de_f1_native = de_f1) %>%
    left_join(
      de_comparison %>%
        filter(de_method == "DESeq2") %>%
        select(scenario, method, de_f1_deseq2),
      by = c("scenario", "method")
    )

  message("Added DESeq2 DE F1 from de_comparison.csv")
} else {
  message("de_comparison.csv not found, using only Native DE")
  grid_metrics <- grid_metrics %>%
    rename(de_f1_native = de_f1) %>%
    mutate(de_f1_deseq2 = NA_real_)
}

# ------------------------------------------------------------------------------
# Figure 1: Batch strength sweep (Bio fixed at Medium)
# ------------------------------------------------------------------------------
create_batch_sweep <- function(df, metric_col, metric_label, ylim = c(0, 1)) {
  # Filter to medium bio strength
  sweep_data <- df %>%
    filter(bio_strength == "medium") %>%
    filter(!is.na(.data[[metric_col]]))

  if (nrow(sweep_data) == 0) {
    message("No data for batch sweep with metric: ", metric_col)
    return(NULL)
  }

  p <- ggplot(sweep_data, aes(x = batch_strength, y = .data[[metric_col]],
                               color = method_label, group = method_label)) +
    geom_line(linewidth = 1) +
    geom_point(size = 3) +
    scale_color_manual(values = setNames(METHOD_COLORS, METHOD_LABELS)) +
    scale_y_continuous(limits = ylim) +
    labs(
      x = "Batch Effect Strength",
      y = metric_label,
      color = "Method",
      title = paste0(metric_label, " vs Batch Strength"),
      subtitle = "Biological signal fixed at Medium",
      caption = if (grepl("de_", metric_col, ignore.case = TRUE)) FULL_CAPTION else STRENGTH_CAPTION
    ) +
    theme_benchmark() +
    theme(legend.position = "right",
          plot.caption = element_text(hjust = 0, size = 8, color = "grey40"))

  p
}

# ------------------------------------------------------------------------------
# Figure 2: Bio strength sweep (Batch fixed at Medium)
# ------------------------------------------------------------------------------
create_bio_sweep <- function(df, metric_col, metric_label, ylim = c(0, 1)) {
  # Filter to medium batch strength
  sweep_data <- df %>%
    filter(batch_strength == "medium") %>%
    filter(!is.na(.data[[metric_col]]))

  if (nrow(sweep_data) == 0) {
    message("No data for bio sweep with metric: ", metric_col)
    return(NULL)
  }

  p <- ggplot(sweep_data, aes(x = bio_strength, y = .data[[metric_col]],
                               color = method_label, group = method_label)) +
    geom_line(linewidth = 1) +
    geom_point(size = 3) +
    scale_color_manual(values = setNames(METHOD_COLORS, METHOD_LABELS)) +
    scale_y_continuous(limits = ylim) +
    labs(
      x = "Biological Signal Strength",
      y = metric_label,
      color = "Method",
      title = paste0(metric_label, " vs Biological Signal"),
      subtitle = "Batch effect fixed at Medium",
      caption = if (grepl("de_", metric_col, ignore.case = TRUE)) FULL_CAPTION else STRENGTH_CAPTION
    ) +
    theme_benchmark() +
    theme(legend.position = "right",
          plot.caption = element_text(hjust = 0, size = 8, color = "grey40"))

  p
}

# ------------------------------------------------------------------------------
# Figure 3: Batch vs Bio heatmap for a single method
# ------------------------------------------------------------------------------
create_heatmap_single <- function(df, method_name, metric_col, metric_label) {
  heatmap_data <- df %>%
    filter(method == method_name) %>%
    filter(!is.na(.data[[metric_col]])) %>%
    select(batch_strength, bio_strength, value = all_of(metric_col)) %>%
    mutate(
      batch_strength = factor(batch_strength, levels = BATCH_LEVELS),
      bio_strength = factor(bio_strength, levels = BIO_LEVELS)
    )

  if (nrow(heatmap_data) == 0) {
    return(NULL)
  }

  # Use full caption for DE metrics
  caption_text <- if (grepl("de_", metric_col, ignore.case = TRUE)) FULL_CAPTION else STRENGTH_CAPTION

  p <- ggplot(heatmap_data, aes(x = batch_strength, y = bio_strength, fill = value)) +
    geom_tile(color = "white", linewidth = 0.5) +
    geom_text(aes(
      label = sprintf("%.2f", value),
      color = ifelse(value > 0.5, "black", "white")
    ), size = 4) +
    scale_color_identity() +
    scale_fill_viridis_c(
      option = "inferno",
      limits = c(0, 1),
      name = metric_label
    ) +
    labs(
      x = "Batch Effect Strength",
      y = "Biological Signal Strength",
      title = paste0(METHOD_LABELS[method_name], ": ", metric_label),
      caption = caption_text
    ) +
    theme_benchmark() +
    theme(
      legend.position = "right",
      panel.grid = element_blank(),
      plot.caption = element_text(hjust = 0, size = 8, color = "grey40")
    ) +
    coord_fixed()

  p
}

# ------------------------------------------------------------------------------
# Figure 4: Batch vs Bio heatmap comparison (multiple methods)
# ------------------------------------------------------------------------------
create_heatmap_comparison <- function(df, metric_col, metric_label, methods_to_show = DE_METHODS) {
  heatmap_data <- df %>%
    filter(method %in% methods_to_show) %>%
    filter(!is.na(.data[[metric_col]])) %>%
    select(method, method_label, batch_strength, bio_strength, value = all_of(metric_col)) %>%
    mutate(
      batch_strength = factor(batch_strength, levels = BATCH_LEVELS),
      bio_strength = factor(bio_strength, levels = BIO_LEVELS),
      method_label = factor(method_label, levels = METHOD_LABELS[methods_to_show])
    )

  if (nrow(heatmap_data) == 0) {
    message("No data for heatmap comparison with metric: ", metric_col)
    return(NULL)
  }

  # Use full caption for DE metrics
  caption_text <- if (grepl("de_", metric_col, ignore.case = TRUE)) FULL_CAPTION else STRENGTH_CAPTION

  p <- ggplot(heatmap_data, aes(x = batch_strength, y = bio_strength, fill = value)) +
    geom_tile(color = "white", linewidth = 0.5) +
    geom_text(aes(
      label = sprintf("%.2f", value),
      color = ifelse(value > 0.5, "black", "white")
    ), size = 2.5) +
    scale_color_identity() +
    scale_fill_viridis_c(
      option = "inferno",
      limits = c(0, 1),
      name = metric_label
    ) +
    facet_wrap(~ method_label, nrow = 1) +
    labs(
      x = "Batch Effect Strength",
      y = "Biological Signal Strength",
      title = paste0(metric_label, " across Methods"),
      caption = caption_text
    ) +
    theme_benchmark() +
    theme(
      legend.position = "bottom",
      panel.grid = element_blank(),
      strip.text = element_text(size = 10),
      plot.caption = element_text(hjust = 0, size = 8, color = "grey40")
    ) +
    coord_fixed()

  p
}

# ==============================================================================
# Generate figures
# ==============================================================================

# --- DE F1 Sweep (Native DE only) ---
message("\nGenerating DE F1 sweep figures (Native DE only)...")

de_sweep_data <- grid_metrics %>%
  filter(method %in% DE_METHODS) %>%
  filter(!is.na(de_f1_native)) %>%
  mutate(method_label = factor(method_label, levels = METHOD_LABELS[DE_METHODS]))

# DE sweep colors (matching METHOD_COLORS)
de_sweep_colors <- setNames(METHOD_COLORS[DE_METHODS], METHOD_LABELS[DE_METHODS])

create_batch_sweep_de <- function(df) {
  sweep_data <- df %>% filter(bio_strength == "medium")
  if (nrow(sweep_data) == 0) return(NULL)

  ggplot(sweep_data, aes(x = batch_strength, y = de_f1_native,
                          color = method_label, group = method_label)) +
    geom_line(linewidth = 1) +
    geom_point(size = 3) +
    scale_color_manual(values = de_sweep_colors, name = NULL) +
    scale_y_continuous(limits = c(0, 1)) +
    labs(
      x = "Batch strength",
      y = "DE F1 Score",
      title = NULL,
      subtitle = NULL
    ) +
    theme_benchmark() +
    theme(legend.position = "right",
          axis.text.x = element_text(angle = 45, hjust = 1))
}

create_bio_sweep_de <- function(df) {
  sweep_data <- df %>% filter(batch_strength == "medium")
  if (nrow(sweep_data) == 0) return(NULL)

  ggplot(sweep_data, aes(x = bio_strength, y = de_f1_native,
                          color = method_label, group = method_label)) +
    geom_line(linewidth = 1) +
    geom_point(size = 3) +
    scale_color_manual(values = de_sweep_colors, name = NULL) +
    scale_y_continuous(limits = c(0, 1)) +
    labs(
      x = "Bio strength",
      y = "DE F1 Score",
      title = NULL,
      subtitle = NULL
    ) +
    theme_benchmark() +
    theme(legend.position = "right",
          axis.text.x = element_text(angle = 45, hjust = 1))
}

p_batch_de <- create_batch_sweep_de(de_sweep_data)
p_bio_de <- create_bio_sweep_de(de_sweep_data)

if (!is.null(p_batch_de) && !is.null(p_bio_de)) {
  p_de_sweep <- p_batch_de + p_bio_de +
    plot_layout(guides = "collect") &
    theme(legend.position = "bottom") &
    guides(color = guide_legend(nrow = 2))

  save_plot(p_de_sweep, "main/fig10_de_f1_sweep", width = fig_dim("fig2b")$w, height = fig_dim("fig2b")$h)
}

# --- DE F1 Heatmap (Native) ---
message("Generating DE F1 heatmap (Native)...")

p_de_heatmap_native <- create_heatmap_comparison(
  grid_metrics,
  "de_f1_native", "DE F1 (Native)",
  methods_to_show = DE_METHODS
)

if (!is.null(p_de_heatmap_native)) {
  save_plot(p_de_heatmap_native, "fig11a_de_f1_heatmap_native", width = 14, height = 5)
}

# --- DE F1 Heatmap (DESeq2) ---
message("Generating DE F1 heatmap (DESeq2)...")

p_de_heatmap_deseq2 <- create_heatmap_comparison(
  grid_metrics,
  "de_f1_deseq2", "DE F1 (DESeq2)",
  methods_to_show = DE_METHODS
)

if (!is.null(p_de_heatmap_deseq2)) {
  save_plot(p_de_heatmap_deseq2, "fig11b_de_f1_heatmap_deseq2", width = 14, height = 5)
}

# --- Batch Correction Sweep ---
message("Generating Batch Correction sweep figures...")

p_batch_bc <- create_batch_sweep(grid_metrics, "batch_correction", "Batch Correction Score")
p_bio_bc <- create_bio_sweep(grid_metrics, "batch_correction", "Batch Correction Score")

if (!is.null(p_batch_bc) && !is.null(p_bio_bc)) {
  p_bc_sweep <- p_batch_bc + p_bio_bc +
    plot_layout(guides = "collect") &
    theme(legend.position = "bottom")

  save_plot(p_bc_sweep, "fig12_batch_correction_sweep", width = 14, height = 6)
}

# --- Bio Conservation Sweep ---
message("Generating Bio Conservation sweep figures...")

p_batch_bio <- create_batch_sweep(grid_metrics, "bio_conservation", "Bio Conservation Score")
p_bio_bio <- create_bio_sweep(grid_metrics, "bio_conservation", "Bio Conservation Score")

if (!is.null(p_batch_bio) && !is.null(p_bio_bio)) {
  p_biocons_sweep <- p_batch_bio + p_bio_bio +
    plot_layout(guides = "collect") &
    theme(legend.position = "bottom")

  save_plot(p_biocons_sweep, "fig13_bio_conservation_sweep", width = 14, height = 6)
}

# --- Total Score Heatmap (all methods) ---
message("Generating Total Score heatmap...")

p_total_heatmap <- create_heatmap_comparison(
  grid_metrics,
  "total", "Total Score",
  methods_to_show = METHODS
)

if (!is.null(p_total_heatmap)) {
  save_plot(p_total_heatmap, "fig14_total_score_heatmap", width = 20, height = 5)
}

# --- Individual method DE F1 heatmaps (Native) ---
message("Generating individual DE F1 heatmaps (Native)...")

de_heatmaps_native <- list()
for (method in DE_METHODS) {
  p <- create_heatmap_single(grid_metrics, method, "de_f1_native", "DE F1 (Native)")
  if (!is.null(p)) {
    de_heatmaps_native[[method]] <- p
  }
}

if (length(de_heatmaps_native) > 0) {
  p_combined <- wrap_plots(de_heatmaps_native, nrow = 1) +
    plot_layout(guides = "collect") &
    theme(legend.position = "bottom")

  save_plot(p_combined, "fig15a_de_f1_heatmap_individual_native", width = 16, height = 5)
}

# --- Individual method DE F1 heatmaps (DESeq2) ---
message("Generating individual DE F1 heatmaps (DESeq2)...")

de_heatmaps_deseq2 <- list()
for (method in DE_METHODS) {
  p <- create_heatmap_single(grid_metrics, method, "de_f1_deseq2", "DE F1 (DESeq2)")
  if (!is.null(p)) {
    de_heatmaps_deseq2[[method]] <- p
  }
}

if (length(de_heatmaps_deseq2) > 0) {
  p_combined <- wrap_plots(de_heatmaps_deseq2, nrow = 1) +
    plot_layout(guides = "collect") &
    theme(legend.position = "bottom")

  save_plot(p_combined, "fig15b_de_f1_heatmap_individual_deseq2", width = 16, height = 5)
}

message("\nGrid sweep figures complete!")
