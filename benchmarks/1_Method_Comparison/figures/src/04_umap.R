# ==============================================================================
# 04_umap.R - UMAP comparison across methods for each scenario
# Style: Methods as columns, Batch/Condition/CellType as rows
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

message("Creating UMAP comparison plots...")

# Load all existing UMAP data
load_umap_data <- function() {
  records <- list()

  for (scenario in SCENARIOS) {
    for (method in METHODS) {
      # Try different filename patterns
      csv_candidates <- c(
        file.path(RESULTS_DIR, paste0("scenario", scenario), method, "figures", paste0(method, "_latent.csv")),
        file.path(RESULTS_DIR, paste0("scenario", scenario), method, "figures", paste0(method, "_student_harmony.csv"))
      )

      csv_path <- NULL
      for (candidate in csv_candidates) {
        if (file.exists(candidate)) {
          csv_path <- candidate
          break
        }
      }

      if (!is.null(csv_path)) {
        df <- read_csv(csv_path, show_col_types = FALSE) %>%
          mutate(
            scenario = scenario,
            scenario_name = SCENARIO_NAMES[as.character(scenario)],
            method = method,
            method_label = METHOD_LABELS[method]
          )
        records[[length(records) + 1]] <- df
      }
    }
  }

  if (length(records) > 0) {
    bind_rows(records)
  } else {
    NULL
  }
}

# Load data
umap_data <- load_umap_data()

if (is.null(umap_data) || nrow(umap_data) == 0) {
  stop("No UMAP data found!")
}

message(sprintf("Loaded UMAP data: %d cells across %d method-scenario combinations",
                nrow(umap_data),
                n_distinct(paste(umap_data$scenario, umap_data$method))))

# Color palettes
batch_colors <- c("1" = "#E64B35", "2" = "#4DBBD5", "3" = "#00A087", "4" = "#3C5488")
condition_colors <- c("control" = "#3C5488", "treated" = "#E64B35")
celltype_colors <- c(
  "TypeA" = "#E64B35", "TypeB" = "#4DBBD5", "TypeC" = "#00A087",
  "TypeD" = "#3C5488", "TypeE" = "#F39B7F", "TypeF" = "#8491B4"
)

# Function to create single UMAP subplot (free scales, fixed plot size)
create_umap_subplot <- function(data, color_var, color_label, method_name, colors) {
  p <- ggplot(data, aes(x = UMAP1, y = UMAP2, color = factor(!!sym(color_var)))) +
    geom_point(size = 0.5, alpha = 0.7) +
    scale_color_manual(values = colors, name = color_label) +
    labs(
      title = method_name,
      subtitle = paste("Colored by", color_label),
      x = "UMAP1",
      y = "UMAP2"
    ) +
    theme_bw(base_size = 9) +
    theme(
      plot.title = element_text(face = "bold", size = 10, hjust = 0.5),
      plot.subtitle = element_text(size = 8, hjust = 0.5, color = "grey40"),
      panel.grid = element_blank(),
      axis.text = element_text(size = 7),
      axis.title = element_text(size = 8),
      legend.position = "bottom",
      legend.title = element_text(size = 7),
      legend.text = element_text(size = 6),
      legend.key.size = unit(0.3, "cm"),
      legend.margin = margin(0, 0, 0, 0),
      plot.margin = margin(2, 2, 2, 2),
      aspect.ratio = 1  # Square plot area
    ) +
    guides(color = guide_legend(
      nrow = 1,
      override.aes = list(size = 2, alpha = 1)
    ))

  return(p)
}

# Create UMAP plots for each scenario
for (scenario in SCENARIOS) {
  message(sprintf("Creating UMAP for scenario %d...", scenario))

  scenario_data <- umap_data %>%
    filter(scenario == !!scenario)

  if (nrow(scenario_data) == 0) {
    message(sprintf("  No data for scenario %d", scenario))
    next
  }

  # Get available methods for this scenario (in order)
  available_methods <- intersect(METHODS, unique(scenario_data$method))
  n_methods <- length(available_methods)

  if (n_methods == 0) next

  # Create list to store all plots
  plot_list <- list()

  for (method in available_methods) {
    method_data <- scenario_data %>% filter(method == !!method)
    method_label <- METHOD_LABELS[method]

    # Batch plot
    plot_list[[paste0(method, "_batch")]] <- create_umap_subplot(
      method_data, "batch", "Batch", method_label, batch_colors
    )

    # Condition plot
    plot_list[[paste0(method, "_cond")]] <- create_umap_subplot(
      method_data, "condition", "Condition", method_label, condition_colors
    )

    # Cell type plot
    plot_list[[paste0(method, "_cell")]] <- create_umap_subplot(
      method_data, "celltype", "Cell Type", method_label, celltype_colors
    )
  }

  # Arrange: rows = Batch/Condition/CellType, cols = methods
  # Row 1: Batch
  batch_plots <- lapply(available_methods, function(m) plot_list[[paste0(m, "_batch")]])
  # Row 2: Condition
  cond_plots <- lapply(available_methods, function(m) plot_list[[paste0(m, "_cond")]])
  # Row 3: Cell Type
  cell_plots <- lapply(available_methods, function(m) plot_list[[paste0(m, "_cell")]])

  # Combine rows
  row1 <- wrap_plots(batch_plots, nrow = 1)
  row2 <- wrap_plots(cond_plots, nrow = 1)
  row3 <- wrap_plots(cell_plots, nrow = 1)

  # Combine all
  p_combined <- row1 / row2 / row3 +
    plot_annotation(
      title = sprintf("UMAP Comparison Across Methods - %s", SCENARIO_NAMES_SHORT[as.character(scenario)]),
      theme = theme(
        plot.title = element_text(face = "bold", hjust = 0.5, size = 14)
      )
    )

  # Adjust size based on number of methods
  width <- 2.5 * n_methods + 1
  height <- 9

  save_plot(p_combined, sprintf("fig04_umap_scenario%d", scenario), width = width, height = height)
}

message("Done!")
