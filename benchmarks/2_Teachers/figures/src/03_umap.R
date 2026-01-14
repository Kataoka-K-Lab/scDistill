# ==============================================================================
# 03_umap.R - UMAP comparison plots for Teacher Ablation
# Style: Teachers as columns, Batch/CellType as rows (matching 1_Method_Comparison)
# ==============================================================================

source(here::here("benchmarks/2_Teachers/figures/src/00_setup.R"))

message("Creating UMAP comparison plots...")

# Load UMAP data from each teacher's figures directory
load_umap_data <- function() {
  records <- list()

  for (scenario in SCENARIOS) {
    for (teacher in TEACHERS) {
      # Try student embedding
      student_path <- file.path(
        RESULTS_DIR,
        paste0("scenario", scenario),
        teacher,
        "figures",
        paste0(teacher, "_student_", gsub("scdistill_", "", teacher), ".csv")
      )

      if (file.exists(student_path)) {
        df <- read_csv(student_path, show_col_types = FALSE)
        # Convert batch to factor for discrete color scale
        if ("batch" %in% names(df)) {
          df$batch <- as.factor(df$batch)
        }
        if ("celltype" %in% names(df)) {
          df$celltype <- as.factor(df$celltype)
        }
        df$scenario <- scenario
        df$teacher <- teacher
        df$teacher_label <- TEACHER_LABELS[teacher]
        df$embedding_type <- "Student"
        records[[length(records) + 1]] <- df
      }
    }
  }

  bind_rows(records)
}

umap_data <- load_umap_data()

if (nrow(umap_data) == 0) {
  message("No UMAP data found. Skipping UMAP plots.")
} else {
  message(sprintf("Loaded UMAP data: %d cells across %d teacher-scenario combinations",
                  nrow(umap_data),
                  n_distinct(paste(umap_data$teacher, umap_data$scenario))))

  # Color palettes (matching 1_Method_Comparison style)
  batch_colors <- c("1" = "#E64B35", "2" = "#4DBBD5", "3" = "#00A087", "4" = "#3C5488")
  celltype_colors <- c(
    "TypeA" = "#E64B35", "TypeB" = "#4DBBD5", "TypeC" = "#00A087",
    "TypeD" = "#3C5488", "TypeE" = "#F39B7F", "TypeF" = "#8491B4"
  )

  # Function to create single UMAP subplot
  create_umap_subplot <- function(data, color_var, color_label, teacher_name, colors) {
    p <- ggplot(data, aes(x = UMAP1, y = UMAP2, color = !!sym(color_var))) +
      geom_point(size = 0.5, alpha = 0.7) +
      scale_color_manual(values = colors, name = color_label) +
      labs(
        title = teacher_name,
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
        aspect.ratio = 1
      ) +
      guides(color = guide_legend(
        nrow = 1,
        override.aes = list(size = 2, alpha = 1)
      ))

    return(p)
  }

  # Create UMAP plots for each scenario
  for (s in SCENARIOS) {
    message(sprintf("Creating UMAP for scenario %d...", s))

    scenario_data <- umap_data %>%
      filter(scenario == s, embedding_type == "Student")

    if (nrow(scenario_data) == 0) {
      message(sprintf("  No data for scenario %d", s))
      next
    }

    # Determine color columns
    has_batch <- "batch" %in% names(scenario_data)
    has_celltype <- "celltype" %in% names(scenario_data)

    if (!has_batch && !has_celltype) {
      message(sprintf("  No batch or celltype column for scenario %d", s))
      next
    }

    # Get available teachers for this scenario (in order)
    available_teachers <- intersect(TEACHERS, unique(scenario_data$teacher))
    n_teachers <- length(available_teachers)

    if (n_teachers == 0) next

    # Create list to store all plots
    plot_list <- list()

    for (teacher in available_teachers) {
      teacher_data <- scenario_data %>% filter(teacher == !!teacher)
      teacher_label <- TEACHER_LABELS[teacher]

      # Batch plot
      if (has_batch) {
        plot_list[[paste0(teacher, "_batch")]] <- create_umap_subplot(
          teacher_data, "batch", "Batch", teacher_label, batch_colors
        )
      }

      # Cell type plot
      if (has_celltype) {
        plot_list[[paste0(teacher, "_cell")]] <- create_umap_subplot(
          teacher_data, "celltype", "Cell Type", teacher_label, celltype_colors
        )
      }
    }

    # Arrange: rows = Batch/CellType, cols = teachers
    if (has_batch && has_celltype) {
      batch_plots <- lapply(available_teachers, function(t) plot_list[[paste0(t, "_batch")]])
      cell_plots <- lapply(available_teachers, function(t) plot_list[[paste0(t, "_cell")]])

      row1 <- wrap_plots(batch_plots, nrow = 1)
      row2 <- wrap_plots(cell_plots, nrow = 1)

      p_combined <- row1 / row2 +
        plot_annotation(
          title = sprintf("Teacher Comparison - %s", SCENARIO_NAMES_SHORT[as.character(s)]),
          theme = theme(
            plot.title = element_text(face = "bold", hjust = 0.5, size = 14)
          )
        )

      width <- 2.5 * n_teachers + 1
      height <- 6

    } else if (has_batch) {
      batch_plots <- lapply(available_teachers, function(t) plot_list[[paste0(t, "_batch")]])
      p_combined <- wrap_plots(batch_plots, nrow = 1) +
        plot_annotation(
          title = sprintf("Teacher Comparison - %s", SCENARIO_NAMES_SHORT[as.character(s)]),
          theme = theme(
            plot.title = element_text(face = "bold", hjust = 0.5, size = 14)
          )
        )

      width <- 2.5 * n_teachers + 1
      height <- 3.5

    } else {
      cell_plots <- lapply(available_teachers, function(t) plot_list[[paste0(t, "_cell")]])
      p_combined <- wrap_plots(cell_plots, nrow = 1) +
        plot_annotation(
          title = sprintf("Teacher Comparison - %s", SCENARIO_NAMES_SHORT[as.character(s)]),
          theme = theme(
            plot.title = element_text(face = "bold", hjust = 0.5, size = 14)
          )
        )

      width <- 2.5 * n_teachers + 1
      height <- 3.5
    }

    save_plot(p_combined, sprintf("fig03_umap_scenario%d", s), width = width, height = height)
  }
}

message("Done!")
