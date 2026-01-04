# Figure 4: Teacher vs Student UMAP Comparison
# Side-by-side UMAP plots colored by batch and condition

source("00_setup.R")

# ============================================================
# Load Data
# ============================================================

scenarios <- get_available_scenarios()

# Load all UMAP data
all_umap <- map_dfr(scenarios, function(s) {
  load_umap(s) %>%
    mutate(
      scenario = s,
      batch = factor(batch)  # Convert batch to factor for discrete colors
    )
})

# ============================================================
# Helper function for UMAP plot
# ============================================================

plot_umap <- function(data, x_col, y_col, color_by, title, palette = NULL) {
  p <- ggplot(data, aes(x = .data[[x_col]], y = .data[[y_col]], color = .data[[color_by]])) +
    geom_point(size = 0.3, alpha = 0.5) +
    labs(
      title = title,
      x = "UMAP 1",
      y = "UMAP 2"
    ) +
    theme_benchmark() +
    theme(
      legend.position = "right",
      axis.text = element_blank(),
      axis.ticks = element_blank(),
      panel.grid = element_blank()
    ) +
    coord_fixed()

  if (!is.null(palette)) {
    p <- p + scale_color_manual(values = palette)
  } else {
    p <- p + scale_color_viridis_d()
  }

  return(p)
}

# ============================================================
# Figure 4A: Teacher vs Student by Batch (single scenario)
# ============================================================

# Use scenario1 as representative
demo_scenario <- "scenario1"
demo_data <- all_umap %>% filter(scenario == demo_scenario)

# Teacher UMAP - colored by batch
fig4a_teacher_batch <- plot_umap(
  demo_data, "teacher_umap1", "teacher_umap2", "batch",
  paste0("Teacher (", demo_scenario, ") - Batch"),
  palette = batch_palette
)

# Student UMAP - colored by batch
fig4a_student_batch <- plot_umap(
  demo_data, "student_umap1", "student_umap2", "batch",
  paste0("Student (", demo_scenario, ") - Batch"),
  palette = batch_palette
)

# Teacher UMAP - colored by condition
fig4a_teacher_cond <- plot_umap(
  demo_data, "teacher_umap1", "teacher_umap2", "condition",
  paste0("Teacher (", demo_scenario, ") - Condition"),
  palette = condition_colors
)

# Student UMAP - colored by condition
fig4a_student_cond <- plot_umap(
  demo_data, "student_umap1", "student_umap2", "condition",
  paste0("Student (", demo_scenario, ") - Condition"),
  palette = condition_colors
)

# Combine for scenario1
fig4a <- wrap_elements(
  (fig4a_teacher_batch | fig4a_student_batch) / (fig4a_teacher_cond | fig4a_student_cond) +
    plot_annotation(title = paste0("Scenario 1: Teacher vs Student Latent Space"))
)

# ============================================================
# Figure 4B: All scenarios - batch coloring (compact view)
# ============================================================

# Create compact UMAP for each scenario
create_scenario_umaps <- function(scenario_name, umap_data) {
  data <- umap_data %>% filter(scenario == scenario_name)

  p_teacher <- ggplot(data, aes(x = teacher_umap1, y = teacher_umap2, color = batch)) +
    geom_point(size = 0.2, alpha = 0.4) +
    scale_color_manual(values = batch_palette) +
    labs(title = "Teacher") +
    theme_void() +
    theme(
      plot.title = element_text(size = 8, hjust = 0.5),
      legend.position = "none"
    ) +
    coord_fixed()

  p_student <- ggplot(data, aes(x = student_umap1, y = student_umap2, color = batch)) +
    geom_point(size = 0.2, alpha = 0.4) +
    scale_color_manual(values = batch_palette) +
    labs(title = "Student") +
    theme_void() +
    theme(
      plot.title = element_text(size = 8, hjust = 0.5),
      legend.position = "none"
    ) +
    coord_fixed()

  (p_teacher | p_student) + plot_annotation(title = scenario_name)
}

# Generate for all scenarios
scenario_plots <- map(scenarios, ~ create_scenario_umaps(.x, all_umap))

# Combine all scenarios in a grid
fig4b <- wrap_elements(
  wrap_plots(scenario_plots, ncol = 3, nrow = 2) +
    plot_annotation(
      title = "All Scenarios: Teacher vs Student UMAP (Colored by Batch)",
      theme = theme(plot.title = element_text(size = 12, face = "bold"))
    )
)

# ============================================================
# Figure 4C: Batch mixing quantification
# ============================================================

# Load metrics for iLISI comparison
metrics <- load_metrics_long()

ilisi_data <- metrics %>%
  filter(grepl("iLISI", metric)) %>%
  mutate(
    model = ifelse(grepl("Teacher", metric), "Teacher", "Student"),
    scenario = factor(scenario, levels = paste0("scenario", 1:6))
  )

fig4c <- ggplot(ilisi_data, aes(x = scenario, y = value, fill = model)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.7), width = 0.6) +
  geom_text(
    aes(label = sprintf("%.2f", value)),
    position = position_dodge(width = 0.7),
    vjust = -0.3, size = 3
  ) +
  scale_fill_manual(values = model_colors) +
  scale_y_continuous(limits = c(0, 1.1), expand = c(0, 0)) +
  labs(
    title = "Batch Mixing (iLISI)",
    subtitle = "Higher = better batch mixing",
    x = "Scenario",
    y = "iLISI Score",
    fill = "Model"
  ) +
  theme_benchmark()

# ============================================================
# Combine final figure
# ============================================================

# Create layout
fig4_combined <- fig4a / fig4b / fig4c +
  plot_layout(heights = c(2, 2, 1)) +
  plot_annotation(
    title = "Figure 4: Teacher vs Student Latent Space Comparison",
    theme = theme(plot.title = element_text(size = 16, face = "bold"))
  )

# Save
save_figure(fig4_combined, "fig4_umap_comparison", width = 14, height = 18)

message("Figure 4 complete!")
