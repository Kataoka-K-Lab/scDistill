# Figure 5: Before/After Comparison
# Raw → Teacher → Student transformation visualization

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
# Figure 5A: Single Scenario Deep Dive (3-stage comparison)
# ============================================================

# Use scenario1 as representative
demo_scenario <- "scenario1"
demo_data <- all_umap %>% filter(scenario == demo_scenario)

# Helper for individual UMAP
plot_stage_umap <- function(data, x_col, y_col, title, batch_col = "batch",
                            condition_col = "condition") {
  ggplot(data, aes(x = .data[[x_col]], y = .data[[y_col]],
                   color = .data[[batch_col]], shape = .data[[condition_col]])) +
    geom_point(size = 0.8, alpha = 0.6) +
    scale_color_manual(values = batch_palette, name = "Batch") +
    scale_shape_manual(values = c("control" = 16, "treated" = 17), name = "Condition") +
    labs(title = title, x = "UMAP 1", y = "UMAP 2") +
    theme_void() +
    theme(
      plot.title = element_text(size = 12, face = "bold", hjust = 0.5),
      legend.position = "none"
    ) +
    coord_fixed()
}

# Raw UMAP
fig5_raw <- plot_stage_umap(
  demo_data, "raw_umap1", "raw_umap2",
  "Raw (Before Integration)"
)

# Teacher UMAP
fig5_teacher <- plot_stage_umap(
  demo_data, "teacher_umap1", "teacher_umap2",
  "Teacher Latent Space"
)

# Student UMAP
fig5_student <- plot_stage_umap(
  demo_data, "student_umap1", "student_umap2",
  "Student Latent Space"
)

# Create arrow annotations
arrow_plot <- function() {
  ggplot() +
    annotate("segment", x = 0.2, xend = 0.8, y = 0.5, yend = 0.5,
             arrow = arrow(length = unit(0.3, "cm")),
             size = 1.5, color = "gray40") +
    xlim(0, 1) + ylim(0, 1) +
    theme_void()
}

arrow1 <- arrow_plot()
arrow2 <- arrow_plot()

# Combine single scenario view
fig5a <- (fig5_raw | arrow1 | fig5_teacher | arrow2 | fig5_student) +
  plot_layout(widths = c(3, 1, 3, 1, 3)) +
  plot_annotation(
    title = paste0("Scenario 1: Batch Effect Removal Process"),
    subtitle = "Colors = Batch, Shapes = Condition (circle = control, triangle = treated)"
  )

# ============================================================
# Figure 5B: All Scenarios - Compact Before/After
# ============================================================

create_scenario_before_after <- function(scenario_name, umap_data) {
  data <- umap_data %>% filter(scenario == scenario_name)

  p_raw <- ggplot(data, aes(x = raw_umap1, y = raw_umap2, color = batch)) +
    geom_point(size = 0.15, alpha = 0.5) +
    scale_color_manual(values = batch_palette) +
    labs(title = "Raw") +
    theme_void() +
    theme(
      plot.title = element_text(size = 7, hjust = 0.5),
      legend.position = "none"
    ) +
    coord_fixed()

  p_student <- ggplot(data, aes(x = student_umap1, y = student_umap2, color = batch)) +
    geom_point(size = 0.15, alpha = 0.5) +
    scale_color_manual(values = batch_palette) +
    labs(title = "Student") +
    theme_void() +
    theme(
      plot.title = element_text(size = 7, hjust = 0.5),
      legend.position = "none"
    ) +
    coord_fixed()

  wrap_elements(
    (p_raw | p_student) +
      plot_annotation(title = scenario_name,
                      theme = theme(plot.title = element_text(size = 9, face = "bold")))
  )
}

scenario_ba_plots <- map(scenarios, ~ create_scenario_before_after(.x, all_umap))

# Combine all scenarios
fig5b <- wrap_plots(scenario_ba_plots, ncol = 3, nrow = 2) +
  plot_annotation(
    title = "All Scenarios: Raw vs Student Latent Space",
    subtitle = "Colored by batch - observe batch mixing improvement"
  )

# ============================================================
# Figure 5C: Condition Preservation Check
# ============================================================

# Show that condition separation is maintained
create_condition_check <- function(scenario_name, umap_data) {
  data <- umap_data %>% filter(scenario == scenario_name)

  p_raw <- ggplot(data, aes(x = raw_umap1, y = raw_umap2, color = condition)) +
    geom_point(size = 0.2, alpha = 0.5) +
    scale_color_manual(values = condition_colors) +
    labs(title = "Raw") +
    theme_void() +
    theme(
      plot.title = element_text(size = 7, hjust = 0.5),
      legend.position = "none"
    ) +
    coord_fixed()

  p_student <- ggplot(data, aes(x = student_umap1, y = student_umap2, color = condition)) +
    geom_point(size = 0.2, alpha = 0.5) +
    scale_color_manual(values = condition_colors) +
    labs(title = "Student") +
    theme_void() +
    theme(
      plot.title = element_text(size = 7, hjust = 0.5),
      legend.position = "none"
    ) +
    coord_fixed()

  wrap_elements(
    (p_raw | p_student) +
      plot_annotation(title = scenario_name,
                      theme = theme(plot.title = element_text(size = 9, face = "bold")))
  )
}

scenario_cond_plots <- map(scenarios, ~ create_condition_check(.x, all_umap))

fig5c <- wrap_plots(scenario_cond_plots, ncol = 3, nrow = 2) +
  plot_annotation(
    title = "Condition Preservation: Raw vs Student",
    subtitle = "Blue = Control, Red = Treated - condition separation should be maintained"
  )

# ============================================================
# Figure 5D: Quantitative Summary
# ============================================================

# Load metrics for integration scores
metrics <- load_metrics_long()

# Extract key before/after metrics
integration_metrics <- metrics %>%
  filter(grepl("iLISI|Silhouette Batch", metric)) %>%
  mutate(
    model = case_when(
      grepl("Teacher", metric) ~ "Teacher",
      grepl("Student", metric) ~ "Student",
      TRUE ~ "Raw"
    ),
    metric_type = case_when(
      grepl("iLISI", metric) ~ "iLISI (Batch Mixing)",
      grepl("Silhouette Batch", metric) ~ "Silhouette Batch",
      TRUE ~ metric
    ),
    scenario = factor(scenario, levels = paste0("scenario", 1:6))
  )

fig5d <- ggplot(integration_metrics, aes(x = scenario, y = value, fill = model)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.8), width = 0.7) +
  facet_wrap(~metric_type, scales = "free_y") +
  scale_fill_manual(values = c("Teacher" = "#3498db", "Student" = "#e74c3c")) +
  labs(
    title = "Batch Integration Improvement",
    subtitle = "Higher iLISI = better batch mixing",
    x = "Scenario",
    y = "Score",
    fill = "Model"
  ) +
  theme_benchmark() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

# ============================================================
# Combine Final Figure
# ============================================================

# Layout:
# Row 1: Single scenario deep dive (Raw → Teacher → Student)
# Row 2: All scenarios before/after (batch)
# Row 3: All scenarios condition preservation + quantitative

fig5_combined <- fig5a / fig5b / (fig5c | fig5d) +
  plot_layout(heights = c(1.5, 2, 2)) +
  plot_annotation(
    title = "Figure 5: Why scDistill Works - Batch Effect Removal with Condition Preservation",
    theme = theme(plot.title = element_text(size = 16, face = "bold"))
  )

# Save
save_figure(fig5_combined, "fig5_before_after", width = 16, height = 20)

message("Figure 5 complete!")
