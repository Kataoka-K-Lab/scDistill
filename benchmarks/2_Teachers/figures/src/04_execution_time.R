# ==============================================================================
# 04_execution_time.R - Execution time comparison for Teacher Ablation
# Style: Horizontal bars, sorted fastest to slowest, faceted by scenario
# ==============================================================================

source(here::here("benchmarks/2_Teachers/figures/src/00_setup.R"))

message("Creating execution time plots...")

# Load metrics (includes training_time)
metrics_df <- load_all_metrics()

# Prepare data - sort by time within each scenario
time_data <- metrics_df %>%
  select(scenario, teacher, teacher_label, training_time) %>%
  filter(!is.na(training_time)) %>%
  group_by(scenario) %>%
  arrange(training_time) %>%
  mutate(
    rank = row_number(),
    time_label = sprintf("%.1fs", training_time)
  ) %>%
  ungroup()

# Horizontal bar plot faceted by scenario
p1 <- ggplot(time_data, aes(x = training_time, y = reorder(teacher_label, -training_time), fill = teacher)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_text(aes(label = time_label), hjust = -0.1, size = 2.5) +
  facet_wrap(~ scenario, ncol = 3, scales = "free_x",
             labeller = labeller(scenario = SCENARIO_NAMES_SHORT)) +
  scale_fill_manual(values = TEACHER_COLORS) +
  labs(
    title = "Teacher Method Execution Time Comparison",
    subtitle = "scDistill Training Time (seconds)",
    x = "Execution Time (seconds)",
    y = NULL
  ) +
  theme_bw(base_size = 10) +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 14),
    plot.subtitle = element_text(hjust = 0.5, size = 11, color = "grey40"),
    strip.background = element_rect(fill = "grey95"),
    strip.text = element_text(face = "bold", size = 9),
    axis.text.y = element_text(size = 8),
    legend.position = "none",
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank()
  ) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.15)))

save_plot(p1, "fig04_execution_time", width = 14, height = 10)

# Summary bar plot across all scenarios
time_summary <- time_data %>%
  group_by(teacher, teacher_label) %>%
  summarize(
    mean_time = mean(training_time),
    sd_time = sd(training_time),
    .groups = "drop"
  ) %>%
  arrange(mean_time)

# Determine text color based on bar fill brightness
text_color_map <- c(
  "scdistill_harmony"   = "white",
  "scdistill_combat"    = "black",
  "scdistill_scanorama" = "white",
  "scdistill_fastmnn"   = "white",
  "scdistill_symphony"  = "black",
  "scdistill_liger"     = "black"
)
time_summary <- time_summary %>%
  mutate(text_color = text_color_map[teacher])

p2 <- ggplot(time_summary, aes(x = mean_time, y = reorder(teacher_label, -mean_time), fill = teacher)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_errorbarh(aes(xmin = pmax(0, mean_time - sd_time), xmax = mean_time + sd_time),
                 height = 0.3, color = "grey30") +
  geom_text(aes(label = sprintf("%.1fs", mean_time), color = text_color),
            x = 0, hjust = -0.1, size = 3.1, fontface = "bold") +
  scale_fill_manual(values = TEACHER_COLORS) +
  scale_color_identity() +
  labs(
    title = NULL,
    subtitle = NULL,
    x = "Execution Time (seconds)",
    y = NULL
  ) +
  theme_bw(base_size = 14) +
  theme(
    plot.title = element_text(face = "bold", hjust = 0.5, size = 16),
    plot.subtitle = element_text(hjust = 0.5, size = 13, color = "grey40"),
    axis.title = element_text(size = 14),
    axis.text = element_text(size = 12),
    legend.position = "none",
    panel.grid.major.y = element_blank(),
    panel.grid.minor = element_blank()
  ) +
  scale_x_continuous(expand = expansion(mult = c(0, 0.15)))

save_plot(p2, "fig04b_execution_time_summary", width = 10, height = 6)
ggsave(file.path(FIGURES_DIR, "main", "fig04b_execution_time_summary.pdf"),
       p2, width = fig_dim("fig3d")$w, height = fig_dim("fig3d")$h)
ggsave(file.path(FIGURES_DIR, "main", "fig04b_execution_time_summary.png"),
       p2, width = fig_dim("fig3d")$w, height = fig_dim("fig3d")$h, dpi = fig_dim("fig3d")$dpi)
message("Saved: main/fig04b_execution_time_summary.pdf/png")

# Boxplot version removed - replaced with bar chart style matching 1_Method_Comparison

message("Done!")
