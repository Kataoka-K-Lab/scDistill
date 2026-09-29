# ==============================================================================
# 08_dotplot.R - Teacher Comparison Dotplot
# ==============================================================================
#
# Dotplot comparing scDistill with different teacher methods across metrics.
# Y-axis shows teacher methods, colored dots represent scenarios.
#
# Usage:
#   Rscript benchmarks/2_Teachers/figures/src/08_dotplot.R
#
# Output:
#   benchmarks/2_Teachers/figures/fig08_dotplot.pdf/png
#   benchmarks/2_Teachers/figures/fig08b_dotplot_2x2.pdf/png
#
# ==============================================================================

source(here::here("benchmarks/2_Teachers/figures/src/00_setup.R"))

# ------------------------------------------------------------------------------
# Load Data
# ------------------------------------------------------------------------------

# Load benchmark results for scenarios 1-6
load_benchmark_results <- function() {
  records <- list()
  for (scenario in SCENARIOS) {
    csv_path <- file.path(RESULTS_DIR, paste0("scenario", scenario), "benchmark_summary.csv")
    if (file.exists(csv_path)) {
      data <- read_csv(csv_path, show_col_types = FALSE) %>%
        mutate(scenario = scenario)
      records[[length(records) + 1]] <- data
    }
  }
  bind_rows(records)
}

df_all <- load_benchmark_results()

df <- df_all %>%
  filter(method %in% TEACHERS) %>%
  select(scenario, method, de_f1, batch_correction, bio_conservation)

message("Loaded ", nrow(df), " records")
message("Teachers: ", paste(unique(df$method), collapse = ", "))

# ------------------------------------------------------------------------------
# Teacher Labels and Ordering
# ------------------------------------------------------------------------------

teacher_order <- c(
  "Harmony",
  "ComBat",
  "Scanorama",
  "FastMNN",
  "Symphony",
  "LIGER"
)

df <- df %>%
  mutate(
    teacher_label = TEACHER_LABELS[method],
    teacher_label = factor(teacher_label, levels = teacher_order)
  )

# ------------------------------------------------------------------------------
# Scenario Colors
# ------------------------------------------------------------------------------

scenario_colors <- c(
  "S1: Balanced" = "#E64B35",
  "S2: Multi-covariate" = "#4DBBD5",
  "S3: Imbalanced" = "#00A087",
  "S4: Weak conf." = "#3C5488",
  "S5: Strong conf." = "#F39B7F",
  "S6: ZINB" = "#8491B4"
)

# ------------------------------------------------------------------------------
# Convert to Long Format
# ------------------------------------------------------------------------------

df_long <- df %>%
  select(scenario, teacher_label, de_f1, batch_correction, bio_conservation) %>%
  pivot_longer(
    cols = c(de_f1, batch_correction, bio_conservation),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = case_when(
      metric == "de_f1" ~ "Covariate DE (F1)",
      metric == "batch_correction" ~ "Batch Correction",
      metric == "bio_conservation" ~ "Bio Conservation",
      TRUE ~ metric
    ),
    metric_label = factor(metric_label, levels = c(
      "Covariate DE (F1)",
      "Batch Correction",
      "Bio Conservation"
    )),
    scenario_label = case_when(
      scenario == 1 ~ "S1: Balanced",
      scenario == 2 ~ "S2: Multi-covariate",
      scenario == 3 ~ "S3: Imbalanced",
      scenario == 4 ~ "S4: Weak conf.",
      scenario == 5 ~ "S5: Strong conf.",
      scenario == 6 ~ "S6: ZINB",
      TRUE ~ paste0("S", scenario)
    ),
    scenario_label = factor(scenario_label, levels = names(scenario_colors))
  )

# ------------------------------------------------------------------------------
# Compute mean baseline for reference lines
# ------------------------------------------------------------------------------

overall_mean <- df_long %>%
  group_by(metric_label) %>%
  summarise(baseline = mean(value, na.rm = TRUE), .groups = "drop")

message("\nOverall mean values:")
print(overall_mean)

# ------------------------------------------------------------------------------
# Create Dotplot
# ------------------------------------------------------------------------------

create_dotplot <- function(facet_nrow = 1) {
  ggplot(df_long, aes(x = value, y = teacher_label)) +
    # Reference line at overall mean
    geom_vline(
      data = overall_mean,
      aes(xintercept = baseline),
      linetype = "dashed", color = "gray50", linewidth = 0.5
    ) +
    # Points for each scenario
    geom_point(
      aes(color = scenario_label),
      size = 2.5,
      alpha = 0.85,
      position = position_jitter(height = 0.15, width = 0, seed = 42),
      na.rm = TRUE
    ) +
    # Facet by metric
    facet_wrap(~ metric_label, scales = "free_x", nrow = facet_nrow) +
    # Scales
    scale_color_manual(values = scenario_colors, name = "Scenario") +
    scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
    scale_y_discrete(limits = rev) +
    # Labels
    labs(
      x = "Score",
      y = NULL,
      caption = "DE: FDR < 0.05, |LFC| >= 0.2. Dashed lines = overall mean."
    ) +
    # Theme
    theme_bw(base_size = 16) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major.y = element_line(color = "gray90", linewidth = 0.3),
      strip.background = element_rect(fill = "grey95", color = NA),
      strip.text = element_text(size = 15, face = "bold"),
      legend.position = "bottom",
      legend.box = "horizontal",
      legend.text = element_text(size = 12),
      legend.title = element_text(size = 13, face = "bold"),
      plot.caption = element_text(hjust = 0, size = 10, color = "gray40"),
      axis.text = element_text(size = 13),
      axis.title = element_text(size = 14)
    ) +
    guides(color = guide_legend(nrow = 2))
}

# 1x3 layout
p <- create_dotplot(facet_nrow = 1)

ggsave(
  file.path(FIGURES_DIR, "fig08_dotplot.pdf"),
  p, width = fig_dim("fig3a")$w, height = fig_dim("fig3a")$h
)
ggsave(
  file.path(FIGURES_DIR, "fig08_dotplot.png"),
  p, width = fig_dim("fig3a")$w, height = fig_dim("fig3a")$h, dpi = fig_dim("fig3a")$dpi
)
message("Saved: fig08_dotplot.pdf/png")

# 2x2 layout (3 metrics in 2x2 grid, one cell empty)
p_2x2 <- create_dotplot(facet_nrow = 2)

ggsave(
  file.path(FIGURES_DIR, "fig08b_dotplot_2x2.pdf"),
  p_2x2, width = 9, height = 6
)
ggsave(
  file.path(FIGURES_DIR, "fig08b_dotplot_2x2.png"),
  p_2x2, width = 9, height = 6, dpi = 600
)
message("Saved: fig08b_dotplot_2x2.pdf/png")

# ==============================================================================
# Summary Statistics
# ==============================================================================

summary_stats <- df %>%
  group_by(teacher_label) %>%
  summarise(
    de_f1_mean = mean(de_f1, na.rm = TRUE),
    de_f1_sd = sd(de_f1, na.rm = TRUE),
    batch_mean = mean(batch_correction, na.rm = TRUE),
    bio_mean = mean(bio_conservation, na.rm = TRUE),
    n = n(),
    .groups = "drop"
  ) %>%
  arrange(desc(de_f1_mean))

message("\n", paste(rep("=", 60), collapse = ""))
message("Summary Statistics (ordered by DE F1 mean)")
message(paste(rep("=", 60), collapse = ""))
print(summary_stats)

message("\nDone!")
