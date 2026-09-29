# ==============================================================================
# 11_de_comparison_dotplot.R - Method Comparison Dotplot (Native DE only)
# ==============================================================================
#
# Dotplot comparing all batch correction methods across multiple metrics.
# Each method uses its own native DE detection approach.
#
# Usage:
#   Rscript benchmarks/1_Method_Comparison/figures/src/11_de_comparison_dotplot.R
#
# Output:
#   benchmarks/1_Method_Comparison/figures/fig11_de_comparison_dotplot.pdf/png
#   benchmarks/1_Method_Comparison/figures/fig11b_de_comparison_dotplot_2x2.pdf/png
#
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

# ------------------------------------------------------------------------------
# Load Data
# ------------------------------------------------------------------------------

# 1. Load benchmark results for all methods (scenarios 1-6)
load_benchmark_results <- function() {
  records <- list()
  for (scenario in 1:6) {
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

# Target methods
target_methods <- c("raw", "scdistill", "scvi", "scanvi", "scdisinfact",
                    "scgen", "fastmnn", "harmonypy", "bbknn", "liger", "symphony")

df <- df_all %>%
  filter(method %in% target_methods) %>%
  select(scenario, method, de_f1, batch_correction, bio_conservation)

# 2. Load Bio Detection data (bio_f1)
bio_data_path <- file.path(FIGURES_DIR, "data", "bio_detection.csv")
if (file.exists(bio_data_path)) {
  df_bio <- read_csv(bio_data_path, show_col_types = FALSE) %>%
    select(scenario, method, bio_f1)
  df <- df %>% left_join(df_bio, by = c("scenario", "method"))
  message("Loaded bio_detection.csv")
} else {
  df <- df %>% mutate(bio_f1 = NA_real_)
  message("bio_detection.csv not found, skipping Bio Detection metric")
}

# ------------------------------------------------------------------------------
# Method Labels and Ordering
# ------------------------------------------------------------------------------

method_label_map <- c(
  "raw" = "Raw (no correction)",
  "scdistill" = "scDistill",
  "scvi" = "scVI",
  "scanvi" = "scANVI",
  "scdisinfact" = "scDisInFact",
  "scgen" = "scGen",
  "fastmnn" = "FastMNN",
  "harmonypy" = "Harmony",
  "bbknn" = "BBKNN",
  "liger" = "LIGER",
  "symphony" = "Symphony"
)

method_order <- c(
  "Raw (no correction)",
  "scDistill",
  "scVI",
  "scANVI",
  "scDisInFact",
  "scGen",
  "FastMNN",
  "Harmony",
  "BBKNN",
  "LIGER",
  "Symphony"
)

df <- df %>%
  mutate(
    method_label = method_label_map[method],
    method_label = factor(method_label, levels = method_order),
    method_type = case_when(
      method == "raw" ~ "Baseline",
      method %in% c("fastmnn", "harmonypy", "bbknn", "liger", "symphony") ~ "Non-VAE",
      method %in% c("scvi", "scanvi", "scdisinfact", "scdistill", "scgen") ~ "VAE",
      TRUE ~ "Other"
    )
  )

message("Loaded ", nrow(df), " records")
message("Methods: ", paste(unique(df$method_label), collapse = ", "))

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
  select(scenario, method_label, method_type, de_f1, bio_f1, batch_correction, bio_conservation) %>%
  pivot_longer(
    cols = c(de_f1, bio_f1, batch_correction, bio_conservation),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric_label = case_when(
      metric == "de_f1" ~ "Covariate DE (F1)",
      metric == "bio_f1" ~ "Cell-type Marker (F1)",
      metric == "batch_correction" ~ "Batch Correction",
      metric == "bio_conservation" ~ "Bio Conservation",
      TRUE ~ metric
    ),
    metric_label = factor(metric_label, levels = c(
      "Covariate DE (F1)",
      "Cell-type Marker (F1)",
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
# Compute Raw baseline for reference lines
# ------------------------------------------------------------------------------

raw_baseline <- df_long %>%
  filter(method_label == "Raw (no correction)") %>%
  group_by(metric_label) %>%
  summarise(baseline = mean(value, na.rm = TRUE), .groups = "drop")

message("\nRaw baseline values:")
print(raw_baseline)

# ------------------------------------------------------------------------------
# Create Dotplot (1x4 horizontal layout)
# ------------------------------------------------------------------------------

create_dotplot <- function(facet_nrow = 1) {
  ggplot(df_long, aes(x = value, y = method_label)) +
    # Reference line at Raw's mean
    geom_vline(
      data = raw_baseline,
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
      caption = paste(
        "DE: FDR < 0.05, |LFC| >= 0.2. Bio: FDR < 0.05, |LFC| >= 0.5. Dashed lines = Raw baseline.",
        "Embedding/graph-based methods (FastMNN, Harmony, BBKNN, LIGER, Symphony) do not",
        "produce corrected expression; not evaluated on DE/marker metrics.",
        sep = "\n"
      )
    ) +
    # Theme
    theme_bw(base_size = 14) +
    theme(
      panel.grid.minor = element_blank(),
      panel.grid.major.y = element_line(color = "gray90", linewidth = 0.3),
      strip.background = element_rect(fill = "grey95", color = NA),
      strip.text = element_text(size = 11, face = "bold"),
      legend.position = "bottom",
      legend.box = "horizontal",
      legend.text = element_text(size = 10),
      legend.title = element_text(size = 11, face = "bold"),
      plot.caption = element_text(hjust = 0, size = 8, color = "gray40"),
      axis.text = element_text(size = 11),
      axis.title = element_text(size = 12)
    ) +
    guides(color = guide_legend(nrow = 2))
}

# 1x4 layout
p <- create_dotplot(facet_nrow = 1)

ggsave(
  file.path(FIGURES_DIR, "fig11_de_comparison_dotplot.pdf"),
  p, width = fig_dim("fig2a")$w, height = fig_dim("fig2a")$h
)
ggsave(
  file.path(FIGURES_DIR, "fig11_de_comparison_dotplot.png"),
  p, width = fig_dim("fig2a")$w, height = fig_dim("fig2a")$h, dpi = fig_dim("fig2a")$dpi
)
message("Saved: fig11_de_comparison_dotplot.pdf/png")

# 2x2 layout
p_2x2 <- create_dotplot(facet_nrow = 2)

ggsave(
  file.path(FIGURES_DIR, "fig11b_de_comparison_dotplot_2x2.pdf"),
  p_2x2, width = 10, height = 8
)
ggsave(
  file.path(FIGURES_DIR, "fig11b_de_comparison_dotplot_2x2.png"),
  p_2x2, width = 10, height = 8, dpi = 600
)
message("Saved: fig11b_de_comparison_dotplot_2x2.pdf/png")

# ==============================================================================
# Summary Statistics
# ==============================================================================

summary_stats <- df %>%
  group_by(method_label) %>%
  summarise(
    de_f1_mean = mean(de_f1, na.rm = TRUE),
    de_f1_sd = sd(de_f1, na.rm = TRUE),
    bio_f1_mean = mean(bio_f1, na.rm = TRUE),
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
