#!/usr/bin/env Rscript
# ==============================================================================
# Figure 2: Teacher comparison - individual panels
# ==============================================================================

source(here::here("benchmarks/2_Teachers/figures/src/00_setup.R"))

OUTPUT_DIR <- here::here("visualization/figures/main")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

save_fig <- function(p, name, w, h) {
  ggsave(file.path(OUTPUT_DIR, paste0(name, ".pdf")), p, width = w, height = h)
  ggsave(file.path(OUTPUT_DIR, paste0(name, ".png")), p, width = w, height = h, dpi = 600)
  message("Saved: ", name)
}

# ==============================================================================
# Fig 2a: Teacher dotplot
# ==============================================================================
message("Fig 2a: dotplot...")

records <- list()
for (scenario in SCENARIOS) {
  csv_path <- file.path(RESULTS_DIR, paste0("scenario", scenario), "benchmark_summary.csv")
  if (file.exists(csv_path)) {
    data <- read_csv(csv_path, show_col_types = FALSE) %>% mutate(scenario = scenario)
    records[[length(records) + 1]] <- data
  }
}
df <- bind_rows(records) %>%
  filter(method %in% TEACHERS) %>%
  select(scenario, method, de_f1, batch_correction, bio_conservation)

teacher_order <- c("Harmony", "ComBat", "Scanorama", "FastMNN", "Symphony", "LIGER")
df <- df %>%
  mutate(teacher_label = TEACHER_LABELS[method],
         teacher_label = factor(teacher_label, levels = teacher_order))

scenario_colors <- c(
  "S1" = "#E64B35", "S2" = "#4DBBD5", "S3" = "#00A087",
  "S4" = "#3C5488", "S5" = "#F39B7F", "S6" = "#8491B4"
)

df_long <- df %>%
  pivot_longer(cols = c(de_f1, batch_correction, bio_conservation),
               names_to = "metric", values_to = "value") %>%
  mutate(
    metric_label = case_when(
      metric == "de_f1" ~ "Covariate DE (F1)",
      metric == "batch_correction" ~ "Batch Correction",
      metric == "bio_conservation" ~ "Bio Conservation"
    ),
    metric_label = factor(metric_label, levels = c(
      "Covariate DE (F1)", "Batch Correction", "Bio Conservation"
    )),
    scenario_label = paste0("S", scenario),
    scenario_label = factor(scenario_label, levels = names(scenario_colors))
  )

overall_mean <- df_long %>%
  group_by(metric_label) %>%
  summarise(baseline = mean(value, na.rm = TRUE), .groups = "drop")

p_dotplot <- ggplot(df_long, aes(x = value, y = teacher_label)) +
  geom_vline(data = overall_mean, aes(xintercept = baseline),
             linetype = "dashed", color = "gray50", linewidth = 0.5) +
  geom_point(aes(color = scenario_label), size = 3, alpha = 0.85,
             position = position_jitter(height = 0.15, width = 0, seed = 42), na.rm = TRUE) +
  facet_wrap(~ metric_label, scales = "free_x", nrow = 1) +
  scale_color_manual(values = scenario_colors, name = "Scenario") +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
  scale_y_discrete(limits = rev) +
  labs(x = "Score", y = NULL) +
  theme_bw(base_size = 15) +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_line(color = "gray90", linewidth = 0.3),
    strip.background = element_rect(fill = "grey95", color = NA),
    strip.text = element_text(size = 14, face = "bold"),
    legend.position = "bottom",
    legend.text = element_text(size = 12),
    legend.title = element_text(size = 13, face = "bold"),
    axis.text = element_text(size = 13),
    axis.title = element_text(size = 14)
  ) +
  guides(color = guide_legend(nrow = 1))

save_fig(p_dotplot, "fig2a_teacher_dotplot", 10, 4.5)

# ==============================================================================
# Fig 2b: By batch effect
# ==============================================================================
message("Fig 2b: grid by batch effect...")

grid_metrics <- load_grid_metrics()

teacher_display_colors <- setNames(
  c("#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4"),
  c("Harmony", "ComBat", "Scanorama", "FastMNN", "Symphony", "LIGER")
)
metric_names <- c("de_f1" = "DE F1", "batch_correction" = "Batch Correction", "bio_conservation" = "Bio Conservation")
metric_levels <- c("DE F1", "Batch Correction", "Bio Conservation")

batch_summary <- grid_metrics %>%
  group_by(teacher_label, batch_effect) %>%
  summarise(across(c(de_f1, batch_correction, bio_conservation), ~mean(.x, na.rm = TRUE)), .groups = "drop") %>%
  pivot_longer(cols = c(de_f1, batch_correction, bio_conservation), names_to = "metric", values_to = "value") %>%
  mutate(metric_label = factor(metric_names[metric], levels = metric_levels),
         batch_effect = factor(batch_effect, levels = BATCH_LEVELS))

p_batch <- ggplot(batch_summary, aes(x = batch_effect, y = value,
                                      color = teacher_label, group = teacher_label)) +
  geom_line(linewidth = 1.2) + geom_point(size = 3.5) +
  facet_wrap(~ metric_label, nrow = 1) +
  scale_color_manual(values = teacher_display_colors, name = "Teacher") +
  scale_y_continuous(limits = c(0, 1)) +
  labs(x = "Batch Effect Strength", y = "Score") +
  theme_bw(base_size = 14) +
  theme(panel.grid.minor = element_blank(),
        strip.background = element_rect(fill = "grey95", color = NA),
        strip.text = element_text(face = "bold", size = 13),
        legend.position = "bottom",
        axis.text = element_text(size = 12))

save_fig(p_batch, "fig2b_grid_batch", 10, 4.5)

# ==============================================================================
# Fig 2c: By bio effect
# ==============================================================================
message("Fig 2c: grid by bio effect...")

bio_summary <- grid_metrics %>%
  group_by(teacher_label, bio_effect) %>%
  summarise(across(c(de_f1, batch_correction, bio_conservation), ~mean(.x, na.rm = TRUE)), .groups = "drop") %>%
  pivot_longer(cols = c(de_f1, batch_correction, bio_conservation), names_to = "metric", values_to = "value") %>%
  mutate(metric_label = factor(metric_names[metric], levels = metric_levels),
         bio_effect = factor(bio_effect, levels = BIO_LEVELS))

p_bio <- ggplot(bio_summary, aes(x = bio_effect, y = value,
                                  color = teacher_label, group = teacher_label)) +
  geom_line(linewidth = 1.2) + geom_point(size = 3.5) +
  facet_wrap(~ metric_label, nrow = 1) +
  scale_color_manual(values = teacher_display_colors, name = "Teacher") +
  scale_y_continuous(limits = c(0, 1)) +
  labs(x = "Biological Effect Strength", y = "Score") +
  theme_bw(base_size = 14) +
  theme(panel.grid.minor = element_blank(),
        strip.background = element_rect(fill = "grey95", color = NA),
        strip.text = element_text(face = "bold", size = 13),
        legend.position = "bottom",
        axis.text = element_text(size = 12))

save_fig(p_bio, "fig2c_grid_bio", 10, 4.5)

message("Done: Fig 2")
