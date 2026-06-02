#!/usr/bin/env Rscript
# ==============================================================================
# Figure 1: Simulation Benchmark - individual panels
# ==============================================================================

source(here::here("benchmarks/1_Method_Comparison/figures/src/00_setup.R"))

OUTPUT_DIR <- here::here("visualization/figures/main")
dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)

save_fig <- function(p, name, w, h) {
  ggsave(file.path(OUTPUT_DIR, paste0(name, ".pdf")), p, width = w, height = h)
  ggsave(file.path(OUTPUT_DIR, paste0(name, ".png")), p, width = w, height = h, dpi = 600)
  message("Saved: ", name)
}

# ==============================================================================
# Fig 1a: Dotplot 2x2
# ==============================================================================
message("Fig 1a: dotplot...")

records <- list()
for (scenario in 1:6) {
  csv_path <- file.path(RESULTS_DIR, paste0("scenario", scenario), "benchmark_summary.csv")
  if (file.exists(csv_path)) {
    data <- read_csv(csv_path, show_col_types = FALSE) %>% mutate(scenario = scenario)
    records[[length(records) + 1]] <- data
  }
}
df <- bind_rows(records)

target_methods <- c("raw", "scdistill", "scvi", "scanvi", "scdisinfact",
                    "scgen", "fastmnn", "harmonypy", "bbknn", "liger", "symphony")
df <- df %>%
  filter(method %in% target_methods) %>%
  select(scenario, method, de_f1, batch_correction, bio_conservation)

bio_data_path <- file.path(FIGURES_DIR, "data", "bio_detection.csv")
if (file.exists(bio_data_path)) {
  df_bio <- read_csv(bio_data_path, show_col_types = FALSE) %>% select(scenario, method, bio_f1)
  df <- df %>% left_join(df_bio, by = c("scenario", "method"))
} else {
  df <- df %>% mutate(bio_f1 = NA_real_)
}

method_label_map <- c(
  "raw" = "Raw", "scdistill" = "scDistill", "scvi" = "scVI",
  "scanvi" = "scANVI", "scdisinfact" = "scDisInFact",
  "scgen" = "scGen", "fastmnn" = "FastMNN", "harmonypy" = "Harmony",
  "bbknn" = "BBKNN", "liger" = "LIGER", "symphony" = "Symphony"
)
method_order <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact",
                  "scGen", "FastMNN", "Harmony", "BBKNN", "LIGER", "Symphony")

df <- df %>%
  mutate(method_label = method_label_map[method],
         method_label = factor(method_label, levels = method_order))

scenario_colors <- c(
  "S1" = "#E64B35", "S2" = "#4DBBD5", "S3" = "#00A087",
  "S4" = "#3C5488", "S5" = "#F39B7F", "S6" = "#8491B4"
)

df_long <- df %>%
  pivot_longer(cols = c(de_f1, bio_f1, batch_correction, bio_conservation),
               names_to = "metric", values_to = "value") %>%
  mutate(
    metric_label = case_when(
      metric == "de_f1" ~ "Covariate DE (F1)",
      metric == "bio_f1" ~ "Cell-type Marker (F1)",
      metric == "batch_correction" ~ "Batch Correction",
      metric == "bio_conservation" ~ "Bio Conservation"
    ),
    metric_label = factor(metric_label, levels = c(
      "Covariate DE (F1)", "Cell-type Marker (F1)", "Batch Correction", "Bio Conservation"
    )),
    scenario_label = paste0("S", scenario),
    scenario_label = factor(scenario_label, levels = names(scenario_colors))
  )

raw_baseline <- df_long %>%
  filter(method_label == "Raw") %>%
  group_by(metric_label) %>%
  summarise(baseline = mean(value, na.rm = TRUE), .groups = "drop")

p_dotplot <- ggplot(df_long, aes(x = value, y = method_label)) +
  geom_vline(data = raw_baseline, aes(xintercept = baseline),
             linetype = "dashed", color = "gray50", linewidth = 0.5) +
  geom_point(aes(color = scenario_label), size = 2.5, alpha = 0.85,
             position = position_jitter(height = 0.15, width = 0, seed = 42), na.rm = TRUE) +
  facet_wrap(~ metric_label, scales = "free_x", nrow = 1) +
  scale_color_manual(values = scenario_colors, name = "Scenario") +
  scale_x_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
  scale_y_discrete(limits = rev) +
  labs(x = "Score", y = NULL) +
  theme_bw(base_size = 14) +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_line(color = "gray90", linewidth = 0.3),
    strip.background = element_rect(fill = "grey95", color = NA),
    strip.text = element_text(size = 13, face = "bold"),
    legend.position = "bottom",
    legend.text = element_text(size = 11),
    legend.title = element_text(size = 12, face = "bold"),
    axis.text = element_text(size = 12),
    axis.title = element_text(size = 13)
  ) +
  guides(color = guide_legend(nrow = 1))

save_fig(p_dotplot, "fig1a_dotplot", 13, 3.5)

# ==============================================================================
# Fig 1b: DE F1 Sweep
# ==============================================================================
message("Fig 1b: DE F1 sweep...")

grid_records <- list()
for (scenario in c(8, GRID_SCENARIOS)) {
  for (method in METHODS) {
    mp <- file.path(RESULTS_DIR, paste0("scenario", scenario), method, "metrics", "metrics.json")
    if (file.exists(mp)) {
      data <- fromJSON(mp)
      metrics <- lapply(data$metrics, function(x) if (is.null(x)) NA else x)
      metrics$scenario <- scenario; metrics$method <- method
      metrics$method_label <- METHOD_LABELS[method]
      grid_records[[length(grid_records) + 1]] <- as_tibble(metrics)
    }
  }
}
grid_metrics <- bind_rows(grid_records) %>%
  left_join(GRID_SCENARIO_INFO, by = "scenario") %>%
  mutate(batch_strength = factor(batch_strength, levels = c("weak", "medium", "strong")),
         bio_strength = factor(bio_strength, levels = c("weak", "medium", "strong")))

de_data <- grid_metrics %>%
  filter(method %in% DE_METHODS, !is.na(de_f1)) %>%
  mutate(method_label = factor(method_label, levels = METHOD_LABELS[DE_METHODS]))
de_colors <- setNames(METHOD_COLORS[DE_METHODS], METHOD_LABELS[DE_METHODS])

p_batch <- ggplot(de_data %>% filter(bio_strength == "medium"),
                  aes(x = batch_strength, y = de_f1, color = method_label, group = method_label)) +
  geom_line(linewidth = 1.2) + geom_point(size = 3.5) +
  scale_color_manual(values = de_colors, name = "Method") +
  scale_y_continuous(limits = c(0, 1)) +
  labs(x = "Batch Effect Strength", y = "DE F1 Score",
       title = "DE F1 vs Batch Strength", subtitle = "Bio signal fixed at Medium") +
  theme_bw(base_size = 14) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5),
        plot.subtitle = element_text(hjust = 0.5, size = 11),
        panel.grid.minor = element_blank(), legend.position = "right")

p_bio <- ggplot(de_data %>% filter(batch_strength == "medium"),
                aes(x = bio_strength, y = de_f1, color = method_label, group = method_label)) +
  geom_line(linewidth = 1.2) + geom_point(size = 3.5) +
  scale_color_manual(values = de_colors, name = "Method") +
  scale_y_continuous(limits = c(0, 1)) +
  labs(x = "Biological Signal Strength", y = "DE F1 Score",
       title = "DE F1 vs Bio Signal", subtitle = "Batch effect fixed at Medium") +
  theme_bw(base_size = 14) +
  theme(plot.title = element_text(face = "bold", hjust = 0.5),
        plot.subtitle = element_text(hjust = 0.5, size = 11),
        panel.grid.minor = element_blank(), legend.position = "right")

p_sweep <- (p_batch | p_bio) +
  plot_layout(guides = "collect") & theme(legend.position = "bottom")

save_fig(p_sweep, "fig1b_de_f1_sweep", 10, 4.5)

# ==============================================================================
# Fig 1c: Confidence Density with S/N
# ==============================================================================
message("Fig 1c: confidence density...")

DATA_DIR_5 <- here::here("benchmarks/5_Method_Digging/data")
RESULTS_DIR_1 <- here::here("benchmarks/1_Method_Comparison/results/scenario1")
gene_info <- read_csv(file.path(DATA_DIR_5, "gene_info.csv"), show_col_types = FALSE)
true_de_genes <- gene_info %>% filter(is_de) %>% pull(gene)

all_de <- bind_rows(
  read_csv(file.path(RESULTS_DIR_1, "scvi", "de_results.csv"), show_col_types = FALSE) %>%
    mutate(method = "scVI", true_de = gene %in% true_de_genes, confidence = proba_de),
  read_csv(file.path(RESULTS_DIR_1, "scanvi", "de_results.csv"), show_col_types = FALSE) %>%
    mutate(method = "scANVI", true_de = gene %in% true_de_genes, confidence = proba_de),
  read_csv(file.path(RESULTS_DIR_1, "scdisinfact", "de_results.csv"), show_col_types = FALSE) %>%
    mutate(method = "scDisInFact", true_de = gene %in% true_de_genes, confidence = gene_score),
  read_csv(file.path(RESULTS_DIR_1, "scdistill", "de_results.csv"), show_col_types = FALSE) %>%
    mutate(method = "scDistill", true_de = gene %in% true_de_genes, confidence = 1 - fdr)
) %>%
  select(gene, method, confidence, true_de) %>%
  mutate(method = factor(method, levels = c("scVI", "scANVI", "scDisInFact", "scDistill")),
         de_status = ifelse(true_de, "True DE", "Non-DE"))

snr_stats <- all_de %>%
  group_by(method, de_status) %>%
  summarise(m = mean(confidence, na.rm = TRUE), s = sd(confidence, na.rm = TRUE), .groups = "drop") %>%
  pivot_wider(names_from = de_status, values_from = c(m, s)) %>%
  mutate(snr = (`m_True DE` - `m_Non-DE`) / sqrt((`s_True DE`^2 + `s_Non-DE`^2) / 2))

method_colors_c <- c("scVI" = "#4DBBD5", "scANVI" = "#00A087",
                      "scDisInFact" = "#3C5488", "scDistill" = "#E64535")

make_dens <- function(m, xlab) {
  ggplot(all_de %>% filter(method == m), aes(x = confidence, fill = de_status, color = de_status)) +
    geom_density(alpha = 0.5, linewidth = 0.6) +
    scale_fill_manual(values = c("True DE" = "#E64535", "Non-DE" = "gray60"), name = "") +
    scale_color_manual(values = c("True DE" = "#E64535", "Non-DE" = "gray40"), name = "") +
    labs(title = m, x = xlab, y = "Density") +
    theme_bw(base_size = 13) +
    theme(legend.position = "bottom",
          plot.title = element_text(face = "bold", hjust = 0.5, size = 13)) +
    scale_x_continuous(limits = c(0, 1), breaks = c(0, 0.5, 1)) +
    scale_y_continuous(expand = expansion(mult = c(0, 0.05)))
}

p_snr <- ggplot(snr_stats, aes(x = method, y = snr, fill = method)) +
  geom_col(width = 0.7) +
  geom_text(aes(label = sprintf("%.2f", snr)), vjust = -0.3, size = 4.5, fontface = "bold") +
  scale_fill_manual(values = method_colors_c) +
  labs(x = NULL, y = "S/N Ratio", title = "S/N Ratio") +
  theme_bw(base_size = 13) +
  theme(legend.position = "none",
        plot.title = element_text(face = "bold", hjust = 0.5, size = 13),
        axis.text.x = element_text(angle = 45, hjust = 1, size = 11)) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15)))

p_density <- wrap_plots(
  make_dens("scVI", "proba_de"), make_dens("scANVI", "proba_de"),
  make_dens("scDisInFact", "gene_score"), make_dens("scDistill", "1 - FDR"), p_snr,
  nrow = 1, widths = c(1, 1, 1, 1, 0.8)
) + plot_layout(guides = "collect") & theme(legend.position = "bottom")

save_fig(p_density, "fig1c_confidence_density", 14, 4)

message("Done: Fig 1")
