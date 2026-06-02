# ==============================================================================
# 07_plot_fp_rate.R
# Plot Null DEG False Positive Rate (5 methods, averaged across celltypes)
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

OUT_DIR <- file.path(FIGURES_DIR, "main")
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

# Load data
message("Loading null DEG data...")
df <- read_csv(
  file.path(RESULTS_DIR, "null_deg_unified", "null_deg_unified.csv"),
  show_col_types = FALSE
)

# Average across celltypes per method
df_avg <- df %>%
  group_by(method) %>%
  summarise(
    mean_fp = mean(pct_fp),
    se_fp = sd(pct_fp) / sqrt(n()),
    .groups = "drop"
  ) %>%
  mutate(
    method_label = case_when(
      method == "raw" ~ "Raw",
      method == "scdistill" ~ "scDistill",
      method == "scvi" ~ "scVI",
      method == "scanvi" ~ "scANVI",
      method == "scdisinfact" ~ "scDisInFact",
      TRUE ~ METHOD_LABELS[method]
    )
  )

# Use METHOD_LABELS if direct match exists
df_avg <- df_avg %>%
  mutate(method_label = ifelse(method_label %in% names(METHOD_COLORS),
                                method_label, method))

METHOD_PLOT_ORDER <- c("Raw", "scDistill", "scVI", "scANVI", "scDisInFact")
df_avg <- df_avg %>%
  mutate(method_label = factor(method_label, levels = METHOD_PLOT_ORDER))

message("FP Rate (averaged across celltypes):")
print(df_avg)

# Create plot
p <- ggplot(df_avg, aes(x = method_label, y = mean_fp, fill = method_label)) +
  geom_col(alpha = 0.9, width = 0.7) +
  geom_errorbar(aes(ymin = mean_fp - se_fp, ymax = mean_fp + se_fp),
                width = 0.2, linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.1f%%", mean_fp)),
            vjust = -0.8, size = 4.5, fontface = "bold") +
  scale_fill_manual(values = METHOD_COLORS) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(
    title = "Null DEG False Positive",
    subtitle = "Healthy (Wilk) vs Healthy (Stephenson)\nDE: pseudobulk DESeq2, FDR<0.05 & |LFC|\u22650.5",
    x = NULL,
    y = "False Positive Rate (%)"
  ) +
  theme_bw(base_size = 14) +
  theme(
    legend.position = "none",
    plot.title = element_text(face = "bold", size = 16),
    plot.subtitle = element_text(size = 10, color = "gray40"),
    axis.title = element_text(size = 13),
    axis.text = element_text(size = 12),
    axis.text.x = element_text(face = "bold", angle = 35, hjust = 1),
    panel.grid.major.x = element_blank(),
    panel.grid.minor = element_blank()
  )

ggsave(file.path(OUT_DIR, "fig02_false_positive_rate.pdf"), p,
       width = 4, height = 4.5)
ggsave(file.path(OUT_DIR, "fig02_false_positive_rate.png"), p,
       width = 4, height = 4.5, dpi = 600)
message("Saved: fig02_false_positive_rate.pdf/png")

message("\nDone!")
