# ==============================================================================
# 05_gsea_nes_comparison.R - GSEA NES score comparison for COVID pathways
# ==============================================================================

source(here::here("benchmarks/3_RealData/figures/src/00_setup.R"))

message("Creating GSEA NES comparison...")

# ------------------------------------------------------------------------------
# Load GSEA results
# ------------------------------------------------------------------------------
gsea_results <- load_gsea_results()

if (is.null(gsea_results)) {
  stop("GSEA results not found. Run 01_run_gsea.py first.")
}

# Clean up pathway names
gsea_clean <- gsea_results %>%
  mutate(
    pathway = Term %>%
      str_replace_all("_", " ") %>%
      str_to_title() %>%
      str_replace("Hallmark ", "")
  )

# ------------------------------------------------------------------------------
# COVID-relevant pathways
# ------------------------------------------------------------------------------
COVID_PATHWAYS <- c(
  "Interferon Alpha Response",
  "Interferon Gamma Response",
  "Inflammatory Response",
  "Tnfa Signaling Via Nfkb",
  "Il6 Jak Stat3 Signaling",
  "Il2 Stat5 Signaling",
  "Complement",
  "Coagulation",
  "Hypoxia",
  "Apoptosis"
)

# Filter to COVID-relevant pathways
covid_gsea <- gsea_clean %>%
  filter(pathway %in% COVID_PATHWAYS)

# ------------------------------------------------------------------------------
# Table: NES comparison across methods (Monocyte)
# ------------------------------------------------------------------------------
mono_covid <- covid_gsea %>%
  filter(celltype == "Monocyte") %>%
  select(pathway, method_label, NES, `FDR q-val`) %>%
  mutate(
    sig = case_when(
      `FDR q-val` < 0.001 ~ "***",
      `FDR q-val` < 0.01 ~ "**",
      `FDR q-val` < 0.05 ~ "*",
      `FDR q-val` < 0.25 ~ ".",
      TRUE ~ ""
    ),
    NES_display = sprintf("%.2f%s", NES, sig)
  ) %>%
  select(pathway, method_label, NES_display, NES) %>%
  pivot_wider(
    names_from = method_label,
    values_from = c(NES_display, NES),
    names_sep = "_"
  ) %>%
  arrange(desc(abs(`NES_scDistill`)))

# Create comparison table
tbl_nes <- mono_covid %>%
  select(pathway, NES_display_Raw, NES_display_scDistill, NES_display_scVI) %>%
  gt() %>%
  tab_header(
    title = md("**COVID-19 Pathway Enrichment (GSEA)**"),
    subtitle = md("Monocyte — NES scores with significance")
  ) %>%
  cols_label(
    pathway = "Pathway",
    NES_display_Raw = "Raw",
    NES_display_scDistill = "scDistill",
    NES_display_scVI = "scVI"
  ) %>%
  tab_style(
    style = cell_text(weight = "bold", size = px(14)),
    locations = cells_body(columns = pathway)
  ) %>%
  tab_style(
    style = cell_text(size = px(14)),
    locations = cells_body(columns = c(NES_display_Raw, NES_display_scDistill, NES_display_scVI))
  ) %>%
  tab_style(
    style = cell_text(weight = "bold", size = px(14)),
    locations = cells_column_labels()
  ) %>%
  tab_source_note(
    source_note = md("*** FDR<0.001, ** FDR<0.01, * FDR<0.05, . FDR<0.25")
  ) %>%
  tab_source_note(
    source_note = md("NES > 0: Upregulated in COVID; NES < 0: Downregulated in COVID")
  ) %>%
  tab_options(
    table.font.size = px(13),
    heading.title.font.size = px(18),
    heading.subtitle.font.size = px(14)
  )

gtsave(tbl_nes, file.path(FIGURES_DIR, "table05_gsea_nes_monocyte.html"))
message("Saved: table05_gsea_nes_monocyte.html")

# ------------------------------------------------------------------------------
# Bar plot: NES comparison
# ------------------------------------------------------------------------------
plot_data <- covid_gsea %>%
  filter(celltype == "Monocyte") %>%
  filter(pathway %in% c("Interferon Alpha Response", "Interferon Gamma Response",
                        "Inflammatory Response", "Tnfa Signaling Via Nfkb")) %>%
  mutate(
    sig = `FDR q-val` < 0.05,
    pathway = factor(pathway, levels = rev(c(
      "Interferon Alpha Response", "Interferon Gamma Response",
      "Inflammatory Response", "Tnfa Signaling Via Nfkb"
    )))
  )

p_nes <- ggplot(plot_data, aes(x = pathway, y = NES, fill = method_label)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.7) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray50") +
  geom_text(aes(label = ifelse(sig, sprintf("%.1f*", NES), sprintf("%.1f", NES))),
            position = position_dodge(width = 0.8),
            hjust = ifelse(plot_data$NES > 0, -0.1, 1.1),
            size = 3.5) +
  coord_flip() +
  scale_fill_manual(values = METHOD_COLORS, name = NULL) +
  scale_y_continuous(limits = c(-0.5, max(plot_data$NES) * 1.2)) +
  labs(
    title = "COVID Pathway Enrichment (Monocyte)",
    subtitle = "GSEA Normalized Enrichment Score",
    x = NULL,
    y = "NES"
  ) +
  theme_covid() +
  theme(
    legend.position = "bottom",
    axis.text.y = element_text(size = 11),
    plot.title = element_text(size = 14, face = "bold")
  )

save_plot(p_nes, "fig05_gsea_nes_barplot", width = 9, height = 5)

# ------------------------------------------------------------------------------
# All celltypes heatmap (horizontal layout - pathway as facet)
# ------------------------------------------------------------------------------
heatmap_data <- covid_gsea %>%
  filter(pathway %in% c("Interferon Alpha Response", "Interferon Gamma Response",
                        "Inflammatory Response")) %>%
  mutate(
    celltype_label = CELLTYPE_LABELS[celltype],
    sig_label = case_when(
      `FDR q-val` < 0.05 ~ "*",
      TRUE ~ ""
    )
  )

p_heatmap <- ggplot(heatmap_data, aes(x = method_label, y = celltype_label, fill = NES)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.1f%s", NES, sig_label)), size = 3.5) +
  facet_wrap(~pathway, nrow = 1) +
  scale_fill_gradient2(low = "#4DBBD5", mid = "white", high = "#E64B35",
                       midpoint = 0, name = "NES") +
  labs(
    title = "COVID Pathway Enrichment Across Cell Types",
    x = NULL,
    y = NULL
  ) +
  theme_covid() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, size = 11),
    strip.text = element_text(size = 10, face = "bold"),
    legend.position = "right"
  )

save_plot(p_heatmap, "fig05b_gsea_heatmap", width = 12, height = 5)

# ------------------------------------------------------------------------------
# Vertical layout heatmap (pathway on Y-axis, celltype as facet - wide)
# ------------------------------------------------------------------------------
heatmap_data_v <- covid_gsea %>%
  filter(pathway %in% c("Interferon Alpha Response", "Interferon Gamma Response",
                        "Inflammatory Response", "Complement", "Tnfa Signaling Via Nfkb")) %>%
  mutate(
    celltype_label = CELLTYPE_LABELS[celltype],
    celltype_label = factor(celltype_label, levels = CELLTYPE_LABELS),
    pathway = factor(pathway, levels = rev(c(
      "Interferon Alpha Response", "Interferon Gamma Response",
      "Inflammatory Response", "Tnfa Signaling Via Nfkb", "Complement"
    ))),
    sig_label = case_when(
      `FDR q-val` < 0.05 ~ "*",
      TRUE ~ ""
    )
  )

p_heatmap_v <- ggplot(heatmap_data_v, aes(x = method_label, y = pathway, fill = NES)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.1f%s", NES, sig_label)), size = 3.5) +
  facet_wrap(~celltype_label, nrow = 1) +
  scale_fill_gradient2(low = "#4DBBD5", mid = "white", high = "#E64B35",
                       midpoint = 0, name = "NES",
                       na.value = "gray90") +
  labs(
    title = "COVID Pathway Enrichment by Cell Type",
    subtitle = "NES scores (* FDR < 0.05), gray = not detected",
    x = NULL,
    y = NULL
  ) +
  theme_covid() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, size = 10),
    axis.text.y = element_text(size = 10),
    strip.text = element_text(size = 11, face = "bold"),
    legend.position = "right",
    panel.spacing = unit(0.5, "lines")
  )

save_plot(p_heatmap_v, "fig05c_gsea_heatmap_wide", width = 14, height = 6)

# ------------------------------------------------------------------------------
# Tall vertical layout (celltypes stacked vertically)
# ------------------------------------------------------------------------------
heatmap_data_tall <- covid_gsea %>%
  filter(pathway %in% c("Interferon Alpha Response", "Interferon Gamma Response",
                        "Inflammatory Response", "Complement", "Tnfa Signaling Via Nfkb")) %>%
  mutate(
    celltype_label = CELLTYPE_LABELS[celltype],
    celltype_label = factor(celltype_label, levels = rev(CELLTYPE_LABELS)),
    pathway_short = case_when(
      pathway == "Interferon Alpha Response" ~ "IFN-α",
      pathway == "Interferon Gamma Response" ~ "IFN-γ",
      pathway == "Inflammatory Response" ~ "Inflammatory",
      pathway == "Tnfa Signaling Via Nfkb" ~ "TNF-α/NF-κB",
      pathway == "Complement" ~ "Complement",
      TRUE ~ pathway
    ),
    pathway_short = factor(pathway_short, levels = c(
      "IFN-α", "IFN-γ", "Inflammatory", "TNF-α/NF-κB", "Complement"
    )),
    sig_label = case_when(
      `FDR q-val` < 0.05 ~ "*",
      TRUE ~ ""
    )
  )

p_heatmap_tall <- ggplot(heatmap_data_tall, aes(x = pathway_short, y = method_label, fill = NES)) +
  geom_tile(color = "white", linewidth = 0.5) +
  geom_text(aes(label = sprintf("%.1f%s", NES, sig_label)), size = 3.5) +
  facet_wrap(~celltype_label, ncol = 1, strip.position = "right") +
  scale_fill_gradient2(low = "#4DBBD5", mid = "white", high = "#E64B35",
                       midpoint = 0, name = "NES",
                       na.value = "gray90") +
  labs(
    title = "COVID Pathway Enrichment",
    subtitle = "NES (* FDR < 0.05), gray = not detected",
    x = NULL,
    y = NULL
  ) +
  theme_covid() +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1, size = 11),
    axis.text.y = element_text(size = 11),
    strip.text.y = element_text(size = 11, face = "bold", angle = 0),
    strip.placement = "outside",
    legend.position = "bottom",
    panel.spacing = unit(0.3, "lines")
  )

save_plot(p_heatmap_tall, "fig05c_gsea_heatmap_vertical", width = 7, height = 10)

# ------------------------------------------------------------------------------
# Summary statistics
# ------------------------------------------------------------------------------
message("\n=== GSEA Summary (Monocyte, COVID pathways) ===")
summary_stats <- covid_gsea %>%
  filter(celltype == "Monocyte") %>%
  group_by(method_label) %>%
  summarize(
    mean_NES = mean(NES, na.rm = TRUE),
    n_sig = sum(`FDR q-val` < 0.05, na.rm = TRUE),
    n_total = n(),
    .groups = "drop"
  )
print(summary_stats)

message("\nDone!")
