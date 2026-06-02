# Supplementary Information: scDistill（日本語版）

> **注記（2026-05 更新）**: 投稿用の正式な Supplementary Information は
> `article/supplementary.tex`（コンパイル可能・英語キャプション）に移行しました。
> 図は初出順に再番号付けされ（旧トピック別番号とは異なる）、冗長パネルは削除済みです。
> 本ファイルは初期計画の記録であり、番号は最新の `supplementary.tex` を参照してください。
> 新番号: S1=スケーラビリティ, S2=シミュレーション拡張, S3=ハイパラ感度,
> S4=3×3グリッド, S5=教師アブレーション, S6=COVID拡張, S7=COVIDパスウェイ,
> S8=老化(保留), S9=NB vs MSE。

Nature Methods 投稿向け Supplementary 資料の最終構成。
本文（results.tex / discussion.tex）の参照と実在パネルが一致するように設計し、
意味的に重複していたパネルは削除、フォントは全パネル 16 pt 以上に統一済み。

未生成項目（[Pending] 印）は別途データ依存で、対応する指示ファイル
（`benchmarks/4_Aging/INSTRUCTIONS.md` 等）に従って後日追加する。

---

## Supplementary Tables

**Supplementary Table 1: 全実験のデータセット概要**

- シミュレーション: シナリオ名（S1–S6 + 3×3 グリッド S8–S16）、バッチ数、バッチあたり細胞数、HVG 数、バッチ効果の強さ、生物学的シグナルの強さ、ノイズモデル。
- COVID-19: Stephenson et al.（EGAS00001005465）、Wilk et al.（GSE150728）のサンプル数、細胞数、使用した細胞種、前処理手順。
- 老化アトラス: 各スタディの GEO アクセッション、スタディごとの細胞数、年齢群（young / old）、内皮細胞のフィルタリング基準。
- スケーラビリティ実験: 計算環境（CPU/GPU、メモリ、ソフトウェアバージョン）、各データセットサイズ（10K–1M）のランタイム・ピークメモリ。

**Supplementary Table 2: 全手法のハイパーパラメータ設定**

- scDistill: 隠れ層数、ユニット数、潜在次元、ドロップアウト率、バッチ埋め込み次元、学習率、バッチサイズ、early stopping patience、教師法固有のパラメータ（例: Harmony の適応的 theta）。
- scVI / scANVI / scDisInFact: デフォルトから変更したパラメータ。
- 埋め込みベース手法: Harmony, FastMNN, LIGER, Symphony, BBKNN で使用したパラメータ。

**Supplementary Table 3: シミュレーション実験の全ベンチマーク結果**

- 全 9 手法 × 6 シナリオ × 4 主要メトリクス（Covariate DE F1, Cell-type Marker F1, Batch Correction, Bio Conservation）。
- 個別サブメトリクススコア（iLISI, kBET, graph connectivity, PCR comparison, NMI, ARI, silhouette label, cLISI, isolated label）。

**Supplementary Table 4: 3×3 バッチ–生物学グリッドの全結果**

- 全教師 × 9 グリッド条件（3 段階のバッチ強度 × 3 段階の生物学的シグナル強度）× 4 メトリクス。

**Supplementary Table 5: COVID-19 DE 解析結果**

- 細胞種ごと・手法ごとの DE 遺伝子の全リスト（遺伝子名、log2FC、p 値、調整済み p 値）。
- リコール評価に使用した既知 COVID-19 応答遺伝子のキュレーションリストと文献ソース（references.bib にリンク済み）。

**Supplementary Table 6: 検証済み老化マーカー（108 遺伝子）** [Pending]

- 遺伝子名、支持するスタディ数、変動方向（上昇 / 下降）、各スタディの調整済み p 値、平均 log2FC。

**Supplementary Table 7: パスウェイエンリッチメント結果**

- COVID-19: 全 GO Hallmark エンリッチメント（パスウェイ、遺伝子数、FDR、エンリッチメントスコア）。
- 老化: GSEA（パスウェイ、NES、p 値、FDR）。 [老化分は Pending]

**Supplementary Table 8: 全手法のスケーラビリティ**

- 9 手法 × データセットサイズ（10K / 50K / 100K / 500K / 1M）× ランタイム・ピーク GPU/CPU メモリ。

---

## Supplementary Figures

### Supplementary Figure 1 — シミュレーションベンチマーク（拡張）

メイン Figure 2 を補完するためのデータ。

- **a.** `figS1_submetrics_heatmap.pdf` — 全 10 手法の Batch correction submetrics（iLISI, kBET, graph connectivity, PCR comparison）と Biological conservation submetrics（NMI, ARI, silhouette label, cLISI, isolated label）のヒートマップ（6 シナリオ平均）。
- **b.** `figS1_execution_time.pdf` — 9 手法 × 6 シナリオの実行時間。学習・補正・評価の合計秒数。
- **c.** `figS1_batch_correction_sweep.pdf` — バッチ強度を変えたとき（バイオ強度=中）の Batch correction スコア、および バイオ強度を変えたとき（バッチ強度=中）の Batch correction スコア。
- **d.** `figS1_bio_conservation_sweep.pdf` — 上記と同じ条件での Bio conservation スコア。

> 旧 `figS1_submetrics_per_scenario` は (a) のヒートマップで完全に代替できるため削除。
> 旧 `figS1c_umap_scenario*` / `figS1d_lfc_scatter` / `figS1e_execution_time` は再設計済み。
> UMAP の per-scenario 比較は計算コストが大きく、Nature Methods supplement の追加要請に応じて別途オンライン supplement として提供する方針。

---

### Supplementary Figure 2 — 3×3 バッチ–生物学グリッド（教師ごと）

- `figS2_grid_full_results.pdf` — 6 教師 × 9 条件（3×3 grid） × 4 メトリクス（DE F1 / Batch correction / Bio conservation / Total）を 2×2 の統合パネルで表示。本文の Figure 3b–c が示す傾向を全グリッドに拡張。

> 旧 `figS2_de_f1_grid` / `figS2_batch_correction_grid` / `figS2_bio_conservation_grid` / `figS2_total_grid` は統合パネル `figS2_grid_full_results` に内包されるため削除済み。

---

### Supplementary Figure 3 — 教師アブレーション × シナリオ詳細

- **a.** `figS3_teacher_scenario_heatmap.pdf` — 6 教師 × 6 シナリオ × 3 メトリクスのヒートマップ。
- **b.** `figS3_teacher_trend.pdf` — 教師ごとのシナリオ越しトレンド（折れ線、3 メトリクス）。

> 旧 `figS3_teacher_per_scenario` のバー版はヒートマップで代替できるため削除。

---

### Supplementary Figure 4 — COVID-19 ケーススタディ拡張

- **a.** `figS4_umap_by_celltype.pdf` — 5 手法の UMAP、細胞種カラー。
- **b.** `figS4_umap_by_study.pdf` — 5 手法の UMAP、スタディカラー（バッチ効果視覚化）。
- **c.** `figS4_umap_by_condition.pdf` — 5 手法の UMAP、COVID vs Healthy カラー。
- **d.** `figS4_covid_gene_ranks.pdf` — 既知 COVID 遺伝子の −log10(FDR) 分布（5 手法 × 5 細胞種、median を crossbar）。
- **e.** `figS4_fp_rate.pdf` — Null DEG False positive rate（Wilk vs Stephenson 同条件比較、5 手法 × B/CD4+T/CD8+T + 平均）。
- **f.** `figS4_topk_recovery.pdf` — 細胞種別 Top-K リカバリ曲線（5 手法 × 5 細胞種）。
- **g.** `figS4_recall_vs_fp_celltype.pdf` — 細胞種別の Recall × FP 散布図（5 手法 × 共通 3 細胞種）。

> 旧 `figS_umap_combined` / `figS_topk_recovery_avg` / `figS_recall_vs_fp`（平均）はメイン Fig 4a・図 d–g で代替可能なため削除。 Volcano プロットとベン図は計画段階の名残で実装されておらず、上記の `figS4_covid_gene_ranks` と `figS4_recall_vs_fp_celltype` がより情報密度の高い置換えとなる。

---

### Supplementary Figure 5 — COVID-19 パスウェイ検証拡張

- **a.** `figS5_gsea_extended_nes.pdf` — 文献キュレート COVID パスウェイ 16 種 × 5 細胞種 × 3 手法（Raw / scDistill / scVI）の NES ヒートマップ。`*` は FDR < 0.25 を示す。
- **b.** `figS5_covid_pathway_comparison.pdf` — 上記をメソッド軸に集約した dot plot（color = mean NES, size = # cell types, shape = significance）。
- **c.** `figS5_pathway_counts.pdf` — 細胞種・手法別の有意 Hallmark パスウェイ数。

文献リファレンス（references.bib に追加済み）: Blanco-Melo et al., Cell, 2020; Hadjadj et al., Science, 2020; Del Valle et al., Nat Med, 2020; Silvin et al., Cell Host Microbe, 2020; Gaebler et al., Nature, 2021; Turner et al., Nature, 2021; Mehta et al., Lancet, 2020; Rodriguez et al., Cell Rep Med, 2020; Karki et al., Cell, 2021.

---

### Supplementary Figure 6 — 老化アトラス拡張 [Pending]

`benchmarks/4_Aging/INSTRUCTIONS.md` に従って生成する。期待される 6 パネル:

- **a.** `figS6A_forest_extra.pdf` — メイン Fig 5b の 8 遺伝子以外の検証済み老化マーカーの forest plot。
- **b.** `figS6B_umap_age.pdf` / `figS6B_umap_study.pdf` — 5 手法 × 年齢群 / スタディの UMAP。
- **c.** `figS6C_composition.pdf` — スタディ × 年齢群 × 細胞種の組成棒グラフ。
- **d.** `figS6D_pathway_counts.pdf` — 5 手法の有意老化パスウェイ数。
- **e.** `figS6E_marker_heatmap.pdf` — 108 マーカーのスタディ間再現性ヒートマップ。
- **f.** `figS6F_topk_aging.pdf` — 老化マーカーの Top-K リカバリ曲線。

---

### Supplementary Figure 7 — ハイパーパラメータ感度

- `figS7_hyperparameter_sensitivity.pdf` — 隠れユニット数（64/128/256/512）、エンコーダ/デコーダ層数（1/2/3/4）、ドロップアウト率（0/0.1/0.2/0.3）、PCA 次元（20/30/50/100）に対する DE F1 / Batch correction / Bio conservation。Default 構成（破線）も同時に表示。

---

### Supplementary Figure 8 — NB vs MSE 再構成損失比較

- **a.** `figS8_nb_vs_mse.pdf` (上段) — シミュレーション S1–S6 における scDistill の Covariate DE F1 を MSE と NB で比較。NB モードでも本文の主張（高 DE F1）が保持されることを示す。
- **b.** `figS8_nb_vs_mse.pdf` (下段) — 同条件での学習時間比較。NB は MSE より重いが、scenario あたり 1 分未満の差。

生成スクリプト: `benchmarks/6_Scalability/src/run_nb_vs_mse.py` → `figures/src/S02_nb_vs_mse.R`。

---

### Supplementary Figure 9 — スケーラビリティ（COVID PBMC サブサンプル）

- **a.** `figS9_scalability.pdf` (左) — Harmony / scVI / scDistill の runtime（log-log）。サイズ 5K / 10K / 25K / 50K の COVID サブサンプル。
- **b.** `figS9_scalability.pdf` (右) — 同条件でのピークメモリ（CPU RSS、GPU 不在環境のため CPU 表示）。

生成スクリプト: `benchmarks/6_Scalability/src/run_scalability_sweep.py` → `figures/src/S01_scalability.R`。CUDA が利用可能な環境では `peak_gpu_mib` の値が記録される。Nature Methods 投稿時には、GPU 環境で 100K–1M の追加点を測って再生成することを推奨。

---

## Supplementary Notes

**Supplementary Note 1: Negative Binomial 尤度の数学的詳細**

- NB 損失関数の完全な導出。
- Poisson および Zero-Inflated NB 分布との関係。
- 分散パラメータの推定と初期化。

**Supplementary Note 2: Harmony 教師の適応的 theta 推定**

- バッチ間 PCA 重心距離を用いた theta パラメータ設定。
- theta がバッチ補正の強さに与える影響。

**Supplementary Note 3: 評価メトリクスの定義**

- Batch correction / Biological conservation の各サブメトリクスの完全な数学的定義（scib-metrics ベース）。
- DE F1 / Cell-type Marker F1 で用いる LFC 閾値選択（Youden 's J）の手順。
- Signal-to-noise ratio の定義。

**Supplementary Note 4: Pseudobulk DE 解析プロトコル**

- 細胞→サンプル集約 (≥5 cell threshold)、Wilcoxon / DESeq2 の使い分け、共変量ハンドリング。
- メソッド別の DE 出力（confidence score / FDR）と Pseudobulk の組み合わせ方法。

**Supplementary Note 5: シミュレーション scDesign3 パラメータ表** [Pending]

- S1–S6 と 3×3 グリッド S8–S16 の全パラメータ（バッチ数、細胞数、HVG 数、ノイズ係数、共変量設計、サンプル数）。
- 再現可能性のため YAML 設定ファイルとして付録予定。

**Supplementary Note 6: 老化マーカーキュレーションの判定基準** [Pending]

- 「≥2 独立スタディで FDR < 0.05」基準の根拠。
- 候補遺伝子の手動再評価プロセス、除外基準。

---

## Supplementary 準備チェックリスト

完了済み:

- [x] Sup Fig 1 (a–d) の再生成（フォント拡大、`figS1_*` プレフィックス統一）
- [x] Sup Fig 2 の冗長パネル削除と統合
- [x] Sup Fig 3 のバー版削除
- [x] Sup Fig 4 (a–g) の整理と命名統一（`figS4_*` プレフィックス）
- [x] Sup Fig 5 (a–c) のフォント拡大と layout 修正
- [x] Sup Fig 7 のフォント拡大とデフォルト値のマーキング修正
- [x] Sup Fig 8（NB vs MSE）の生成と article 配置
- [x] Sup Fig 9（スケーラビリティ）の生成と article 配置
- [x] 老化アトラス（Sup Fig 6）の生成指示ファイル `benchmarks/4_Aging/INSTRUCTIONS.md`

未完了:

- [ ] Sup Fig 6 の実行（aging データを `benchmarks/4_Aging/data/aging/` に配置後）
- [ ] Sup Fig 9 を GPU 環境で 100K–1M 細胞まで拡張して再生成
- [ ] Sup Table 1 / 5 / 6 / 7 / 8 の CSV→PDF/Word 化（解析ノートブックから自動生成スクリプト整備）
- [ ] Sup Note 1–4 の完全執筆（既存原稿のセクション統合）
- [ ] Sup Note 5–6 の Pending 分の執筆
- [ ] 本文（results.tex / discussion.tex）の Sup Fig 6 参照を `% TODO` から差し替え
- [ ] 本文の Sup Fig 8 / 9 への参照を追加
- [ ] Nature Methods Supplementary Information ガイドラインに従った最終フォーマット
