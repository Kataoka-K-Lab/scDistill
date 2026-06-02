# Fix Plan — 残課題（最終投稿前）

> 老化アトラスは完成済み（Fig 5 a–d、Supp Fig 8 a–d、Table S2/S8）。本ファイルは
> 最終 Nature Methods 査読耐性レビュー後の**残課題**に更新した。多くの本文・図・表・
> 参照は対応済み（下記「対応済み」参照）。

## A. 著者対応が必須（当方では埋められない）
- [ ] **資金情報**: `main.tex` Acknowledgments の `[funding agencies ...]` を実際の助成番号で記入。
- [ ] **Zenodo DOI**: `main.tex` Code Availability の `zenodo.XXXXXXX` を受理時に実DOIへ。
- [ ] **Nature Portfolio Reporting Summary**: 投稿時にフォーム記入・添付（.tex変更不要）。
- [ ] **ORCID**: 投稿システムで著者メタデータに入力（最低限 corresponding author）。
- [ ] **CRediT ロール確認**: `main.tex` の草案ロールを各著者が確認。

## B. 査読対応で要判断（科学的フレーミングに関わる — 著者決定）
- [x] **scGen の扱い**: 方針決定 = **含めない**。scGen はシミュレーションで DE F1 = 0.9491
      （scDistill 0.9556 に次ぐ2位）だが実データ比較から除外。原稿で言及しない方針のため、
      先に追加した `lotfollahi2019scgen` 参照は**削除済み**。
      > 留意: 査読者が scGen 不在を指摘した場合は (a) Methods の比較手法・Fig 2a に追加して
      > 実データでも評価、または (b) 「scGen はシミュレーション DE F1 ≈ 0.95 で他の深層生成
      > モデルと同等だったが、条件ラベルを学習入力に要する条件付きVAEで教師なし実データ比較の
      > 主対象から外した」旨を1文追加、で対応可能（その時点で再判断）。
- [ ] **covariate-modeling との直接比較**: Discussion は Nguyen et al. の「batchを共変量に」
      推奨を反論するが、Raw baseline は共変量設計ではない。→ 識別可能性に基づく理論的議論
      である旨と「head-to-head 未実施」を明記する caveat を**追加済み**（L49）。さらに
      強化するなら、共変量モデル DE（DESeq2 ~ batch + condition）をシミュレーション/COVID で
      実走し、均衡時は同等・交絡時は破綻を実証すると盤石（任意）。

## C. 図の修正（ユーザー対応中 — 老化図の生成元がリポジトリ外）
- [ ] **赤緑色覚問題（major, ユーザー対応中）**: Fig 5a（Age: young=緑/old=赤）と
      Supp Fig 8c（組成）が赤緑配色で ~8% の読者が判別不能。Nature Methods のカラー
      アクセシビリティ規約に抵触。老化図の実生成スクリプトはリポジトリ外。
      → 老化パイプラインで Age 配色を色覚安全な対に（例: Okabe–Ito young=`#E69F00` 橙 /
      old=`#0072B2` 青）変更して Fig 5a・Supp Fig 8c を再生成。**ユーザーが対応予定**。
- [ ] **カテゴリ凡例の近似色（minor）**: Fig 5a の Study 凡例（12色）/ Fig 4c の cell-type
      凡例（15色）に近似色。Fig 4c は `04_plot_umap.R` で高分離パレットに調整可。
- [ ] **Fig 5c のラベル「prec 7%」 vs 本文「6.6%」（nit）**: 図ラベルを 6.6% に揃えるか
      キャプションに丸め注記（老化図再生成時にユーザー対応）。

## D. その他の不一致・文章（対応済み）
- [x] Abstract の「keeping false positives low」を削除し、低FP+高recall を COVID に、
      老化を signal-recovery として提示（過剰一般化の解消）。
- [x] 推論時の reference-batch 選択感度を Discussion に追記。
- [x] 評価した teacher は全て線形/PCA系である旨（非線形teacher未検証）を Discussion に追記。
- [x] decoder「denoising」寄与を batch除去から分離していない点を明示（Discussion L16）。
- [ ] **Supp Fig 初出順が非昇順** [1,2,5,9,3,4,6,7,8]: S5(teacher)/S9(NB)を S5強交絡の
      文脈で前方参照するため。文脈上は妥当で、厳密昇順には再番号付けが必要だが、本文・SI
      の同時編集中でリスクが高く、編集者修正レベルのため**保留**（要判断）。

---

## 対応済み（参考）
- 老化アトラス全体（Fig 5、Supp Fig 8、Table S2/S8）— ユーザー実装、完成。
- Supplementary Table を新8体系に再番号付け、本文と整合。
- **A4**: Table S1 スケーラビリティを5手法（+scANVI/scDisInFact）で再生成、キャプション更新。
- **A3**: COVID curated 遺伝子–出典リスト `TableS6_curated_covid_genes.csv` を生成。
- **参照**: 全33件の書誌を Web 照合・検証（すべて正確）。curated遺伝子の出典記述を
  「9論文は文献的基盤、遺伝子ごとの実出典は Table S6 のPubMed ID」と正確化（methods.tex:151）。
- **過剰主張**: Discussion の specificity 主張をベンチマーク別トレードオフに修正（L25–31）。
- **統計の対称性**: 老化 top-K で Raw が K≈400 まで scDistill 同等以上にランクする点を
  results・Supp Fig 8d キャプションに明記（scDisInFact 否定の論理を Raw にも対称適用）。
- **新規性**: Intro の「end-to-end が達成不可」を識別可能性の機構で限定（L19）。
- **限界**: PCA bottleneck の希少細胞型への影響を Discussion 限界2に追記。
- fig2a 図注（Non-VAE→Embedding/graph-based）、fig3b/c 軸ラベル、fig4c UMAP ラベル、
  fig4d Average行表記、fig1b 4手法化、Supp Fig 1 5手法化 等は対応済み。
