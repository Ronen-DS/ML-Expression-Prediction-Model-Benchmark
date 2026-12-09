# ML-Expression-Prediction-Model-Benchmark

### Pathway-level evaluation of models that predict gene expression

**If only a few patients can get full RNA-seq, is it better to analyse them directly, or to
train a model on them and predict everyone else?**

Many models output gene expression: they predict a full transcriptome (~20,000 genes) from
something cheaper or easier to obtain, such as a gene panel or a DNA methylome. Gene-by-gene accuracy (e.g. correlation between
predicted and measured values) doesn't show whether the *biology* survives the prediction.
This repository evaluates a model at the **pathway level**:

1. Compute how strongly every gene is linked to patient **survival** (c-index).
2. Rank the genes and run **direction-aware preranked GSEA**.
3. Check which expression profile best recovers the survival pathways of new (test) patients,
   with the same direction (UP/DOWN), when the model is trained on **20 patients** or on the
   **full** training set. Agreement is measured as recall, precision and F1.

The framework is **model-agnostic**: any model that outputs a *samples × genes* expression
matrix can be evaluated. The included example model predicts the full transcriptome from a
**small gene panel**.

### Methods & skills

* **Supervised regression:** a multi-output Ridge model predicts the whole transcriptome from a
  small gene panel
* **Cross-validation:** 6 folds, with the small training set drawn 5 times at random per fold
* **Learning curve:** performance with 20 training patients compared with the full training set
* **Model evaluation:** precision, recall and F1 against measured expression (the reference)
* **Survival analysis:** a per-gene Harrell's concordance index (c-index)
* **Pathway analysis:** direction-aware preranked GSEA, plus how often each pathway recurs
  across replicates
* **Reproducible pipeline:** command-line scripts, fixed random seeds and a synthetic-data demo

![Pipeline scheme](docs/pipeline_scheme.svg)

---

## 1. The example model: from a small panel to the full transcriptome

Full RNA-seq is expensive, so in practice only a few patients may get it. A small **gene panel**
(a few hundred to ~1,000 genes, in the spirit of the L1000 "landmark genes") is cheap, so
every patient can have it.

```
panel expression (input)  ──►  multi-output regression head  ──►  expression of all other genes (output)
```

* **Input:** expression of the panel genes for one patient.
* **Output:** predicted expression of every other gene for that patient.
* **Model:** a multi-output Ridge regression (`build_cindex_table.py`). Each predicted gene has
  its own weight vector over the panel genes, and all genes are fitted together.

The **panel genes are excluded** from the evaluation. They are model input, not predictions,
and including them would give the predictions an unfair advantage.

## 2. The split: 6 folds

The patients of each group are split into **6 equal folds**. Each fold is the test set once:

* **Replicate k:** test on **fold k**.
* **Training patients** come **only from the other 5 folds**: a random **20** of them, or
  **all** of them ("full"). Within a fold, the 20 are a subset of the full training set.
* So every patient is tested exactly once, the 6 test sets never overlap, and the training
  patients never overlap the test fold.
* **Repeated draws.** One random 20 could be lucky or unlucky. So for every fold, the 20 are
  drawn **5 times** (`--draws`), each time a new random set from the other 5 folds. Each draw
  goes through the whole analysis on its own: its own model, its own predicted expression,
  c-indexes, GSEA and agreement. Only the final results are averaged (see section 5); the
  predicted expression itself is never averaged. "Full" always uses every training patient,
  so it needs only one draw.

## 3. Three expression profiles

For each gene, the **c-index** measures how well its expression orders patients by survival.
It's like a rank correlation, but it handles censored patients (those still alive at the end of
follow-up). Over all comparable patient pairs, it's the fraction where the patient who had the
event first also has the higher expression.

| c-index | Meaning |
|---|---|
| 0.5 | no association with survival |
| > 0.5 | high expression goes with **shorter** survival (higher risk) |
| < 0.5 | high expression goes with **longer** survival |

In every replicate and for every training size, a c-index is computed for every gene from
three profiles:

| Profile | Patients | Expression |
|---|---|---|
| **Predicted (test)** | test fold | **predicted** by the model trained on the training patients |
| **Measured (train)** | training patients (20 or full) | real RNA-seq |
| **Measured (test)** | test fold | real RNA-seq, hidden from the model: **the reference** |

**Predicted (test)** and **Measured (train)** are both compared with **Measured (test)**. They
are the two ways to use the fully profiled training patients:

* **Measured (train): analyse them directly.** Find the survival pathways in their own RNA-seq,
  and hope these pathways also hold in new patients.
* **Predicted (test): use them to train the model.** Predict expression for the new patients
  from their cheap panel, and find the pathways there.

**The questions:**
* **Is the model useful?** Does Predicted (test) recover more of the test patients' real
  pathways than Measured (train)?
* **Is it stable?** Does that still hold when only 20 patients are fully profiled?

## 4. From c-index to pathways (direction-aware GSEA)

```mermaid
flowchart LR
    A[per-gene c-index] --> B[centre: c-index − 0.5]
    B --> C[deterministic tie-breaking]
    C --> D[preranked GSEA<br/>gseapy, 1000 permutations]
    D --> E["significant pathways<br/>FDR &lt; 0.05, with direction<br/>UP if NES ≥ 0, DOWN if NES &lt; 0"]
```

1. **Centring.** `score = c-index − 0.5`, so genes with no association sit at 0. Risk genes are
   at the top of the list and protective genes at the bottom.
2. **Keeping direction.** Values are **not** folded (no `|c − 0.5|`). A pathway enriched at the
   top (NES > 0) is labelled **UP** (linked to higher risk). One enriched at the bottom
   (NES < 0) is labelled **DOWN** (linked to lower risk). A pathway counts as a match only if
   **both the name and the direction** agree.
3. **Tie-breaking.** Genes with identical c-index are ordered alphabetically and separated by a
   tiny ε (1e-10), so rankings and GSEA results are reproducible.
4. **GSEA.** `gseapy.prerank` with minimum gene-set size 30, 1000 permutations and a fixed seed.
   Any `.gmt` file works (e.g. MSigDB Hallmarks).

## 5. Evaluation metrics

### 5.1 Agreement with Measured (test): recall, precision and F1

For each training size, group, draw and replicate, let $P$ be the profile's set of significant
*(pathway, direction)* pairs and $R$ the reference's (Measured (test)). A match needs the same
pathway **and** the same direction. Three percentages are computed for **Predicted (test)** and
**Measured (train)**:

| Metric | Formula | Question it answers |
|---|---|---|
| **Recall** | $100 \cdot \|P \cap R\| \,/\, \|R\|$ | How many of the reference pathways does the profile find? (the original "percent agreement") |
| **Precision** | $100 \cdot \|P \cap R\| \,/\, \|P\|$ | How many of the profile's pathways are real (in the reference)? |
| **F1** (headline) | $100 \cdot 2\|P \cap R\| \,/\, (\|P\| + \|R\|)$ | Both at once |

Why all three: recall alone never penalises a profile for reporting extra pathways, so a profile
that calls many pathways (for example from noisy data) can score well by chance. F1 only rewards
a profile that finds the reference pathways **without** many false ones.

With repeated draws, each metric is first **averaged over the 5 draws within each fold**, then
summarised as mean ± standard error **across the 6 folds**.

### 5.2 Pathway recurrence (stability across the 6 folds)

A single fold can produce chance findings. For each *(pathway, direction)* we count **in how
many of the 6 replicates** it's significant, separately for each profile.

* **Recurrence over all pathways:** do the pathways come back? Real biology should recur in
  most replicates (5–6). Noise appears once or twice (1–2).
* **Recurrence of robust reference pathways** (`robust_6` figures): keep only pathways that
  Measured (test) finds in **all 6** replicates, then ask how often each profile recovers each
  one. Recurrence 0 means the profile never found that robust pathway.
* **Grouped recurrence:** low (1–2), medium (3–4) and high (5–6).

With repeated draws, each draw is one complete run over the 6 folds (fold 1 with draw 1, fold 2
with draw 1, …). Recurrence (0–6) is counted **per draw**, and the resulting distributions are
**averaged over the 5 draws**.

## 6. Example run on synthetic data

The repository includes a **synthetic** data generator, so the whole pipeline runs without any
private data. The fake cohort has two patient groups of 300 (6 folds of 50; full training set =
250), 2,000 genes in 40 gene "programs", and a 200-gene panel (5 marker genes per program).
Four programs per group are truly linked to survival.

> These numbers come from **made-up data** and only show what the outputs look like. They are
> **not evidence** about any real model. Run the pipeline on real data before drawing conclusions.

<p align="center">
  <img src="docs/example_agreement_vs_training_size.png" width="95%" alt="F1, recall and precision vs training size">
</p>
<p align="center">
  <img src="docs/example_recurrence_robust_full.png" width="60%" alt="Recurrence of robust reference pathways, full training set">
</p>

| Agreement with Measured (test) | Predicted (test), 20 patients | Measured (train), 20 patients | Predicted (test), full (250) | Measured (train), full (250) |
|---|---|---|---|---|
| **F1** (headline) | **41.1 %** | **30.5 %** | **63.6 %** | **29.1 %** |
| Recall | 42.9 % | 31.1 % | 75.1 % | 24.0 % |
| Precision | 40.6 % | 30.8 % | 56.0 % | 38.6 % |

20-patient values are averaged over 5 draws. Robust reference pathways (found in all 6 folds)
recovered in ≥ 5 of 6 folds: Predicted (test) 13 % (20 patients) and 83 % (full); Measured
(train) 63 % and 100 %.

How to read this demo:

* **Agreement:** Predicted (test) beats Measured (train) on **all three metrics**, at both
  training sizes. With only 20 training patients, its advantage shrinks a lot.
* **Why Measured (train) doesn't improve with more patients:** with 250 patients it reports
  fewer, more reliable pathways (about 11 per fold instead of 17). Its precision rises and its
  recall falls, so its F1 stays about the same. Recall alone would wrongly suggest it got worse,
  which is why F1 is the headline.
* **Which 20 patients hardly matters here:** the 5 draws give a mean recall between 41.5 % and
  45.1 % for Predicted (test).
* **Robust pathways:** the few pathways the reference finds in every fold are recovered more
  consistently by Measured (train). Part of the Predicted (test) advantage in agreement comes
  from using the **same test patients** as the reference, which lets it also pick up findings
  specific to those patients. Agreement and recurrence answer different questions, and both are
  worth reporting.

## 7. Repository contents

| File | Purpose |
|---|---|
| `make_synthetic_data.py` | Creates the synthetic demo dataset (expression, survival, panel, gene sets) |
| `build_cindex_table.py` | **Step 1:** splits patients into 6 folds, trains the panel → transcriptome model for each training size and draw, and computes the three c-index vectors |
| `gsea_agreement_recurrence.py` | **Step 2:** runs direction-aware GSEA and writes the agreement and recurrence tables |
| `plot_results.py` | **Step 3:** makes all figures |
| `docs/` | Pipeline scheme and example figures |
| `requirements.txt` | Python dependencies |

## 8. Usage

```bash
pip install -r requirements.txt

# 0) Optional: create the synthetic demo data in demo_data/
python make_synthetic_data.py

# 1) Train the model and compute the per-gene c-indexes  ->  cindex_tables/
python build_cindex_table.py --expression demo_data/expression.csv \
    --clinical demo_data/clinical.csv --panel demo_data/panel_genes.txt
#   optional: --train_sizes 20 full  --folds 6  --draws 5  --seed 42
#   e.g. --train_sizes 20 50 100 full  for a finer curve

# 2) Direction-aware GSEA + agreement + recurrence  ->  results/
python gsea_agreement_recurrence.py --gmt_file demo_data/gene_sets.gmt
#   optional: --fdr 0.05  --replicates 6  --permutations 1000  --exclude <group ...>

# 3) Figures  ->  figures/
python plot_results.py
#   optional: --replicates 6  --format tiff
```

The full demo takes a few minutes on a laptop.

### Using your own data or your own model

* **Real data:** any cohort with full expression and survival works, for example public TCGA
  RNA-seq with its clinical survival data, and a `.gmt` gene-set file such as the MSigDB
  Hallmarks from [MSigDB](https://www.gsea-msigdb.org/gsea/msigdb).
* **Input formats for step 1:**
  * `expression.csv`: one row per sample, one column per gene (log-scale values)
  * `clinical.csv`: columns `sample`, `group`, `time`, `event` (1 = event, 0 = censored)
  * `panel_genes.txt`: one panel gene per line
* **Another model:** steps 2 and 3 don't depend on the panel model. Build a table with the
  columns `group`, `cindex_predicted_test`, `cindex_measured_train`, `cindex_measured_test`
  (and optionally `train_size`, `draw`, `replicate`) from any model's predictions, and the
  evaluation runs unchanged.

### Outputs

| Output | Content |
|---|---|
| `cindex_tables/cindex_table.pkl` | One row per training size × draw × group × replicate, with the three c-index arrays |
| `results/percent_agreement.txt` | `Train_size`, `Draw`, `Group`, `Replicate`, then `<profile>_f1`, `<profile>_recall`, `<profile>_precision` for `Predicted_test` and `Measured_train`: agreement per run |
| `results/pathway_recurrence.txt` | `Train_size`, `Draw`, `Predicted_test`, `Measured_train`, `Measured_test` (recurrence counts), `Group`, `Pathways` (e.g. `HALLMARK_HYPOXIA (UP)`) |
| `results/gsea_qc_outputs/` | Full GSEA table for every run |
| `figures/agreement_vs_training_size.png` | Headline figure: F1, recall and precision (mean ± SEM) per training size |
| `figures/n<size>/` | Per training size: agreement bar/box plots (`agreement_f1_*`, `agreement_recall_*`, `agreement_precision_*`) and recurrence bar/pie charts |

## 9. Notes and limitations

* **Recall vs F1.** Recall (the original "percent agreement") doesn't penalise extra pathways;
  precision and F1 do. If the reference finds no significant pathway in a replicate, all three
  are left empty for it. If a profile finds none, its precision is empty and its recall and F1
  are 0.
* **Measured (test) is a reference, not perfect truth.** Each test fold is small, so the
  reference also contains chance findings. The robust-pathway (`robust_6`) view focuses on
  pathways the reference finds in every fold.
* **Preranked GSEA shuffles genes, not patients.** It doesn't account for genes in a set being
  co-expressed, so strongly co-expressed gene sets can come out significant from a small chance
  association. Recurrence across replicates helps separate robust pathways from such findings.
* The recurrence colour maps in `plot_results.py` support up to 6 replicates.

## License

Copyright © 2026. **All rights reserved.** See [`LICENSE`](LICENSE). This code is shared for
viewing and review only. It may not be used, copied, modified or redistributed without written
permission.
