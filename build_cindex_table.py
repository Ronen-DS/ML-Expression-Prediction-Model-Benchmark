#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1 of the pipeline: train the expression model and compute per-gene c-indexes.

The story
---------
Full RNA-seq (~20K genes) is expensive, so only a few patients may get it. A small
gene PANEL is cheap, so every patient gets it. A multi-output regression model
learns to predict the full transcriptome from the panel:

    panel expression (input)  --->  Ridge regression head  --->  all other genes (output)

Two questions:
  * Is the model useful? Do pathways from its predictions for new (test) patients
    match those patients' real biology better than pathways found directly in the
    few fully profiled training patients?
  * Is it stable? Does that still hold when the model is trained on only a few
    patients (e.g. 20) instead of the full training set?

Design: 6-fold cross-validation
-------------------------------
The patients of each group are split into 6 equal folds. In replicate k:
  * TEST patients  = fold k
  * TRAIN patients = drawn ONLY from the other 5 folds:
      - "full" -> all patients of the other 5 folds
      - 20     -> a random 20 of them (a subset of the full training set)
So every patient is tested exactly once, the 6 test sets never overlap, and the
training patients never overlap the test fold.

Repeated draws: for a numeric training size (e.g. 20), the result could depend on
which 20 patients happen to be drawn. So for every fold, the random 20 are drawn
--draws times (default 5), each time a new random set from the other 5 folds.
The plots then average over the draws. "full" uses all training patients, so it
has only one draw. Within one draw, smaller sizes are subsets of larger ones
(e.g. the 20 are part of the 50).

For every training size and every replicate, a survival c-index is computed for
every predicted gene, three ways:
  Predicted (test) -> TEST patients, expression PREDICTED by the model
  Measured (train) -> TRAINING patients, their real MEASURED expression
  Measured (test)  -> TEST patients, their real MEASURED expression (the reference)
Panel genes are left out of the c-index vectors: they are model input, not
predictions, so they would give the predictions an unfair advantage in GSEA.

Inputs
------
    --expression   CSV, one row per sample, one column per gene (log-scale values)
    --clinical     CSV with columns: sample, group, time, event (1 = event, 0 = censored)
    --panel        text file, one panel gene per line

Outputs (in --out_dir, default cindex_tables/)
-------
    cindex_table.pkl   one row per (train_size, draw, group, replicate) with the three
                       c-index arrays -> input of gsea_agreement_recurrence.py
    gene_names.pkl     the gene order of those arrays

Usage
-----
    python build_cindex_table.py --expression demo_data/expression.csv \
        --clinical demo_data/clinical.csv --panel demo_data/panel_genes.txt
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Candidate regularisation strengths; RidgeCV picks the best by cross-validation
RIDGE_ALPHAS = np.logspace(-1, 5, 13)


def cindex_per_gene(expr, time, event, genes_per_chunk=500):
    """
    Harrell's concordance index (c-index) of every gene with survival.

    expr  : array (n_patients, n_genes)
    time  : array (n_patients,) survival or follow-up time
    event : array (n_patients,) 1 = event (e.g. death), 0 = censored

    A pair of patients is "comparable" when the one with the shorter time
    actually had the event. For each gene, the c-index is the fraction of
    comparable pairs where the patient who had the event first has the HIGHER
    expression (ties count 0.5).
      c > 0.5 -> high expression goes with SHORTER survival (higher risk)
      c < 0.5 -> high expression goes with LONGER survival
      c = 0.5 -> no association
    """
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=int)

    # All comparable pairs (i, j): patient i had the event before time j
    first, second = np.where((event[:, None] == 1) & (time[:, None] < time[None, :]))
    n_genes = expr.shape[1]
    if len(first) == 0:
        return np.full(n_genes, np.nan)  # no usable pairs

    cindex = np.empty(n_genes)
    # Work through the genes in chunks to keep memory use small
    for start in range(0, n_genes, genes_per_chunk):
        stop = min(start + genes_per_chunk, n_genes)
        diff = expr[first, start:stop] - expr[second, start:stop]
        concordant = (diff > 0) + 0.5 * (diff == 0)
        cindex[start:stop] = concordant.mean(axis=0)
    return cindex


def train_and_predict(expression, train, test, panel, targets):
    """Fit the multi-output Ridge model on `train` and predict the `test` patients."""
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))
    model.fit(expression.loc[train, panel].to_numpy(),     # input: panel genes
              expression.loc[train, targets].to_numpy())   # output: every other gene
    return model.predict(expression.loc[test, panel].to_numpy())


def parse_train_sizes(values):
    """Turn ["20", "50", "full"] into [20, 50, "full"]."""
    return [v if v == "full" else int(v) for v in values]


def main():
    parser = argparse.ArgumentParser(description="Train panel -> transcriptome model and compute c-indexes")
    parser.add_argument("--expression", required=True, help="CSV: samples x genes")
    parser.add_argument("--clinical", required=True, help="CSV: sample, group, time, event")
    parser.add_argument("--panel", required=True, help="Text file with one panel gene per line")
    parser.add_argument("--train_sizes", nargs="+", default=["20", "full"],
                        help='Training-set sizes to compare (numbers or "full"). Default: 20 full')
    parser.add_argument("--folds", type=int, default=6,
                        help="Number of folds = number of replicates per group (default: 6)")
    parser.add_argument("--draws", type=int, default=5,
                        help="Random draws of the training patients per fold, for numeric "
                             "training sizes (default: 5; 'full' always has 1)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", default="cindex_tables")
    args = parser.parse_args()

    train_sizes = parse_train_sizes(args.train_sizes)
    rng = np.random.default_rng(args.seed)

    # ---- Load the data ----
    expression = pd.read_csv(args.expression, index_col=0)
    clinical = pd.read_csv(args.clinical).set_index("sample")
    with open(args.panel) as f:
        panel = [line.strip() for line in f if line.strip()]

    panel = [g for g in panel if g in expression.columns]
    targets = [g for g in expression.columns if g not in set(panel)]  # genes the model predicts
    print(f"{len(panel)} panel (input) genes -> {len(targets)} predicted genes")

    rows = []
    for group in clinical["group"].unique():
        samples = [s for s in clinical.index[clinical["group"] == group] if s in expression.index]

        # Split the group's patients into equal folds, in random order
        folds = np.array_split(rng.permutation(samples), args.folds)
        print(f"Group {group}: {len(samples)} patients in {args.folds} folds of ~{len(folds[0])}")

        for k in range(args.folds):
            test = list(folds[k])
            # Training pool = all patients of the other folds
            pool = np.concatenate([folds[j] for j in range(args.folds) if j != k])

            time_test = clinical.loc[test, "time"].to_numpy()
            event_test = clinical.loc[test, "event"].to_numpy()
            # The measured test c-index does not depend on the training set: compute it once per fold
            measured_test = cindex_per_gene(expression.loc[test, targets].to_numpy(), time_test, event_test)

            for draw in range(1, args.draws + 1):
                # A new random order of the pool for every draw: "the first 20" is a new random 20
                order = list(rng.permutation(pool))

                for size in train_sizes:
                    if size == "full" and draw > 1:
                        continue  # "full" always uses every training patient: one draw is enough
                    n_train = len(order) if size == "full" else size
                    if n_train > len(order):
                        raise ValueError(f"Train size {size} is larger than the {len(order)} "
                                         f"patients outside the test fold in {group}")
                    train = order[:n_train]  # within a draw, smaller sizes are subsets of larger ones
                    print(f"  replicate {k + 1}/{args.folds} (test = fold {k + 1}, {len(test)} patients), "
                          f"draw {draw}, train size {size} ({n_train} patients)")

                    predicted_test = train_and_predict(expression, train, test, panel, targets)

                    rows.append({
                        "train_size": str(size),
                        "draw": draw,
                        "group": group,
                        "replicate": k + 1,
                        "n_train": n_train,
                        "n_test": len(test),
                        "cindex_predicted_test": cindex_per_gene(predicted_test, time_test, event_test),
                        "cindex_measured_train": cindex_per_gene(
                            expression.loc[train, targets].to_numpy(),
                            clinical.loc[train, "time"].to_numpy(),
                            clinical.loc[train, "event"].to_numpy()),
                        "cindex_measured_test": measured_test,
                    })

    # ---- Save ----
    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame(rows).to_pickle(os.path.join(args.out_dir, "cindex_table.pkl"))
    pd.to_pickle(targets, os.path.join(args.out_dir, "gene_names.pkl"))
    print(f"[DONE] Wrote {args.out_dir}/cindex_table.pkl and {args.out_dir}/gene_names.pkl")


if __name__ == "__main__":
    main()
