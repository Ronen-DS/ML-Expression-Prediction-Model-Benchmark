#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2 of the pipeline: evaluate an expression-predicting model with
direction-aware GSEA pathway enrichment.

Background
----------
A model predicts genome-wide expression (here: from a small gene panel). For
every predicted gene, a survival concordance index (c-index) is computed in
three ways (see build_cindex_table.py):

  * Predicted (test) -> TEST patients, expression PREDICTED by the model
  * Measured (train) -> TRAINING patients, real MEASURED expression
  * Measured (test)  -> TEST patients, real MEASURED expression (the reference)

Each set of per-gene c-indexes is centred (c-index - 0.5) and used as a ranked
gene list for preranked GSEA. The pathways from Predicted (test) and from
Measured (train) are then compared with the Measured (test) pathways:

  1. Agreement (term + direction must match), as three percentages:
       recall    -> % of Measured (test) pathways also found by the profile
                    (the original "percent agreement")
       precision -> % of the profile's pathways that are also Measured (test) pathways
       F1        -> combines recall and precision (the headline metric)
  2. Pathway recurrence: in how many replicates (folds) each pathway
     (term + direction) is significant.

  * Predicted (test) beats Measured (train) -> the model is useful: training it on
    the fully profiled patients and applying it to new patients recovers more of
    their biology than analysing the fully profiled patients directly.
  * This is done for each training size (e.g. 20 and full) -> is it stable?

Repeated draws: for a numeric training size, the training patients were drawn
several times per fold (see build_cindex_table.py). Each draw is analysed as one
complete run over all folds; the plots average over the draws.

Usage
-----
    python gsea_agreement_recurrence.py --gmt_file demo_data/gene_sets.gmt

Outputs (in --output_dir, default results/)
-------
    percent_agreement.txt    one row per training size x draw x group x replicate
    pathway_recurrence.txt   one row per training size x draw x group x pathway (with direction)
    gsea_qc_outputs/         full GSEA result table for every run
"""

import argparse
import os
from collections import Counter

import numpy as np
import pandas as pd
import gseapy as gp

# =========================
# Input column names (in the c-index table)
# =========================
SIZE_COL = "train_size"                        # training-set size, e.g. "20" or "full"
DRAW_COL = "draw"                              # which random draw of the training patients
REPLICATE_COL = "replicate"                    # which fold is the test set
GROUP_COL = "group"                            # patient group / cohort / tissue
PRED_TEST_COL = "cindex_predicted_test"        # TEST patients, PREDICTED expression
MEAS_TRAIN_COL = "cindex_measured_train"       # TRAINING patients, MEASURED expression
MEAS_TEST_COL = "cindex_measured_test"         # TEST patients, MEASURED expression (reference)

# Names used in the output tables, in the same order as the columns above
PRED_TEST, MEAS_TRAIN, MEAS_TEST = "Predicted_test", "Measured_train", "Measured_test"
REFERENCE = MEAS_TEST                          # what the other two are compared with

# GSEA settings
MIN_GENE_SET_SIZE = 30
N_THREADS = 4


# =========================
# Small helpers for reading the GSEA result table (res.res2d)
# =========================

def _first_present_column(df, candidates):
    """Return the first column name from `candidates` that exists in df (or None)."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _term_series(df):
    """Return the pathway names as a Series of strings."""
    if "Term" in df.columns:
        return df["Term"].astype(str)
    if "term" in df.columns:
        return df["term"].astype(str)
    # Otherwise assume the index holds the pathway names
    return df.index.to_series().astype(str)


def _fdr_column(df):
    col = _first_present_column(df, ["FDR q-val", "FDR", "fdr"])
    if col is None:
        raise ValueError(f"Could not find an FDR column; columns: {list(df.columns)}")
    return col


def _nes_column(df):
    col = _first_present_column(df, ["NES", "nes"])
    if col is None:
        raise ValueError(f"Could not find an NES column; columns: {list(df.columns)}")
    return col


# =========================
# GSEA
# =========================

def break_ties_lexicographically(cindex_values, gene_names, epsilon=1e-10):
    """
    Make the ranking deterministic when several genes share the same c-index.

    Genes are sorted by c-index (high to low), then by gene name (A to Z).
    Tied values are then nudged down by a tiny epsilon so every value is unique.
    Returns (adjusted_cindex_values, sorted_gene_names).
    """
    df = pd.DataFrame({"gene": gene_names, "cindex": cindex_values})
    df = df.sort_values(by=["cindex", "gene"], ascending=[False, True]).reset_index(drop=True)

    # copy=True: we change the values below (newer pandas returns read-only arrays otherwise)
    values = df["cindex"].to_numpy(dtype=np.float64, copy=True)
    for i in range(1, len(values)):
        if values[i] >= values[i - 1]:  # enforce a strict decrease
            values[i] = values[i - 1] - epsilon
    return values, df["gene"].to_numpy()


def gsea_from_cindex(cindex, gene_names, gmt_file, seed=42, permutations=1000):
    """
    Run preranked GSEA on the centred c-index (c-index - 0.5).

    Direction is kept on purpose:
      c-index > 0.5 -> positive score (high expression goes with shorter survival)
      c-index < 0.5 -> negative score (high expression goes with longer survival)
    So a positive NES means "UP" and a negative NES means "DOWN".
    """
    centred = cindex - 0.5
    rnk = pd.DataFrame({"gene": gene_names, "score": centred}).dropna()
    rnk = rnk.sort_values(by="score", ascending=False)

    res = gp.prerank(
        rnk=rnk,
        gene_sets=gmt_file,
        min_size=MIN_GENE_SET_SIZE,
        threads=N_THREADS,
        permutation_num=permutations,
        outdir=None,      # do not write gseapy's own report files
        seed=seed,
        verbose=False,
    )
    return res


def run_gsea_for_column(row, column, gene_names, gmt_file, seed, permutations):
    """Tie-break one c-index vector and run GSEA on it."""
    cindex = np.array(row[column], dtype=np.float64)
    adjusted, sorted_genes = break_ties_lexicographically(cindex, gene_names)
    return gsea_from_cindex(adjusted, sorted_genes, gmt_file, seed=seed, permutations=permutations)


# =========================
# Direction-aware comparison
# =========================

def significant_signed_pathways(res, fdr_thresh):
    """
    Return the significant pathways as a set of (pathway, "UP"/"DOWN") pairs.
    A pathway is significant when FDR < fdr_thresh; the direction is the NES sign.
    """
    df = res.res2d
    fdr = pd.to_numeric(df[_fdr_column(df)], errors="coerce")
    nes = pd.to_numeric(df[_nes_column(df)], errors="coerce")
    terms = _term_series(df)

    sig = fdr < fdr_thresh
    if not sig.any():
        return set()

    directions = np.where(nes[sig] >= 0, "UP", "DOWN")
    return set(zip(terms[sig].tolist(), directions.tolist()))


AGREEMENT_METRICS = ["recall", "precision", "f1"]


def agreement_metrics(profile_res, reference_res, fdr_thresh):
    """
    Compare a profile's significant pathways with the reference's, as percentages.
    A match needs the SAME pathway AND the SAME direction.

      recall    = % of the reference pathways that the profile also finds
                  (the original "percent agreement")
      precision = % of the profile's pathways that are also reference pathways
      f1        = combines both: 2 x matches / (profile pathways + reference pathways)
                  -> a profile can't score well just by reporting many pathways

    If the reference has no significant pathway, all three are undefined (NaN,
    skipped in plots). If the profile has none, precision is undefined and
    recall and f1 are 0.
    """
    profile_set = significant_signed_pathways(profile_res, fdr_thresh)
    reference_set = significant_signed_pathways(reference_res, fdr_thresh)
    if not reference_set:
        return {"recall": np.nan, "precision": np.nan, "f1": np.nan}

    matches = len(profile_set & reference_set)
    return {
        "recall": 100.0 * matches / len(reference_set),
        "precision": 100.0 * matches / len(profile_set) if profile_set else np.nan,
        "f1": 100.0 * 2 * matches / (len(profile_set) + len(reference_set)),
    }


def pathway_recurrence(res_lists, group, fdr_thresh):
    """
    Count in how many replicates each (pathway, direction) is significant.

    res_lists: {"Predicted_test": [...], "Measured_train": [...], "Measured_test": [...]}
               with one GSEA result per replicate.
    Returns a table with the columns:
      Predicted_test, Measured_train, Measured_test, Group, Pathways
    The direction is added to the pathway name, e.g. "HALLMARK_HYPOXIA (UP)".
    """
    def tally(res_list):
        counts = Counter()
        for res in res_list:
            for term, direction in significant_signed_pathways(res, fdr_thresh):
                counts[f"{term} ({direction})"] += 1
        return counts

    counts = {name: tally(res_list) for name, res_list in res_lists.items()}
    all_pathways = sorted(set().union(*counts.values()))

    rows = []
    for key in all_pathways:
        row = {name: counts[name].get(key, 0) for name in res_lists}
        row.update({"Group": group, "Pathways": key})
        rows.append(row)

    df = pd.DataFrame(rows, columns=list(res_lists) + ["Group", "Pathways"])
    return df.sort_values(by=REFERENCE, ascending=False)


# =========================
# Output helpers
# =========================

def save_gsea_qc_output(res, name, output_dir):
    """Save the full GSEA result table of one run, for quality control."""
    qc_dir = os.path.join(output_dir, "gsea_qc_outputs")
    os.makedirs(qc_dir, exist_ok=True)
    res.res2d.to_csv(os.path.join(qc_dir, f"{name}_full_gsea.tsv"), sep="\t")


# =========================
# MAIN
# =========================

def main():
    parser = argparse.ArgumentParser(
        description="Direction-aware GSEA comparison of Predicted (test) and Measured (train) "
                    "against Measured (test)")
    parser.add_argument("--gmt_file", required=True,
                        help="Gene set .gmt file (e.g. MSigDB Hallmarks)")
    parser.add_argument("--cindex_table", default="cindex_tables/cindex_table.pkl",
                        help="Pickled pandas DataFrame with the c-index vectors (from build_cindex_table.py)")
    parser.add_argument("--gene_names", default="cindex_tables/gene_names.pkl",
                        help="Pickled list of gene names, in the same order as the c-index vectors")
    parser.add_argument("--fdr", type=float, default=0.05,
                        help="FDR q-value threshold (default: 0.05)")
    parser.add_argument("--replicates", type=int, default=6,
                        help="Number of replicates (folds) per group (default: 6)")
    parser.add_argument("--permutations", type=int, default=1000,
                        help="GSEA permutations (default: 1000)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for the GSEA permutations (default: 42)")
    parser.add_argument("--exclude", nargs="*", default=[],
                        help="Groups to skip (default: none)")
    parser.add_argument("--output_dir", default="results",
                        help="Folder for all outputs (default: results)")
    args = parser.parse_args()

    if not os.path.exists(args.gmt_file):
        raise FileNotFoundError(f"GMT file not found: {args.gmt_file}")

    # ---- Load the input data ----
    cindex_table = pd.read_pickle(args.cindex_table)
    gene_names = pd.read_pickle(args.gene_names)
    cindex_table = cindex_table[~cindex_table[GROUP_COL].isin(args.exclude)]

    # Tables made by another pipeline may lack these columns: fill in single values
    if SIZE_COL not in cindex_table.columns:
        cindex_table[SIZE_COL] = "all"
    if DRAW_COL not in cindex_table.columns:
        cindex_table[DRAW_COL] = 1
    if REPLICATE_COL not in cindex_table.columns:
        # number the rows 1, 2, 3, ... within each (size, draw, group)
        cindex_table[REPLICATE_COL] = cindex_table.groupby([SIZE_COL, DRAW_COL, GROUP_COL]).cumcount() + 1

    # Which c-index column feeds which output name
    columns = {PRED_TEST: PRED_TEST_COL, MEAS_TRAIN: MEAS_TRAIN_COL, MEAS_TEST: MEAS_TEST_COL}
    compared = [PRED_TEST, MEAS_TRAIN]   # the two profiles compared with the reference

    # Measured (test) depends only on the test fold, not on the training size or draw,
    # so its GSEA is run once per (group, replicate) and then reused.
    reference_cache = {}

    agreement_tables = []
    recurrence_tables = []

    for size in cindex_table[SIZE_COL].unique():
        for draw in sorted(cindex_table.loc[cindex_table[SIZE_COL] == size, DRAW_COL].unique()):
            for group in cindex_table[GROUP_COL].unique():
                print(f"Train size: {size}, draw: {draw}, group: {group}")
                rows = (cindex_table[(cindex_table[SIZE_COL] == size)
                                     & (cindex_table[DRAW_COL] == draw)
                                     & (cindex_table[GROUP_COL] == group)]
                        .sort_values(REPLICATE_COL).reset_index(drop=True))

                if len(rows) < args.replicates:
                    raise ValueError(f"{group} (train size {size}, draw {draw}) has only {len(rows)} "
                                     f"replicates, but --replicates is {args.replicates}")

                # One list per (profile, metric), e.g. agreement["Predicted_test_f1"]
                agreement = {f"{name}_{m}": [] for name in compared for m in AGREEMENT_METRICS}
                res_lists = {name: [] for name in columns}

                for i in range(args.replicates):
                    print(f"  replicate {i + 1}/{args.replicates}")
                    row = rows.loc[i]
                    replicate = row[REPLICATE_COL]

                    # Run GSEA on each of the three c-index vectors
                    results = {}
                    for name, column in columns.items():
                        if name == REFERENCE:
                            key = (group, replicate)
                            if key not in reference_cache:
                                reference_cache[key] = run_gsea_for_column(
                                    row, column, gene_names, args.gmt_file, args.seed, args.permutations)
                                save_gsea_qc_output(reference_cache[key],
                                                    f"{group}_rep{replicate}_{name}", args.output_dir)
                            results[name] = reference_cache[key]
                        else:
                            results[name] = run_gsea_for_column(
                                row, column, gene_names, args.gmt_file, args.seed, args.permutations)
                            save_gsea_qc_output(results[name],
                                                f"n{size}_draw{draw}_{group}_rep{replicate}_{name}",
                                                args.output_dir)
                        res_lists[name].append(results[name])

                    # Compare each profile with the reference, Measured (test)
                    for name in compared:
                        scores = agreement_metrics(results[name], results[REFERENCE], args.fdr)
                        for m in AGREEMENT_METRICS:
                            agreement[f"{name}_{m}"].append(scores[m])

                agreement_tables.append(pd.DataFrame({
                    "Train_size": [size] * args.replicates,
                    "Draw": [draw] * args.replicates,
                    "Group": [group] * args.replicates,
                    "Replicate": rows[REPLICATE_COL].iloc[:args.replicates].tolist(),
                    **agreement,
                }))
                recurrence = pathway_recurrence(res_lists, group, args.fdr)
                recurrence.insert(0, "Draw", draw)
                recurrence.insert(0, "Train_size", size)
                recurrence_tables.append(recurrence)

    # ---- Write the results ----
    os.makedirs(args.output_dir, exist_ok=True)
    agreement_path = os.path.join(args.output_dir, "percent_agreement.txt")
    recurrence_path = os.path.join(args.output_dir, "pathway_recurrence.txt")
    pd.concat(agreement_tables, ignore_index=True).to_csv(agreement_path, sep="\t", index=False)
    pd.concat(recurrence_tables, ignore_index=True).to_csv(recurrence_path, sep="\t", index=False)

    print("[DONE] Wrote:")
    print(f"  - {agreement_path}")
    print(f"  - {recurrence_path}")
    print(f"  - full GSEA tables in {args.output_dir}/gsea_qc_outputs/")


if __name__ == "__main__":
    main()
