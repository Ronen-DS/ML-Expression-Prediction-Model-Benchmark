#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 3 of the pipeline: plot the results written by gsea_agreement_recurrence.py.

Compares two profiles against the reference, Measured (test):
  Predicted (test) -> the model's predictions for the test patients
  Measured (train) -> the real expression of the training patients

Reads (from --results_dir, default results/):
    percent_agreement.txt
    pathway_recurrence.txt
Repeated draws of the training patients are averaged:
    agreement  -> mean over the draws within each fold, then mean +/- SEM across folds
    recurrence -> counted per draw (0-6 folds, as usual), then averaged over the draws

Writes figures (300 dpi) into --figures_dir (default figures/):
    agreement_vs_training_size.<fmt>   headline figure: F1, recall and precision for both
                                       profiles, for each training size
    n<size>/...                        per training size: agreement plots (one set per
                                       metric) and recurrence plots

Usage:
    python plot_results.py                       # assumes 6 replicates, PNG output
    python plot_results.py --replicates 6 --format tiff
"""

import argparse
import os

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# ---------------- Names and colours ----------------
PRED_TEST, MEAS_TRAIN, MEAS_TEST = "Predicted_test", "Measured_train", "Measured_test"
COMPARED = [PRED_TEST, MEAS_TRAIN]   # the two profiles compared with Measured (test)

# Readable labels for the figures
LABELS = {
    PRED_TEST: "Predicted (test)",
    MEAS_TRAIN: "Measured (train)",
    MEAS_TEST: "Measured (test)",
}
COLORS = {PRED_TEST: "#532156", MEAS_TRAIN: "#5C7B88", MEAS_TEST: "#B8901A"}

# Recurrence colours: red = found in few replicates, green = found in many.
RECURRENCE_COLORS = {
    0: "#B21111", 1: "#D15959", 2: "#E68676", 3: "#CAC778",
    4: "#599E59", 5: "#347234", 6: "#1F491F",
}
# Without the 0 bucket, 1 starts at the darkest red.
RECURRENCE_COLORS_NO_ZERO = {
    1: "#B21111", 2: "#D15959", 3: "#CAC778",
    4: "#599E59", 5: "#347234", 6: "#1F491F",
}

# Agreement metrics (see gsea_agreement_recurrence.py) and their axis labels.
# F1 is the headline metric; recall is the original "percent agreement".
METRICS = ["f1", "recall", "precision"]
METRIC_LABELS = {
    "f1": "F1 agreement with Measured (test) (%)",
    "recall": "Recall: % of Measured (test) pathways found",
    "precision": "Precision: % of found pathways in Measured (test)",
}
METRIC_TITLES = {"f1": "F1 (headline)", "recall": "Recall", "precision": "Precision"}


def size_sort_key(size):
    """Order training sizes as numbers, with "full" / "all" last."""
    size = str(size)
    return (0, int(size)) if size.isdigit() else (1, 0)


def sem(x):
    """Standard error of the mean, ignoring missing values."""
    x = x.dropna()
    return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def legend_labels():
    return [LABELS[p] for p in COMPARED]


def average_over_draws(df_pagrees):
    """Agreement: one value per (training size, group, replicate) = the mean over the draws."""
    keys = ["Train_size", "Group", "Replicate"]
    value_columns = [f"{p}_{m}" for p in COMPARED for m in METRICS]
    return df_pagrees.groupby(keys)[value_columns].mean().reset_index()


def metric_view(df_pagrees, metric):
    """
    Keep one metric and name its columns after the profiles, e.g.
    "Predicted_test_f1" -> "Predicted_test". The agreement plots then work for any metric.
    """
    rename = {f"{p}_{metric}": p for p in COMPARED}
    keep = ["Train_size", "Group", "Replicate"] + list(rename)
    return df_pagrees[keep].rename(columns=rename)


def mean_distribution(df, column, buckets, mapping=None):
    """
    Recurrence distribution of `column`, averaged over the draws.

    For each draw: count the pathways in each recurrence bucket and turn the counts
    into percentages. Then average these percentages over the draws.
    `mapping` optionally groups recurrence values (e.g. 1 and 2 -> "1-2").
    """
    percentages = []
    for _, sub in df.groupby("Draw"):
        values = sub[column].map(mapping) if mapping else sub[column]
        counts = values.value_counts().reindex(buckets, fill_value=0)
        if counts.sum() > 0:
            percentages.append(100 * counts / counts.sum())
    if not percentages:
        return pd.Series(0, index=buckets)
    return pd.concat(percentages, axis=1).mean(axis=1)


# ---------------- Training-size plot (headline figure) ----------------

def plot_agreement_vs_training_size(df_pagrees, output_file):
    """
    Headline figure: one panel per metric (F1, recall, precision). Each panel shows the
    mean (+/- standard error across folds) for each training size, for both profiles.
    """
    sizes = sorted(df_pagrees["Train_size"].unique(), key=size_sort_key)
    x = np.arange(len(sizes))

    fig, axes = plt.subplots(1, len(METRICS), figsize=(5 * len(METRICS), 5), sharey=True)
    for ax, metric in zip(axes, METRICS):
        df = metric_view(df_pagrees, metric)
        for profile in COMPARED:
            stats = df.groupby("Train_size")[profile].agg(["mean", sem]).reindex(sizes)
            ax.errorbar(x, stats["mean"], yerr=stats["sem"], marker="o", capsize=5,
                        linewidth=2, markersize=8, color=COLORS[profile], label=LABELS[profile])
        ax.set_title(METRIC_TITLES[metric], fontsize=14)
        ax.set_xticks(x)
        ax.set_xticklabels(sizes)
        ax.set_xlim(-0.5, len(sizes) - 0.5)
        ax.set_xlabel("Training-set size")
        ax.set_ylim(0, 105)
        sns.despine(ax=ax)
    axes[0].set_ylabel("% (pathway and direction must match Measured (test))")
    axes[0].legend(frameon=False, loc="upper left")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


# ---------------- Percent agreement plots ----------------

def plot_agreement_summary_bars(df_pagrees, output_file, ylabel):
    """Overall mean agreement (+/- standard error) for both profiles."""
    summary = df_pagrees[COMPARED].agg(["mean", sem]).T.reindex(COMPARED)

    fig, ax = plt.subplots(figsize=(5, 6))
    ax.bar(legend_labels(), summary["mean"], yerr=summary["sem"], capsize=10,
           color=[COLORS[p] for p in COMPARED], edgecolor="black", linewidth=1.2, width=0.6)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 105)
    sns.despine()
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def plot_percent_agreement_barplot(df_pagrees, output_file, ylabel):
    """Mean agreement per group, for both profiles."""
    df_long = pd.melt(df_pagrees, id_vars="Group", value_vars=COMPARED,
                      var_name="Profile", value_name=ylabel)
    mean_long = df_long.groupby(["Group", "Profile"])[ylabel].mean().reset_index()

    # Order the groups from highest to lowest agreement of the predictions
    order = (mean_long[mean_long["Profile"] == PRED_TEST]
             .sort_values(ylabel, ascending=False)["Group"].tolist())

    plt.figure(figsize=(max(6, 1.2 * len(order) + 3), 6))
    ax = sns.barplot(data=mean_long, x="Group", y=ylabel, hue="Profile",
                     order=order, hue_order=COMPARED, palette=COLORS)
    plt.ylim(0, 105)
    plt.xticks(rotation=90)
    handles, _ = ax.get_legend_handles_labels()
    plt.legend(handles, legend_labels(), title="")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def plot_agreement_boxplot_by_group(df_pagrees, output_file, ylabel):
    """Box plot of per-group mean agreement; each dot is one group."""
    df_avg = df_pagrees.groupby("Group")[COMPARED].mean().reset_index()
    df_long = pd.melt(df_avg, id_vars="Group", value_vars=COMPARED,
                      var_name="Profile", value_name="Agreement")

    plt.figure(figsize=(6, 6))
    ax = sns.boxplot(data=df_long, x="Profile", y="Agreement", order=COMPARED, width=0.3,
                     showcaps=True,
                     boxprops={"facecolor": "#E8E8E8", "edgecolor": "black", "linewidth": 0.5},
                     whiskerprops={"color": "black", "linewidth": 0.5},
                     medianprops={"color": "black", "linewidth": 0.5})
    sns.stripplot(data=df_long, x="Profile", y="Agreement", hue="Group", order=COMPARED,
                  palette="tab10", dodge=False, jitter=0.01, size=6.5, alpha=0.9,
                  linewidth=0.4, edgecolor="black")
    ax.set_xticks(range(len(COMPARED)))
    ax.set_xticklabels(legend_labels())
    plt.ylabel(ylabel)
    plt.xlabel("")
    plt.ylim(0, 105)
    plt.legend(title="Group", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


# ---------------- Pathway recurrence plots ----------------

def recurrence_counts_per_group(df_recurr, num_replicates, robust_only):
    """
    For each group, count how many pathways have each recurrence value (for both profiles),
    averaged over the draws.
    If robust_only is True, keep only pathways Measured (test) finds in ALL replicates.
    """
    df = df_recurr[df_recurr[MEAS_TEST] == num_replicates] if robust_only else df_recurr
    n_draws = df_recurr["Draw"].nunique()

    tables = []
    for p in COMPARED:
        tables.append(df.groupby(["Draw", "Group"])[p].value_counts().reset_index()
                      .rename(columns={p: "Recurrence", "count": p}))
    combined = pd.merge(tables[0], tables[1], on=["Draw", "Group", "Recurrence"], how="outer").fillna(0)

    # Mean count per draw (a draw where a value doesn't occur counts as 0)
    mean_counts = combined.groupby(["Group", "Recurrence"])[COMPARED].sum() / n_draws
    return mean_counts.reset_index().sort_values(by="Recurrence")


def plot_pathway_recurrence_barplot(combined, num_replicates, output_file, robust_only):
    """Number of pathways per recurrence value, summed over all groups."""
    df_melted = pd.melt(combined, id_vars=["Group", "Recurrence"], value_vars=COMPARED,
                        var_name="Profile", value_name="Count")
    df_grouped = df_melted.groupby(["Recurrence", "Profile"])["Count"].sum().reset_index()

    # Make sure every recurrence value appears on the x-axis, even if its count is 0
    all_recurrences = list(range(0 if robust_only else 1, num_replicates + 1))
    full_index = pd.MultiIndex.from_product(
        [all_recurrences, COMPARED], names=["Recurrence", "Profile"]).to_frame(index=False)
    df_full = pd.merge(full_index, df_grouped, on=["Recurrence", "Profile"], how="left").fillna(0)

    plt.figure(figsize=(10, 6))
    ax = sns.barplot(data=df_full, x="Recurrence", y="Count", hue="Profile",
                     order=all_recurrences, hue_order=COMPARED, palette=COLORS)
    plt.xlabel(f"Recurrence Count (out of {num_replicates})")
    plt.ylabel("Total Pathways (mean over draws)")
    handles, _ = ax.get_legend_handles_labels()
    plt.legend(handles, legend_labels(), title="")
    plt.tight_layout()
    plt.savefig(output_file, dpi=300)
    plt.close()


def _print_percentages(label, counts):
    total = counts.sum()
    print(f"{label}:")
    for value, n in counts.items():
        pct = (n / total * 100) if total > 0 else 0
        print(f"  {value}: {pct:.1f}%")


def _draw_pies(panels, colors, output_file, show_autopct=True, show_labels=True):
    """Draw one pie per (title, counts) pair, side by side."""
    def autopct_func(pct):
        return f"{pct:.1f}%" if pct > 3 else ""  # hide tiny labels

    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 6))
    for ax, (title, counts) in zip(axes, panels):
        # Label only non-empty slices, so empty buckets don't pile up on top of each other
        labels = [str(k) if v > 0 else "" for k, v in counts.items()]
        ax.pie(counts, labels=labels if show_labels else None,
               autopct=autopct_func if show_autopct else None,
               startangle=90, counterclock=False, colors=colors)
        ax.set_title(title, fontsize=14)
    plt.tight_layout()
    plt.subplots_adjust(top=0.88)
    plt.savefig(output_file, dpi=300)
    plt.close()


def plot_pathway_recurrence_piecharts(df_recurr, num_replicates, output_file,
                                      robust_only=False, include_reference=False,
                                      show_autopct=True, show_labels=True):
    """
    Pie charts of recurrence values: one pie per compared profile
    (and one for Measured (test) if include_reference=True).

    robust_only=True  -> only pathways Measured (test) finds in all replicates;
                         the 0 bucket is shown (= a robust pathway the profile never found).
    robust_only=False -> all pathways; buckets 1..num_replicates.
    """
    if num_replicates > 6:
        raise ValueError("Recurrence colours are defined for up to 6 replicates only")

    if robust_only:
        df = df_recurr[df_recurr[MEAS_TEST] == num_replicates]
        buckets = list(range(0, num_replicates + 1))
        color_map = RECURRENCE_COLORS
    else:
        df = df_recurr
        buckets = list(range(1, num_replicates + 1))
        color_map = RECURRENCE_COLORS_NO_ZERO

    columns = COMPARED + ([MEAS_TEST] if include_reference else [])
    panels = [(LABELS[col], mean_distribution(df, col, buckets)) for col in columns]

    if any(counts.sum() == 0 for _, counts in panels):
        print(f"Warning: no data to plot in {output_file}")
        return

    print(f"\nRecurrence percentages for {output_file}")
    for title, counts in panels:
        _print_percentages(title, counts)

    _draw_pies(panels, [color_map[b] for b in buckets], output_file, show_autopct, show_labels)


def plot_grouped_pathway_recurrence_piecharts(df_recurr, num_replicates, output_file,
                                              robust_only=False, show_autopct=True, show_labels=True):
    """Same as above, but recurrence is grouped into low (1-2), mid (3-4) and high (5-6)."""
    df = df_recurr[df_recurr[MEAS_TEST] == num_replicates] if robust_only else df_recurr
    groups = {1: "1-2", 2: "1-2", 3: "3-4", 4: "3-4", 5: "5-6", 6: "5-6"}
    labels = ["1-2", "3-4", "5-6"]

    panels = [(LABELS[col], mean_distribution(df, col, labels, mapping=groups)) for col in COMPARED]

    if any(counts.sum() == 0 for _, counts in panels):
        print(f"Warning: no data to plot in {output_file}")
        return

    print(f"\nGrouped recurrence percentages for {output_file}")
    for title, counts in panels:
        _print_percentages(title, counts)

    colors = ["#B21111", "#CAC778", "#1F491F"]
    _draw_pies(panels, colors, output_file, show_autopct, show_labels)


# ---------------- All plots for one training size ----------------

def plot_one_training_size(df_pagrees, df_recurr, n, out_dir, fmt):
    """Make every agreement and recurrence figure for one training size."""
    os.makedirs(out_dir, exist_ok=True)

    def path(name):
        return os.path.join(out_dir, f"{name}.{fmt}")

    # Agreement: the same three plots for each metric (F1, recall, precision)
    for metric in METRICS:
        df = metric_view(df_pagrees, metric)
        label = METRIC_LABELS[metric]
        plot_agreement_summary_bars(df, path(f"agreement_{metric}_barchart_averaged"), label)
        plot_percent_agreement_barplot(df, path(f"agreement_{metric}_barchart"), label)
        plot_agreement_boxplot_by_group(df, path(f"agreement_{metric}_boxplot_avg_by_group"), label)

    # Recurrence bar charts
    plot_pathway_recurrence_barplot(recurrence_counts_per_group(df_recurr, n, robust_only=True),
                                    n, path(f"recurrence_barchart.robust_{n}"), robust_only=True)
    plot_pathway_recurrence_barplot(recurrence_counts_per_group(df_recurr, n, robust_only=False),
                                    n, path("recurrence_barchart"), robust_only=False)

    # Recurrence pie charts
    plot_pathway_recurrence_piecharts(df_recurr, n, path(f"recurrence_piecharts.robust_{n}"), robust_only=True)
    plot_pathway_recurrence_piecharts(df_recurr, n, path("recurrence_piecharts"), robust_only=False)
    plot_grouped_pathway_recurrence_piecharts(df_recurr, n, path("recurrence_piecharts.3groups"))
    plot_pathway_recurrence_piecharts(df_recurr, n, path("recurrence_pie_triplet.all"),
                                      robust_only=False, include_reference=True)


# ---------------- Main ----------------

def main():
    parser = argparse.ArgumentParser(description="Plot percent agreement and pathway recurrence")
    parser.add_argument("--results_dir", default="results",
                        help="Folder with percent_agreement.txt and pathway_recurrence.txt")
    parser.add_argument("--figures_dir", default="figures", help="Where to write the figures")
    parser.add_argument("--replicates", type=int, default=6,
                        help="Number of replicates used in the analysis (default: 6)")
    parser.add_argument("--format", default="png", help="Figure format: png, tiff, pdf, ... (default: png)")
    args = parser.parse_args()
    n = args.replicates

    df_pagrees = pd.read_csv(os.path.join(args.results_dir, "percent_agreement.txt"), sep="\t")
    df_recurr = pd.read_csv(os.path.join(args.results_dir, "pathway_recurrence.txt"), sep="\t")
    df_pagrees["Train_size"] = df_pagrees["Train_size"].astype(str)
    df_recurr["Train_size"] = df_recurr["Train_size"].astype(str)

    # Average the agreement over the repeated draws: one value per fold remains
    df_pagrees = average_over_draws(df_pagrees)

    os.makedirs(args.figures_dir, exist_ok=True)

    # Headline figure: agreement for each training size
    plot_agreement_vs_training_size(
        df_pagrees, os.path.join(args.figures_dir, f"agreement_vs_training_size.{args.format}"))

    # Detailed figures, one folder per training size
    for size in sorted(df_pagrees["Train_size"].unique(), key=size_sort_key):
        print(f"\n===== Training size: {size} =====")
        plot_one_training_size(df_pagrees[df_pagrees["Train_size"] == size],
                               df_recurr[df_recurr["Train_size"] == size],
                               n, os.path.join(args.figures_dir, f"n{size}"), args.format)

    print(f"\n[DONE] Figures written to {args.figures_dir}/")


if __name__ == "__main__":
    main()
