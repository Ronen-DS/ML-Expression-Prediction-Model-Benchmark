#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create a small SYNTHETIC dataset so the whole pipeline can be run end to end.

Nothing here is real data. The fake data is built so that a few gene
"programs" (gene sets) really are linked to survival, which gives the
pipeline something to find:

  * Every patient has a hidden activity level for each of N_PROGRAMS programs.
  * Every gene belongs to one program; its expression follows that program's
    activity plus noise.
  * Survival depends on a few programs (some raise risk, some lower it), and
    the survival programs differ a little between the two patient groups.
  * The cheap "gene panel" the model sees is 5 marker genes per program
    (10% of all genes). Like real panels (e.g. the L1000 landmark genes),
    markers are chosen to track their program well, so they follow it more
    strongly than the other genes do.

Output files (in --out_dir, default demo_data/):
    expression.csv      samples x genes, measured expression (log scale)
    clinical.csv        sample, group, time, event
    panel_genes.txt     one gene name per line: the input panel
    gene_sets.gmt       the programs as gene sets (GMT format, like MSigDB)

Usage:
    python make_synthetic_data.py
"""

import argparse
import os

import numpy as np
import pandas as pd

N_GENES = 2000
N_PROGRAMS = 40            # 40 programs x 50 genes = 2000 genes
PATIENTS_PER_GROUP = 300
MARKERS_PER_PROGRAM = 5    # panel genes per program -> 40 x 5 = 200 panel genes (10%)
MARKER_LOADING = 1.0       # markers follow their program strongly
OTHER_LOADING = (0.3, 0.7) # other genes follow their program more weakly (random in this range)

# Survival effect of each program, per group: {program index: effect size}
# Positive effect -> higher activity means higher risk (shorter survival).
SURVIVAL_EFFECTS = {
    "Cohort_A": {0: 1.0, 1: -1.0, 2: 0.8, 3: -0.6},
    "Cohort_B": {0: 1.0, 4: -1.0, 5: 0.8, 6: 0.6},
}


def main():
    parser = argparse.ArgumentParser(description="Create a synthetic demo dataset")
    parser.add_argument("--out_dir", default="demo_data")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    gene_names = [f"GENE{i:04d}" for i in range(1, N_GENES + 1)]
    genes_per_program = N_GENES // N_PROGRAMS
    # program_of_gene[g] = which program gene g belongs to
    program_of_gene = np.repeat(np.arange(N_PROGRAMS), genes_per_program)

    # The panel: pick MARKERS_PER_PROGRAM random genes from every program
    panel_idx = np.concatenate([
        rng.choice(np.where(program_of_gene == p)[0], size=MARKERS_PER_PROGRAM, replace=False)
        for p in range(N_PROGRAMS)])
    panel = sorted(gene_names[i] for i in panel_idx)

    baseline = rng.uniform(2, 10, N_GENES)              # average expression of each gene
    loading = rng.uniform(*OTHER_LOADING, N_GENES)      # how strongly a gene follows its program
    loading[panel_idx] = MARKER_LOADING                 # markers follow it strongly

    expression_parts, clinical_parts = [], []
    for group, effects in SURVIVAL_EFFECTS.items():
        n = PATIENTS_PER_GROUP
        samples = [f"{group}_P{i:03d}" for i in range(1, n + 1)]

        # Hidden program activities: one row per patient, one column per program
        activity = rng.normal(0, 1, size=(n, N_PROGRAMS))

        # Expression = baseline + loading * program activity + noise
        expr = baseline + loading * activity[:, program_of_gene] + rng.normal(0, 1, size=(n, N_GENES))
        expression_parts.append(pd.DataFrame(expr, index=samples, columns=gene_names))

        # Risk score from the survival programs -> exponential survival times
        risk = sum(effect * activity[:, p] for p, effect in effects.items())
        true_time = rng.exponential(scale=np.exp(-risk) * 5)
        censor_time = rng.uniform(1, 15, n)        # end of follow-up for each patient
        time = np.minimum(true_time, censor_time)
        event = (true_time <= censor_time).astype(int)  # 1 = died, 0 = censored (still alive)

        clinical_parts.append(pd.DataFrame({
            "sample": samples, "group": group, "time": time.round(3), "event": event}))

    expression = pd.concat(expression_parts)
    clinical = pd.concat(clinical_parts, ignore_index=True)

    # ---- Write the files ----
    expression.round(4).to_csv(os.path.join(args.out_dir, "expression.csv"), index_label="sample")
    clinical.to_csv(os.path.join(args.out_dir, "clinical.csv"), index=False)
    with open(os.path.join(args.out_dir, "panel_genes.txt"), "w") as f:
        f.write("\n".join(panel) + "\n")

    # GMT format: name <tab> description <tab> gene1 <tab> gene2 ...
    with open(os.path.join(args.out_dir, "gene_sets.gmt"), "w") as f:
        for p in range(N_PROGRAMS):
            members = [g for g, prog in zip(gene_names, program_of_gene) if prog == p]
            f.write("\t".join([f"PROGRAM_{p:02d}", "synthetic"] + members) + "\n")

    print(f"Wrote synthetic data to {args.out_dir}/: "
          f"{len(expression)} patients, {N_GENES} genes, {len(panel)} panel genes, {N_PROGRAMS} gene sets")


if __name__ == "__main__":
    main()
