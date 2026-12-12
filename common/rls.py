"""Rank-list stability (RLS) between saved top-K lists, after Oh et al. (CIKM 2022).

Two kinds of comparisons, both on the test split:

    perturbation  <Model>/del-<method>-n<k>/seed<s>  vs  <Model>/seed<s>
                  (same seed, so the difference comes only from the deletion)
    seed          <Model>/seed<a>  vs  <Model>/seed<b>, every pair of baseline seeds
                  (how much lists change without any deletion: the noise floor)

Per-user metrics, for lists A and B with overlap O_d = |A[:d] & B[:d]|:

    jaccard@10    O_10 / (20 - O_10)
    frbo@10       finite RBO with p=0.9, scaled so identical lists score 1 (Betello et al., 2024),
                  the same formula as RLSRSIP/src/util.py
    rbo@K         average overlap, mean of O_d / d for d = 1..K: RBO with p=1 as in the paper,
                  but over the saved top-K (100) instead of all items, so values are not
                  directly comparable to the paper's full-list RBO
    hit_changed   whether hit@10 differs between the two models

    conda run -n pmrs python -m common.rls --dataset ml-1m

Writes results/rls/<dataset>.csv (one row per comparison, with means over users)
and rls_users.csv into each perturbed run folder.
"""
import argparse
import itertools

import numpy as np
import pandas as pd

from common.paths import ROOT

FAMILIES = ("sequential", "graph")


def overlap_curve(a, b):
    """O_d for d = 1..K for each row; rows of a and b are top-K lists of distinct items."""
    n, k = a.shape
    curve = np.empty((n, k))
    cur = np.zeros(n)
    for d in range(k):
        cur = cur + (a[:, d] == b[:, d])
        if d:
            cur = cur + (b[:, :d] == a[:, d, None]).any(1) + (a[:, :d] == b[:, d, None]).any(1)
        curve[:, d] = cur
    return curve


def compare(dir_a, dir_b, p=0.9):
    users_a = pd.read_csv(dir_a / "test_users.csv")
    users_b = pd.read_csv(dir_b / "test_users.csv")
    assert (users_a["user"].values == users_b["user"].values).all(), "runs rank different users"
    a, b = np.load(dir_a / "test_topk.npy"), np.load(dir_b / "test_topk.npy")
    curve = overlap_curve(a, b)
    depth = np.arange(1, curve.shape[1] + 1)
    o10 = curve[:, 9]
    weights = p ** (depth[:10] - 1)
    return pd.DataFrame({
        "user": users_a["user"].values,
        "jaccard@10": o10 / (20 - o10),
        "frbo@10": (1 - p) * (curve[:, :10] / depth[:10] * weights).sum(1) / (1 - p ** 10),
        f"rbo@{curve.shape[1]}": (curve / depth).mean(1),
        "hit_changed": (users_a["hit@10"].values != users_b["hit@10"].values).astype(float),
        "ndcg_diff": users_b["ndcg@10"].values - users_a["ndcg@10"].values,
    })


def main():
    parser = argparse.ArgumentParser(description="Rank-list stability of perturbed and reseeded runs.")
    parser.add_argument("--dataset", required=True)
    args = parser.parse_args()

    rows = []
    for family in FAMILIES:
        for model_dir in sorted((ROOT / family / "runs" / args.dataset).glob("*")):
            baselines = {int(d.name[4:]): d for d in model_dir.glob("seed*") if (d / "metrics.json").exists()}
            for a, b in itertools.combinations(sorted(baselines), 2):
                per_user = compare(baselines[a], baselines[b])
                rows.append({"model": model_dir.name, "kind": "seed", "method": "none",
                             "seed": f"{a}-{b}", **per_user.drop(columns="user").mean()})
            for pert_dir in sorted(model_dir.glob("del-*")):
                for run_dir in sorted(pert_dir.glob("seed*")):
                    seed = int(run_dir.name[4:])
                    if not (run_dir / "metrics.json").exists() or seed not in baselines:
                        continue
                    per_user = compare(baselines[seed], run_dir)
                    per_user.to_csv(run_dir / "rls_users.csv", index=False)
                    rows.append({"model": model_dir.name, "kind": "perturbation", "method": pert_dir.name,
                                 "seed": str(seed), **per_user.drop(columns="user").mean()})

    if not rows:
        raise SystemExit(f"no runs found for {args.dataset}")
    table = pd.DataFrame(rows)
    out = ROOT / "results" / "rls" / f"{args.dataset}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    summary = table.groupby(["model", "kind", "method"]).mean(numeric_only=True)
    print(summary.round(3).to_string())
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
