"""Train every RecBole model (or a chosen subset) for a fixed epoch budget and seeds.

    conda run -n pmrs python -m common.train_all --epochs 5 --seeds 0 1 2
    conda run -n pmrs python -m common.train_all --epochs 300 --seeds 0 1 2 --models SASRec LightGCN --dataset steam goodreads_comics

Each (model, seed) runs in its own process, so every run gets its own log file
and a crash in one run does not stop the rest. A summary is printed at the end.
"""
import argparse
import subprocess
import sys
import time

from common.paths import ROOT

FAMILIES = ("sequential", "graph")


def available_models():
    """Map each model name to its family, from <family>/configs/<Model>.yaml."""
    return {p.stem: family for family in FAMILIES
            for p in sorted((ROOT / family / "configs").glob("*.yaml")) if p.stem != "family"}


def main():
    models = available_models()
    parser = argparse.ArgumentParser(description="Train all RecBole models on a frozen split.")
    parser.add_argument("--epochs", type=int, required=True, help="maximum training epochs per run")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--models", nargs="+", default=list(models), choices=list(models),
                        help="default: all models")
    parser.add_argument("--dataset", nargs="+", default=["ml-1m"],
                        help="one or more datasets, e.g. --dataset ml-1m steam")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="extra config overrides passed to every run, e.g. learning_rate=0.002")
    parser.add_argument("--perturb", nargs="+", default=[], metavar="METHOD",
                        help="deletion methods to run (random earliest latest casper); default: none")
    parser.add_argument("--n_delete", type=int, default=1, help="interactions each --perturb method deletes")
    args = parser.parse_args()
    # With --perturb, only perturbed runs are trained: they are compared against existing baselines.
    variants = [["--perturb", m, "--n_delete", str(args.n_delete)] for m in args.perturb] or [[]]

    results = []
    for dataset in args.dataset:
        for model in args.models:
            for variant in variants:
                name = variant[1] if variant else "baseline"
                for seed in args.seeds:
                    cmd = [sys.executable, "-m", f"{models[model]}.train", "--model", model,
                           "--dataset", dataset, "--seeds", str(seed), *variant,
                           "--set", f"epochs={args.epochs}", *args.set]
                    print(f"\n=== {dataset} {model} {name} seed{seed} ({args.epochs} epochs) ===", flush=True)
                    start = time.time()
                    code = subprocess.run(cmd, cwd=ROOT).returncode
                    results.append((dataset, model, name, seed, code, time.time() - start))

    print("\n=== summary ===")
    for dataset, model, name, seed, code, seconds in results:
        status = "ok" if code == 0 else f"FAILED (exit {code})"
        print(f"{dataset:20s} {model:10s} {name:9s} seed{seed:<3d} {status:16s} {seconds / 60:6.1f} min")
    sys.exit(int(any(code for *_, code, _ in results)))


if __name__ == "__main__":
    main()
