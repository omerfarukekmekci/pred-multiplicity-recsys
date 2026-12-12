"""Choose training interactions to delete, as in Oh et al. (CIKM 2022).

Methods (ported from RLSRSIP/src/main.py):

    random    n random training interactions
    earliest  the first training interaction of n random users
    latest    the last training interaction of n random users
    casper    the n training interactions with the most descendants in the
              interaction-to-interaction dependency graph (IDAG)

The IDAG links each interaction to the next one of the same user and to the
next one of the same item, but only inside the last `look_back - 1`
interactions of that user or item (the window the model sees). Deleting an
interaction with many descendants is expected to cascade the furthest.

Only the training split is ever changed; valid and test stay frozen. The
chosen rows are cached in data/processed/<dataset>/perturbations/<tag>.json so
every model and run deletes exactly the same interactions.
"""
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order

from common.paths import processed_dir

METHODS = ("random", "earliest", "latest", "casper")


def tag(method, n, seed):
    """Name of a perturbation. CASPER is deterministic, the others depend on the seed."""
    base = f"del-{method}-n{n}"
    return base if method == "casper" else f"{base}-r{seed}"


def run_tag(method, n):
    """Folder name for perturbed runs; the seed is the run's own seed folder."""
    return f"del-{method}-n{n}"


def _casper(train, n, look_back):
    num = len(train)
    order = np.argsort(train["timestamp"].to_numpy(), kind="stable")  # time order, ties keep file order
    src, dst = [], []
    for col in ("user", "item"):
        df = pd.DataFrame({"key": train[col].to_numpy()[order], "node": order})
        from_end = df.groupby("key", sort=False).cumcount(ascending=False)
        kept = df[from_end < look_back - 1].sort_values("key", kind="stable")
        keys, nodes = kept["key"].to_numpy(), kept["node"].to_numpy()
        same = keys[1:] == keys[:-1]
        src.append(nodes[:-1][same])
        dst.append(nodes[1:][same])
    src, dst = np.concatenate(src), np.concatenate(dst)
    graph = sp.csr_matrix((np.ones(len(src), dtype=np.int8), (src, dst)), shape=(num, num))

    in_degree = np.bincount(dst, minlength=num)
    out_degree = np.bincount(src, minlength=num)
    # Roots without children count only themselves; non-roots get 0, as in the original.
    descendants = np.where(in_degree == 0, 1, 0)
    for root in np.flatnonzero((in_degree == 0) & (out_degree > 0)):
        descendants[root] = len(breadth_first_order(graph, root, directed=True, return_predecessors=False))
    # Largest first; ties go to the earliest row (the original's argsort left ties unspecified).
    return np.argsort(-descendants, kind="stable")[:n], descendants


def choose(dataset, train, method, n, seed, look_back=50):
    """Row positions in `train` to delete, cached per dataset and tag."""
    if method not in METHODS:
        raise ValueError(f"unknown perturbation {method!r}; choose from {METHODS}")
    cache = processed_dir(dataset) / "perturbations" / f"{tag(method, n, seed)}.json"
    if cache.exists():
        rows = json.loads(cache.read_text())["rows"]
        return np.array([r["row"] for r in rows], dtype=np.int64)

    rng = np.random.default_rng(seed)
    extra = {}
    if method == "random":
        rows = rng.choice(len(train), n, replace=False)
    elif method == "casper":
        rows, descendants = _casper(train, n, look_back)
        extra = {"look_back": look_back, "descendants": [int(descendants[r]) for r in rows]}
    else:
        grouped = pd.Series(np.arange(len(train))).groupby(train["user"].to_numpy())
        first_or_last = grouped.first() if method == "earliest" else grouped.last()
        users = rng.choice(first_or_last.index.to_numpy(), n, replace=False)
        rows = first_or_last.loc[users].to_numpy()

    rows = np.sort(np.asarray(rows, dtype=np.int64))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({
        "dataset": dataset, "method": method, "n": n, "seed": seed, **extra,
        "rows": [{"row": int(r), **{k: int(v) for k, v in train.iloc[r][["user", "item", "timestamp"]].items()}}
                 for r in rows],
    }, indent=2))
    return rows


def apply(split, rows):
    """A copy of the split with the given training rows removed."""
    return {**split, "train": split["train"].drop(index=split["train"].index[rows]).reset_index(drop=True)}
