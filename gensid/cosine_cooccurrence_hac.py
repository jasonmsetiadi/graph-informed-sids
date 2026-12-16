"""Build full-path semantic IDs with average linkage on cosine distances."""

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.sparse import csr_matrix
from scipy.spatial.distance import pdist

from gensid.generate_graph_cluster_indices import make_default_prefixes


DEFAULT_CONTENT_HAC_POWER = 5


def training_item_users(histories: dict[str, list[int]], num_items: int) -> csr_matrix:
    item_rows = []
    user_columns = []
    for user, history in enumerate(histories.values()):
        training_items = set(history[:-2])
        item_rows.extend(training_items)
        user_columns.extend([user] * len(training_items))
    return csr_matrix(
        (np.ones(len(item_rows), dtype=np.int64), (item_rows, user_columns)),
        shape=(num_items, len(histories)),
    )


def condensed_cosine_distances(item_users: csr_matrix) -> np.ndarray:
    """Compute distances for observed items in SciPy's condensed row order."""
    n = item_users.shape[0]
    user_counts = item_users.getnnz(axis=1).astype(np.float64)
    distances = np.ones(n * (n - 1) // 2, dtype=np.float64)
    users_by_item = item_users.T.tocsr()

    # Keep temporary co-occurrences sparse and limit them to a block of item rows.
    block_size = 128
    for start in range(0, n, block_size):
        cooccurrences = (item_users[start : start + block_size] @ users_by_item).tocoo()
        rows = cooccurrences.row.astype(np.int64) + start
        columns = cooccurrences.col
        upper = rows < columns
        rows, columns = rows[upper], columns[upper]
        offsets = n * rows - rows * (rows + 1) // 2 + columns - rows - 1
        cosine = cooccurrences.data[upper] / np.sqrt(user_counts[rows] * user_counts[columns])
        distances[offsets] = np.clip(1.0 - cosine, 0.0, 1.0)
    return distances


def compress_tree(merges: np.ndarray, percentile: float) -> tuple[dict[int, list[int]], float]:
    """Contract small height changes while keeping every original item leaf."""
    n = len(merges) + 1
    children = merges[:, :2].astype(np.int64)
    heights = merges[:, 2]
    parents, slots = np.nonzero(children >= n)
    gaps = heights[parents] - heights[children[parents, slots] - n]
    positive_gaps = gaps[gaps > 0]
    threshold = float(np.percentile(positive_gaps, percentile)) if positive_gaps.size else 0.0

    root = 2 * n - 2
    tree: dict[int, list[int]] = {root: []}
    stack = [(int(child), root) for child in reversed(children[-1])]
    while stack:
        node, ancestor = stack.pop()
        if node < n:
            tree[ancestor].append(node)
            continue

        gap = heights[ancestor - n] - heights[node - n]
        if gap > 0 and gap >= threshold:
            tree[ancestor].append(node)
            tree[node] = []
            ancestor = node
        stack.extend((int(child), ancestor) for child in reversed(children[node - n]))

    return tree, threshold


def build_sid_index(
    histories: dict[str, list[int]], num_items: int, gap_percentile: float | None = None,
) -> dict[str, list[str]]:
    item_users = training_item_users(histories, num_items)
    observed_mask = item_users.getnnz(axis=1) > 0
    observed = np.flatnonzero(observed_mask)
    unobserved = np.flatnonzero(~observed_mask)
    print(f"Cosine co-occurrence HAC: {len(observed):,} observed items, {len(unobserved):,} outside training.", flush=True)
    return build_tree_sid_index(
        condensed_cosine_distances(item_users[observed]), observed, gap_percentile, unobserved,
    )


def build_content_sid_index(
    embeddings: np.ndarray,
    gap_percentile: float | None = None,
    *,
    similarity_power: float = DEFAULT_CONTENT_HAC_POWER,
) -> dict[str, list[str]]:
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
        raise ValueError("Content HAC requires a finite two-dimensional item embedding matrix.")
    if not 0 < similarity_power < float("inf"):
        raise ValueError("Content HAC similarity power must be positive and finite.")
    zero_rows = np.flatnonzero(~np.any(embeddings, axis=1))
    if zero_rows.size:
        raise ValueError(f"Cosine distance is undefined for the zero embedding at item row {zero_rows[0]}.")
    print(f"Content HAC: {len(embeddings):,} catalog items, similarity power {similarity_power:g}.", flush=True)
    return build_tree_sid_index(
        content_cosine_distances(embeddings, similarity_power), np.arange(len(embeddings)), gap_percentile,
    )


def content_cosine_distances(embeddings: np.ndarray, similarity_power: float) -> np.ndarray:
    distances = pdist(embeddings, metric="cosine")
    # Avoid allocating another condensed distance array.
    np.subtract(1.0, distances, out=distances)
    np.clip(distances, 0.0, 1.0, out=distances)
    np.power(distances, similarity_power, out=distances)
    np.subtract(1.0, distances, out=distances)
    return distances


def build_tree_sid_index(
    distances: np.ndarray,
    clustered_items: np.ndarray,
    gap_percentile: float | None,
    unclustered_items: Iterable[int] = (),
) -> dict[str, list[str]]:
    n = len(clustered_items)
    root = 2 * n - 2
    if n > 1:
        merges = linkage(distances, method="average")
        del distances
        if gap_percentile is None:
            tree = {n + i: pair for i, pair in enumerate(merges[:, :2].astype(np.int64).tolist())}
        else:
            tree, threshold = compress_tree(merges, gap_percentile)
            print(f"HAC height-gap threshold at P{gap_percentile:g}: {threshold:.6g}.", flush=True)

    reserved = len(tree[root]) if n > 1 else 2
    index = {str(item): [f"<a_{reserved}>", f"<b_{rank}>"] for rank, item in enumerate(unclustered_items)}
    if n <= 1:
        if n == 1:
            index[str(clustered_items[0])] = ["<a_0>"]
        return index

    prefixes = make_default_prefixes(n - 1)
    stack = [(root, 0, 0)]
    path = []
    lengths = []
    while stack:
        node, depth, child_rank = stack.pop()
        if depth:
            del path[depth - 1 :]
            path.append(prefixes[depth - 1].format(child_rank))
        if node < n:
            index[str(clustered_items[node])] = path.copy()
            lengths.append(depth)
        else:
            children = tree[node]
            stack.extend((children[rank], depth + 1, rank) for rank in range(len(children) - 1, -1, -1))

    median, p95 = np.percentile(lengths, [50, 95])
    print(f"Tree SID lengths: min={min(lengths)}, median={median:g}, p95={p95:g}, max={max(lengths)}.")
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--interactions", type=Path, help="Histories using zero-based catalog rows")
    source.add_argument("--embeddings", type=Path, help="NumPy embeddings in catalog row order")
    parser.add_argument("--num-items", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gap-percentile", type=float, help="Percentile of positive linkage height gaps")
    parser.add_argument("--similarity-power", type=float, help="Exponent for content cosine similarity (default: 5)")
    args = parser.parse_args()
    if args.gap_percentile is not None and not 0 <= args.gap_percentile <= 100:
        parser.error("--gap-percentile must be between 0 and 100")
    if args.similarity_power is not None and (
        args.embeddings is None or not 0 < args.similarity_power < float("inf")
    ):
        parser.error("--similarity-power requires --embeddings and a positive finite value")
    if args.embeddings is not None:
        embeddings = np.load(args.embeddings, mmap_mode="r", allow_pickle=False)
        if embeddings.ndim != 2 or embeddings.shape[0] != args.num_items:
            parser.error(f"--embeddings must have {args.num_items} rows, one per catalog item")
        power = DEFAULT_CONTENT_HAC_POWER if args.similarity_power is None else args.similarity_power
        index = build_content_sid_index(embeddings, args.gap_percentile, similarity_power=power)
    else:
        with args.interactions.open(encoding="utf-8") as interaction_file:
            histories = json.load(interaction_file)
        index = build_sid_index(histories, args.num_items, args.gap_percentile)
    with args.output.open("w", encoding="utf-8") as output:
        json.dump(index, output)


if __name__ == "__main__":
    main()
