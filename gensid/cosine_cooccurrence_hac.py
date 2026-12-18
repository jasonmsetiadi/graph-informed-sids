"""Build full-path semantic IDs with average linkage on cosine distances."""

import argparse
import csv
import hashlib
import json
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np
import scipy
from scipy.cluster.hierarchy import linkage
from scipy.sparse import csr_matrix
from scipy.spatial.distance import pdist

from gensid.generate_graph_cluster_indices import make_default_prefixes


DEFAULT_CONTENT_HAC_POWER = 5
DEFAULT_HYBRID_TAU = 30.0
DEFAULT_HYBRID_BETA = 1.0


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
    distances = np.ones(n * (n - 1) // 2, dtype=np.float64)
    for rows, columns, cosine in shared_user_cosines(item_users):
        offsets = n * rows - rows * (rows + 1) // 2 + columns - rows - 1
        distances[offsets] = np.clip(1.0 - cosine, 0.0, 1.0)
    return distances


def shared_user_cosines(item_users: csr_matrix) -> Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Yield upper-triangular pairs with at least one common training user."""
    n = item_users.shape[0]
    user_counts = item_users.getnnz(axis=1).astype(np.float64)
    users_by_item = item_users.T.tocsr()

    # Keep temporary co-occurrences sparse and limit them to a block of item rows.
    block_size = 128
    for start in range(0, n, block_size):
        cooccurrences = (item_users[start : start + block_size] @ users_by_item).tocoo()
        rows = cooccurrences.row.astype(np.int64) + start
        columns = cooccurrences.col
        upper = rows < columns
        rows, columns = rows[upper], columns[upper]
        cosine = cooccurrences.data[upper] / np.sqrt(user_counts[rows] * user_counts[columns])
        yield rows, columns, cosine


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
    histories: dict[str, list[int]],
    num_items: int,
    gap_percentile: float | None = None,
    *,
    analysis_csv: Path | None = None,
    analysis_only: bool = False,
) -> dict[str, list[str]]:
    item_users = training_item_users(histories, num_items)
    observed_mask = item_users.getnnz(axis=1) > 0
    observed = np.flatnonzero(observed_mask)
    unobserved = np.flatnonzero(~observed_mask)
    print(f"Cosine co-occurrence HAC: {len(observed):,} observed items, {len(unobserved):,} outside training.", flush=True)
    return build_tree_sid_index(
        condensed_cosine_distances(item_users[observed]), observed, gap_percentile, unobserved,
        analysis_csv=analysis_csv, analysis_only=analysis_only,
    )


def build_content_sid_index(
    embeddings: np.ndarray,
    gap_percentile: float | None = None,
    *,
    similarity_power: float = DEFAULT_CONTENT_HAC_POWER,
    analysis_csv: Path | None = None,
    content_pair_cache: Path | None = None,
    analysis_only: bool = False,
) -> dict[str, list[str]]:
    validate_content_embeddings(embeddings, similarity_power)
    print(f"Content HAC: {len(embeddings):,} catalog items, similarity power {similarity_power:g}.", flush=True)
    return build_tree_sid_index(
        content_cosine_distances(embeddings, similarity_power, content_pair_cache),
        np.arange(len(embeddings)), gap_percentile,
        analysis_csv=analysis_csv, analysis_only=analysis_only,
    )


def validate_content_embeddings(embeddings: np.ndarray, similarity_power: float) -> None:
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
        raise ValueError("Content HAC requires a finite two-dimensional item embedding matrix.")
    if not 0 < similarity_power < float("inf"):
        raise ValueError("Content HAC similarity power must be positive and finite.")
    zero_rows = np.flatnonzero(~np.any(embeddings, axis=1))
    if zero_rows.size:
        raise ValueError(f"Cosine distance is undefined for the zero embedding at item row {zero_rows[0]}.")


def content_pair_cache_path(cache_dir: Path, embeddings_path: Path) -> Path:
    signature = f"clipped-cosine-v1:{np.__version__}:{scipy.__version__}"
    digest = hashlib.sha256(signature.encode())
    with embeddings_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return cache_dir / f"{digest.hexdigest()}.npy"


def clipped_content_cosines(embeddings: np.ndarray, cache_path: Path | None = None) -> np.ndarray:
    if cache_path is not None:
        n = len(embeddings)
        try:
            with cache_path.open("rb") as stream:
                scores = np.load(stream, allow_pickle=False)
            if (
                isinstance(scores, np.ndarray)
                and scores.shape == (n * (n - 1) // 2,)
                and scores.dtype == np.float64
                and np.isfinite(scores).all()
            ):
                print(f"Using cached content pair scores from {cache_path}.", flush=True)
                return scores
        except (OSError, ValueError, EOFError):
            pass

    similarities = pdist(embeddings, metric="cosine")
    # Avoid allocating another condensed distance array.
    np.subtract(1.0, similarities, out=similarities)
    np.clip(similarities, 0.0, 1.0, out=similarities)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache_path.parent, prefix=".content-pairs-") as staging:
            temporary = Path(staging) / cache_path.name
            np.save(temporary, similarities, allow_pickle=False)
            temporary.replace(cache_path)
        print(f"Cached content pair scores at {cache_path}.", flush=True)
    return similarities


def content_cosine_distances(
    embeddings: np.ndarray, similarity_power: float, cache_path: Path | None = None,
) -> np.ndarray:
    distances = clipped_content_cosines(embeddings, cache_path)
    np.power(distances, similarity_power, out=distances)
    np.subtract(1.0, distances, out=distances)
    return distances


def calibrated_content_distances(embeddings: np.ndarray, cache_path: Path | None = None) -> np.ndarray:
    distances = clipped_content_cosines(embeddings, cache_path)
    reference = np.sort(distances)
    reference = reference[np.searchsorted(reference, 0.0, side="right"):]
    if reference.size:
        block_size = 1_000_000
        for start in range(0, distances.size, block_size):
            scores = distances[start:start + block_size]
            scores[:] = np.searchsorted(reference, scores, side="right") / reference.size
    return np.subtract(1.0, distances, out=distances)


def positive_p95(scores: np.ndarray) -> float:
    """Return the linear-interpolated P95 of nonzero scores."""
    positives = np.count_nonzero(scores)
    if not positives:
        return 0.0
    rank = 0.95 * (positives - 1)
    lower = int(np.floor(rank))
    start = scores.size - positives
    left, right = start + lower, start + int(np.ceil(rank))
    values = np.partition(scores, (left, right))
    return float(values[left] + (rank - lower) * (values[right] - values[left]))


def hybrid_cosine_distances(
    histories: dict[str, list[int]],
    embeddings: np.ndarray,
    *,
    tau: float = DEFAULT_HYBRID_TAU,
    beta: float = DEFAULT_HYBRID_BETA,
    similarity_power: float | None = None,
    calibration: Literal["linear", "percentile", "none"] = "linear",
    content_pair_cache: Path | None = None,
) -> np.ndarray:
    """Blend shared-user and content signals with adaptive reliability."""
    if similarity_power is None:
        similarity_power = DEFAULT_CONTENT_HAC_POWER if calibration == "none" else 1.0
    if calibration == "percentile" and similarity_power != 1:
        raise ValueError("Percentile calibration uses unpowered content cosine.")
    validate_content_embeddings(embeddings, similarity_power)
    if not 0 < tau < float("inf") or not 0 <= beta <= 1:
        raise ValueError("Hybrid HAC requires finite tau > 0 and beta in [0, 1].")

    n = len(embeddings)
    item_users = training_item_users(histories, n)
    collaborative_scale = 1.0
    collaborative_reference = None
    if calibration != "none":
        chunks = [cosine for _, _, cosine in shared_user_cosines(item_users) if cosine.size]
        if chunks:
            collaborative_reference = np.concatenate(chunks)
            del chunks
    if calibration == "linear":
        counts = item_users.getnnz(axis=1)
        distances = clipped_content_cosines(embeddings, content_pair_cache)
        np.power(distances, similarity_power, out=distances)
        content_scale = 1.0
        if collaborative_reference is not None:
            collaborative_p95 = float(np.percentile(collaborative_reference, 95, overwrite_input=True))
            content_p95 = positive_p95(distances)
            if content_p95 > 0:
                anchor = min(collaborative_p95, content_p95)
                collaborative_scale = anchor / collaborative_p95
                content_scale = anchor / content_p95
        collaborative_reference = None
        print(f"P95 linear scaling factors: collaborative={collaborative_scale:g}, content={content_scale:g}.", flush=True)
        distances *= content_scale
        np.subtract(1.0, distances, out=distances)
    elif calibration == "percentile":
        counts = item_users.getnnz(axis=1)
        distances = calibrated_content_distances(embeddings, content_pair_cache)
        if collaborative_reference is not None:
            collaborative_reference.sort()
    elif calibration == "none":
        train_items = (item for items in histories.values() for item in items[:-2])
        counts = np.bincount(np.fromiter(train_items, dtype=np.int64), minlength=n)
        distances = content_cosine_distances(embeddings, similarity_power, content_pair_cache)
    else:
        raise ValueError(f"Unknown hybrid calibration: {calibration}")
    reliability = np.sqrt(counts / (counts + tau))
    # Start with zero collaborative similarity for every pair. Update only
    # pairs with shared users afterwards, using the same condensed buffer.
    offset = 0
    for row in range(n - 1):
        width = n - row - 1
        row_distances = distances[offset:offset + width]
        weights = beta * reliability[row] * reliability[row + 1:]
        row_distances += weights * (1.0 - row_distances)
        offset += width

    for rows, columns, cosine in shared_user_cosines(item_users):
        if collaborative_reference is not None:
            cosine = np.searchsorted(collaborative_reference, cosine, side="right") / collaborative_reference.size
        offsets = n * rows - rows * (rows + 1) // 2 + columns - rows - 1
        distances[offsets] -= (beta * collaborative_scale) * reliability[rows] * reliability[columns] * cosine
    return np.clip(distances, 0.0, 1.0, out=distances)


def hac_tree(merges: np.ndarray, gap_percentile: float | None) -> tuple[dict[int, list[int]], float | None]:
    if gap_percentile is not None:
        return compress_tree(merges, gap_percentile)
    n = len(merges) + 1
    return {n + i: pair for i, pair in enumerate(merges[:, :2].astype(np.int64).tolist())}, None


def write_sid_length_analysis(
    path: Path, merges: np.ndarray | None, clustered_count: int, fallback_count: int,
    exported_percentile: float | None,
    *,
    sweep_only: bool = False,
) -> None:
    item_count = clustered_count + fallback_count
    if not item_count:
        raise ValueError("SID length analysis requires at least one catalog item.")
    percentiles = set(range(5, 101, 5))
    if not sweep_only and exported_percentile is not None:
        percentiles.add(exported_percentile)

    export_column = [] if sweep_only else ["is_exported"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "percentile", "merge_height_gap_threshold", *export_column, "items", "fallback_items",
            "mean_sid_length", "median_sid_length", "min_sid_length", "max_sid_length", "p95_sid_length",
        ])
        for percentile in (None, *sorted(percentiles)):
            lengths = np.full(item_count, 2, dtype=np.int64)
            threshold = None
            if merges is not None:
                tree, threshold = hac_tree(merges, percentile)
                stack = [(2 * clustered_count - 2, 0)]
                while stack:
                    node, depth = stack.pop()
                    if node < clustered_count:
                        lengths[node] = depth
                    else:
                        stack.extend((child, depth + 1) for child in tree[node])
            elif clustered_count == 1:
                lengths[0] = 1
            median, p95 = np.percentile(lengths, [50, 95])
            exported = [] if sweep_only else [percentile == exported_percentile]
            writer.writerow([
                "uncompressed" if percentile is None else percentile, threshold,
                *exported, item_count, fallback_count,
                lengths.mean(), median, lengths.min(), lengths.max(), p95,
            ])


def build_tree_sid_index(
    distances: np.ndarray,
    clustered_items: np.ndarray,
    gap_percentile: float | None,
    unclustered_items: Iterable[int] = (),
    *,
    analysis_csv: Path | None = None,
    analysis_sweep_only: bool = False,
    analysis_only: bool = False,
) -> dict[str, list[str]]:
    n = len(clustered_items)
    root = 2 * n - 2
    merges = None
    if n > 1:
        merges = linkage(distances, method="average")
        del distances
    if analysis_csv is not None:
        unclustered_items = tuple(unclustered_items)
        write_sid_length_analysis(
            analysis_csv, merges, n, len(unclustered_items), gap_percentile,
            sweep_only=analysis_sweep_only or analysis_only,
        )
    if analysis_only:
        return {}

    if merges is not None:
        tree, threshold = hac_tree(merges, gap_percentile)
        if threshold is not None:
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
    parser.add_argument("--interactions", type=Path, help="Histories using zero-based catalog rows")
    parser.add_argument("--embeddings", type=Path, help="NumPy embeddings in catalog row order")
    parser.add_argument("--content-pair-cache-dir", type=Path, help="Cache directory for clipped content cosine scores")
    parser.add_argument("--num-items", type=int, required=True)
    parser.add_argument("--output", type=Path, help="Write an item-to-SID index")
    parser.add_argument("--analysis-csv", type=Path, help="Write a SID length sweep CSV")
    parser.add_argument("--analysis-sweep-only", action="store_true",
                        help="Write a hybrid analysis CSV independent of the exported compression percentile")
    parser.add_argument("--gap-percentile", type=float, help="Percentile of positive linkage height gaps")
    parser.add_argument("--similarity-power", type=float, help="Exponent for content cosine similarity (default: 5)")
    parser.add_argument("--hybrid-tau", type=float, help="Interaction-count reliability smoothing (default: 30)")
    parser.add_argument("--hybrid-beta", type=float, help="Maximum collaborative weight (default: 1)")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument("--hybrid-percentile-calibration", dest="hybrid_calibration",
                             action="store_const", const="percentile", help="Use the earlier percentile-rank calibration")
    calibration.add_argument("--no-hybrid-percentile-calibration", dest="hybrid_calibration",
                             action="store_const", const="none", help="Use uncalibrated hybrid similarities")
    args = parser.parse_args()
    analysis_only = args.output is None
    if analysis_only and args.analysis_csv is None:
        parser.error("provide --output, --analysis-csv, or both")
    if args.interactions is None and args.embeddings is None:
        parser.error("provide --interactions, --embeddings, or both for hybrid HAC")
    if args.content_pair_cache_dir is not None and args.embeddings is None:
        parser.error("--content-pair-cache-dir requires --embeddings")
    hybrid = args.interactions is not None and args.embeddings is not None
    if args.analysis_sweep_only and (not hybrid or args.analysis_csv is None):
        parser.error("--analysis-sweep-only requires hybrid HAC with --analysis-csv")
    calibration_mode = (args.hybrid_calibration or "linear") if hybrid else "none"
    if not hybrid and (
        args.hybrid_tau is not None or args.hybrid_beta is not None or args.hybrid_calibration is not None
    ):
        parser.error("hybrid settings require both --interactions and --embeddings")
    if calibration_mode == "percentile" and args.similarity_power not in (None, 1):
        parser.error("percentile calibration uses --similarity-power 1")
    if args.gap_percentile is not None and not 0 <= args.gap_percentile <= 100:
        parser.error("--gap-percentile must be between 0 and 100")
    if args.similarity_power is not None and (
        args.embeddings is None or not 0 < args.similarity_power < float("inf")
    ):
        parser.error("--similarity-power requires --embeddings and a positive finite value")
    if args.interactions is not None:
        with args.interactions.open(encoding="utf-8") as interaction_file:
            histories = json.load(interaction_file)
    if args.embeddings is not None:
        embeddings = np.load(args.embeddings, mmap_mode="r", allow_pickle=False)
        if embeddings.ndim != 2 or embeddings.shape[0] != args.num_items:
            parser.error(f"--embeddings must have {args.num_items} rows, one per catalog item")
        default_power = DEFAULT_CONTENT_HAC_POWER if calibration_mode == "none" else 1
        power = default_power if args.similarity_power is None else args.similarity_power
        content_pair_cache = None
        if args.content_pair_cache_dir is not None:
            content_pair_cache = content_pair_cache_path(args.content_pair_cache_dir, args.embeddings)
        if hybrid:
            tau = DEFAULT_HYBRID_TAU if args.hybrid_tau is None else args.hybrid_tau
            beta = DEFAULT_HYBRID_BETA if args.hybrid_beta is None else args.hybrid_beta
            print(
                f"Hybrid HAC: {len(embeddings):,} catalog items, power {power:g}, tau {tau:g}, beta {beta:g}, "
                f"calibration {calibration_mode}.", flush=True,
            )
            if calibration_mode == "percentile":
                print("Calibrating positive scores over all catalog pairs with distinct-user reliability.", flush=True)
            index = build_tree_sid_index(
                hybrid_cosine_distances(
                    histories, embeddings, tau=tau, beta=beta, similarity_power=power,
                    calibration=calibration_mode, content_pair_cache=content_pair_cache,
                ),
                np.arange(args.num_items), args.gap_percentile, analysis_csv=args.analysis_csv,
                analysis_sweep_only=args.analysis_sweep_only, analysis_only=analysis_only,
            )
        else:
            index = build_content_sid_index(
                embeddings, args.gap_percentile, similarity_power=power, analysis_csv=args.analysis_csv,
                content_pair_cache=content_pair_cache, analysis_only=analysis_only,
            )
    else:
        index = build_sid_index(
            histories, args.num_items, args.gap_percentile, analysis_csv=args.analysis_csv, analysis_only=analysis_only,
        )
    if args.output is not None:
        with args.output.open("w", encoding="utf-8") as output:
            json.dump(index, output)


if __name__ == "__main__":
    main()
