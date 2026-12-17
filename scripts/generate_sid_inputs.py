"""Build a tokenizer from processed dataset files and export SID and IST inputs."""

import argparse
import hashlib
import html
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from string import ascii_lowercase
from tempfile import TemporaryDirectory


REPO_ROOT = Path(__file__).resolve().parents[1]
EMBEDDING_MODEL = "google/flan-t5-xl"
EMBEDDER = EMBEDDING_MODEL.rsplit("/", 1)[-1]
EMBEDDING_BATCH_SIZE = 16
FIELD_TOKEN_LIMIT = 128
EMBEDDING_DIM = 2048


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    with path.open("w", encoding="utf-8") as output:
        json.dump(data, output, ensure_ascii=False, indent=4)
        output.write("\n")


def clean_item_field(value):
    if isinstance(value, list):
        text = " ".join(clean_item_field(part).rstrip(".") for part in value if part is not None)
    else:
        text = str(value)[1:-1] if isinstance(value, dict) else str(value or "")
        text = re.sub(r"</?\w+[^>]*>", "", html.unescape(text.strip()))
        text = re.sub(r'["\n\r]', "", text)
    text = text.strip()
    if not text:
        return ""
    if not text.endswith("."):
        text += "."
    return text if len(text) < 2000 else ""


def encode_item_embeddings(items, item_ids, device):
    import numpy as np
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoTokenizer, T5EncoderModel

    print(f"Encoding {len(item_ids):,} items with {EMBEDDING_MODEL}.", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
    model = T5EncoderModel.from_pretrained(EMBEDDING_MODEL, torch_dtype=torch.float32).to(device)
    model.eval()
    texts = []
    for item_id in item_ids:
        fields = [clean_item_field(items[item_id].get(field)) for field in ("title", "description")]
        texts.append([field for field in fields if field] or [""])

    # Match SST's per-field encoding, including how it pads missing fields within each batch.
    batches = []
    with torch.inference_mode():
        for start in tqdm(range(0, len(texts), EMBEDDING_BATCH_SIZE), desc="Embedding items"):
            batch = texts[start : start + EMBEDDING_BATCH_SIZE]
            pooled = []
            for position in range(max(map(len, batch))):
                field_texts = [fields[position] if position < len(fields) else "" for fields in batch]
                encoded = tokenizer(
                    field_texts, max_length=FIELD_TOKEN_LIMIT, truncation=True, padding=True, return_tensors="pt"
                ).to(device)
                mask = encoded.attention_mask
                hidden = model(input_ids=encoded.input_ids, attention_mask=mask).last_hidden_state
                pooled.append((hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1))
            batches.append(torch.stack(pooled).mean(dim=0).cpu().numpy())
    return np.concatenate(batches)


def get_embeddings_path(args, items, item_ids, device):
    import numpy as np

    if args.embeddings_path is not None:
        path = args.embeddings_path.resolve()
    else:
        catalog_digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
        cache_dir = REPO_ROOT / "cache" / "sid_inputs" / args.dataset
        name = f"{EMBEDDER}-fields{FIELD_TOKEN_LIMIT}-batch{EMBEDDING_BATCH_SIZE}-{catalog_digest}.npy"
        path = cache_dir / name
        if not path.is_file():
            cache_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=cache_dir) as staging:
                temporary = Path(staging) / name
                np.save(temporary, encode_item_embeddings(items, item_ids, device))
                temporary.replace(path)

    embeddings = np.load(path, mmap_mode="r", allow_pickle=False)
    expected_shape = (len(item_ids), EMBEDDING_DIM)
    if embeddings.shape != expected_shape or embeddings.dtype != np.float32 or not np.isfinite(embeddings).all():
        raise ValueError(f"{path} must contain a finite float32 array of shape {expected_shape}.")
    print(f"Using item embeddings from {path}.", flush=True)
    return path


def prepare_row_histories(interactions, item_ids, path):
    # The tokenizer entry points use embedding row numbers as item IDs.
    item_to_row = {item_id: row for row, item_id in enumerate(item_ids)}
    row_histories = {
        user: [item_to_row[str(item)] for item in history]
        for user, history in interactions.items()
    }
    save_json(path, row_histories)


def train_rqvae(args, embeddings_path, histories_path, work_dir, device):
    cache = histories_path.parent
    (cache / f"{args.dataset}.emb-{EMBEDDER}-td.npy").symlink_to(embeddings_path)

    # The repository's RQ-VAE uses the first n-2 events in each history for fitting.
    subprocess.run(
        [
            sys.executable, "-u", str(REPO_ROOT / "main_gensid.py"),
            f"--root_path={work_dir}",
            f"--dataset={args.dataset}",
            f"--embedder={EMBEDDER}",
            "--saved_model_dir=rqvae",
            f"--device={device}",
            f"--global_seed={args.seed}",
            f"--epochs={args.epochs}",
            "--disable_tensorboard",
            "--num_workers=0",
            "--eval_step=100",
            "--num_emb_list", "256", "256", "256", "256",
            "--layers", "512", "256", "128", "64",
            "--quant_loss_weight=0.25",
            "--alpha=0.0",
            "--beta=0.0",
            "--disable_cf_loss",
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return load_json(cache / f"{args.dataset}.index.rqvae.json")


def cluster_recursive(args, embeddings_path, work_dir, device, histories_path=None):
    hierarchy_path = work_dir / "graph_hierarchy_labels.json"
    index_path = work_dir / "index.json"
    if args.tokenizer == "recdmon":
        cluster_args = [
            "--method=recursive_dmon",
            f"--interactions_path={histories_path}",
            "--graph_type=adjacent_cooc",
            "--skip_n_last=2",
            "--lr=3e-4",
            "--assign_hidden_dim=256",
            "--dropout=0.0",
            f"--recursive_epochs={args.recursive_epochs}",
            "--max_dense_nodes=100000",
            f"--device={device}",
        ]
        if args.adaptive_branching:
            cluster_args.append(f"--branch_selection_epochs={args.branch_selection_epochs}")
        unclustered_strategy = "shared"
    else:
        cluster_args = [
            "--method=recursive_kmeans",
            "--graph_embedding_method=semantic",
            "--embedding_only",
            "--device=cpu",
        ]
        unclustered_strategy = "error"
    if args.adaptive_branching:
        cluster_args.append("--adaptive_branching")
    if args.adaptive_leaf_size is None:
        cluster_args.append(f"--recursive_levels={args.recursive_levels}")
    else:
        cluster_args.append(f"--adaptive_leaf_size={args.adaptive_leaf_size}")
    subprocess.run(
        [
            sys.executable, "-u", str(REPO_ROOT / "gensid" / "hierarchical_mincut_clustering.py"),
            *cluster_args,
            f"--embeddings_path={embeddings_path}",
            f"--recursive_factor={args.recursive_factor}",
            f"--seed={args.seed}",
            f"--output_dir={work_dir}",
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    if args.adaptive_leaf_size is None:
        index_args = ["--append_unique_leaf", f"--unique_prefix=<{ascii_lowercase[args.recursive_levels]}_{{}}>"]
    else:
        index_args = ["--adaptive_depth"]
    subprocess.run(
        [
            sys.executable, "-u", str(REPO_ROOT / "gensid" / "generate_graph_cluster_indices.py"),
            f"--labels_path={hierarchy_path}",
            f"--output_file={index_path}",
            f"--unclustered_strategy={unclustered_strategy}",
            *index_args,
        ],
        cwd=REPO_ROOT,
        check=True,
    )
    return load_json(index_path)


def export_bundle(dataset, index, interactions, interactions_json, output_dir, *, analysis_csv=None):
    item_to_sid = {item: "".join(tokens) for item, tokens in index.items()}
    counts = Counter(str(item) for history in interactions.values() for item in history)
    sid_to_pid = defaultdict(list)
    for item, sid in item_to_sid.items():
        sid_to_pid[sid].append({"pid": item, "count": counts[item]})
    for candidates in sid_to_pid.values():
        candidates.sort(key=lambda entry: (-entry["count"], int(entry["pid"])))

    train_data = []
    for user, items in interactions.items():
        if len(items) < 4:
            continue
        target = str(items[-3])
        train_data.append({
            "text": "".join(item_to_sid[str(item)] for item in items[:-3]),
            "sid_ground_truth": [item_to_sid[target]],
            "pid_ground_truth": [target],
            "user_id": user,
        })

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent, prefix=".sid-inputs-") as staging:
        bundle = Path(staging) / "bundle"
        bundle.mkdir()
        save_json(bundle / f"{dataset}.index.json", index)
        (bundle / f"{dataset}.inter.json").write_bytes(interactions_json)
        save_json(bundle / f"{dataset}.sid2pid.json", sid_to_pid)
        save_json(bundle / "train_data.json", train_data)
        if analysis_csv is not None:
            (bundle / "sid_length_analysis.csv").write_bytes(analysis_csv.read_bytes())
        bundle.rename(output_dir)
    print(f"Wrote {len(index):,} item SIDs and {len(train_data):,} IST training rows to {output_dir}.")


def save_shared_analysis(source: Path, destination: Path) -> None:
    contents = source.read_bytes()
    if destination.is_file() and destination.read_bytes() == contents:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".hac-analysis-") as staging:
        temporary = Path(staging) / destination.name
        temporary.write_bytes(contents)
        temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["Beauty", "Instruments", "Yelp"], required=True)
    parser.add_argument(
        "--tokenizer",
        type=str.lower,
        choices=["rqvae", "recursive_kmeans", "recdmon", "cosine_hac", "content_hac", "hybrid_hac"],
        required=True,
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with the matching item and interaction JSON files")
    parser.add_argument("--output-dir", type=Path, help="New or empty directory for the four exported files")
    parser.add_argument("--hac-analysis-only", action="store_true",
                        help="Write the HAC percentile sweep to analysis/ without exporting a SID bundle")
    parser.add_argument("--device", help="PyTorch device, defaults to CUDA when available or CPU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20000)
    parser.add_argument("--embeddings-path", type=Path, help="Existing FLAN-T5-XL .npy matrix, sorted by numeric item ID")
    parser.add_argument(
        "--hac-similarity-power", type=float,
        help="Content cosine exponent (5 without calibration, 1 with calibration)",
    )
    parser.add_argument("--hac-hybrid-tau", type=float, help="Hybrid HAC interaction-count smoothing (default: 30)")
    parser.add_argument("--hac-hybrid-beta", type=float, help="Hybrid HAC maximum collaborative weight (default: 1)")
    calibration = parser.add_mutually_exclusive_group()
    calibration.add_argument(
        "--hac-hybrid-percentile-calibration", action="store_true", default=None,
        help="Calibrate positive similarities before hybrid fusion (default)",
    )
    calibration.add_argument(
        "--no-hac-hybrid-percentile-calibration", dest="hac_hybrid_percentile_calibration", action="store_false",
        help="Use uncalibrated hybrid similarities",
    )
    hac_compression = parser.add_mutually_exclusive_group()
    hac_compression.add_argument("--hac-gap-percentile", type=float, help="Cosine HAC height-gap percentile (default: 5)")
    hac_compression.add_argument("--hac-no-compression", action="store_true", help="Keep the original cosine HAC binary paths")
    parser.add_argument("--recursive-factor", type=int, help="Maximum children per split (default: 6, or 10 with adaptive branching)")
    parser.add_argument("--recursive-levels", type=int, default=4, help="Number of levels for fixed-depth clustering")
    parser.add_argument("--recursive-epochs", type=int, default=1000, help="Training epochs per RecDMoN split")
    parser.add_argument("--adaptive-leaf-size", type=int, help="Stop recursive branches at or below this item count")
    parser.add_argument("--adaptive-branching", action="store_true", help="Choose branch counts by K-means silhouette or RecDMoN modularity")
    parser.add_argument("--branch-selection-epochs", type=int, default=50, help="Screening epochs per RecDMoN candidate")
    args = parser.parse_args()
    uses_hac_content = args.tokenizer in {"content_hac", "hybrid_hac"}
    is_hac = args.tokenizer == "cosine_hac" or uses_hac_content
    if args.hac_analysis_only and (
        not is_hac or args.output_dir is not None or args.hac_gap_percentile is not None or args.hac_no_compression
    ):
        parser.error("--hac-analysis-only requires a HAC tokenizer and runs the full sweep without SID export options")
    calibrated = args.tokenizer == "hybrid_hac" and args.hac_hybrid_percentile_calibration is not False
    if args.hac_similarity_power is not None and (
        not uses_hac_content or not 0 < args.hac_similarity_power < float("inf")
    ):
        parser.error("--hac-similarity-power requires content_hac or hybrid_hac and a positive finite value")
    default_power = 1 if calibrated else 5
    content_power = default_power if args.hac_similarity_power is None else args.hac_similarity_power
    if args.tokenizer != "hybrid_hac" and (
        args.hac_hybrid_tau is not None
        or args.hac_hybrid_beta is not None
        or args.hac_hybrid_percentile_calibration is not None
    ):
        parser.error("hybrid HAC settings require --tokenizer hybrid_hac")
    if calibrated and content_power != 1:
        parser.error("percentile calibration uses --hac-similarity-power 1")
    hybrid_tau = 30.0 if args.hac_hybrid_tau is None else args.hac_hybrid_tau
    hybrid_beta = 1.0 if args.hac_hybrid_beta is None else args.hac_hybrid_beta
    if not 0 < hybrid_tau < float("inf") or not 0 <= hybrid_beta <= 1:
        parser.error("--hac-hybrid-tau must be positive and finite and --hac-hybrid-beta must be between 0 and 1")
    if args.hac_gap_percentile is not None and (
        not is_hac or not 0 <= args.hac_gap_percentile <= 100
    ):
        parser.error("--hac-gap-percentile requires a HAC tokenizer and a percentile between 0 and 100")
    if args.hac_no_compression and not is_hac:
        parser.error("--hac-no-compression requires a HAC tokenizer")
    if is_hac and not args.hac_analysis_only and not args.hac_no_compression and args.hac_gap_percentile is None:
        args.hac_gap_percentile = 5
    if args.recursive_factor is None:
        args.recursive_factor = 10 if args.adaptive_branching else 6
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    if args.tokenizer in {"recursive_kmeans", "recdmon"}:
        if args.recursive_factor < 2:
            parser.error("--recursive-factor must be at least 2")
        if args.adaptive_leaf_size is None and not 1 <= args.recursive_levels <= 25:
            parser.error("--recursive-levels must be between 1 and 25")
    if args.tokenizer == "recdmon" and args.recursive_epochs < 1:
        parser.error("--recursive-epochs must be positive")
    if args.adaptive_leaf_size is not None and (
        args.adaptive_leaf_size < 1 or args.tokenizer not in {"recursive_kmeans", "recdmon"}
    ):
        parser.error("--adaptive-leaf-size must be positive and requires recursive_kmeans or recdmon")
    if args.adaptive_branching:
        if args.tokenizer not in {"recursive_kmeans", "recdmon"}:
            parser.error("--adaptive-branching requires recursive_kmeans or recdmon")
        if args.tokenizer == "recdmon" and args.branch_selection_epochs < 1:
            parser.error("--branch-selection-epochs must be positive for adaptive RecDMoN")

    output_name = f"{args.dataset}_{args.tokenizer}"
    if calibrated:
        output_name += "_percentile"
    elif uses_hac_content:
        output_name += f"_power{content_power:g}"
    shared_analysis = None
    if args.tokenizer == "hybrid_hac":
        output_name += f"_tau{hybrid_tau:g}_beta{hybrid_beta:g}"
    if args.tokenizer == "hybrid_hac" or args.hac_analysis_only:
        shared_analysis = REPO_ROOT / "analysis" / f"{output_name}_sid_length_analysis.csv"
    if args.adaptive_branching:
        output_name += "_adaptive_branch"
    if args.hac_gap_percentile is not None:
        output_name += f"_gap_p{args.hac_gap_percentile:g}"
    if args.adaptive_leaf_size is not None or is_hac:
        output_name += "_varlen"
    output_dir = args.output_dir or REPO_ROOT / "data" / output_name
    if not args.hac_analysis_only and output_dir.exists() and (
        not output_dir.is_dir() or any(output_dir.iterdir())
    ):
        parser.error(f"output directory must be new or empty: {output_dir}")

    items_path = args.input_dir / f"{args.dataset}.item.json"
    interactions_path = args.input_dir / f"{args.dataset}.inter.json"
    try:
        items = load_json(items_path)
        interactions_json = interactions_path.read_bytes()
        interactions = json.loads(interactions_json)
        if not isinstance(items, dict) or not all(isinstance(metadata, dict) for metadata in items.values()):
            raise ValueError("Catalog JSON must map item IDs to metadata objects.")
        if not isinstance(interactions, dict) or not all(isinstance(history, list) for history in interactions.values()):
            raise ValueError("Interaction JSON must map user IDs to lists of item IDs.")
        if not items or any(not item.isdecimal() or str(int(item)) != item for item in items):
            raise ValueError("Catalog keys must be canonical nonnegative integer strings.")
        missing = {str(item) for history in interactions.values() for item in history} - items.keys()
        if missing:
            raise ValueError(f"{len(missing)} interaction items are missing from the catalog, including {min(missing)!r}.")
        item_ids = sorted(items, key=int)
        if args.tokenizer != "cosine_hac":
            device = args.device
            if device is None and (args.embeddings_path is None or args.tokenizer in {"rqvae", "recdmon"}):
                import torch

                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            embeddings_path = get_embeddings_path(args, items, item_ids, device)
        with TemporaryDirectory(prefix=f"{args.tokenizer}-") as temporary:
            work_dir = Path(temporary)
            histories_path = None
            analysis_csv = None
            if args.tokenizer in {"rqvae", "recdmon", "cosine_hac", "hybrid_hac"}:
                cache = work_dir / "cache" / "gensid" / args.dataset
                cache.mkdir(parents=True)
                histories_path = cache / f"{args.dataset}.inter.json"
                prepare_row_histories(interactions, item_ids, histories_path)
            if is_hac:
                index_path = work_dir / "index.json"
                analysis_csv = work_dir / "sid_length_analysis.csv"
                source_args = []
                if uses_hac_content:
                    pair_cache = REPO_ROOT / "cache" / "sid_inputs" / args.dataset / "content_pair_scores"
                    source_args.extend([
                        "--embeddings", str(embeddings_path), "--similarity-power", str(content_power),
                        "--content-pair-cache-dir", str(pair_cache),
                    ])
                if histories_path is not None:
                    source_args.extend(["--interactions", str(histories_path)])
                if args.tokenizer == "hybrid_hac":
                    source_args.extend(["--hybrid-tau", str(hybrid_tau), "--hybrid-beta", str(hybrid_beta)])
                    source_args.append("--analysis-sweep-only")
                    if not calibrated:
                        source_args.append("--no-hybrid-percentile-calibration")
                hac_args = []
                if not args.hac_analysis_only:
                    hac_args.extend(["--output", str(index_path)])
                if args.hac_gap_percentile is not None:
                    hac_args.extend(["--gap-percentile", str(args.hac_gap_percentile)])
                subprocess.run(
                    [
                        sys.executable, "-u", "-m", "gensid.cosine_cooccurrence_hac",
                        "--num-items", str(len(item_ids)),
                        "--analysis-csv", str(analysis_csv),
                        *source_args, *hac_args,
                    ],
                    cwd=REPO_ROOT,
                    check=True,
                )
                if args.hac_analysis_only:
                    save_shared_analysis(analysis_csv, shared_analysis)
                    print(f"SID length sweep: {shared_analysis}")
                    return
                row_index = load_json(index_path)
            elif args.tokenizer == "rqvae":
                row_index = train_rqvae(args, embeddings_path, histories_path, work_dir, device)
            else:
                row_index = cluster_recursive(args, embeddings_path, work_dir, device, histories_path)
            index = {item_id: row_index[str(row)] for row, item_id in enumerate(item_ids)}
            if shared_analysis is not None:
                save_shared_analysis(analysis_csv, shared_analysis)
            export_bundle(
                args.dataset, index, interactions, interactions_json, output_dir,
                analysis_csv=analysis_csv if shared_analysis is None else None,
            )
            if shared_analysis is not None:
                print(f"SID length sweep: {shared_analysis}")
    except subprocess.CalledProcessError as error:
        command = error.cmd[3] if error.cmd[2] == "-m" else Path(error.cmd[2]).name
        parser.exit(1, f"{command} failed with exit status {error.returncode}.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Could not generate SID inputs: {error}\n")


if __name__ == "__main__":
    main()
