# Graph-Informed Semantic IDs (GrIS Framework)

Official implementation of "Neither Black nor White: Balancing Semantic and Collaborative Signals with Graph-Informed Semantic IDs (GrIS)".

## Project Structure

- `gensid`: Based on the [LETTER codebase](https://github.com/HonghuiBao2000/LETTER), extended to generate graph-based semantic IDs via non-parametric message passing.
- `genrec`: Based on [MemGen-GR](https://github.com/Jamesding000/MemGen-GR) and [phonism's](https://github.com/phonism/genrec) codebases, contains the GR and atomic baselines (SASRec, HSTU, and TIGER). Several improvements were added, including fixed evaluation in case of SID collisions, enhanced logging/results saving, a tokenizer abstraction to easily add new models, improved config handling, extended dataset and tokenizer classes to work with extra sequence columns (e.g. time and rating), and support for new datasets ([MIND-small](https://msnews.github.io/#getting-started) and [Yelp](https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset/download?datasetVersionNumber=1)).

## Installation

```shell
conda create -n gr_env python=3.11 -y
conda activate gr_env
pip install -r requirements.txt
pip install torch_geometric pyg_lib torch_scatter torch_sparse torch_cluster \
  -f https://data.pyg.org/whl/torch-2.11.0+cu126.html
```

The pinned PyTorch CUDA 12.6 build supports NVIDIA V100 GPUs (compute capability
7.0). On a machine without a compatible NVIDIA GPU, install the CPU-only PyTorch
build instead of using the CUDA wheel index above.

## Exporting SID inputs for fixed SID and IST

The exporter supports the processed `Beauty`, `Instruments`, and `Yelp` datasets.
Put the matching `<dataset>.item.json` and `<dataset>.inter.json` in
`data/<dataset>/`. For example, to train Beauty:

```shell
python scripts/generate_sid_inputs.py --dataset Beauty --tokenizer rqvae \
  --input-dir data/Beauty
```

For embedding-based tokenizers, the exporter uses `google/flan-t5-xl` with the SST TIGER-KM embedding
recipe. It encodes titles and descriptions separately with a 128-token cap
per field, mean-pools the non-padding token states, and averages the field
vectors. It exports
`<dataset>.index.json`, `<dataset>.inter.json`, `<dataset>.sid2pid.json`, and
`train_data.json` to `data/<dataset>_<tokenizer>/`, for example `data/Beauty_rqvae/`.
The reverse mapping counts
full histories. The IST corpus uses histories with at least four events and
holds out each user's last two interactions. Use `--output-dir` for a
different destination or `--epochs` to override the 20,000-epoch default.

To generate SIDs with recursive K-means on the same embeddings, run:

```shell
python scripts/generate_sid_inputs.py --dataset Beauty --tokenizer recursive_kmeans \
  --input-dir data/Beauty
```

This clusters the full catalog by content and writes the four files to
`data/Beauty_recursive_kmeans/`. The default is four levels with up to six
children per cluster, followed by a fifth token that distinguishes items with
the same cluster path. Change the tree with `--recursive-levels` and
`--recursive-factor`. The tokenizers reuse embeddings cached under
`cache/sid_inputs/<dataset>/`. Use `--embeddings-path` to supply a precomputed
FLAN-T5-XL float32 `.npy` matrix in ascending numeric item ID order.

To generate RecDMoN SIDs using the same embeddings and an interaction graph, run:

```shell
python scripts/generate_sid_inputs.py --dataset Beauty --tokenizer recdmon \
  --input-dir data/Beauty
```

RecDMoN builds an adjacent-item graph from histories with the last two events
held out. It defaults to six children per split, four levels, and 1,000
training epochs per split. Use `--recursive-factor`, `--recursive-levels`, or
`--recursive-epochs` to change those settings. Items absent from the training
graph share a reserved cluster path and receive distinct final tokens. The
four files are written to `data/Beauty_recdmon/`.

For either recursive tokenizer, pass `--adaptive-leaf-size N` to stop a branch
when it contains at most `N` items or a split produces a single child.
`--recursive-levels` applies to fixed-depth runs. For example:

```shell
python scripts/generate_sid_inputs.py --dataset Beauty --tokenizer recdmon \
  --input-dir data/Beauty --adaptive-leaf-size 5
```

Adaptive-depth runs add `_varlen` to the default directory name, for example
`data/Beauty_recdmon_varlen/`. They write the same four JSON files with
variable-length SIDs. Each
SID ends with a token that distinguishes it from other items and prevents it
from being a prefix of a longer SID. The standard SST builders expect
fixed-length base SIDs, so downstream consumers of adaptive exports need to
support variable-length item IDs.

For recursive K-means, use `--adaptive-leaf-size 5` for variable depth with
fixed branching. Add `--adaptive-branching` to choose the branch count at each
split by silhouette score. It tests counts starting at two up to
`--recursive-factor` (default 10 for adaptive branching), requires at least
two items per child, and stops if no feasible split has a positive score.
The default Beauty output directories are `data/Beauty_recursive_kmeans_varlen/`
and `data/Beauty_recursive_kmeans_adaptive_branch_varlen/`, respectively.

To combine adaptive branching and depth for RecDMoN, run:

```shell
python scripts/generate_sid_inputs.py --dataset Beauty --tokenizer recdmon \
  --input-dir data/Beauty --adaptive-branching --adaptive-leaf-size 5
```

Adaptive branching adds `_adaptive_branch` before any `_varlen` suffix.
The command above writes to `data/Beauty_recdmon_adaptive_branch_varlen/`.
RecDMoN tests candidate child counts from 2 to `--recursive-factor` (10 by
default), excluding the trivial one-child-per-item split. It picks the
candidate with the highest positive modularity gain. Exact ties favor the
smaller child count, and screening continues through the full range. The default
screening budget is 50 epochs per candidate, capped by `--recursive-epochs`. Use
`--branch-selection-epochs` to change it. When no candidate improves
modularity, the branch stops even if it has more than five items.

For embedding-free average-linkage clustering with cosine co-occurrence, run:

```shell
python scripts/generate_sid_inputs.py --dataset Beauty --tokenizer cosine_hac \
  --input-dir data/Beauty
```

The exporter holds out the final two interactions per user and counts each
remaining user–item pair once. It computes cosine distances over the resulting
item–user vectors and builds a binary merge tree. By default, the exporter
compresses paths using the **5th percentile** of positive height gaps. Each
observed item receives its path to its singleton leaf in the resulting tree.
Items absent from training share a reserved first token and get distinct
second tokens. The SID bundle goes to `data/Beauty_cosine_hac_gap_p5_varlen/`.
Average linkage uses quadratic memory in
the number of observed items, and the resulting SIDs can vary widely in length.
Downstream consumers of these SIDs must support variable-length item IDs and
register the exported position tokens, including prefixes after `z` such as
`<aa_0>`.

To change the compression threshold, pass `--hac-gap-percentile`:

```shell
python scripts/generate_sid_inputs.py --dataset Beauty --tokenizer cosine_hac \
  --input-dir data/Beauty --hac-gap-percentile 90
```

The threshold is the requested percentile of positive height differences
between adjacent internal nodes in the original merge tree. The compressor
compares each node with its nearest retained ancestor, contracts smaller
gaps and exact height ties, and keeps all singleton leaves. Higher
percentiles generally produce shorter SIDs. This example writes to
`data/Beauty_cosine_hac_gap_p90_varlen/`. Use `--hac-no-compression` to export
the original binary paths to `data/Beauty_cosine_hac_varlen/`.

Content-only HAC uses FLAN-T5-XL embeddings of item titles and descriptions
with average linkage. The clustering distance is `1 - max(0, cosine)^power`.
The default power is 5. Set `--hac-similarity-power` to try another positive
exponent.

```shell
python scripts/generate_sid_inputs.py --dataset Beauty --tokenizer content_hac \
  --input-dir data/Beauty
```

The SID bundle goes to `data/Beauty_content_hac_power5_gap_p5_varlen/` by default. Use
`--hac-gap-percentile` or `--hac-no-compression` to control compression.
The exporter reuses its embedding cache or accepts `--embeddings-path` for a
FLAN-T5-XL matrix in numeric item ID order. Every catalog item gets a tree path,
including items absent from training. The interaction file is used to build
the downstream training inputs.

Adaptive hybrid HAC blends cosine similarity between binary training-user
vectors with clipped content cosine. By default, both positive scores are
converted to empirical percentile ranks over unordered catalog pairs before
fusion. The percentile is the fraction of positive scores at or below the
pair's score in that modality. Zeros stay at zero. For an item with `n`
distinct training users, reliability is `r = n / (n + tau)`. A pair's
collaborative weight is `beta * sqrt(r_i * r_j)`, and the remaining weight
goes to content. Pairs with a cold-start item use the full calibrated content
score. Both collaborative scores and reliability use training histories with
each user's last two interactions held out.

```shell
python scripts/generate_sid_inputs.py --dataset Beauty --tokenizer hybrid_hac \
  --input-dir data/Beauty
```

The default output is `data/Beauty_hybrid_hac_percentile_tau30_beta1_gap_p5_varlen/`.
Use `--hac-hybrid-tau` or `--hac-hybrid-beta` to change the fusion weights.
Use `--no-hac-hybrid-percentile-calibration` to reproduce the uncalibrated
experiment with power-5 content similarity and event counts for reliability.

HAC analysis CSVs report catalog-wide mean, median, minimum, maximum, and
95th-percentile SID length. Hybrid HAC writes one shared sweep per dataset
and hybrid configuration under `analysis/`, such as
`analysis/Beauty_hybrid_hac_percentile_tau30_beta1_sid_length_analysis.csv`.
The shared sweep covers the uncompressed tree and P5 through P100 in steps
of 5. Each hybrid SID bundle's directory name records the exported percentile.
Content and collaborative HAC write `sid_length_analysis.csv` into each
bundle, with a row marked for the exported percentile. Collaborative rows
include the two-token fallback SIDs.

To run just the sweep, add `--hac-analysis-only` with `cosine_hac`,
`content_hac`, or `hybrid_hac`. This fits the tree and writes a standalone
CSV under `analysis/`. It can run alongside an existing SID bundle.

Content and hybrid HAC share a cache of clipped item-pair cosine scores under
`cache/sid_inputs/<dataset>/content_pair_scores/`. The cache is keyed by the
embedding file contents and stores eight bytes per distinct item pair.
The exporter applies power transforms or calibration after loading those
scores. Each export fits a fresh linkage tree from its configured distances.

## Reproducing Experiments

The MIND dataset requires signing Microsoft's license terms, and Yelp 2018 is only available via Kaggle. Download both manually and place them under `cache/{dataset}/raw/`. The dataset classes handle processing the raw files.

1. **Prepare the dataset** — downloads Amazon datasets (if applicable), prepares item text representations, and generates sentence embeddings for SID generation:

```shell
python prepare_dataset.py --category=Beauty \
  --sent_emb_model=sentence-transformers/sentence-t5-base \
  --sent_emb_batch_size=64

# Other Amazon categories:
# python prepare_dataset.py --category=Toys_and_Games
# python prepare_dataset.py --category=Sports_and_Outdoors
# python prepare_dataset.py --category=Books
# python prepare_dataset.py --dataset=Yelp
# python prepare_dataset.py --dataset=MIND
```

2. **Run the experiments:**

```shell
bash scripts/run_sasrec.sh
bash scripts/run_hstu.sh
bash scripts/run_letter.sh                           # Pretrains a CF model for LETTER CF-loss regularization
bash scripts/run_s2gr.sh
bash scripts/run_mmgrec.sh
bash scripts/run_gae_components_ablation.sh          # TIGER, RQ-GAE, RQ-GAE w/o graph-loss, RQ-GAE w/o graph-input
bash scripts/run_recdmon.sh
bash scripts/run_reckmeans.sh semantic                # Recursive K-means over the original semantic embeddings
bash scripts/run_reckmeans.sh fastrp                 # Recursive K-means over FastRP embeddings
bash scripts/run_recspectral.sh semantic             # Recursive spectral with semantic-embedding kNN fusion
bash scripts/run_recspectral.sh fastrp               # Recursive spectral with FastRP-embedding kNN fusion
bash scripts/run_recspectral.sh s3gc                 # Recursive spectral with S3GC-embedding kNN fusion
bash scripts/run_recleiden.sh semantic               # Recursive Leiden with semantic-embedding kNN fusion
bash scripts/run_recleiden.sh fastrp                 # Recursive Leiden with FastRP-embedding kNN fusion
bash scripts/run_recleiden.sh s3gc                   # Recursive Leiden with S3GC-embedding kNN fusion
bash scripts/run_reckmeans.sh magi                   # MAGI and NS4GC are also available to all three runners
bash scripts/run_recspectral.sh ns4gc                # Local weighted NS4GC, sampled mode by default
NS4GC_TRAINING_MODE=full bash scripts/run_reckmeans.sh ns4gc  # Exact small-graph NS4GC
```

Embedding choices are `semantic`, `fastrp`, `s3gc`, `magi`, and `ns4gc`.
For recursive K-means, `semantic` clusters the original item embeddings directly. For
recursive spectral and Leiden, it converts those embeddings into a cosine kNN graph.
All three recursive clustering runners default to `semantic`.
The `ns4gc` backend is a local weighted variant rather than the standard unweighted
PyAGC objective. It uses raw interaction edge weights in GCN propagation and the
neighbor-consistency loss, falling back to unit weights only when weights are absent.
Use `NS4GC_TRAINING_MODE=sampled` for scalable training or `full` for exact
full-graph training up to `NS4GC_MAX_FULL_NODES` (default `10000`).

The `scripts/` directory contains all experiments needed to reproduce the results in the paper. Results are saved under `results/`, named by the alias specified in each script.

## Acknowledgements

We sincerely thank the authors of [LETTER](https://github.com/HonghuiBao2000/LETTER), [MemGen-GR](https://github.com/Jamesding000/MemGen-GR), and [phonism](https://github.com/phonism/genrec) repositories for their valuable contributions to the open-source community.
