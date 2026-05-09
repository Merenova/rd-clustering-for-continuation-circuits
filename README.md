# RD clustering Implementation

## Paper Mapping

- Stage 0: `0_preprocess/prepare_ambigqa_questions.py`
- Stage 1: `1_data_preparation/format_ambigqa_questions.py`
- Stage 2: `2_branch_sampling/sample_branches.py`
- Stage 3: `3_attribution_graphs/compute_continuation_attribution.py`
- Stage 4: `4_feature_extraction/compute_embeddings.py`
- Stage 5: `5_gaussian_clustering/cluster.py`
- Stage 6: `6_semantic_graphs/extract_graphs.py`
- Stage 7:
  - `7_validation/rd_medoid.py` for `RD`
  - `7_validation/km_sem.py` for `KM-Sem`
  - `7_validation/single.py` for `Single`

## Inputs

The main workflow starts from a local Hugging Face dataset on disk. Stage 0 groups the raw AmbigQA-style questions, and Stage 1 formats them into the Stage-2 prefix schema using the configured model tokenizer.

The Stage-2 prefix schema is still available as a fallback:

```json
[
  {
    "prefix_id": "cloze_0000",
    "prefix": "The capital of France is"
  }
]
```

An example file is included at `inputs/prefixes.example.json`.

## Run

Use one of:

- `configs/paper_qwen3_4b.json`
- `configs/paper_qwen3_8b.json`

Then run:

```bash
bash scripts/run_paper_pipeline.sh \
  --config configs/paper_qwen3_8b.json \
  --dataset-dir /path/to/ambigqa_dataset \
  --output-dir .
```

Optional dataset-prep controls:

```bash
bash scripts/run_paper_pipeline.sh \
  --config configs/paper_qwen3_8b.json \
  --dataset-dir /path/to/ambigqa_dataset \
  --split train \
  --n-groups 100 \
  --prepare-only \
  --output-dir .
```

Direct prefix runs still work:

```bash
bash scripts/run_paper_pipeline.sh \
  --config configs/paper_qwen3_8b.json \
  --prefixes-file inputs/prefixes.example.json \
  --output-dir .
```

Results are written under `results/` by stage:

- `results/0_preprocess`
- `results/1_data_preparation`
- `results/2_branch_sampling`
- `results/3_attribution_graphs`
- `results/4_feature_extraction`
- `results/5_clustering`
- `results/6_semantic_graphs`
- `results/7_validation`
