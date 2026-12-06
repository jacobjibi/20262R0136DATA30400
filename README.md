# DATA304 Final Project: Which Product Are These Reviews About?

Given five reviews of an unknown product, rank 10 candidates from a 50,000-product catalog
(metric: Recall@10).

> Work in progress: this README is extended as more pipeline stages are added.

## Setup

```bash
pip install -r requirements.txt      # on SageMaker: inside the conda_pytorch environment
```

Place the four provided data files in `data/` (see `data/README.md`) or set `BDA_DATA_DIR`.

## Reproduce

```bash
bash run.sh
```

`run.sh` executes all notebooks in order with `jupyter nbconvert --execute`. Seeds are fixed to 42
(`random`, `numpy`, `torch`, `torch.cuda`) at the top of every notebook.

## Structure

| Path | Content |
|---|---|
| `01_data_and_validation.ipynb` | data checks, text cleaning, stratified 2k validation split |
| `02_lexical_retrieval.ipynb` | TF-IDF and BM25 retrieval, ablations, k1/b grid (A1–A3) |
| `03_training_reviews.ipynb` | training reviews as extra product evidence: document expansion, review index, prior (F4, F5) |
| `04_dense_zero_shot.ipynb` | dense retrieval with pretrained BERT (no fine-tuning): pooling, query construction, BM25 hybrid (B1–B3, E1) |
| `src/` | shared helper code imported by the notebooks (data, metrics, retrievers, submission writer) |
| `results/experiments.csv` | every experiment: validation metrics + Kaggle public score |
| `submissions/<exp>/` | generated Kaggle files (`2026952126_final.csv`) |
| `artifacts/` | generated caches: split, candidate lists, embeddings, checkpoints |
| `llm/` | prompts and outputs of all GPT-4o-mini calls (if any) |
