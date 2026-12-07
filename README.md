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
(`random`, `numpy`, `torch`, `torch.cuda`) at the top of every notebook. Notebooks 05–07
(fine-tuning, reranker) need a CUDA GPU; all other notebooks also run on a laptop (CPU or Apple MPS).

## Running on AWS SageMaker (GPU notebooks)

Tested setup: a SageMaker notebook instance with an NVIDIA L4 (24 GB, `ml.g6.xlarge`) and the
`conda_pytorch` environment (an A10G `ml.g5.xlarge` works the same way). All code detects the
device automatically. Approximate run times on the L4: notebook 05 about 1.5 h, 06 about 2 h,
07 about 1.5 h.

1. **Clone** (in a JupyterLab terminal). The repository is private until the deadline, so use a
   GitHub token as the password (github.com/settings/tokens, fine-grained, access to this
   repository only, permission *Contents: read and write*):
   ```bash
   cd ~/SageMaker            # persistent folder on notebook instances (Studio: your home folder)
   git clone https://github.com/jacobjibi/20262R0136DATA30400.git
   cd 20262R0136DATA30400
   git config user.name "Jacob Haug"
   git config user.email "86887686+jacobjibi@users.noreply.github.com"
   ```
2. **Data:** upload `catalog.json`, `train_gold.json`, `test_queries.json` and
   `category_taxonomy.txt` into `data/` with the JupyterLab file browser (upload button).
3. **Packages** (inside the PyTorch environment; on notebook instances with the `conda_pytorch`
   kernel: `source activate pytorch` first, see `conda env list`):
   ```bash
   pip install -r requirements.txt
   python -m ipykernel install --user --name bda --display-name "BDA project"
   ```
4. **Run the GPU notebooks** in the background with `sagemaker_run.sh`: they run one after the
   other (07 needs the output of 06), keep running when the browser tab is closed, and the instance
   is stopped automatically when all of them succeeded (files in `~/SageMaker` are kept;
   `STOP_INSTANCE=0` keeps it running). If a notebook fails, the instance stays on for debugging.
   A notebook instance keeps only `~/SageMaker` across stop/start, so the script first reinstalls
   the requirements and the `bda` kernel when they are missing:
   ```bash
   source activate pytorch
   nohup bash sagemaker_run.sh 05_finetune_biencoder.ipynb 06_biencoder_scaled.ipynb \
     07_cross_encoder_rerank.ipynb > gpu.log 2>&1 &
   grep "===" gpu.log        # start / done / FAILED with timestamps
   ```
5. **Bring the results back:** commit the executed notebooks and the experiment log, and download
   the generated files (Kaggle submissions, embeddings, candidate lists) as one zip from the file
   browser:
   ```bash
   git add 0[5-7]_*.ipynb results/experiments.csv
   git commit -m "Notebooks 05-07: executed on SageMaker" && git push
   zip -r gpu_outputs.zip submissions artifacts/emb/ft* artifacts/runs/stage1_* artifacts/runs/ce_*
   ```
   The trained models (`artifacts/models/*.pt`, 440 MB each) stay on SageMaker; they are too large
   for GitHub and will be linked from this README (Google Drive) for the final submission.

## Structure

| Path | Content |
|---|---|
| `01_data_and_validation.ipynb` | data checks, text cleaning, stratified 2k validation split |
| `02_lexical_retrieval.ipynb` | TF-IDF and BM25 retrieval, ablations, k1/b grid (A1–A3) |
| `03_training_reviews.ipynb` | training reviews as extra product evidence: document expansion, review index, prior (F4, F5) |
| `04_dense_zero_shot.ipynb` | dense retrieval with pretrained BERT (no fine-tuning): pooling, query construction, BM25 hybrid (B1–B3, E1) |
| `05_finetune_biencoder.ipynb` | **GPU:** bi-encoder fine-tuned with point-wise / pair-wise / list-wise learning-to-rank losses, BM25 hard negatives, augmentation (C1–C5), hybrid with BM25 |
| `06_biencoder_scaled.ipynb` | **GPU:** list-wise bi-encoder with larger batch, longer inputs and more epochs (C6), plus a review-to-review task for comparing test reviews with known training reviews (C7); hybrid with BM25; stage-1 candidates for 07 |
| `07_cross_encoder_rerank.ipynb` | **GPU:** BERT cross-encoder (reviews and product read together) reranks the stage-1 top-K (E3) |
| `src/` | shared helper code imported by the notebooks (data, metrics, retrievers, submission writer) |
| `results/experiments.csv` | every experiment: validation metrics + Kaggle public score |
| `submissions/<exp>/` | generated Kaggle files (`2026952126_final.csv`) |
| `artifacts/` | generated caches: split, candidate lists, embeddings, checkpoints |
| `llm/` | prompts and outputs of all GPT-4o-mini calls (if any) |
