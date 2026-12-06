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
(`random`, `numpy`, `torch`, `torch.cuda`) at the top of every notebook. Notebook 05 (fine-tuning)
needs a CUDA GPU; all other notebooks also run on a laptop (CPU or Apple MPS).

## Running on AWS SageMaker (GPU notebooks)

Tested setup: a SageMaker JupyterLab with a GPU (`ml.g5.xlarge`, A10G 24 GB, or `ml.g4dn.xlarge`,
T4 16 GB) and the conda PyTorch environment. All code detects the device automatically.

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
4. **Run a notebook** in the background (keeps running if the browser tab is closed; progress in
   the log file):
   ```bash
   nohup jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 \
     --ExecutePreprocessor.kernel_name=bda 05_finetune_biencoder.ipynb > nb05.log 2>&1 &
   tail -f nb05.log          # Ctrl+C stops watching, not the run
   ```
5. **Bring the results back:** commit the executed notebook and the experiment log, and download
   the generated files (Kaggle submissions, fine-tuned embeddings) as one zip from the file browser:
   ```bash
   git add 05_finetune_biencoder.ipynb results/experiments.csv
   git commit -m "Notebook 05: executed on SageMaker" && git push
   zip -r nb05_outputs.zip submissions/C-best submissions/E1-ft-hybrid artifacts/emb/ft_*.npz
   ```
   The trained model (`artifacts/models/biencoder_best.pt`, 440 MB) stays on SageMaker; it is too
   large for GitHub and will be linked from this README (Google Drive) for the final submission.

## Structure

| Path | Content |
|---|---|
| `01_data_and_validation.ipynb` | data checks, text cleaning, stratified 2k validation split |
| `02_lexical_retrieval.ipynb` | TF-IDF and BM25 retrieval, ablations, k1/b grid (A1–A3) |
| `03_training_reviews.ipynb` | training reviews as extra product evidence: document expansion, review index, prior (F4, F5) |
| `04_dense_zero_shot.ipynb` | dense retrieval with pretrained BERT (no fine-tuning): pooling, query construction, BM25 hybrid (B1–B3, E1) |
| `05_finetune_biencoder.ipynb` | **GPU:** bi-encoder fine-tuned with point-wise / pair-wise / list-wise learning-to-rank losses, BM25 hard negatives, augmentation (C1–C5), hybrid with BM25 |
| `src/` | shared helper code imported by the notebooks (data, metrics, retrievers, submission writer) |
| `results/experiments.csv` | every experiment: validation metrics + Kaggle public score |
| `submissions/<exp>/` | generated Kaggle files (`2026952126_final.csv`) |
| `artifacts/` | generated caches: split, candidate lists, embeddings, checkpoints |
| `llm/` | prompts and outputs of all GPT-4o-mini calls (if any) |
