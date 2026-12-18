# DATA304 Final Project: Which Product Are These Reviews About?

Given five reviews of an unknown product, rank 10 candidates from a 50,000-product catalog
(metric: Recall@10).

The best public submission is **E7-W60-TTA, Recall@10 0.89183**. The
development scores below use the same 2,000 labels, with 18,000 additional
competitors. The public scores were recorded after the development comparisons.
The private leaderboard score remains unknown.

| Method | Standard Recall@10 | Half-overlap Recall@10 | Public Recall@10 | Kaggle reference |
|---|---:|---:|---:|---|
| E3-hub | 0.7115 | 0.6280 | 0.76543 | Original submission |
| S1v2-hub | 0.7630 | 0.6730 | 0.82395 | 59970770 |
| E6-Bv2-cap | 0.7825 | 0.7705 | 0.86645 | 59970775 |
| E6-B9-cap | 0.7870 | 0.7765 | 0.85990 | 60064887 |
| E6-W60-mean | 0.8060 | 0.8035 | 0.88830 | 60064891 |
| E7-W60-TTA | 0.8155 | **0.8045** | **0.89183** | 60064896 |
| E7-W60-single | **0.8195** | 0.8025 | 0.89092 | 60064895 |

## Setup

Use Python 3.11 in a clean environment with the CPU or CUDA build of PyTorch 2.8.

```bash
python -m pip install -r requirements-final.txt
```

Place the four provided data files in `data/` (see `data/README.md`) or set `BDA_DATA_DIR`.
Keep `results/splits.json` and `results/replay/runs/` in place. The normal replay uses
the four competition files and the compressed score arrays in this repository. Leave
`BDA_ARTIFACT_DIR` unset for this path.

## Reproduce

```bash
bash run.sh
```

The default command executes `08_final_pipeline.ipynb` offline on CPU using Jupyter.
It saves the executed notebook in `artifacts/`. Python, NumPy, PyTorch and CUDA use
seed 42. The compact arrays contain candidate indices, unadjusted model scores,
query IDs and development folds. The notebook repeats the cross-query computation,
checks the validation results, ranks the candidates, validates the CSV in input order
and checks the exact file digests.

The clean replay used the 24 files in `results/replay/runs/` (147,416,661
bytes in total), the split, the package manifest and the four data files.
It reproduced all seven SHA-256 values below without a model directory.
The existing local CSVs were checked before the writer ran and compared
again after it finished.

| Output | SHA-256 |
|---|---|
| `submissions/E3-lock/2026952126_final.csv` | `ef8ff68c53e9a651162939a60769497eba6daf1e6c1b2ec50cadae61a66665f1` |
| `submissions/S1v2-lock/2026952126_final.csv` | `1f066159d893cfa658fb0fd265748a2551eec0e02ed6d407b689bc6466a0cae8` |
| `submissions/E6-Bv2-cap/2026952126_final.csv` | `6df6e1bb64a56faaaa94d681a5560a786cdc3e39fd6aff1900e5101a851852d6` |
| `submissions/E6-B9-cap/2026952126_final.csv` | `7dabbe59d657b8706bee592c24e7694ea4a20274a2248530fafd9cb679fb9069` |
| `submissions/E6-W60-mean/2026952126_final.csv` | `5394f2c8f803951899ac7df885de7be81adfa4d32546627f727e8728b3d02c80` |
| `submissions/E7-W60-TTA/2026952126_final.csv` | `66b2146ee4e992d9e27d7dceeed2863d38ad242cdc0c03f7eebe1e563ef6e1e3` |
| `submissions/E7-W60-single/2026952126_final.csv` | `715f915264eb600461d743deeced2739f027376be8b0d9b9bf02978ffb570fd6` |

E6-Bv2-cap uses the C8 hybrid top 100, a BERT pair scorer, a joint LambdaMART
model and 30 one-sided normalizations at temperature 0.75 with a unit product cap.
Both development views hold out exactly the same 2,000 queries from the neural
models. The five-fold ranker puts all views of each query in the same fold. The
proxy adds 18,000 competitors while evaluating only those 2,000 labels. Its Recall@10
is 0.7825 on standard validation and 0.7705 under simulated half-overlap. These
development scores informed model selection. Test uses its own 19,858 competitors.
E6-B9-cap adds ten features from the supervised C9 query adapter. Relative to the
public BERT ranker it gains 34 hits and loses 25 in standard validation, and gains
34 and loses 22 in the half-overlap simulation. The changes are small relative to
their paired standard errors. See `results/e6_b9_vs_e6_bertv2_paired.csv`.

The original evidence-aware E4 and E5 pair encoders are excluded from the
production path. Their sampler made the number of attached reviews predictive
of the label. In a diagnostic on 64 unlabelled queries, adding known reviews
to the same products reduced the mean logits by 4.41 and 4.59 respectively.
The aggregate measurements are in `results/legacy_shortcut_grid.csv`.
The metadata-only cold start stayed near the random-choice loss of 2.485
through 1,000 updates. Its replacement E5-warm starts from E7, which was
trained on C8 with 16 products per list. E5-warm scores one product at a
time using the E7 candidate marker and head. Every candidate receives
metadata only, for both training and scoring. The two epochs of E5-warm
averaged losses of 1.1491 and 0.9640. On 256 held-out groups of 12
candidates, the correct product ranked strictly first 106 times before
fine-tuning and 170 times after. This test checks transfer to single-pair
scoring. The leaderboard metric uses the full retrieval pipeline. C9 uses
either training labels alone or a teacher built without the review bank.

E6-W60-mean gives the 60 leading BERT candidates an extra E5-warm score.
All 100 products remain eligible. The first ranker is fitted again inside
each outer development split to prevent the shortlist from leaking labels.
Four rankers share the supervised C9 adapter and differ in whether they
include a review-set comparison (E8), additional cross-query competition
features from E5-warm, or both. Standardize their logits within each query
and average them with equal weights. Use the same unit cap at temperature
0.75. Relative to E6-Bv2-cap this gained 88 hits and lost 41 on standard
validation, and gained 94 and lost 28 in the simulation. The two-view
mean gain was 0.02825, with paired standard error 0.00414 over 2,000
queries. See `results/e6_v2_mean_vs_e6_bertv2_paired.csv`.

E7 compares the first 16 products after that matching pass. It scores three
seeded permutations of each list, restoring product order after each pass.
Blend the standardized log probabilities with the standardized E7 logits
and preserve the total probability of those 16 products. Apply a second
unit cap across all 100 candidates, including the 84 outside the list.

- **E7-W60-single** uses only the first order with E7 weight 0.50 and
  second temperature 0.75. Its mean Recall@10 across the two views is 0.8110.
- **E7-W60-TTA** averages all three orders with second temperature 0.65.
  Its E7 weight is 0.30 times the first-pass probability assigned to
  products without known reviews. Its mean Recall@10 is 0.8100.
  It performs better on the simulated view and has higher MRR@10 on
  both views. The two methods differ by four hits across 4,000 views of
  2,000 queries. This comparison also changes the weight and temperature,
  so the difference cannot be attributed to order averaging alone.

The paired standard error of the 0.0010 difference in mean recall is
0.00235, counting each query once. Compared with E6-W60-mean, TTA gained
19 net hits on standard validation and two on the simulated view.
Single gained 27 and lost two respectively. The saved files were chosen
on development data. Neither has a measured leaderboard score.

Holding the adaptive weight and second temperature fixed, averaging the
three orders gave a paired mean of 0.8100, compared with 0.8090, 0.8085
and 0.8075 for the individual orders. The fixed-weight result was more
sensitive to order. The extra audit also measured the risk of suppressing
repeated answers. Replacing 1,000 rivals before the second cap with
alternate views of the same 1,000 products cost TTA five hits and single
two hits on that subset. See `results/e7_packed_e6_v2_mean_audit_grid.csv`.

## Reading the evidence

- `results/validation_summary.csv` pairs standard and simulated results for
  the principal methods. The local columns use 2,000 queries. The proxy
  columns include 18,000 extra competitors. Both evaluate the same 2,000
  labels. A blank cell means that combination was never measured.
- `results/validation_all.csv` retains the parameter grids and row references,
  including unsuccessful settings. The records labelled `repeat-stress` test
  repeated answers on a separate 1,000-query subset. Hyperparameters selected
  on these splits have development estimates only.
- `results/training_metrics.csv` reports epoch losses. The periodic values in
  `results/training_progress.csv` include both stopped attempts and the mean
  of the last 50 updates. At update 1,000 the cold start had mean loss 2.4860
  against 1.1045 for the first E5-warm attempt under the same 12-way sampling
  scheme. That input was interrupted at update 1,600. The next fit restarted
  from E7 and saved optimizer recovery state every 750 steps.
- `results/e7_packed_e6_v2_mean_fine_grid.csv` compares the two final
  configurations. The `_second_grid.csv` and `_second_adaptive_grid.csv`
  files with the same prefix compare capped matching and belief propagation.
- `results/e7_e6_v2_mean_cases.md` and `results/e7_1_e6_v2_mean_cases.md`
  give the exact product IDs, review cues and ranks for three successes
  and three failures of each final configuration.
- `results/experiments.csv` includes the checks, failures, reported public
  scores and paths to the detailed comparisons.

## Rebuild scores or train

The archived score path above is the byte-exact reproduction. A rebuild starts from
the original BERT models and requires more time, memory and disk. PyTorch on CUDA
with bf16 is recommended. The large models can also run in float32 on CPU. Numerical
differences across devices, training runs and library builds can change fine rankings.

| Google Drive package | Contents |
|---|---|
| **[Base files link pending]** | Original BERT checkpoints, original training pools, D1 and optional cached BERT embeddings |
| **[Fine-tuned encoders link pending]** | Large PyTorch state dictionaries for rescoring |
| **[Full scores link pending]** | Full embeddings, development predictions, model features, test scores and fitted LightGBM models |

The following paths are relative to the repository. When using a separate
artifact directory, replace the `artifacts/` prefix with that directory.

| Model | Checkpoint | Bytes |
|---|---|---:|
| C5 | `artifacts/models/biencoder_best.pt` | 438,012,049 |
| C6 | `artifacts/models/biencoder2_best.pt` | 438,012,255 |
| BERT | `artifacts/models/cross_encoder.pt` | 438,017,927 |
| D1 | `artifacts/models/D1.pt` | 3,114,091 |
| C8 | `artifacts/models/c8_mblarge.pt` | 1,579,197,436 |
| C9 supervised | `artifacts/models/c9_control.pt` | 4,195,966 |
| C9 distillation | `artifacts/models/c9_blind.pt` | 4,195,952 |
| D2 | `artifacts/models/c8_category.pt` | 10,254,021 |
| E7 | `artifacts/models/e7_packed.pt` | 1,579,201,995 |
| E5-warm | `artifacts/models/e5_meta_warm.pt` | 1,579,202,526 |

Both rebuild modes fit the E8 tree and the LambdaMART rankers from the
provided training data and fixed development split. The saved trees in
the full score package provide a reference for these fits.

The package manifest in `results/final_artifacts.csv` gives the relative path, byte
count and SHA-256 for each file. Entries marked **Archived diagnostics** can be
omitted from all rebuilds. Use a fresh artifact root for each rebuild. Extract
the base package into that root so it contains `models/`, `runs/` and optionally
`emb/`. For `score`, extract the
fine-tuned encoders there too. The first preparation step checks the original public
backbone weights against pinned SHA-256 values and downloads missing releases.
All later model steps run offline. Allow at least 40 GB of temporary space for the
catalog matrices, plus disk space for the checkpoints and output caches.

`09_train_and_score.ipynb` lists and explains these stages. Opening it in Jupyter
defaults to a command preview. The following commands execute the same notebook.
Training and rescoring write new experiment tables under the chosen artifact
directory's `results/` subdirectory. Both use the committed `results/splits.json`,
so the archived grids and validation split remain intact.

```bash
bash run.sh plan
# Choose one rebuild command in a fresh checkout with the corresponding inputs.
BDA_ARTIFACT_DIR=/path/to/rescore bash run.sh score
BDA_ARTIFACT_DIR=/path/to/retrain bash run.sh train
```

Both commands regenerate C5/C6 embeddings when absent, produce the C8 candidate
pool, score the pairs in query shards and fit the five-fold and full rankers. The
`train` command also trains the new neural encoders. The base BERT models can
be trained using notebooks 05–07. To regenerate D1, omit both its model and its
posterior file from the fresh root. With the full base files, including the
original test pool and test BERT scores, the commands below export the five
rankers and their shared inputs into a separate directory. Existing arrays
are checked before reuse. Rebuilt scores can differ from the archived scores.

```bash
export BDA_ARTIFACT_DIR=/path/to/rescore
export BDA_RESULTS_DIR="$BDA_ARTIFACT_DIR/results"
for tag in e6_bertv2 e6_b9 e6_v2_mean e7_1_e6_v2_mean e7_e6_v2_mean; do
    python -m experiments.compact "$tag"
done
unset BDA_RESULTS_DIR BDA_ARTIFACT_DIR
```

Use `bash run.sh originals` in a fresh checkout to rerun the original notebooks 01–07.
This historical path saves notebook outputs in place and trains the BERT models. Use a
CUDA machine for notebooks 05–07. The saved scores preserve the original floating-point
predictions across platforms.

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
| `08_final_pipeline.ipynb` | Offline submission replay, validation metrics and digest checks |
| `09_train_and_score.ipynb` | Training, pair scoring, nested shortlists and ranking from the base package |
| `experiments/` | Standalone training, scoring, evaluation and reproducibility checks |
| `src/` | shared helper code imported by the notebooks (data, metrics, retrievers, submission writer) |
| `results/experiments.csv` | every experiment: validation metrics + Kaggle public score |
| `submissions/<exp>/` | generated Kaggle files (`2026952126_final.csv`) |
| `artifacts/` | generated caches: split, candidate lists, embeddings, checkpoints |
| `llm/` | prompts and outputs of all GPT-4o-mini calls (if any) |
