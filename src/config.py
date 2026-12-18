"""Central paths and constants. Override the data location with BDA_DATA_DIR."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("BDA_DATA_DIR", ROOT / "data"))
ARTIFACT_DIR = Path(os.environ.get("BDA_ARTIFACT_DIR", ROOT / "artifacts"))
RESULTS_DIR = Path(os.environ.get("BDA_RESULTS_DIR", ROOT / "results"))
SUBMISSION_DIR = ROOT / "submissions"

CATALOG_PATH = DATA_DIR / "catalog.json"
TRAIN_PATH = DATA_DIR / "train_gold.json"
TEST_PATH = DATA_DIR / "test_queries.json"
TAXONOMY_PATH = DATA_DIR / "category_taxonomy.txt"
SPLIT_PATH = ROOT / "results" / "splits.json"  # Always read the committed split.
EXPERIMENT_LOG = RESULTS_DIR / "experiments.csv"

STUDENT_ID = os.environ.get("STUDENT_ID", "2026952126")  # Kaggle file must be <studentID>_final.csv

SEED = 42
N_VAL = 2000          # held-out training instances used as local validation
TOP_K = 10            # Kaggle cut-off
CAND_K = 200          # candidate depth kept for fusion / reranking

for d in (ARTIFACT_DIR, RESULTS_DIR, SUBMISSION_DIR):
    d.mkdir(parents=True, exist_ok=True)
