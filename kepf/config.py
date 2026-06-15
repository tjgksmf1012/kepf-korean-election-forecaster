from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = REPO_ROOT / "data_raw"
DATA_PROCESSED = REPO_ROOT / "data_processed"
NESDC_RAW = DATA_RAW / "nesdc"
NEC_RAW = DATA_RAW / "nec"
