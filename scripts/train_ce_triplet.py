"""Run the isolated CE + triplet experiment."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.triplet_trainer import TripletTrainer
from src.utils.config import load_config


if __name__ == "__main__":
    cfg_path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs" / "ce_triplet.yaml"
    history = TripletTrainer(load_config(cfg_path)).fit()
    print(history)
