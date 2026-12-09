"""Retrieve similar SEM images with the CE + Triplet checkpoint."""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference.retrieve import retrieve_images
from src.utils.config import load_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query_image")
    parser.add_argument("reference_dir")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--config", default=str(ROOT / "configs" / "ce_triplet.yaml"))
    args = parser.parse_args()
    config = load_config(args.config)
    results = retrieve_images(args.query_image, args.reference_dir, config.best_checkpoint, config, args.top_k)
    for row in results:
        print(f"{row['cosine_similarity']:.4f}\t{row['predicted_class']}\t{row['path']}")
