#!/usr/bin/env python3
"""Run the full adaptive hybrid retrieval pipeline on MS MARCO."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from adaptive_hybrid_msmarco.config import ensure_project_dirs, load_config
from adaptive_hybrid_msmarco.data import load_msmarco_dev
from adaptive_hybrid_msmarco.evaluator import run_full_evaluation
from adaptive_hybrid_msmarco.utils import set_reproducibility


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Adaptive hybrid retrieval evaluation on MS MARCO"
    )
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to YAML config",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    ensure_project_dirs(config)

    set_reproducibility(
        seed=int(config["experiment"]["seed"]),
        deterministic=bool(config["experiment"]["deterministic"]),
    )

    print("=" * 60)
    print("Adaptive Hybrid Retrieval - MS MARCO Evaluation")
    print("=" * 60)

    # Load data via ir_datasets
    corpus, queries_dev, qrels_dev = load_msmarco_dev(config)

    # Run full evaluation pipeline
    results = run_full_evaluation(config, corpus, queries_dev, qrels_dev)

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    for name, payload in results["systems"].items():
        m = payload["metrics"]
        print(f"  {name:45s} MRR@10={m['MRR@10']:.4f}  nDCG@10={m['nDCG@10']:.4f}")


if __name__ == "__main__":
    main()
