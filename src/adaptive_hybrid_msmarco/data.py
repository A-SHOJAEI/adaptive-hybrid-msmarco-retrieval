"""Data loading for MS MARCO passage ranking.

Uses ir_datasets for qrels/queries, and directly reads the collection TSV
that ir_datasets has already downloaded, working around Windows encoding issues.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from adaptive_hybrid_msmarco.utils import save_json


def _find_collection_tsv() -> Path:
    """Find the MS MARCO collection.tsv that ir_datasets downloaded."""
    candidates = [
        Path.home() / ".ir_datasets" / "msmarco-passage" / "collection.tsv",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        "collection.tsv not found. Run: python -c "
        "\"import ir_datasets; ir_datasets.load('msmarco-passage')\" first."
    )


def _load_collection_subset(
    collection_path: Path,
    needed_pids: set[str],
    extra_sample: int,
    seed: int,
) -> pd.DataFrame:
    """Load relevant passages + a random sample from collection.tsv."""
    rng = random.Random(seed)

    relevant_rows = []
    sample_reservoir: list[dict[str, str]] = []
    reservoir_count = 0

    print(f"[data] Reading collection.tsv ({collection_path})...")
    with open(collection_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f, delimiter="\t")
        for i, row in enumerate(tqdm(reader, desc="Reading collection", total=8841823)):
            if len(row) < 2:
                continue
            pid, text = row[0], row[1]

            if pid in needed_pids:
                relevant_rows.append({"passage_id": pid, "passage_text": text})
            else:
                # Reservoir sampling for the extra sample
                reservoir_count += 1
                if len(sample_reservoir) < extra_sample:
                    sample_reservoir.append({"passage_id": pid, "passage_text": text})
                else:
                    j = rng.randint(0, reservoir_count - 1)
                    if j < extra_sample:
                        sample_reservoir[j] = {"passage_id": pid, "passage_text": text}

    print(f"[data] Found {len(relevant_rows)} relevant passages, "
          f"{len(sample_reservoir)} sampled passages")

    all_rows = relevant_rows + sample_reservoir
    return pd.DataFrame(all_rows)


def load_msmarco_dev(
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load MS MARCO passage ranking dev set.

    Returns (corpus, queries_dev, qrels_dev).
    """
    max_queries = int(config["data"].get("max_dev_queries", 500))
    corpus_sample = int(config["data"].get("corpus_sample", 100000))
    seed = int(config["experiment"]["seed"])
    processed_dir = Path(config["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    cache_corpus = processed_dir / "corpus.parquet"
    cache_queries = processed_dir / "queries_dev.parquet"
    cache_qrels = processed_dir / "qrels_dev.parquet"

    if cache_corpus.exists() and cache_queries.exists() and cache_qrels.exists():
        corpus = pd.read_parquet(cache_corpus)
        queries = pd.read_parquet(cache_queries)
        qrels = pd.read_parquet(cache_qrels)
        print(f"[data] Loaded cached data: {len(corpus)} passages, "
              f"{len(queries)} queries, {len(qrels)} qrels")
        return corpus, queries, qrels

    # Use ir_datasets for qrels and queries (these are small and work fine)
    import ir_datasets
    print("[data] Loading MS MARCO passage ranking via ir_datasets...")
    dataset = ir_datasets.load("msmarco-passage/dev/small")

    # Load qrels
    print("[data] Loading qrels...")
    qrels_rows = []
    for qrel in dataset.qrels_iter():
        qrels_rows.append({
            "query_id": str(qrel.query_id),
            "passage_id": str(qrel.doc_id),
            "relevance": int(qrel.relevance),
        })
    qrels_df = pd.DataFrame(qrels_rows)
    print(f"[data] Loaded {len(qrels_df)} total qrels")

    # Load all queries that have qrels
    print("[data] Loading queries...")
    judged_qids = set(qrels_df["query_id"].unique())
    query_rows = []
    for query in dataset.queries_iter():
        if str(query.query_id) in judged_qids:
            query_rows.append({
                "query_id": str(query.query_id),
                "query_text": str(query.text),
            })
    all_queries_df = pd.DataFrame(query_rows)

    # Randomly sample max_queries
    rng = random.Random(seed)
    if len(all_queries_df) > max_queries:
        sampled_indices = rng.sample(range(len(all_queries_df)), max_queries)
        queries_df = all_queries_df.iloc[sorted(sampled_indices)].reset_index(drop=True)
    else:
        queries_df = all_queries_df
    print(f"[data] Selected {len(queries_df)} dev queries")

    # Filter qrels to selected queries
    selected_qids = set(queries_df["query_id"].unique())
    qrels_df = qrels_df[qrels_df["query_id"].isin(selected_qids)].reset_index(drop=True)
    relevant_pids = set(qrels_df["passage_id"].unique())
    print(f"[data] {len(relevant_pids)} relevant passages from qrels")

    # Load corpus from the TSV file directly (handles Windows encoding)
    collection_path = _find_collection_tsv()
    corpus_df = _load_collection_subset(
        collection_path=collection_path,
        needed_pids=relevant_pids,
        extra_sample=corpus_sample,
        seed=seed,
    )
    print(f"[data] Total corpus: {len(corpus_df)} passages")

    # Cache to parquet
    corpus_df.to_parquet(cache_corpus, index=False)
    queries_df.to_parquet(cache_queries, index=False)
    qrels_df.to_parquet(cache_qrels, index=False)

    save_json(
        processed_dir / "metadata.json",
        {
            "dataset": "msmarco-passage/dev/small",
            "source": "ir_datasets + direct TSV",
            "num_passages": len(corpus_df),
            "num_relevant_passages": len(relevant_pids),
            "num_dev_queries": len(queries_df),
            "num_dev_qrels": len(qrels_df),
        },
    )

    return corpus_df, queries_df, qrels_df
