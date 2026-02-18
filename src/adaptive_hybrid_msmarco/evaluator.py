"""Evaluation pipeline: BM25, Dense, Static Hybrid, Adaptive Hybrid."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from adaptive_hybrid_msmarco.metrics import build_qrels_map, evaluate_rankings
from adaptive_hybrid_msmarco.models import DenseEncoder
from adaptive_hybrid_msmarco.reporting import write_report
from adaptive_hybrid_msmarco.retrieval import (
    BM25Retriever,
    DenseRetriever,
    blend_scores,
    ranking_from_scores,
)
from adaptive_hybrid_msmarco.trainer import gate_alpha, load_gate_checkpoint, train_gate
from adaptive_hybrid_msmarco.utils import save_json, utc_now_iso


def _evaluate_system(
    system_name: str,
    queries: pd.DataFrame,
    qrels_map: dict[str, dict[str, int]],
    retrieve_fn: Callable[[str, str], list[str]],
    metrics_cfg: dict[str, Any],
) -> dict[str, float]:
    """Evaluate a retrieval system on all queries."""
    rankings: dict[str, list[str]] = {}
    latencies_ms: list[float] = []

    for _, row in tqdm(queries.iterrows(), total=len(queries), desc=system_name):
        qid = str(row["query_id"])
        query = str(row["query_text"])
        start = time.perf_counter()
        ranked_ids = retrieve_fn(qid, query)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(elapsed_ms)
        rankings[qid] = ranked_ids

    relevance = evaluate_rankings(
        rankings=rankings,
        qrels=qrels_map,
        mrr_k=int(metrics_cfg["top_k_mrr"]),
        ndcg_k=int(metrics_cfg["top_k_ndcg"]),
        recall_k=int(metrics_cfg["top_k_recall"]),
        map_k=int(metrics_cfg["top_k_map"]),
    )

    p95 = float(np.percentile(latencies_ms, 95))
    total_sec = sum(latencies_ms) / 1000.0
    throughput = len(latencies_ms) / max(total_sec, 1e-9)

    return {
        **relevance,
        "P95 latency (ms)": round(p95, 2),
        "Throughput (q/s)": round(throughput, 1),
    }


def run_full_evaluation(
    config: dict[str, Any],
    corpus: pd.DataFrame,
    queries_dev: pd.DataFrame,
    qrels_dev: pd.DataFrame,
) -> dict[str, Any]:
    """Run the complete evaluation pipeline."""
    device_str = config["experiment"].get("device", "cpu")
    if device_str == "cuda" and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    top_k = int(config["retrieval"]["top_k"])
    fixed_alpha = float(config["retrieval"]["fixed_alpha"])
    dense_model_name = config["dense"]["model_name"]
    dense_batch_size = int(config["dense"].get("batch_size", 64))

    doc_ids = corpus["passage_id"].astype(str).tolist()
    texts = corpus["passage_text"].astype(str).tolist()
    model_dir = Path(config["artifacts"]["model_dir"])
    model_dir.mkdir(parents=True, exist_ok=True)

    # --- Build BM25 index ---
    print(f"[eval] Building BM25 index over {len(doc_ids)} passages...")
    bm25 = BM25Retriever(
        doc_ids=doc_ids,
        texts=texts,
        k1=float(config["retrieval"]["bm25"]["k1"]),
        b=float(config["retrieval"]["bm25"]["b"]),
    )

    # --- Encode passages with dense model ---
    print(f"[eval] Encoding {len(texts)} passages with {dense_model_name}...")
    encoder = DenseEncoder(model_name=dense_model_name, device=device_str)
    passage_embeddings = encoder.encode(texts, batch_size=dense_batch_size, show_progress=True)
    dense_retriever = DenseRetriever(doc_ids=doc_ids, embeddings=passage_embeddings)

    # --- Encode queries ---
    print(f"[eval] Encoding {len(queries_dev)} queries...")
    query_texts_list = queries_dev["query_text"].astype(str).tolist()
    query_ids_list = queries_dev["query_id"].astype(str).tolist()
    query_embeddings_arr = encoder.encode(query_texts_list, batch_size=dense_batch_size, show_progress=True)
    query_embeddings: dict[str, np.ndarray] = {}
    for i, qid in enumerate(query_ids_list):
        query_embeddings[qid] = query_embeddings_arr[i]

    # --- Train gate ---
    print("[eval] Training adaptive fusion gate...")
    gate_result = train_gate(
        config=config,
        queries_dev=queries_dev,
        qrels_dev=qrels_dev,
        bm25=bm25,
        dense_retriever=dense_retriever,
        query_embeddings=query_embeddings,
        model_dir=model_dir,
        device=device,
    )
    gate_payload = load_gate_checkpoint(gate_result.checkpoint_path, device)

    # --- Build qrels map ---
    qrels_map = build_qrels_map(
        (str(row["query_id"]), str(row["passage_id"]), int(row["relevance"]))
        for _, row in qrels_dev.iterrows()
    )

    # --- Define retrieval functions ---
    def bm25_retrieve(qid: str, query: str) -> list[str]:
        return bm25.retrieve(query, top_k).doc_ids

    def dense_retrieve(qid: str, query: str) -> list[str]:
        q_emb = query_embeddings[qid]
        return dense_retriever.retrieve(q_emb, top_k).doc_ids

    def static_hybrid_retrieve(qid: str, query: str) -> list[str]:
        bm25_scores = bm25.score_all(query)
        q_emb = query_embeddings[qid]
        dense_scores = dense_retriever.score_all(q_emb)
        blended = blend_scores(bm25_scores, dense_scores, alpha=fixed_alpha)
        return ranking_from_scores(doc_ids, blended, top_k).doc_ids

    def adaptive_hybrid_retrieve(qid: str, query: str) -> list[str]:
        bm25_scores = bm25.score_all(query)
        q_emb = query_embeddings[qid]
        dense_scores = dense_retriever.score_all(q_emb)
        alpha = gate_alpha(gate_payload, query, bm25_scores, dense_scores, device)
        blended = blend_scores(bm25_scores, dense_scores, alpha=alpha)
        return ranking_from_scores(doc_ids, blended, top_k).doc_ids

    # --- Evaluate all systems ---
    systems = {
        "BM25": {
            "category": "baseline",
            "fn": bm25_retrieve,
        },
        f"Dense ({dense_model_name})": {
            "category": "baseline",
            "fn": dense_retrieve,
        },
        f"Static hybrid (alpha={fixed_alpha})": {
            "category": "baseline",
            "fn": static_hybrid_retrieve,
        },
        "Adaptive hybrid (learned gate)": {
            "category": "proposed",
            "fn": adaptive_hybrid_retrieve,
        },
    }

    out_systems: dict[str, Any] = {}
    for name, payload in systems.items():
        print(f"\n[eval] Evaluating: {name}")
        metrics = _evaluate_system(
            system_name=name,
            queries=queries_dev,
            qrels_map=qrels_map,
            retrieve_fn=payload["fn"],
            metrics_cfg=config["metrics"],
        )
        out_systems[name] = {
            "category": payload["category"],
            "metrics": metrics,
        }
        print(f"  MRR@10={metrics['MRR@10']:.4f}  nDCG@10={metrics['nDCG@10']:.4f}  "
              f"Recall@100={metrics['Recall@100']:.4f}  MAP@1000={metrics['MAP@1000']:.4f}")

    results = {
        "project_name": config["project"]["name"],
        "project_title": config["project"]["title"],
        "generated_at_utc": utc_now_iso(),
        "dataset": "msmarco-passage/dev/small",
        "num_queries": len(queries_dev),
        "num_passages": len(corpus),
        "dense_model": dense_model_name,
        "gate_train_loss": gate_result.train_loss,
        "systems": out_systems,
    }

    results_path = Path(config["artifacts"]["results_json"])
    save_json(results_path, results)
    write_report(results, config["artifacts"]["report_md"])
    print(f"\n[eval] Results saved to {results_path}")

    return results
