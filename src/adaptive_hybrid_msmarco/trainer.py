"""Training for the adaptive fusion gate."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from tqdm import tqdm

from adaptive_hybrid_msmarco.metrics import reciprocal_rank_at_k
from adaptive_hybrid_msmarco.models import DenseEncoder, QueryGate
from adaptive_hybrid_msmarco.retrieval import BM25Retriever, DenseRetriever
from adaptive_hybrid_msmarco.text import tokenize


@dataclass
class TrainedGate:
    name: str
    checkpoint_path: str
    train_loss: float


def _query_features(
    query: str,
    bm25_scores: np.ndarray,
    dense_scores: np.ndarray,
) -> np.ndarray:
    """Extract 4 features for the gate MLP: query length, token uniqueness,
    BM25 top-margin, dense top-margin."""
    tokens = tokenize(query)
    query_len = float(len(tokens))
    unique_ratio = float(len(set(tokens)) / max(len(tokens), 1))

    def _margin(scores: np.ndarray) -> float:
        if scores.size == 0:
            return 0.0
        order = np.sort(scores)[::-1]
        top1 = float(order[0])
        tail = float(np.mean(order[1:6])) if order.size > 1 else 0.0
        return top1 - tail

    return np.asarray(
        [query_len, unique_ratio, _margin(bm25_scores), _margin(dense_scores)],
        dtype=np.float32,
    )


def train_gate(
    config: dict[str, Any],
    queries_dev: pd.DataFrame,
    qrels_dev: pd.DataFrame,
    bm25: BM25Retriever,
    dense_retriever: DenseRetriever,
    query_embeddings: dict[str, np.ndarray],
    model_dir: Path,
    device: torch.device,
) -> TrainedGate:
    """Train the query gate on dev set: label = 1 if BM25 RR >= dense RR, else 0."""
    qrels_map: dict[str, set[str]] = {}
    for _, row in qrels_dev.iterrows():
        qrels_map.setdefault(str(row["query_id"]), set()).add(str(row["passage_id"]))

    features: list[np.ndarray] = []
    labels: list[float] = []

    print("[gate] Extracting gate training features...")
    for _, row in tqdm(queries_dev.iterrows(), total=len(queries_dev), desc="Gate features"):
        qid = str(row["query_id"])
        query = str(row["query_text"])
        relevant = qrels_map.get(qid, set())
        if not relevant:
            continue

        bm25_scores = bm25.score_all(query)
        q_emb = query_embeddings[qid]
        dense_scores = dense_retriever.score_all(q_emb)

        bm25_order = np.argsort(-bm25_scores)[:10]
        dense_order = np.argsort(-dense_scores)[:10]
        bm25_ranked = [bm25.doc_ids[int(i)] for i in bm25_order]
        dense_ranked = [dense_retriever.doc_ids[int(i)] for i in dense_order]

        bm25_rr = reciprocal_rank_at_k(bm25_ranked, relevant, 10)
        dense_rr = reciprocal_rank_at_k(dense_ranked, relevant, 10)

        label = 1.0 if bm25_rr >= dense_rr else 0.0
        features.append(_query_features(query, bm25_scores, dense_scores))
        labels.append(label)

    if not features:
        raise ValueError("No training examples for gate model")

    x = np.stack(features)
    y = np.asarray(labels, dtype=np.float32).reshape(-1, 1)

    # Normalize features
    x_mean = x.mean(axis=0, keepdims=True)
    x_std = x.std(axis=0, keepdims=True)
    x_std[x_std == 0.0] = 1.0
    x_norm = (x - x_mean) / x_std

    gate_cfg = config["gate"]
    model = QueryGate(in_dim=x.shape[1], hidden_dim=int(gate_cfg["hidden_dim"]))
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=float(gate_cfg["learning_rate"]))
    loss_fn = nn.BCELoss()

    x_tensor = torch.tensor(x_norm, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y, dtype=torch.float32, device=device)

    epochs = int(gate_cfg["epochs"])
    final_loss = math.nan
    print(f"[gate] Training gate for {epochs} epochs on {len(features)} examples...")
    for epoch in range(epochs):
        model.train()
        preds = model(x_tensor)
        loss = loss_fn(preds, y_tensor)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().cpu().item())

    print(f"[gate] Final gate loss: {final_loss:.4f}")

    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = model_dir / "gate.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_dim": x.shape[1],
            "hidden_dim": int(gate_cfg["hidden_dim"]),
            "x_mean": x_mean.astype(np.float32),
            "x_std": x_std.astype(np.float32),
            "train_loss": final_loss,
            "num_examples": len(features),
            "bm25_preferred_fraction": float(np.mean(labels)),
        },
        ckpt_path,
    )

    return TrainedGate(name="gate", checkpoint_path=str(ckpt_path), train_loss=final_loss)


def load_gate_checkpoint(
    path: str | Path, device: torch.device
) -> dict[str, Any]:
    payload = torch.load(path, map_location=device, weights_only=False)
    model = QueryGate(
        in_dim=int(payload["in_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    payload["model"] = model
    return payload


def gate_alpha(
    gate_payload: dict[str, Any],
    query: str,
    bm25_scores: np.ndarray,
    dense_scores: np.ndarray,
    device: torch.device,
) -> float:
    """Predict per-query alpha (BM25 weight) using the trained gate."""
    x = _query_features(query, bm25_scores, dense_scores).reshape(1, -1)
    x_mean = gate_payload["x_mean"]
    x_std = gate_payload["x_std"]
    x_norm = (x - x_mean) / x_std

    model: QueryGate = gate_payload["model"]
    with torch.inference_mode():
        tensor = torch.tensor(x_norm, dtype=torch.float32, device=device)
        alpha = model(tensor).detach().cpu().item()
    return float(alpha)
