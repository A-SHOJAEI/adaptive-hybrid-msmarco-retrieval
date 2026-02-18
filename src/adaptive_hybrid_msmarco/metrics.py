from __future__ import annotations

import math
from typing import Iterable


def build_qrels_map(qrels_rows: Iterable[tuple[str, str, int]]) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    for qid, pid, rel in qrels_rows:
        qrels.setdefault(str(qid), {})[str(pid)] = int(rel)
    return qrels


def reciprocal_rank_at_k(ranked_doc_ids: list[str], relevant: set[str], k: int) -> float:
    for rank, pid in enumerate(ranked_doc_ids[:k], start=1):
        if pid in relevant:
            return 1.0 / float(rank)
    return 0.0


def dcg_at_k(ranked_doc_ids: list[str], rels: dict[str, int], k: int) -> float:
    score = 0.0
    for rank, pid in enumerate(ranked_doc_ids[:k], start=1):
        rel = rels.get(pid, 0)
        if rel > 0:
            score += (2**rel - 1) / math.log2(rank + 1)
    return score


def ndcg_at_k(ranked_doc_ids: list[str], rels: dict[str, int], k: int) -> float:
    ideal_rels = sorted(rels.values(), reverse=True)
    if not ideal_rels:
        return 0.0
    ideal = 0.0
    for rank, rel in enumerate(ideal_rels[:k], start=1):
        ideal += (2**rel - 1) / math.log2(rank + 1)
    if ideal == 0.0:
        return 0.0
    return dcg_at_k(ranked_doc_ids, rels, k) / ideal


def recall_at_k(ranked_doc_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = len(set(ranked_doc_ids[:k]).intersection(relevant))
    return hits / float(len(relevant))


def average_precision_at_k(ranked_doc_ids: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, pid in enumerate(ranked_doc_ids[:k], start=1):
        if pid in relevant:
            hits += 1
            total += hits / float(rank)
    if hits == 0:
        return 0.0
    return total / float(len(relevant))


def evaluate_rankings(
    rankings: dict[str, list[str]],
    qrels: dict[str, dict[str, int]],
    mrr_k: int,
    ndcg_k: int,
    recall_k: int,
    map_k: int,
) -> dict[str, float]:
    mrr_scores: list[float] = []
    ndcg_scores: list[float] = []
    recall_scores: list[float] = []
    map_scores: list[float] = []

    for qid, rel_map in qrels.items():
        ranked = rankings.get(qid, [])
        relevant = {pid for pid, rel in rel_map.items() if rel > 0}
        mrr_scores.append(reciprocal_rank_at_k(ranked, relevant, mrr_k))
        ndcg_scores.append(ndcg_at_k(ranked, rel_map, ndcg_k))
        recall_scores.append(recall_at_k(ranked, relevant, recall_k))
        map_scores.append(average_precision_at_k(ranked, relevant, map_k))

    n = max(len(mrr_scores), 1)
    return {
        "MRR@10": float(sum(mrr_scores) / n),
        "nDCG@10": float(sum(ndcg_scores) / n),
        "Recall@100": float(sum(recall_scores) / n),
        "MAP@1000": float(sum(map_scores) / n),
    }
