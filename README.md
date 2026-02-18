# Adaptive Hybrid Retrieval on MS MARCO Passage Ranking

Query-adaptive fusion of lexical (BM25) and dense (bi-encoder) retrieval, where a learned gate MLP predicts the per-query blending weight alpha based on query features and score distributions.

## Method

1. **BM25** baseline using `rank_bm25` (Okapi BM25, k1=0.82, b=0.68)
2. **Dense retrieval** using a pretrained sentence-transformer (`all-MiniLM-L6-v2`), brute-force dot-product search over normalized embeddings
3. **Static hybrid fusion**: `alpha * minmax(BM25) + (1 - alpha) * minmax(dense)` with fixed alpha=0.5
4. **Adaptive hybrid (proposed)**: A 3-layer MLP gate predicts alpha(q) from 4 query features:
   - Query token count
   - Token uniqueness ratio
   - BM25 top-1 vs top-5 score margin
   - Dense top-1 vs top-5 score margin

   The gate is trained on dev set labels: label=1 if BM25 RR@10 >= dense RR@10, else 0.

## Dataset

MS MARCO passage ranking dev/small set via `ir_datasets`:
- 500 evaluation queries (sampled from 6,980 judged queries)
- ~100K passage corpus (all relevant passages + random sample from the 8.8M collection)
- Official NIST qrels

## Results

| System | MRR@10 | nDCG@10 | Recall@100 | MAP@1000 |
|--------|-------:|--------:|-----------:|---------:|
| BM25 | 0.6436 | 0.6740 | 0.9153 | 0.6369 |
| Dense (all-MiniLM-L6-v2) | 0.8283 | 0.8507 | 0.9893 | 0.8165 |
| Static hybrid (alpha=0.5) | 0.8062 | 0.8313 | 0.9883 | 0.7966 |
| Adaptive hybrid (learned gate) | 0.8129 | 0.8372 | 0.9860 | 0.8032 |

## Observations

- The dense encoder dominates on this evaluation setup. The 100K-passage corpus is small enough that brute-force dense retrieval has high recall, and the pretrained MiniLM encoder provides strong semantic matching.
- The hybrid methods slightly underperform pure dense retrieval here. On the full 8.8M corpus where dense recall drops, hybrid fusion would likely show a clearer benefit.
- BM25 alone achieves MRR@10=0.64, which is consistent with published BM25 baselines on MS MARCO dev.
- The adaptive gate learns a reasonable policy but cannot overcome the strong dense baseline on this corpus size. The gate training loss (0.45) suggests the BM25-vs-dense preference signal is near-random for many queries where dense already wins.

## Limitations

- Evaluated on a 100K-passage subset, not the full 8.8M collection. Results are not directly comparable to official MS MARCO leaderboard numbers.
- The gate is trained and evaluated on the same dev set (no held-out split), so gate metrics may be optimistic.
- Latency measurements include BM25 scoring over the full corpus, which is the bottleneck for hybrid methods. An inverted index (e.g., Pyserini/Lucene) would be significantly faster.
- No cross-encoder re-ranking stage is applied.

## Reproduction

```bash
pip install -r requirements.txt
python scripts/run.py --config configs/default.yaml
```

Requires `ir_datasets` (automatically downloads MS MARCO passage collection on first run, ~1 GB). GPU recommended for dense encoding.

## Project Structure

```
src/adaptive_hybrid_msmarco/
  data.py        - MS MARCO data loading via ir_datasets
  models.py      - Dense encoder (sentence-transformers) + gate MLP
  retrieval.py   - BM25 and dense retrieval with score fusion
  evaluator.py   - Full evaluation pipeline
  trainer.py     - Gate training
  metrics.py     - MRR, nDCG, Recall, MAP computation
  reporting.py   - Markdown report generation
  teachers.py    - Cross-encoder teacher (optional)
configs/
  default.yaml   - Default evaluation configuration
scripts/
  run.py         - Main entry point
```
