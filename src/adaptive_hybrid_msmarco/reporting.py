"""Render evaluation results as Markdown report."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def render_report(results: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append(f"# {results['project_title']}")
    lines.append("")
    lines.append(f"Generated: `{results['generated_at_utc']}`")
    lines.append(f"Dataset: `{results['dataset']}`")
    lines.append(f"Queries: {results['num_queries']} | Passages: {results['num_passages']}")
    lines.append(f"Dense encoder: `{results['dense_model']}`")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append(
        "| System | Type | MRR@10 | nDCG@10 | Recall@100 | MAP@1000 | P95 lat. (ms) | Throughput (q/s) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")

    for name, payload in results["systems"].items():
        m = payload["metrics"]
        lines.append(
            f"| {name} | {payload['category']} "
            f"| {_fmt(m['MRR@10'])} | {_fmt(m['nDCG@10'])} "
            f"| {_fmt(m['Recall@100'])} | {_fmt(m['MAP@1000'])} "
            f"| {_fmt(m.get('P95 latency (ms)', 0.0), 2)} "
            f"| {_fmt(m.get('Throughput (q/s)', 0.0), 1)} |"
        )

    lines.append("")
    return "\n".join(lines) + "\n"


def write_report(results: dict[str, Any], out_path: str | Path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(results), encoding="utf-8")
