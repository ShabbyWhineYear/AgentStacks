#!/usr/bin/env python3
"""Anthropic Knowledge Wiki Deterministic Retrieval Regression Harness (`wiki_eval.py`).

Measures repeatable retrieval quality before & after any search/index/model upgrade:
  - Recall@1, Recall@3, Recall@5, MRR
  - Dual-Tier Foundation Hit Rate (whether foundation/prerequisite axioms are surfaced on tool/workflow queries)
  - Section Anchor Coverage (% of top-1 hits carrying a non-empty `#section` anchor)
  - Steady-state p50 / mean latency (ms)
  - Exact per-query misses & cross-lingual canary (`Q21`) status

Usage:
  python3 .agents/skills/study/scripts/wiki_eval.py --compare
  python3 .agents/skills/study/scripts/wiki_eval.py --backend fts --deep --rerank
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from wiki_core import find_repo_root
from wiki_search_engine import execute_hybrid_search

DEFAULT_BENCH = Path(__file__).resolve().parents[1] / "eval" / "retrieval_benchmark.json"


def eval_mode(
    repo_root: Path,
    queries: list[dict[str, Any]],
    *,
    backend: str = "hybrid",
    deep: bool = False,
    rerank: bool = False,
    limit: int = 10,
) -> dict[str, Any]:
    # Warmup one query so index/SQLite OS page cache reflects steady-state latency
    buf = io.StringIO()
    with redirect_stdout(buf):
        execute_hybrid_search(repo_root, "warmup pixel art", limit=5, as_json=True, backend=backend)

    per_q: list[dict[str, Any]] = []
    lats: list[float] = []
    anchor_hits = 0
    dual_tier_checked = 0
    dual_tier_passed = 0

    for q in queries:
        buf = io.StringIO()
        t0 = time.perf_counter()
        with redirect_stdout(buf):
            execute_hybrid_search(
                repo_root,
                query=q["query"],
                limit=limit,
                as_json=True,
                backend=backend,
                deep=deep,
                rerank=rerank,
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lats.append(dt_ms)
        data = json.loads(buf.getvalue())
        res = data.get("results", [])
        ranked_ids = [r["id"] for r in res]
        gold = set(q["gold_ids"])
        first_rank = next((i for i, cid in enumerate(ranked_ids, 1) if cid in gold), None)

        if res and res[0].get("bestAnchor"):
            anchor_hits += 1

        if q.get("expect_foundation"):
            dual_tier_checked += 1
            tiers_hit = {r.get("tier") for r in res[:5]}
            closure_tiers = {str(d.get("tierDomain", "")).split("/")[0] for d in data.get("oneHopClosure", [])}
            if "foundations" in (tiers_hit | closure_tiers):
                dual_tier_passed += 1

        per_q.append({
            "id": q["id"],
            "group": q["group"],
            "r1": 1.0 if (first_rank is not None and first_rank <= 1) else 0.0,
            "r3": 1.0 if (first_rank is not None and first_rank <= 3) else 0.0,
            "r5": 1.0 if (first_rank is not None and first_rank <= 5) else 0.0,
            "mrr": (1.0 / first_rank) if first_rank is not None else 0.0,
            "firstRank": first_rank,
            "top1": ranked_ids[0] if ranked_ids else None,
            "ms": round(dt_ms, 2),
        })

    n = max(1, len(per_q))
    groups: dict[str, list[dict[str, Any]]] = {}
    for x in per_q:
        groups.setdefault(x["group"], []).append(x)

    return {
        "mode": f"{backend}{'+deep' if deep else ''}{'+rerank' if rerank else ''}",
        "n": len(per_q),
        "R@1": round(sum(x["r1"] for x in per_q) / n, 4),
        "R@3": round(sum(x["r3"] for x in per_q) / n, 4),
        "R@5": round(sum(x["r5"] for x in per_q) / n, 4),
        "MRR": round(sum(x["mrr"] for x in per_q) / n, 4),
        "anchorCoverage": round(anchor_hits / n, 4),
        "dualTierHitRate": round(dual_tier_passed / max(1, dual_tier_checked), 4),
        "p50Ms": round(statistics.median(lats), 2) if lats else 0.0,
        "meanMs": round(statistics.mean(lats), 2) if lats else 0.0,
        "byGroup": {
            g: {
                "n": len(lst),
                "R@1": round(sum(x["r1"] for x in lst) / len(lst), 4),
                "MRR": round(sum(x["mrr"] for x in lst) / len(lst), 4),
            }
            for g, lst in groups.items()
        },
        "misses": [x for x in per_q if x["r1"] == 0.0],
    }


def _print_summary(rep: dict[str, Any]) -> None:
    print(
        f"  {rep['mode']:22s} | R@1={rep['R@1']:.3f}  R@3={rep['R@3']:.3f}  R@5={rep['R@5']:.3f}  "
        f"MRR={rep['MRR']:.3f} | anchor={rep['anchorCoverage']:.0%} | dualTier={rep['dualTierHitRate']:.0%} | "
        f"p50={rep['p50Ms']:6.1f}ms"
    )
    for g, gm in rep["byGroup"].items():
        print(f"      - {g:22s} (n={gm['n']:2d}): R@1={gm['R@1']:.3f}  MRR={gm['MRR']:.3f}")
    if rep["misses"]:
        m_str = ", ".join(f"{m['id']}(#{m['firstRank']}->{m['top1']})" for m in rep["misses"])
        print(f"      Misses (R@1=0): {m_str}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run AgentStacks deterministic retrieval regression benchmark")
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--bench", type=Path, default=DEFAULT_BENCH)
    ap.add_argument("--backend", choices=["hybrid", "fts"], default="hybrid")
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--compare", action="store_true", help="Compare hybrid, fts, and fts+deep side-by-side")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    repo_root = find_repo_root(args.root)
    bench = json.loads(args.bench.read_text(encoding="utf-8"))
    queries = bench["queries"]

    reports = []
    if args.compare:
        for b, d, r in [("hybrid", False, False), ("fts", False, False), ("fts", True, False)]:
            reports.append(eval_mode(repo_root, queries, backend=b, deep=d, rerank=r))
    else:
        reports.append(eval_mode(repo_root, queries, backend=args.backend, deep=args.deep, rerank=args.rerank))

    if args.json:
        print(json.dumps(reports, ensure_ascii=False, indent=2))
        return 0

    print("=" * 102)
    print(f"📊 AGENTSTACKS DETERMINISTIC RETRIEVAL BENCHMARK ({len(queries)} queries)")
    print("=" * 102)
    for rep in reports:
        _print_summary(rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
