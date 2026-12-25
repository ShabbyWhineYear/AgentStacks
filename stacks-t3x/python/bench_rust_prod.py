"""End-to-end Real-File Rust `t3x serve` Production Accuracy, Parity, and CPU Latency Benchmark
for both `dist/jasper-600m-prod.t3x` (430 unseen bilingual pairs) and `dist/d3-mini-text-prod.t3x`
(496 unseen 6-task System-1 decision prompts).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
T3X_BIN = REPO_ROOT / "target/release" / ("t3x.exe" if os.name == "nt" else "t3x")
JASPER_QUERY_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)


def format_jasper_query(text: str, use_prompt: bool = True) -> str:
    if not use_prompt or text.startswith("Instruct:"):
        return text
    return JASPER_QUERY_PROMPT + text


class T3xDaemon:
    def __init__(self, args: list[str]) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="t3x_bench_")
        self.sock_path = os.path.join(self._td.name, "t3x.sock")
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            [str(T3X_BIN), "serve", "--socket", self.sock_path, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(400):
            if os.path.exists(self.sock_path):
                break
            if self.proc.poll() is not None:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"t3x serve failed during startup: {err}")
            time.sleep(0.05)
        if not os.path.exists(self.sock_path):
            self.close()
            raise RuntimeError("t3x serve timed out waiting for unix socket")
        self.health_info = self.call({"op": "health"})
        self.startup_ms = (time.perf_counter() - t0) * 1000.0

    def call(self, req: dict) -> dict:
        import sys
        sys.path.insert(0, str(REPO_ROOT / "python"))
        from client import _open_rpc_socket

        with _open_rpc_socket(self.sock_path, 120.0) as s:
            s.sendall((json.dumps(req, separators=(",", ":")) + "\n").encode("utf-8"))
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = s.recv(1 << 20)
                if not chunk:
                    break
                buf += chunk
        if not buf:
            raise RuntimeError("t3x serve closed connection unexpectedly")
        resp = json.loads(buf.decode("utf-8"))
        if not resp.get("ok", False):
            raise RuntimeError(f"t3x serve error: {resp}")
        return resp

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._td.cleanup()


def retrieval_metrics(q: np.ndarray, p: np.ndarray, tq: np.ndarray, tp: np.ndarray) -> dict[str, float]:
    sim = q @ p.T
    tsim = tq @ tp.T
    n = sim.shape[0]
    r1 = r5 = 0
    mrr10 = ndcg10 = 0.0
    for i in range(n):
        order = np.argsort(-sim[i])
        rank = int(np.where(order == i)[0][0]) + 1
        if rank == 1:
            r1 += 1
        if rank <= 5:
            r5 += 1
        if rank <= 10:
            mrr10 += 1.0 / rank
            ndcg10 += 1.0 / math.log2(rank + 1)
    pos_mean = float(np.diag(sim).mean())
    neg_mean = float((sim.sum() - np.trace(sim)) / max(1, n * (n - 1)))
    return {
        "recall@1": round(r1 / n, 4),
        "recall@5": round(r5 / n, 4),
        "mrr@10": round(mrr10 / n, 4),
        "ndcg@10": round(ndcg10 / n, 4),
        "pos_sim": round(pos_mean, 4),
        "neg_sim": round(neg_mean, 4),
        "margin": round(pos_mean - neg_mean, 4),
        "cos_vs_teacher": round(float(0.5 * (np.sum(q * tq, axis=1).mean() + np.sum(p * tp, axis=1).mean())), 4),
        "sim_pearson": round(float(np.corrcoef(sim.reshape(-1), tsim.reshape(-1))[0, 1]), 4),
    }


def bench_jasper(args: argparse.Namespace) -> None:
    use_prompt = not args.no_query_prompt
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    eval_pairs = [json.loads(line) for line in open(args.data_dir / "eval_pairs.jsonl", encoding="utf-8")]
    tq = np.load(args.cache_dir / "eval_q.npy").astype(np.float32)
    tp_1x = np.load(args.cache_dir / "eval_p_1x.npy").astype(np.float32)
    tp_033 = np.load(args.cache_dir / "eval_p_033x.npy").astype(np.float32)

    srv_args = ["--jasper", str(args.t3x)]
    if args.threads:
        srv_args += ["--threads", str(args.threads)]
    daemon = T3xDaemon(srv_args)
    try:
        print(f"[Rust Jasper] Loaded {args.t3x} in {daemon.startup_ms:.1f} ms | query_prompt={use_prompt} | health={daemon.health_info}", flush=True)

        q_ids_list = [tok.encode(format_jasper_query(r["query"], use_prompt), truncation=True, max_length=384) for r in eval_pairs]
        p_ids_list = [tok.encode(r["positive"], truncation=True, max_length=384) for r in eval_pairs]

        # Warmup
        daemon.call({"op": "embed_ids", "token_ids": q_ids_list[0], "compression_ratio": 1.0})

        n = len(eval_pairs)
        rq = np.empty((n, 2048), dtype=np.float32)
        rp_1x = np.empty((n, 2048), dtype=np.float32)
        rp_033 = np.empty((n, 2048), dtype=np.float32)

        q_lat, p1_lat, p3_lat = [], [], []
        q_lens = [len(x) for x in q_ids_list]
        p_lens = [len(x) for x in p_ids_list]

        for i in range(n):
            r = daemon.call({"op": "embed_ids", "token_ids": q_ids_list[i], "compression_ratio": 1.0})
            rq[i] = np.asarray(r["embedding"], dtype=np.float32)
            q_lat.append(float(r["latency_ms"]))

            r1 = daemon.call({"op": "embed_ids", "token_ids": p_ids_list[i], "compression_ratio": 1.0})
            rp_1x[i] = np.asarray(r1["embedding"], dtype=np.float32)
            p1_lat.append(float(r1["latency_ms"]))

            r3 = daemon.call({"op": "embed_ids", "token_ids": p_ids_list[i], "compression_ratio": 0.3333})
            rp_033[i] = np.asarray(r3["embedding"], dtype=np.float32)
            p3_lat.append(float(r3["latency_ms"]))

            if (i + 1) % 100 == 0 or i + 1 == n:
                print(f"  Encoded {i+1}/{n} unseen pairs in Rust CPU...", flush=True)

        m_1x = retrieval_metrics(rq, rp_1x, tq, tp_1x)
        m_033 = retrieval_metrics(rq, rp_033, tq, tp_033)
        t_1x = retrieval_metrics(tq, tp_1x, tq, tp_1x)
        t_033 = retrieval_metrics(tq, tp_033, tq, tp_033)

        # End-to-end Rust Int8VecBank search verification on all 430 compressed passages
        for i in range(n):
            daemon.call({"op": "bank_push", "id": f"doc_{i}", "vector": rp_033[i].tolist()})
        bank_r1 = bank_r5 = 0
        bank_e2e_ms = []
        for i in range(n):
            res = daemon.call(
                {"op": "embed_and_search", "token_ids": q_ids_list[i], "top_k": 5, "compression_ratio": 1.0}
            )
            hits = [h["id"] for h in res["hits"]]
            if hits and hits[0] == f"doc_{i}":
                bank_r1 += 1
            if f"doc_{i}" in hits:
                bank_r5 += 1
            bank_e2e_ms.append(float(res["latency_ms"]))
    finally:
        daemon.close()

    def lat_stats(xs, lens):
        a = np.asarray(xs, dtype=np.float64)
        return {
            "mean_ms": round(float(a.mean()), 2),
            "p50_ms": round(float(np.median(a)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "mean_tokens": round(float(np.mean(lens)), 1),
            "eff_tok_per_s": round(float(np.sum(lens) / (a.sum() / 1000.0)), 1),
        }

    report = {
        "t3x_path": str(args.t3x),
        "t3x_size_mib": round(args.t3x.stat().st_size / (1024 * 1024), 2),
        "startup_ms": round(daemon.startup_ms, 1),
        "threads": daemon.health_info.get("threads"),
        "n_eval_pairs": n,
        "bf16_teacher_1x": t_1x,
        "bf16_teacher_033x": t_033,
        "rust_158bit_1x": m_1x,
        "rust_158bit_033x": m_033,
        "rust_int8_bank_033x": {
            "recall@1": round(bank_r1 / n, 4),
            "recall@5": round(bank_r5 / n, 4),
            "e2e_embed_and_search_p50_ms": round(float(np.median(bank_e2e_ms)), 2),
            "e2e_embed_and_search_mean_ms": round(float(np.mean(bank_e2e_ms)), 2),
        },
        "latency": {
            "query_1x": lat_stats(q_lat, q_lens),
            "passage_1x": lat_stats(p1_lat, p_lens),
            "passage_033x": lat_stats(p3_lat, p_lens),
        },
    }
    out_json = args.t3x.with_suffix(".rust_bench.json")
    out_json.write_text(json.dumps(report, indent=2))
    print("\n=== RUST PRODUCTION JASPER-600M BENCHMARK ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


def bench_d3(args: argparse.Namespace) -> None:
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    eval_rows = [json.loads(line) for line in open(args.data_dir / "eval_prompts.jsonl", encoding="utf-8")]
    t_logits = np.load(args.cache_dir / "eval_logits255.npy").astype(np.float64)

    srv_args = ["--d3", str(args.t3x), "--d3-variant", "d3mini"]
    if args.threads:
        srv_args += ["--threads", str(args.threads)]
    daemon = T3xDaemon(srv_args)
    try:
        print(f"[Rust d3-mini] Loaded {args.t3x} in {daemon.startup_ms:.1f} ms | health={daemon.health_info}", flush=True)

        ids_list = [tok.encode(r["prompt"], add_special_tokens=False) for r in eval_rows]
        # Warmup
        daemon.call({"op": "decide_ids", "token_ids": ids_list[0], "valid_codes": eval_rows[0]["valid_codes"]})

        n = len(eval_rows)
        gt_ok = t_gt_ok = agree = 0
        l1_sum = kl_sum = 0.0
        lat_ms = []
        lens = [len(x) for x in ids_list]
        by_task: dict[str, dict[str, float]] = {}

        for i, r in enumerate(eval_rows):
            codes = r["valid_codes"]
            resp = daemon.call({"op": "decide_ids", "token_ids": ids_list[i], "valid_codes": codes})
            lat_ms.append(float(resp["latency_ms"]))
            sp = np.asarray(resp["probs"], dtype=np.float64)
            s_pred = int(np.argmax(sp))

            tl = t_logits[i, codes]
            tl -= tl.max()
            tp = np.exp(tl)
            tp /= tp.sum()
            t_pred = int(np.argmax(tp))

            is_gt = int(s_pred == r["label"])
            is_tgt = int(t_pred == r["label"])
            is_ag = int(s_pred == t_pred)
            l1 = float(np.abs(sp - tp).mean())
            kl = float(np.sum(tp * (np.log(np.clip(tp, 1e-12, 1.0)) - np.log(np.clip(sp, 1e-12, 1.0)))))

            gt_ok += is_gt
            t_gt_ok += is_tgt
            agree += is_ag
            l1_sum += l1
            kl_sum += kl

            tk = r.get("task", "all")
            td = by_task.setdefault(tk, {"n": 0, "gt": 0, "tgt": 0, "ag": 0, "l1": 0.0})
            td["n"] += 1
            td["gt"] += is_gt
            td["tgt"] += is_tgt
            td["ag"] += is_ag
            td["l1"] += l1

            if (i + 1) % 50 == 0 or i + 1 == n:
                print(
                    f"  Scored {i+1}/{n} unseen prompts in Rust CPU (GT={gt_ok/(i+1):.4f} Agree={agree/(i+1):.4f} med={np.median(lat_ms):.1f}ms)...",
                    flush=True,
                )

        # Prefix Snapshot Reuse benchmark (system + rubric cached once, short suffix scored incrementally)
        prefix_ids = ids_list[0][:128]
        p_resp = daemon.call({"op": "prefill_prefix", "prefix_id": "agentstacks_rubric", "token_ids": prefix_ids})
        suffix_ids = tok.encode(
            "Query: How do I configure sidechain compression in DAW mixing?\nOptions:\nA: daw_music_prod\nB: blender_3d_layout\nReply with only the code of the best option.",
            add_special_tokens=False,
        )
        suf_lats = []
        for _ in range(5):
            sr = daemon.call(
                {"op": "decide_ids", "prefix_id": "agentstacks_rubric", "token_ids": suffix_ids, "valid_codes": [0, 1]}
            )
            suf_lats.append(float(sr["latency_ms"]))
    finally:
        daemon.close()

    a = np.asarray(lat_ms, dtype=np.float64)
    per_task = {}
    for tk, td in sorted(by_task.items()):
        cnt = max(1, int(td["n"]))
        per_task[tk] = {
            "n": cnt,
            "teacher_gt_acc": round(td["tgt"] / cnt, 4),
            "rust_158bit_gt_acc": round(td["gt"] / cnt, 4),
            "teacher_top1_agree": round(td["ag"] / cnt, 4),
            "mean_prob_l1": round(td["l1"] / cnt, 4),
        }

    report = {
        "t3x_path": str(args.t3x),
        "t3x_size_mib": round(args.t3x.stat().st_size / (1024 * 1024), 2),
        "startup_ms": round(daemon.startup_ms, 1),
        "threads": daemon.health_info.get("threads"),
        "n_eval_prompts": n,
        "teacher_gt_acc": round(t_gt_ok / n, 4),
        "rust_158bit_gt_acc": round(gt_ok / n, 4),
        "teacher_top1_agree": round(agree / n, 4),
        "mean_prob_l1": round(l1_sum / n, 4),
        "mean_kl": round(kl_sum / n, 4),
        "per_task": per_task,
        "latency": {
            "mean_ms": round(float(a.mean()), 2),
            "p50_ms": round(float(np.median(a)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "mean_tokens": round(float(np.mean(lens)), 1),
            "tok_per_s": round(float(np.sum(lens) / (a.sum() / 1000.0)), 1),
            "prefix_cache_ms": round(float(p_resp["latency_ms"]), 2),
            "prefix_tokens": len(prefix_ids),
            "prefix_snapshot_mib": round(float(p_resp["snapshot_bytes"]) / (1024 * 1024), 2),
            "inc_suffix_p50_ms": round(float(np.median(suf_lats)), 2),
            "suffix_tokens": len(suffix_ids),
        },
    }
    out_json = args.t3x.with_suffix(".rust_bench.json")
    out_json.write_text(json.dumps(report, indent=2))
    print("\n=== RUST PRODUCTION D3-MINI (4.21B) BENCHMARK ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    j = sub.add_parser("jasper")
    j.add_argument("--t3x", type=Path, default=REPO_ROOT / "dist/jasper-600m-prod.t3x")
    j.add_argument("--model", default=str(REPO_ROOT / "dist/jasper-600m-tokenizer"))
    j.add_argument("--data-dir", type=Path, default=REPO_ROOT / "work/jasper_prod_data")
    j.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "work/jasper_prod_cache_v2")
    j.add_argument("--no-query-prompt", action="store_true")
    j.add_argument("--threads", type=int, default=0)

    d = sub.add_parser("d3")
    d.add_argument("--t3x", type=Path, default=REPO_ROOT / "dist/d3-mini-text-prod.t3x")
    d.add_argument("--model-dir", type=Path, default=REPO_ROOT / "dist/d3-mini-tokenizer")
    d.add_argument("--data-dir", type=Path, default=REPO_ROOT / "work/d3_prod_data")
    d.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "work/d3_prod_cache")
    d.add_argument("--threads", type=int, default=0)

    args = p.parse_args()
    if args.cmd == "jasper":
        bench_jasper(args)
    else:
        bench_d3(args)
