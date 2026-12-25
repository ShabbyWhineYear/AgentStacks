"""Zero-setup production smoke test & latency probe for `stacks-t3x`.

Launches `./target/release/t3x serve` against the bundled production models:
  - `dist/jasper-600m-prod.t3x` + `dist/jasper-600m-tokenizer/`
  - `dist/d3-mini-text-prod.t3x` + `dist/d3-mini-tokenizer/`

Works with `transformers` (full bilingual text + chat template), OR lightweight
`tokenizers`, OR pure Python stdlib (`--raw-ids` / automatic fallback when no
tokenizer library is installed on a fresh machine).
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from client import T3xClient, format_jasper_query, render_d3_messages


def _load_tokenizers(use_raw_ids: bool):
    if use_raw_ids:
        return None, None, "raw-ids"
    try:
        from transformers import AutoTokenizer

        tj = AutoTokenizer.from_pretrained(str(REPO_ROOT / "dist/jasper-600m-tokenizer"), local_files_only=True)
        td = AutoTokenizer.from_pretrained(str(REPO_ROOT / "dist/d3-mini-tokenizer"), local_files_only=True)
        return tj, td, "transformers"
    except ImportError:
        pass
    try:
        from tokenizers import Tokenizer

        tj = Tokenizer.from_file(str(REPO_ROOT / "dist/jasper-600m-tokenizer/tokenizer.json"))
        td = Tokenizer.from_file(str(REPO_ROOT / "dist/d3-mini-tokenizer/tokenizer.json"))
        return tj, td, "tokenizers"
    except ImportError:
        return None, None, "raw-ids"


def _encode(tok, backend: str, text: str, add_special_tokens: bool = True) -> list[int]:
    if backend == "transformers":
        return tok.encode(text, add_special_tokens=add_special_tokens)
    if backend == "tokenizers":
        return tok.encode(text, add_special_tokens=add_special_tokens).ids
    raise RuntimeError("No tokenizer available")


def _render_d3_prompt(td, backend: str, state: str, question: str, options: list[str]) -> list[int]:
    msgs = render_d3_messages(state, question, options)
    if backend == "transformers":
        prompt = td.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return td.encode(prompt, add_special_tokens=False)
    if backend == "tokenizers":
        # Qwen3.5 chatml format matching `dist/d3-mini-tokenizer/chat_template.jinja` with enable_thinking=False
        prompt = (
            f"<|im_start|>system\n{msgs[0]['content']}<|im_end|>\n"
            f"<|im_start|>user\n{msgs[1]['content']}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        return td.encode(prompt, add_special_tokens=False).ids
    # Raw deterministic token IDs fallback (zero Python deps)
    return [151644, 8948, 198, 2610, 525, 264, 5472, 4748, 13, 151645, 198] + [100 + (i * 37) % 8000 for i in range(96)]


def main() -> None:
    if os.name == "nt":
        for _s in (sys.stdout, sys.stderr):
            if hasattr(_s, "reconfigure"):
                try:
                    _s.reconfigure(encoding="utf-8", errors="replace")
                except Exception:
                    pass
    exe = "t3x.exe" if os.name == "nt" else "t3x"
    p = argparse.ArgumentParser(description="Smoke test both production .t3x models via Rust t3x serve")
    p.add_argument("--binary", type=Path, default=REPO_ROOT / "target/release" / exe)
    p.add_argument("--jasper", type=Path, default=REPO_ROOT / "dist/jasper-600m-prod.t3x")
    p.add_argument("--d3", type=Path, default=REPO_ROOT / "dist/d3-mini-text-prod.t3x")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--raw-ids", action="store_true", help="Skip HuggingFace tokenizers and run pure-stdlib IDs")
    args = p.parse_args()

    if not args.binary.exists():
        sys.exit(f"Binary not found: {args.binary}\nBuild first: RUSTFLAGS=\"-C target-cpu=native\" cargo build --release")

    tj, td, backend = _load_tokenizers(args.raw_ids)
    print(f"[smoke] Tokenizer backend: {backend}")

    with tempfile.TemporaryDirectory(prefix="t3x_smoke_") as tmpdir:
        sock = os.path.join(tmpdir, "t3x.sock")
        t0 = time.perf_counter()
        cli = T3xClient.launch(
            binary=args.binary,
            socket_path=sock,
            jasper_t3x=args.jasper,
            d3_t3x=args.d3,
            d3_variant="d3mini",
            threads=args.threads,
            startup_timeout=120.0,
        )
        load_ms = (time.perf_counter() - t0) * 1000.0
        try:
            health = cli.health()
            print(f"[smoke] Loaded both models in {load_ms:.1f} ms | health={health}")

            # --- 1. Jasper-600M Embedding + INT8 Bank Search ---
            docs = [
                ("visual_aesthetics/color", "色彩构成与对比度设计：冷暖色调互补、明度层级与视觉焦点平衡。"),
                ("daw_music_prod/mixing", "DAW混音与压缩器阈值设置：侧链压缩、频段均衡EQ与动态母带响度控制。"),
                ("ludology_systems/economy", "游戏数值系统设计：伤害公式、边际收益递减与经济循环通胀控制。"),
            ]
            query = "如何用冷暖对比和明度分层提升画面视觉聚焦？"

            if backend == "raw-ids":
                doc_ids = [[1000 + d * 100 + i for i in range(64)] for d in range(len(docs))]
                q_ids = doc_ids[0][:40]
            else:
                doc_ids = [_encode(tj, backend, text, add_special_tokens=True) for _, text in docs]
                q_ids = _encode(tj, backend, format_jasper_query(query), add_special_tokens=True)

            # Warmup + index
            t_j0 = time.perf_counter()
            for (slug, _), ids in zip(docs, doc_ids):
                vec = cli.embed_ids(ids, compression_ratio=0.3333)
                cli.bank_push(slug, vec)
            t_j_doc = (time.perf_counter() - t_j0) * 1000.0 / len(docs)

            t_q0 = time.perf_counter()
            hits = cli.embed_and_search(q_ids, top_k=3, compression_ratio=1.0)
            t_q = (time.perf_counter() - t_q0) * 1000.0
            print(f"[Jasper-600M] doc(0.33x) avg={t_j_doc:.1f} ms | query embed_and_search={t_q:.1f} ms")
            print(f"  top hits: {[(h['id'], round(h['score'], 4)) for h in hits]}")
            if backend != "raw-ids":
                assert hits[0]["id"] == "visual_aesthetics/color", f"Unexpected top-1 hit: {hits}"

            # --- 2. d3-mini (4.21B) System-1 Routing + Prefix Snapshot ---
            options = [
                "visual_aesthetics (色彩/构图/光影)",
                "daw_music_prod (编曲/混音/母带)",
                "ludology_systems (游戏机制与数值)",
            ]
            d3_ids = _render_d3_prompt(td, backend, query, "Route to the best AgentStacks module.", options)
            t_d0 = time.perf_counter()
            probs = cli.decide_ids(d3_ids, valid_codes=[0, 1, 2])
            t_d = (time.perf_counter() - t_d0) * 1000.0
            best_idx = max(range(len(probs)), key=lambda i: probs[i])
            print(
                f"[d3-mini 4.21B] full decide ({len(d3_ids)} tok) = {t_d:.1f} ms "
                f"({len(d3_ids) / (t_d / 1000.0):.1f} tok/s) | probs={[round(x, 4) for x in probs]} -> {options[best_idx]}"
            )
            if backend != "raw-ids":
                assert best_idx == 0, f"Unexpected d3 route: {probs}"

            # Prefix snapshot + incremental suffix test
            split = max(16, len(d3_ids) - 32)
            pref = cli.prefill_prefix("smoke_pref", d3_ids[:split])
            t_s0 = time.perf_counter()
            probs_inc = cli.decide_ids(d3_ids[split:], valid_codes=[0, 1, 2], prefix_id="smoke_pref")
            t_s = (time.perf_counter() - t_s0) * 1000.0
            cli.drop_prefix("smoke_pref")
            print(
                f"[d3-mini 4.21B] prefix({split} tok)={pref['latency_ms']:.1f} ms "
                f"({pref['snapshot_bytes'] / (1024 * 1024):.2f} MiB) | "
                f"inc_suffix({len(d3_ids) - split} tok)={t_s:.1f} ms | probs={[round(x, 4) for x in probs_inc]}"
            )
            print("[PASS] Production smoke test succeeded on both models!")
        finally:
            cli.close()


if __name__ == "__main__":
    main()
