# `stacks-t3x` — Bare-Metal 1.58-bit Ternix CPU Engine & Production Distillation Suite

> **📦 Pre-distilled 1.58-bit Weights on ModelScope**: [`https://modelscope.cn/models/ljynhhzw/stacks-t3x`](https://modelscope.cn/models/ljynhhzw/stacks-t3x)
> (`jasper-600m-prod.t3x` 185.9 MiB · `d3-mini-text-prod.t3x` 1,129.4 MiB · `t3x-tokenizers.tar.gz` 9.0 MiB · `SHA256SUMS.txt`).
> Works **100% standalone (zero AgentStacks / PyTorch / pip dependencies)** via embedded Rust tokenizers & Unix-socket JSON RPC, or via AgentStacks one-command `python3 .agents/skills/study/scripts/wiki_fts.py t3x install`.

Independent Rust + SIMD CPU-native inference engine and PyTorch distillation/export toolchain delivering **two production-grade 1.58-bit `.t3x` models** (total **`1.28 GiB`** combined vs `10.05–17.6 GiB` BF16) plus a **Milvus/Knowhere-inspired 1M-vector `FWHT-RaBitQ + mmap INT8` engine (`crates/t3x-core/src/ann.rs`)**:

1. **Embedding Tower (`dist/jasper-600m-prod.t3x`, `185.94 MiB`, v2 Prompt-Aligned)**: 1.58-bit `infgrad/Jasper-Token-Compression-600M` (`Qwen3-0.6B` 28L + pre-compression `jasper_mlp` + exact `AdaptiveAvgPool1d` elastic token compression + Mean Pooling + `linear_1` 1024→2048), distilled with Jasper's official asymmetric query instruction prompt (`Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ` for queries, `""` for documents). **Surpasses the 1,214.7 MiB BF16 teacher** on unseen bilingual retrieval (`1.00× R@1 = 0.9558` vs `0.9465`; `0.33× R@1 = 0.9558` vs `0.9395`; `neg_sim = 0.3389`, `margin = 0.4648`) at **`29.95 ms` p50 end-to-end `embed_and_search`** on CPU.
2. **System-1 Decision Tower (`dist/d3-mini-text-prod.t3x`, `1,129.44 MiB`)**: Vision-stripped text-only 4.21B `Qwen3.5` hybrid Gated DeltaNet (`24× GDN + 8× non-causal FullAttn + 255-way FP32 readout`) **cross-size distilled from 9B `vllm-sr/d3-flash` (`Jev 55.8`)**. **Surpasses full 9.08 GB BF16 `vllm-sr/d3-mini` overall** (`75.60%` vs `75.00%`, `96.9%` of 16.8 GB 9B `d3-flash`, **`67.39%` on 15-way AgentStacks routing [+15.2% over 4B BF16]**) at **`283 tok/s`** full-prompt / **`195.4 ms`** prefix-cached suffix decision on CPU.

---

## Core Engine Architecture (`v0.4`)

- **1.58-bit Shared-Scaling Ternary (`Ternix`, `arXiv:2611.36480`)**: Group size `K = 64` with per-group `u8` magnitudes `c_q * row_scale` and output-shared Helmert `source_scale` — **zero SubLN architecture surgery**, `1.875 bpw` on disk including scales (`64×64` panels = 960 B, 64-byte cache-line aligned, CRC32 IEEE verified, Q4_0 mmap embeddings).
- **Zero-Dependency `t3x-core` Rust/SIMD Engine (`LTO = fat`)**:
  - **x86_64 AVX2 + FMA (up to `2.50 TFLOP/s` on CPU)**: 16-token vectorized INT16 Triplet LUT (`21 × 27 × 32 B = 18.1 KiB` L1d-resident), 4-row unrolled accumulation, AVX2 group-64 quantization, load-time row fusion for shared-`source_scale` projections (**1-barrier `gemm_t3x_split3` QKV**, **`gemm_t3x_split2` GDN QKVZ**, and **in-register AVX2 `silu_ps_avx2` fused `gemm_t3x_swiglu`**).
  - **ARM64 NEON + Exact Scalar Ref**: 8-token NEON INT16 Triplet LUT for mobile/Apple Silicon, plus `gemm_t3x_ref`.
  - **Vectorized Non-GEMM Ops**: Two-pass AVX2 softmax (`exp_ps_avx2`, `<2e-6` rel err) + dynamic `(head, token_tile)` GQA attention (both causal and `d3` `noncausal_full_attention`), 8-wide AVX2 Conv1d+SiLU + **L1d-blocked 32-column fused Gated DeltaNet recurrence**, AVX2 RoPE (full & partial 0.25×), parallel RMSNorm/residual/small-dense matmul, and AVX2 INT8 Top-K corpus search (`Int8VecBank` + `.t3vb`).
  - **Heterogeneous Hybrid-CPU `SpinBarrierPool`**: Auto-detects Intel hybrid P+E topology (`8P + 8E = 16` physical cores by default, pinned via Linux `sched_setaffinity`), lock-free `AtomicUsize` dynamic work-stealing eliminating E-core tail stragglers, 2 ms spin-then-park.
  - **Zero-Page-Fault Prefix Snapshots**: `D3PrefixSnapshot` caches 24 fixed-size GDN states + 8 FullAttn KV caches (`58.25 MiB` on `d3-mini`) and reuses a pre-allocated working buffer (`decide_with_snapshot_buf`).

---

## Real-File Production Benchmarks (Intel Core i9-14900K CPU, 16 Physical Cores `[8P+8E]`, AVX2+FMA)

### 1. Embedding Tower — `dist/jasper-600m-prod.t3x` (`185.94 MiB`, v2 Prompt-Aligned, CRC32 Cold Load `628.4 ms`)

Distilled on 1× RTX 4090 using Jasper's official asymmetric query prompt over 107,260 dual-subspace texts (71,258 raw passages + 36,002 prompted queries in Stage 1: elastic compression cosine + simMSE) + 36,002 real `(prompted query, positive)` pairs (Stage 2: 400-negative cross-batch queue InfoNCE + teacher ranking KL + `60×` similarity matrix calibration + `g=64` A8 alignment), then evaluated **end-to-end through Rust `t3x serve`** on **430 strictly unseen multi-domain bilingual pairs**:

| Model (430 Unseen Bilingual Pairs, Official Query Prompt) | File Size | `1.00× R@1` | `1.00× MRR@10` | `1.00× nDCG@10` | `0.33× R@1` | `0.33× R@5` | `0.33× MRR@10` | `Neg / Margin` | `Cos vs BF16` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Original `Jasper-600M` BF16 Teacher (GPU) | 1,214.7 MiB | 0.9465 | 0.9655 | 0.9724 | 0.9395 | 0.9814 | 0.9614 | `0.337 / 0.458` | 1.0000 |
| Zero-Shot `Ternix` 1.58-bit (`A8 ON`, 0 steps) | 185.94 MiB | 0.2721 | 0.3204 | 0.3457 | 0.1674 | 0.2628 | 0.2075 | `0.613 / 0.070` | 0.5732 |
| **Rust `t3x serve` `jasper-600m-prod.t3x` (v2)** | **185.94 MiB** | **0.9558** | **0.9702** | **0.9769** | **0.9558** | **0.9884** | **0.9702** | **`0.339 / 0.465`** | **0.9734** *(Pearson `0.9802`)* |
| **Rust `Int8VecBank` `embed_and_search` (`0.33×`)** | **185.94 MiB** | — | — | — | **0.9558** | **0.9884** | — | — | **`p50 = 29.95 ms` E2E** |

**Measured Real-File CPU Latency (`jasper-600m-prod.t3x` v2)**:
- Query with official instruction prompt (`mean 62 tok`, `1.00×`): **`p50 = 30.39 ms`** (`mean 39.84 ms`, `1,556.6 eff tok/s`)
- Passage (`mean 213 tok`, `1.00×`): `p50 = 94.77 ms` (`1,684.7 eff tok/s`)
- Passage (`mean 213 tok`, `0.333×` elastic compression): **`p50 = 61.95 ms`** (**`3,060.9 eff tok/s`**)
- End-to-end `embed_and_search` (prompted query embed + 430-doc INT8 Top-5): **`p50 = 29.95 ms`** (`mean 39.11 ms`)
- Live AgentStacks 267-card × 30 unseen golden queries (`embed_and_search_text`, `0.33×` INT8 bank): **`R@3 = 96.7%`**, **`R@10 = 100.0%`**, **`MRR@10 = 0.8986`**, `neg_sim = 0.4639` (`-0.1003` vs unprompted v1), `p50 = 28.7 ms` (hybrid search: `R@5 = 100.0%`, `Negative-Trap Rejection = 100.0%`, `MRR = 0.901`).

### 2. System-1 Decision Tower — `dist/d3-mini-text-prod.t3x` (`1,129.44 MiB`, CRC32 Cold Load `3.43 s`)

Cross-size distilled from **9B `vllm-sr/d3-flash` (`Jev 55.8`, `h=4096`)** into vision-stripped **4.21B `d3-mini` (`h=2560`)** over 19,521 6-task `d3-code-readout-v1` prompts (2 ep Stage-1 A16 + 1 ep Stage-2 `g=64` A8 alignment, Dual-GPU 8-bit AdamW), then evaluated **end-to-end through Rust `t3x serve`** on **496 strictly unseen 6-task prompts**:

| Task (`496` Unseen Prompts) | Zero-Shot 1.58b | `d3-mini` 4B BF16 (`9.08 GB`) | `d3-flash` 9B BF16 (`16.79 GB`) | **Rust `t3x serve` `d3-mini-text-prod.t3x` (`1.10 GiB`)** | Teacher Agree / Prob L1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `agentstacks_l0` (15-way Wiki Routing, n=46) | 6.52% | 52.17% | 63.04% | **67.39%** *(+15.2% vs 4B)* | 63.0% / `0.0421` |
| `tool_routing` (3–10 way Function Select, n=100) | 31.00% | 98.00% | 98.00% | **97.00%** | 97.0% / `0.0321` |
| `relevance_noul` (Bilingual Relevance, n=100) | 60.00% | 88.00% | 90.00% | **96.00%** *(+8.0% vs 4B)* | 94.0% / `0.0540` |
| `domain_routing` (5-way Domain, n=50) | 14.00% | 74.00% | 80.00% | **86.00%** *(+12.0% vs 4B)* | 92.0% / `0.0515` |
| `gov_intent` (5-way Gov Intent, n=80) | 20.00% | 50.00% | 48.75% | **56.25%** *(+6.3% vs 4B)* | 77.5% / `0.0877` |
| `cflue_mcq` (Chinese CPA/CFA Finance, n=120) | 33.33% | 70.83% | 75.83% | **52.50%** | 47.5% / `0.2088` |
| **OVERALL (`n = 496`)** | **31.65%** | **75.00%** | **78.02%** | **75.60%** *(+0.60% vs 4B BF16; 96.9% of 9B)* | **77.62% / `0.0911`** |

**Measured Real-File CPU Latency (`d3-mini-text-prod.t3x`)**:
- Full uncached prompt (`mean 258.3 tok`, `noncausal_full_attention`): **`p50 = 739.0 ms`** (`mean 912.5 ms`, **`283.0 tok/s`**)
- Fixed prefix snapshot (`128 tok`, `58.25 MiB` state): **`449.66 ms`** (cached once)
- Incremental suffix decision (`42 tok` query on cached prefix): **`p50 = 195.4 ms`** (`215 tok/s`)

### 3. Synthetic Full-Scale Engine Throughput (`./target/release/t3x bench --include-d3-mini`)

| Workload (`i9-14900K`, `8P+8E = 16` cores) | Active Weights | Latency | Effective Throughput |
| :--- | :---: | :---: | :---: |
| Micro-kernel `3072×1024, L=224` | 0.72 MiB (`1.917 bpw`) | **0.57 ms** | **2,465.5 GFLOP/s** |
| Micro-kernel `9216×2560, L=48` | 5.32 MiB (`1.891 bpw`) | **0.91 ms** | **2,499.0 GFLOP/s** |
| **Jasper-600M `L=32` / `L=64`** | 111.3 MiB active | **23.96 ms** / **35.09 ms** | **1,335.5** / **1,823.8 eff tok/s** |
| **Jasper-600M `L=512 → 223 (0.33×)`** | 111.3 MiB active | **130.38 ms** | **3,927.0 eff tok/s** |
| **Jasper-600M `L=1024 → 268 (0.20×)`** | 111.3 MiB active | **162.12 ms** | **6,316.4 eff tok/s** |
| **5,000 × 2048-d Exact INT8 Search** | 9.77 MiB bank | **0.228–0.282 ms** | ~20M vec/s |
| **QEV-2B / d3-nano `Prefill(128)` / `IncDecide(32)`** | 318.9 MiB active | **238.0 ms** / **69.4 ms** | **537.8** / **461.2 tok/s** |
| **d3-mini (4.21B) `Prefill(128)` / `IncDecide(32)`** | 825.3 MiB active | **488.7 ms** / **145.4 ms** | **261.9** / **220.1 tok/s** |

> `verify.sh` asserts full multi-layer HuggingFace PyTorch ↔ Rust AVX2 fused-kernel parity on `Qwen3-Jasper` (`max_abs_diff = 4.47e-8`) and `Qwen3.5-D3` (`max_abs_diff = 5.96e-8`), plus all 13 Rust release tests and live `T3xClient` Unix-socket IPC tests.

---

## Repository Layout

```text
stacks-t3x/
├── Cargo.toml                       # Workspace (`lto = "fat"`, zero heavy runtime deps)
├── verify.sh                        # Full verification: Rust tests + build + HF parity + daemon IPC
├── crates/
│   ├── t3x-core/src/
│   │   ├── format.rs                # .t3x v1 binary format, 5-bit triplet packing, Q4 mmap, try_concat_rows
│   │   ├── kernels.rs               # AVX2 16-tok / NEON 8-tok LUT GEMM, fused SwiGLU/split2/split3, Int8VecBank
│   │   ├── ops.rs                   # AVX2 exp/sigmoid/silu, 2-pass GQA, L1d-blocked GDN, parallel RMSNorm/RoPE
│   │   └── threadpool.rs            # Hybrid P+E Linux topology detector + sched_setaffinity SpinBarrierPool
│   ├── t3x-models/src/
│   │   ├── qwen3_jasper.rs          # Qwen3-0.6B + jasper_mlp + AdaptiveAvgPool1d + fused QKV/SwiGLU
│   │   └── qwen35_d3.rs             # Vision-stripped Qwen3.5 hybrid GDN + noncausal FullAttn + D3PrefixSnapshot
│   └── t3x-cli/src/main.rs          # `t3x bench | inspect | verify-export | serve`
├── python/
│   ├── client.py                    # Zero-dependency stdlib Python SDK (`T3xClient` + `render_d3_messages`)
│   ├── shared_scaling.py            # TernixLinear (Helmert source_scale, sibling tying, zero-alloc A8 STE)
│   ├── export_t3x.py                # Bit-exact `.t3x` v1 exporter (strips `visual.*`)
│   ├── build_corpus.py              # Bilingual retrieval corpus builder (71K texts / 36K pairs / 430 eval)
│   ├── build_d3_corpus.py           # 6-task `d3-code-readout-v1` corpus builder (19.5K train / 496 eval)
│   ├── distill_jasper.py            # 2-stage Jasper-600M distillation (elastic compression + 280-neg InfoNCE/KL)
│   ├── distill_d3.py                # Cross-size d3-flash(9B)->d3-mini(4.21B) distillation + Dual-GPU 8-bit AdamW
│   ├── bench_rust_prod.py           # Real-file end-to-end Rust `t3x serve` accuracy & latency benchmarker
│   └── test_parity.py               # NumPy/PyTorch/HF <-> Rust AVX2 parity + T3xClient IPC test suite
└── dist/                            # (gitignored) Production `.t3x` weights, tokenizers & benchmark JSONs
    ├── jasper-600m-prod.t3x         # 185.94 MiB + jasper-600m-tokenizer/
    └── d3-mini-text-prod.t3x        # 1,129.44 MiB + d3-mini-tokenizer/
```

---

## `AgentStacks` Drop-In Integration (`python/client.py` + `t3x serve`)

## Standalone Usage (Zero AgentStacks / Zero `pip` Dependencies)

Download weights from ModelScope (`https://modelscope.cn/models/ljynhhzw/stacks-t3x`) into `./dist/` and extract `t3x-tokenizers.tar.gz`, then build natively:

```bash
RUSTFLAGS="-C target-cpu=native" cargo build --release
mkdir -p dist && cd dist
# Download with `modelscope download --model ljynhhzw/stacks-t3x --local_dir .`
# or curl from https://modelscope.cn/models/ljynhhzw/stacks-t3x/resolve/master/<file>
shasum -a 256 -c SHA256SUMS.txt --ignore-missing
tar -xzf t3x-tokenizers.tar.gz && cd ..
```

Start the persistent daemon (keeps both 1.58-bit models resident in ~1.3 GiB RAM, built-in Rust HuggingFace Tokenizer, zero cold-start per call; omit `--d3*` if you only need 186 MiB embeddings). On Windows, `--socket <path>` automatically binds a `127.0.0.1` loopback TCP port with `TCP_NODELAY` and writes the address to `<path>` (or pass `--tcp 127.0.0.1:18739` explicitly on any OS):

```bash
# macOS / Linux:
./target/release/t3x serve \
  --socket /tmp/stacks-t3x.sock \
  --jasper ./dist/jasper-600m-prod.t3x \
  --jasper-tokenizer ./dist/jasper-600m-tokenizer/tokenizer.json \
  --d3 ./dist/d3-mini-text-prod.t3x \
  --d3-tokenizer ./dist/d3-mini-tokenizer/tokenizer.json \
  --d3-variant d3mini

# Windows (PowerShell, after `$env:RUSTFLAGS="-C target-cpu=native"; cargo build --release`):
.\target\release\t3x.exe serve `
  --tcp 127.0.0.1:18739 `
  --jasper .\dist\jasper-600m-prod.t3x `
  --jasper-tokenizer .\dist\jasper-600m-tokenizer\tokenizer.json `
  --d3 .\dist\d3-mini-text-prod.t3x `
  --d3-tokenizer .\dist\d3-mini-tokenizer\tokenizer.json `
  --d3-variant d3mini
```

**Pure-stdlib Python client (ZERO `transformers` / `torch` / `pip` packages required!)**:

```python
import json, socket

def rpc(payload: dict, sock: str = "/tmp/stacks-t3x.sock") -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(sock)
        s.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        buf = b""
        while not buf.endswith(b"\n"):
            c = s.recv(1 << 20)
            if not c:
                break
            buf += c
    return json.loads(buf.decode("utf-8"))

# 1. Text -> 2048-d unit vector + upsert into 1M-scale TieredVecIndex (FWHT-RaBitQ + mmap INT8)
rpc({"op": "bank_upsert_text", "id": "doc_1", "text": "FWHT-RaBitQ compresses 2048-d vectors to 260 B/vec."})
rpc({"op": "bank_save", "path": "./my_bank.t3vb"})  # compacts & writes .t3vb + .t3vb.t3rq

# 2. One-shot text query + Top-K search (~22-32 ms on CPU)
hits = rpc({"op": "embed_and_search_text", "text": "low-memory 1M vector search", "top_k": 10})

# 3. Prefix-cached System-1 reranking (`d3-mini`, calibrated 0..1 relevance probabilities)
scores = rpc({
    "op": "decide_noul_batch",
    "query": "low-memory 1M vector search",
    "candidates": [{"id": "doc_1", "domain": "db", "title": "RaBitQ", "description": "260 B/vec", "excerpt": ""}],
    "prompt_style": "noul_compact",
})
```

| RPC Operation | Request JSON | Response Fields (`ok: true`) |
| :--- | :--- | :--- |
| Health | `{"op":"health"}` | `threads`, `jasper_loaded`, `d3_loaded`, `jasper_tokenizer_loaded`, `d3_tokenizer_loaded`, `bank_count` |
| Text Embed | `{"op":"embed_text","text":"...","is_query":false,"compression_ratio":0.3333}` | `embedding` (2048-d unit L2), `latency_ms` *(pass `is_query:true` for search queries to apply Jasper's official instruction prompt)* |
| Text Upsert | `{"op":"bank_upsert_text","id":"doc_1","text":"..."}` | `bank_count`, `latency_ms` *(raw unprompted document encoding)* |
| O(1) Delete | `{"op":"bank_delete","id":"doc_1"}` | `bank_count` (BitsetView tombstone) |
| Seal / Load | `{"op":"bank_save","path":"./bank.t3vb"}` / `bank_load` | `bank_count` (writes/mmaps `.t3vb` + `.t3rq`) |
| Text Search | `{"op":"embed_and_search_text","text":"...","top_k":20}` | `hits`, `median_score`, `std_score`, `latency_ms` *(auto-applies Jasper's official query prompt unless `raw_prompt:true` or text starts with `"Instruct:"`)* |
| Batch Rerank | `{"op":"decide_noul_batch","query":"...","candidates":[...]}` | `scores` (`{id: prob}`), `prefix_ms`, `latency_ms` |
| L0 Route | `{"op":"route_l0","query":"...","options":[{"name","description"}]}` | `scores`, `latency_ms` |
| Raw Token Ops | `embed_ids` / `bank_push` / `bank_search` / `prefill_prefix` / `decide_ids` | Low-level pre-tokenized RPCs |

---

## Verification & Reproduction

```bash
# 1. Full regression suite (16 Rust release tests + Python/Rust parity)
./verify.sh

# 2. Benchmark 10k / 100k / 1,000,000 x 2048-d Knowhere FWHT-RaBitQ + INT8 scale on your CPU
./target/release/t3x bench-scale

# 3. Inspect production .t3x archives & verify CRC32 integrity
./target/release/t3x inspect dist/jasper-600m-prod.t3x
./target/release/t3x inspect dist/d3-mini-text-prod.t3x

# 3. Reproduce production distillation & real-file Rust benchmarks
python3 python/build_corpus.py && python3 python/distill_jasper.py
python3 python/build_d3_corpus.py && python3 python/distill_d3.py --teacher-dir work/d3-flash-hf --cache-dir work/d3_flash_cache
python3 python/bench_rust_prod.py jasper && python3 python/bench_rust_prod.py d3 --cache-dir work/d3_flash_cache
```
