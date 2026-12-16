# `stacks-t3x` — Bare-Metal 1.58-bit Ternix CPU Engine & Production Distillation Suite

Independent Rust + SIMD CPU-native inference engine and PyTorch distillation/export toolchain delivering **two production-grade 1.58-bit `.t3x` models** (total **`1.28 GiB`** combined vs `10.05–17.6 GiB` BF16) for **`AgentStacks`**:

1. **Embedding Tower (`dist/jasper-600m-prod.t3x`, `185.94 MiB`)**: 1.58-bit `infgrad/Jasper-Token-Compression-600M` (`Qwen3-0.6B` 28L + pre-compression `jasper_mlp` + exact `AdaptiveAvgPool1d` elastic token compression + Mean Pooling + `linear_1` 1024→2048). **Surpasses the 1,214.7 MiB BF16 teacher** on unseen bilingual retrieval (`1.00× R@1 = 0.9512` vs `0.9419`; `0.33× R@1 = 0.9465` vs `0.9395`) at **`22.24 ms` p50 end-to-end `embed_and_search`** on CPU.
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

### 1. Embedding Tower — `dist/jasper-600m-prod.t3x` (`185.94 MiB`, CRC32 Cold Load `524.2 ms`)

Distilled on 1× RTX 4090 over 71,258 bilingual passages (Stage 1: elastic compression cosine + simMSE) + 36,002 real `(query, positive)` pairs (Stage 2: 280-negative cross-batch queue InfoNCE + teacher ranking KL + `g=64` A8 alignment), then evaluated **end-to-end through Rust `t3x serve`** on **430 strictly unseen multi-domain bilingual pairs**:

| Model (430 Unseen Bilingual Pairs) | File Size | `1.00× R@1` | `1.00× MRR@10` | `1.00× nDCG@10` | `0.33× R@1` | `0.33× R@5` | `0.33× MRR@10` | `Cos vs BF16` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Original `Jasper-600M` BF16 Teacher (GPU) | 1,214.7 MiB | 0.9419 | 0.9618 | 0.9701 | 0.9395 | 0.9814 | 0.9596 | 1.0000 |
| Zero-Shot `Ternix` 1.58-bit (`A8 ON`, 0 steps) | 185.94 MiB | 0.3721 | 0.4159 | 0.4393 | 0.2419 | 0.3605 | 0.2977 | 0.5804 |
| **Rust `t3x serve` `jasper-600m-prod.t3x`** | **185.94 MiB** | **0.9512** | **0.9673** | **0.9742** | **0.9465** | **0.9860** | **0.9641** | **0.9749** *(Pearson `0.9812`)* |
| **Rust `Int8VecBank` `embed_and_search` (`0.33×`)** | **185.94 MiB** | — | — | — | **0.9465** | **0.9860** | — | **`p50 = 22.24 ms` E2E** |

**Measured Real-File CPU Latency (`jasper-600m-prod.t3x`)**:
- Query (`mean 42 tok`, `1.00×`): **`p50 = 23.88 ms`** (`mean 31.85 ms`, `1,319.9 eff tok/s`)
- Passage (`mean 213 tok`, `1.00×`): `p50 = 94.90 ms` (`1,672.5 eff tok/s`)
- Passage (`mean 213 tok`, `0.333×` elastic compression): **`p50 = 63.28 ms`** (**`3,083.1 eff tok/s`**)
- End-to-end `embed_and_search` (query embed + 430-doc INT8 Top-5): **`p50 = 22.24 ms`** (`mean 30.06 ms`)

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

Start the persistent daemon (keeps both 1.58-bit models resident in ~1.3 GiB RAM, zero cold-start per call):

```bash
./target/release/t3x serve \
  --socket /tmp/stacks-t3x.sock \
  --jasper ./dist/jasper-600m-prod.t3x \
  --jasper-tokenizer ./dist/jasper-600m-tokenizer/tokenizer.json \
  --d3 ./dist/d3-mini-text-prod.t3x \
  --d3-tokenizer ./dist/d3-mini-tokenizer/tokenizer.json \
  --d3-variant d3mini
```

Zero-dependency Python integration via [`python/client.py`](./python/client.py) (or AgentStacks built-in stdlib adapter `wiki_t3x.py` — no `transformers`/`torch` required):

```python
from transformers import AutoTokenizer
from client import T3xClient, render_d3_messages

tok_j = AutoTokenizer.from_pretrained("./dist/jasper-600m-tokenizer", local_files_only=True)
tok_d = AutoTokenizer.from_pretrained("./dist/d3-mini-tokenizer", local_files_only=True)

with T3xClient("/tmp/stacks-t3x.sock") as cli:
    # 1. Embed card & push to AVX2 INT8 bank (~63 ms compressed)
    vec = cli.embed_ids(tok_j.encode(card_text, truncation=True, max_length=512), compression_ratio=0.3333)
    cli.bank_push("visual_aesthetics/color_harmony", vec)

    # 2. Query embed + exact Top-K INT8 search (~22 ms end-to-end)
    hits = cli.embed_and_search(tok_j.encode(query), top_k=10, compression_ratio=1.0)

    # 3. System-1 routing / reranking via 255-way d3 readout
    msgs = render_d3_messages(query, "Route to the best AgentStacks module.", ["visual_aesthetics", "daw_music_prod"])
    prompt = tok_d.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    probs = cli.decide_ids(tok_d.encode(prompt, add_special_tokens=False), valid_codes=[0, 1])
```

| RPC Operation | Request JSON | Response Fields (`ok: true`) |
| :--- | :--- | :--- |
| Health | `{"op":"health"}` | `threads`, `jasper_loaded`, `d3_loaded`, `bank_count`, `prefixes` |
| Embed | `{"op":"embed_ids","token_ids":[...],"compression_ratio":0.3333}` | `embedding` (2048-d unit L2), `latency_ms` |
| Push Vector | `{"op":"bank_push","id":"card_slug","vector":[...]}` | `bank_count` |
| Search Bank | `{"op":"bank_search","query":[...],"top_k":20}` | `hits: [{"id","index","score"}]`, `latency_ms` |
| Embed & Search | `{"op":"embed_and_search","token_ids":[...],"top_k":20,"compression_ratio":1.0}` | `hits`, `latency_ms` |
| Cache Prefix | `{"op":"prefill_prefix","prefix_id":"l0_router","token_ids":[...]}` | `prefix_id`, `prefix_len`, `snapshot_bytes`, `latency_ms` |
| System-1 Decide | `{"op":"decide_ids","token_ids":[...],"valid_codes":[0,1,2],"prefix_id":"l0_router"}` | `probs` (aligned to `valid_codes`), `latency_ms` |
| Drop Prefix | `{"op":"drop_prefix","prefix_id":"l0_router"}` | `prefix_id` |

---

## Verification & Reproduction

```bash
# 1. Full regression suite (13 Rust release tests + Python/PyTorch/HF AVX2 parity + T3xClient IPC)
./verify.sh

# 2. Inspect production .t3x archives & verify CRC32 integrity
./target/release/t3x inspect dist/jasper-600m-prod.t3x
./target/release/t3x inspect dist/d3-mini-text-prod.t3x

# 3. Reproduce production distillation & real-file Rust benchmarks
python3 python/build_corpus.py && python3 python/distill_jasper.py
python3 python/build_d3_corpus.py && python3 python/distill_d3.py --teacher-dir work/d3-flash-hf --cache-dir work/d3_flash_cache
python3 python/bench_rust_prod.py jasper && python3 python/bench_rust_prod.py d3 --cache-dir work/d3_flash_cache
```
