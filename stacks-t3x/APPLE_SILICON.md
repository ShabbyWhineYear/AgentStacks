# `stacks-t3x` — Apple Silicon (`aarch64-apple-darwin`) 部署与深度适配指南

本压缩包包含**两个生产级 1.58-bit `.t3x` 成品模型**、**离线 Tokenizer**、**完整 Rust 推理引擎源码**、**Python 客户端/验证/蒸馏脚本**以及 **x86_64 实测基准 JSON**，解压后可直接在 Apple Silicon (M1 / M2 / M3 / M4) 上编译、验证、运行与继续做 ARM64/Metal/AMX 深度优化。

---

## 1. 压缩包清单与完整性校验

解压后验证权重与关键文件 SHA256（macOS 原生自带 `shasum`）：

```bash
tar -xzf stacks-t3x-apple-silicon.tar.gz
cd stacks-t3x
shasum -a 256 -c SHA256SUMS.txt
```

核心交付物：

| 路径 | 大小 | 说明 |
| :--- | :---: | :--- |
| `dist/jasper-600m-prod.t3x` | 185.94 MiB | 1.58-bit 生产 Embedding 权重 (`1.00× R@1=0.9512`, `0.33× R@1=0.9465`, 超越 BF16 教师) |
| `dist/jasper-600m-tokenizer/` | 15.2 MiB | Jasper 离线 Tokenizer (`tokenizer.json`, `vocab.json`, `merges.txt`, `tokenizer_config.json`) |
| `dist/d3-mini-text-prod.t3x` | 1,129.44 MiB | 1.58-bit 生产 System-1 决策权重（9B `d3-flash` 跨尺寸蒸馏至 4.21B 文本模型，`75.60%` 6-task 总分超越 4B BF16） |
| `dist/d3-mini-tokenizer/` | 18.7 MiB | d3-mini 离线 Tokenizer + `chat_template.jinja` + `decision_config.json` |
| `dist/*.metrics.json` & `*.rust_bench.json` | ~11 KiB | 蒸馏指标与 Linux AVX2 实测基准参考 |
| `crates/{t3x-core,t3x-models,t3x-cli}` | ~292 KiB | 零重依赖 Rust 推理引擎源码（已验证 `aarch64-apple-darwin` 零错误零告警通过，已修复 Darwin 16 KiB `mmap` 页对齐） |
| `python/client.py` & `python/smoke_prod.py` | ~12 KiB | 零外部依赖 Unix-socket Python SDK + 双成品模型端到端冒烟与延迟测试 |
| `python/{shared_scaling,export_t3x,distill_*,build_*,bench_rust_prod,test_parity}.py` | ~330 KiB | 完整蒸馏、导出与跨语言一致性验证脚本 |

---

## 2. Apple Silicon 快速编译与运行（3 步上手）

前置环境：Xcode Command Line Tools (`xcode-select --install`) + Rust 工具链 (`rustup`, stable 1.75+)。

```bash
# 1) 针对本机 Apple Silicon 微架构开启 native SIMD + Fat LTO 编译
RUSTFLAGS="-C target-cpu=native" cargo build --release

# 2) 运行 Rust 单元测试 + Python/Rust 跨语言精度与 Unix-socket IPC 回归
#    (若本机已安装 numpy；若有 torch/transformers 还会自动跑 PyTorch 对齐校验)
./verify.sh

# 3) 用两个真实成品 .t3x 模型跑端到端冒烟与 Apple Silicon 实测延迟
#    (有 transformers/tokenizers 时自动测真实中英文语义检索+路由；无任何三方库也可自动退化为 --raw-ids 测速)
python3 python/smoke_prod.py
```

微内核与全模型合成压测（无需 Python）：

```bash
./target/release/t3x bench --include-d3-mini
./target/release/t3x inspect dist/jasper-600m-prod.t3x
./target/release/t3x inspect dist/d3-mini-text-prod.t3x
```

---

## 3. 常驻推理服务启动（`t3x serve` + `python/client.py`）

```bash
./target/release/t3x serve \
  --socket /tmp/stacks-t3x.sock \
  --jasper ./dist/jasper-600m-prod.t3x \
  --d3 ./dist/d3-mini-text-prod.t3x \
  --d3-variant d3mini
```

Python 调用（支持 `transformers` 或轻量级 `tokenizers`，详见 [`README.md`](./README.md)）：

```python
import sys
sys.path.insert(0, "./python")
from transformers import AutoTokenizer
from client import T3xClient, render_d3_messages

tok_j = AutoTokenizer.from_pretrained("./dist/jasper-600m-tokenizer", local_files_only=True)
tok_d = AutoTokenizer.from_pretrained("./dist/d3-mini-tokenizer", local_files_only=True)

with T3xClient("/tmp/stacks-t3x.sock") as cli:
    vec = cli.embed_ids(tok_j.encode("文档正文...", truncation=True, max_length=512), compression_ratio=0.3333)
    cli.bank_push("card_001", vec)
    hits = cli.embed_and_search(tok_j.encode("查询问题"), top_k=10, compression_ratio=1.0)

    msgs = render_d3_messages("查询问题", "Choose the best module.", ["visual_aesthetics", "daw_music_prod"])
    prompt = tok_d.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    probs = cli.decide_ids(tok_d.encode(prompt, add_special_tokens=False), valid_codes=[0, 1])
```

---

## 4. Apple Silicon 深度优化已落地实测（M5 实测成果）

以下原计划的 3 项核心 CPU/NEON 优化与百万向量引擎均**已合并入本仓库源码并通过 `< 1e-4` 精度与 15/15 Rust 单元测试**：
- **Apple M5 NEON 加速实测**：16-token 4-row 展开 NEON Triplet LUT + `AtomicUsize` 动态分块 + `thread_local!` 零分配 + 融合 `gemm_t3x_swiglu/split2/split3` + ARMv8.2-A `vdotq_s32` (`SDOT`) + `16-col` L1d 分块 GDN + `sysctl` P-core QoS（Jasper Doc `116.5ms -> 48.3ms` `2.41×`，Jasper Query `69.3ms -> 32.0ms` `2.19×`，`d3-mini` Full Decide `3220ms -> 1514ms` `2.13×`，Prefix Snapshot `2455ms -> 970ms` `2.53×`）。
- **Knowhere `FWHT-RaBitQ` + DiskANN `mmap` INT8 百万级向量召回（`./target/release/t3x bench-scale`）**：
  - `10,000 × 2048-d`：`2.5 MiB` RAM · **`0.50 ms`** · `10/10` Recall@128
  - `100,000 × 2048-d`：`24.8 MiB` RAM · **`0.87 ms`** · `10/10` Recall@128
  - `1,000,000 × 2048-d`：**`248.0 MiB`** RAM · **`6.87 ms`** · `10/10` Recall@128 · 单卡增量写入 **`11.2 µs`**

> 后续可选进阶方向（Metal Compute Shader）：M 系列统一内存带宽达 `150–546 GB/s`，两个模型合计 `1.28 GiB`，未来将 `64×64` panel 接入 Metal kernel 有望把 `d3-mini (4.21B)` 进一步压低至 `< 50 ms`。

### 原优化路线参考：

1. **升级 NEON Triplet LUT 主内核 (`crates/t3x-core/src/kernels.rs:gemm_t3x_neon_parallel`)**：
   - 将当前 8-token (`int16x8_t`) 升级为 **16-token (2×`int16x8_t`) + 4-row 同时展开**（Apple Silicon 拥有 32 个 128-bit NEON 寄存器，远多于 AVX2 的 16 个 YMM，且 4 条 NEON 发射管线极吃寄存器展开）。
   - 复用 `thread_local!` 累加缓冲（消除当前每次调用 `vec!` 分配）并接入 `AtomicUsize` 动态分块调度。
   - 补齐 `quantize_group64_transposed` 的 NEON 向量化（`vmaxq_f32` / `vcvtnq_s32_f32`），以及 `gemm_t3x_swiglu`、`gemm_t3x_split2`、`gemm_t3x_split3` 的 NEON 融合实现（消除当前非 x86_64 下的临时缓冲分配与二次扫描）。
   - `Int8VecBank` (`dot_i8_neon`) 接入 ARMv8.2-A `vdotq_s32` (`SDOT`)，1 条指令完成 16 路 INT8 乘加。
2. **补齐非 GEMM 算子 NEON / Accelerate (`crates/t3x-core/src/ops.rs`)**：
   - 为 `dot_f32`、`add_inplace`、`rmsnorm`、`exp_ps` / `silu_ps`、`rope` 与 **Gated DeltaNet 分块递推 (`gdn_recurrence`)** 增加 `#[cfg(target_arch = "aarch64")]` NEON 实现（目前走编译器自动向量化标量路径）。
   - 对长上下文 Full Attention 的 FP32 `Q@K^T` 与 `P@V` 可通过 `#[link(name = "Accelerate", kind = "framework")]` 调用 Apple AMX 加速的 `cblas_sgemm`。
3. **Apple Silicon P-Core 拓扑识别与 QoS 绑核 (`crates/t3x-core/src/threadpool.rs`)**：
   - 当前 macOS 回退到 `available_parallelism()`（同时包含 P 核与 E 核）。可通过 `sysctlbyname("hw.perflevel0.physicalcpu")` 识别纯 P 核数，并在 worker 启动时调用 `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)` 锁定 Firestorm/Avalanche/Everest 高性能核。
4. **统一内存 Metal Compute Shader（可选）**：
   - M1/M2/M3/M4 Pro/Max/Ultra 拥有 `150–546 GB/s` 统一内存带宽，两个成品模型合计仅 `1.28 GiB`，可直接零拷贝驻留共享缓冲区；将 `T3xMatrix` 的 `64×64` panel 直接送入 Metal kernel 解包 + 共享内存 LUT，有望将 `d3-mini (4.21B)` 推理进一步压低至 `< 50 ms`。
5. **模型格式与精度兼容性**：
   - `.t3x` 容器为标准小端字节序 + 64B 对齐 + IEEE CRC32，**无需重新蒸馏或转换权重**，直接复用本包内的两个 `.t3x` 文件即可；所有内核改写均可直接通过 `cargo test --release` 与 `./verify.sh` 回归到 `< 1e-4` 精度对齐。
