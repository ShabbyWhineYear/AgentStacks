# 📚 AgentStacks (书栈): The Self-Evolving Personal Agent Library

<p align="center">
  <a href="README.md">简体中文</a> | <strong>English</strong>
</p>

> **A Zero-Context-Explosion, 5-Level Fractal Stacks, Pareto-Budgeted, Prefix-Cache-Pinned Personal Library for Coding & Creative Agents.**
>
> **Why `AgentStacks` (书栈)?**
> In library science, **Stacks** are the multi-tiered bookshelves organized by call numbers; in software engineering, a **Stack** is your executable technology and call stack. **AgentStacks (书栈)** turns every primary-source textbook (PDF/EPUB) and course you study into a 5-level fractal bookshelf (`L0–L4`) backed by deterministic Rust verifiers—giving your agent a personal library that grows infinitely wiser without ever overflowing its context window or invalidating its KV prefix cache.
>
> Fuses **Karpathy's LLM Wiki**, **ModelScope Sirchmunk (`arXiv:2608.16185`)**, **Tsinghua Prof. Jie Tang Team's HarnessPro (`arXiv:2610.26770`)**, **DeepSeek `dsh-superagent-prototype`**, **Closed-Book Skill Training (`arXiv:2607.27557`)**, **Prime Agent (`PrimeIntellect-ai/prime-agent` & `verifiers`)**, **PenguinHarness (`ACE + AWM + OPRO + Gotcha Harvester`)**, **Ponytail (`DietrichGebert/ponytail` Reuse Decision Ladder)**, **SAG2 (`Zleap-AI/SAG-Wiki` 2-Hop Dynamic Hyperedges)**, and **LangChain OpenWiki (`OKF v0.2`)**.

---

## 🏛️ The Personal Agent Library Metaphor (`AgentStacks`)

| Library Space Metaphor | AgentStacks Layer | Context Cost | Role |
| :--- | :--- | :--- | :--- |
| **📖 Primary Source Vault** | `raw/<tier>/<domain>/` + `*.receipt.json` | `0 KB` (on-demand) | Permanent primary-source PDF/EPUB archive (Git tracks only `1 KB` SHA-256 Ex-Libris `.receipt.json` stamps). |
| **🗺️ L0 Main Catalog Hall** | [`GEMINI.md`](GEMINI.md) & [`wiki/index.md`](wiki/index.md) | `≤ 3.5 KB` ($O(1)$) | Byte-frozen 3-row Tier catalog at Token 0 (preserves 100% KV Prefix Cache even across 50+ domains). |
| **🚪 L1 Reading Rooms** | `wiki/<tier>/<domain>/quickstart.md` | `≤ 4.5–14 KB` | 3 Orthogonal Wings: **Foundations (`foundations`)**, **Tools Craft (`tools_craft`)**, and **Workflows (`workflows`)**. |
| **🗄️ L2 Subject Stacks** | `_subtrees/<slug>.md` & `_domain_gotchas.md` | `≤ 12 KB` (5-tier compaction) | Auto-clustered `Sirchmunk` subject stacks (`≥10` cards/domain) with 5-tier adaptive compaction + scoped domain gotchas. |
| **📜 L3 Action Folios & Lending Modes** | `00_core / 01_craft / 02_style` (`--mode {lite,medium,heavy}`) | `≤ 6 / 20 / 40 KB` (UTF-8 hard cap) | Quantitative rules distilled via closed-book reconstruction, enforced by an airtight `BudgetTracker`. |
| **🔖 L4 Section Bookmarks & Lab** | `03_deep_concepts/#section` + `wiki/**/scripts/*.rs` | `~2–5 KB` | `PageIndex` `#section` laser reading + unified Cargo Rust generators, analyzers, and verifiers. |

---

## 🎛️ Minimalist 4-Command Personal Library Interface (`/study` · `/stacks` · `/organize` · `/sync`)

To eliminate CLI cognitive load and preserve your **Token-0 KV Prefix Cache**, `AgentStacks` exposes only **four intuitive commands**:

- **`/study` (📖 Ingest into Stacks)** — *Manual-Only Lock (`disable-model-invocation: true`)*: Exhaustively ingests primary-source textbooks/videos (`raw/`) via closed-book `Skill-Training` reconstruction (`Corrupt -> Forward -> Loss -> Reduce & Backward`).
- **`/stacks` (🔍 Consult Stacks & Refine)** — *Explicit Library Consultation + Turn-End Refinement*: Performs dual-tier routing (`L0 -> L1 -> L2 Subtree`), `HarnessPro` Pareto bounded reads (`lite/medium/heavy`), Rust verifier checks (`verify-suite`), and deferred Turn-End experience persistence.
- **`/organize` (🧹 Reorganize Stacks)** — *Manual-Only Lock (`disable-model-invocation: true`)*: Audits low-utility bloated cards (`trace-diagnose`), re-reads original `raw/` textbooks (`inspect-sources`), merges duplicate fragments (`D-Merge`), and re-clusters L2 subtrees.
- **`/sync` (🔄 Cross-Machine Sync)** — *Manual-Only Lock (`disable-model-invocation: true`)*: Pulls/pushes your personal knowledge base across computers via `sync_wiki.py` with automatic derived-index rebase conflict healing.

---

## 🔌 Universal Multi-Agent Harness Support (`Claude Code` · `OpenAI Codex` · `Cursor` · `Gemini / Antigravity`)

The core `AgentStacks` engine is pure **Python 3 + Cargo Rust** and is **100% LLM- and IDE-agnostic**. Out of the box, [`wiki_finalize.py`](.agents/skills/study/scripts/wiki_finalize.py) automatically synchronizes the byte-pinned L0 Router across all four major agent harnesses:

| Agent Harness / IDE | L0 Master Catalog (Auto-Synced) | Native Command / Skill Adapters (`/study` · `/stacks` · `/organize` · `/sync`) |
| :--- | :--- | :--- |
| **Anthropic Claude Code (`claude`)** | [`CLAUDE.md`](CLAUDE.md) *(symlinked to `AGENTS.md` on POSIX)* | [`.claude/skills/`](.agents/skills/) *(symlink to `../.agents/skills`)* or [`.claude/commands/{study,stacks,organize,sync}.md`](.claude/commands/) *(`--copy`)* |
| **OpenAI Codex CLI (`codex`)** | [`AGENTS.md`](AGENTS.md) | [`.agents/skills/{study,stacks,organize,sync}/SKILL.md`](.agents/skills/) + `agents/openai.yaml` *(manual-only invocation lock)* |
| **Cursor IDE (`Cursor Agent`)** | [`.cursor/rules/agentstacks.mdc`](.cursor/rules/agentstacks.mdc) & [`AGENTS.md`](AGENTS.md) | [`.cursor/rules/{study,stacks,organize,sync}.mdc`](.cursor/rules/) (`alwaysApply: false`) |
| **Google Gemini CLI / Antigravity** | [`GEMINI.md`](GEMINI.md) *(symlinked to `AGENTS.md` on POSIX)* | [`.agents/skills/{study,stacks,organize,sync}/SKILL.md`](.agents/skills/) |

> **One-Command Harness Sync (`link-harnesses`)**: Run `python3 .agents/skills/study/scripts/study_runner.py link-harnesses` for zero-drift POSIX symlinks (`CLAUDE.md` / `GEMINI.md` / `.claude/skills` / `.codex/skills`), pass `--copy` for Windows-safe regular files + `.claude/commands/*.md`, or pass `--check` to verify cross-harness parity and audit `~/.codex/skills` & `~/.claude/skills` for legacy shadowing.

---

## ✨ Why AgentStacks?

Traditional agent memory systems and flat Markdown wikis fail as knowledge grows:
1. **Context Explosion & Prefix-Cache Invalidation**: Dumping full cards into the prompt exceeds `100 KB–400 KB+`, while mutating dynamic counters in `GEMINI.md` or rewriting file timestamps mid-task invalidates the LLM's Token-0 KV Prefix Cache.
2. **Shallow Textbook Parroting (`+Distill` Trap)**: Summarizing textbooks directly produces vague, qualitative platitudes instead of fixing the model's actual amateur habits.
3. **Tool-vs-Foundation Coupling**: Mixing software button-clicks (e.g., Blender/Krita/REAPER) with universal domain theory (e.g., anatomy, color science, music theory) creates siloed, non-reusable rules.
4. **Mental Arithmetic & Subagent Paraphrase Degradation**: Letting LLMs mentally guess domain math or delegating core synthesis via lossy paraphrased prompts to cold-start subagents.

This repository provides a **clean, Day-0 empty Personal Agent Library shell** ready to ingest textbooks, papers, and video courses from scratch (`/study`) without ever suffering context explosion.

---

## 🏗️ Core Architecture Pillars

1. **3-Tier Orthogonal Matrix**: `wiki/foundations/<domain>/` (universal axioms), `wiki/tools_craft/<tool>/` (software craft), and `wiki/workflows/<pipeline>/` (end-to-end pipelines).
2. **Sirchmunk (`arXiv:2608.16185`) × HarnessPro (`arXiv:2610.26770`) Pareto Context & 4-Channel Hybrid Search Engine**:
   - **PageIndex `DocumentTree` (`wiki/.tree-index.json`)** for `#section` laser reading.
   - **3 Airtight UTF-8 Pareto Operating Modes (`wiki_query.py read --mode {lite,medium,heavy}`)**: `Lite (<=6KB)` Contract Digests only, `Medium (<=20KB)` primary prose + 1-Hop Contract Digests, and `Heavy (<=40KB)` full 1-Hop expansion, enforced across multi-card & subtree reads via `BudgetTracker`.
   - **Unified 4-Channel Recall-First + Stage-2 Faceted Search (`wiki_search_engine.py`)**: Fuses positive-clause `BM25F` (with Stratified Domain Round-Robin `CorpusTopicMap`), bilingual/colloquial `ConceptGraph`, degree-damped bidirectional `1-Hop` dependency/ACE graph walk, and cross-domain `SAG2` `2-Hop` hyperedges (`1.6x`), followed by a `Negative Scope Gate (0.18x)`, relevance-gated anti-Matthew ACE boost, and `[🎯 Primary Hits]` + `[🌉 Cross-Domain Synergy]` faceted output (`--explain`).
   - **Trace Diagnosis & OPRO Utility-per-KB Audit (`study_runner.py trace-diagnose`)**—zero multi-candidate token waste.
3. **KV Prefix-Cache Pinning & Turn-End Deferred Write Engine**:
   - Removes volatile card/script/ACE counters from `GEMINI.md` and `_domain_index.md`, enforces idempotent `write_text_if_changed` / `write_json_if_changed` (`0` file writes when unchanged), and defers all telemetry/commits to Turn-End.
4. **DeepSeek `dsh-superagent-prototype` Router-Worker & Attention Conservation**:
   - Enforces `000-Philosophy.md` Observe-by-Default, `dispatch.md` Zero-Paraphrase Source-Pointer Law, and `verify.md` Pre-Outbox Deterministic Verification Gate.
5. **Closed-Book Skill Training (`arXiv:2607.27557`) × Prime Agent × PenguinHarness**:
   - `Corrupt -> Closed-Book Forward -> Ground-Truth Loss -> Reduce & Backward`, paired with Cargo Rust verifiers, Scoped Gotchas, AWM Workflows, and ACE/OPRO Scoreboard.

---

## 🚀 Quickstart (From 0 Knowledge)

```bash
git clone https://github.com/ShabbyWhineYear/AgentStacks.git
cd AgentStacks

# 1. Sync tree indexes & run strict linter + unit tests
python3 .agents/skills/study/scripts/wiki_finalize.py
python3 .agents/skills/study/scripts/wiki_linter.py --strict

# 2. Inspect tree & Pareto trace diagnostics
python3 .agents/skills/study/scripts/wiki_query.py tree
python3 .agents/skills/study/scripts/study_runner.py trace-diagnose --domain all

# 3. Unified 4-channel cross-domain search & airtight Pareto bounded reads (lite | medium | heavy)
python3 .agents/skills/study/scripts/wiki_query.py search "<keywords>" --explain
python3 .agents/skills/study/scripts/wiki_query.py read <card_id>[#section] --mode medium

# 4. Run sleep-time dream triage, telemetry reconciliation, retrieval benchmark, harness check, viz.html & 41 sandboxed regression tests
python3 .agents/skills/study/scripts/study_runner.py dream-plan --domain all --max-batches 1 --budget-kb 20
python3 .agents/skills/study/scripts/study_runner.py reconcile-telemetry
python3 .agents/skills/study/scripts/study_runner.py retrieval-bench
python3 .agents/skills/study/scripts/study_runner.py link-harnesses --check
python3 .agents/skills/study/scripts/study_runner.py visualize --out scratch/agentstacks_viz.html
python3 -m unittest discover -s .agents/skills/study/tests -v
# 5. (Optional) One-command install of bare-metal Rust 1.58-bit `stacks-t3x` weights from ModelScope (`ljynhhzw/stacks-t3x`)
#    (Standalone non-AgentStacks usage guide: https://modelscope.cn/models/ljynhhzw/stacks-t3x)
python3 .agents/skills/study/scripts/wiki_fts.py t3x install
# Or embed-only (186 MiB Jasper-600M only, skips 1.13 GiB d3-mini):
python3 .agents/skills/study/scripts/wiki_fts.py t3x install --embed-only
./stacks-t3x/target/release/t3x bench-scale
```

---

## ⚡ v4.2 Bare-Metal Rust 1.58-bit `stacks-t3x` × Milvus/Knowhere 1M Vector Scale × SAG2 v4.1 × `/sync`

Engineered for **organically growing libraries from 200 to 1,000,000+ cards** with zero third-party Python dependencies and zero external crates in `t3x-core`:

- **Bundled Bare-Metal 1.58-bit Rust Inference Engine ([`stacks-t3x/`](stacks-t3x/README.md) & [`wiki_t3x.py`](.agents/skills/study/scripts/wiki_t3x.py))**:
  - Ships pure-Rust 1.58-bit Ternix kernels (`x86_64` AVX2 on Linux & Windows + deeply optimized **Apple Silicon ARM64 NEON**: 16-token 4-row unrolled LUT, `AtomicUsize` work-stealing, `thread_local!` zero-alloc, fused `SwiGLU/split2/split3`, `vdotq_s32 SDOT`, 16-col L1d-blocked GDN; Win32 `GetLogicalProcessorInformationEx` + `SetThreadAffinityMask` physical/P-core pinning on Windows; `sysctl` P-core QoS on macOS) plus embedded Rust tokenizers over Unix socket (macOS/Linux) or loopback TCP with `TCP_NODELAY` (Windows) for offline **Jasper-600M v2 (`186 MiB`, official query-prompt aligned distillation, `0.33×/1.0× R@1=0.9558` beating BF16 teacher, with `model_sha256` auto bank refresh)** dense recall and **d3-mini (`1.13 GiB`)** prefix-cached System-1 reranking (`R@1=90.0% / R@3=96.7% / MRR=0.938`, `p50=37–42 ms`).
  - Supports pluggable remote HTTP overrides via `AGENTSTACKS_EMBED_URL` (with MRL `--dims` truncation) and `AGENTSTACKS_JEV_URL` (`/v1/systemone`, OpenAI `/v1/decisions`, `/v1/decide`).
- **Milvus / Knowhere (Apache 2.0) Scale-Out Architecture ([`ann.rs`](stacks-t3x/crates/t3x-core/src/ann.rs))**:
  - Ports **FWHT-RaBitQ** (4-bit asymmetric bitplane `AND + POPCNT`, `260 B/vec` = `33×` smaller than FP32) + DiskANN-style **`mmap` NVMe INT8 Stage-B rerank** + **`Growing / Sealed` segments** + **`BitsetView` 1-bit tombstones** — zero Vamana/HNSW graph rebuild pauses on organic writes:

  | Corpus Size (`N × 2048-d`, Apple M5) | RaBitQ RAM | Stage-A RaBitQ (Top-128) | Stage-B INT8 (128) | Total Search | Recall@128 | Single-Card Insert |
  | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | **10,000** | `2.5 MiB` | `0.49 ms` | `0.011 ms` | **`0.50 ms`** | `10/10` | `27.3 µs` |
  | **100,000** | `24.8 MiB` | `0.86 ms` | `0.011 ms` | **`0.87 ms`** | `10/10` | `21.7 µs` |
  | **1,000,000** | **`248.0 MiB`** | **`6.86 ms`** | `0.013 ms` | **`6.87 ms`** | **`10/10`** | **`11.2 µs`** |

- **Incremental Contentless SQLite FTS5 v6, Indexed SQL BFS & SAG2 v4.1 ([`wiki_fts.py`](.agents/skills/study/scripts/wiki_fts.py))**:
  - Uses SQLite `content='', contentless_delete=1` (auto-detected on SQLite ≥ 3.43) for `O(Δ)` incremental upserts (`1051 ms -> 9.2 ms` no-op, **114× speedup**), automatically promotes `>5,000`-card libraries off monolithic `.search-index.json`, replaces full-table edge scans in `path`/`subgraph` with indexed frontier SQL BFS, and adds Graphify `GRAPH_REPORT.md`, Anthropic `CONFLICTS.md`, PageIndex `raw_tree_index.py`, SAG2 sentence-co-occurrence Hop-2 expansion, and local `<1 ms` Cholesky DPP diversity reranking.
- **Cross-Machine `/sync` Skill ([`sync_wiki.py`](.agents/skills/study/scripts/sync_wiki.py)) & One-Command ModelScope `t3x install`**:
  - Pull/push personal wikis across machines with automatic derived-index rebase healing, and install verified 1.58-bit weights directly from [ModelScope (`ljynhhzw/stacks-t3x`)](https://modelscope.cn/models/ljynhhzw/stacks-t3x) in one command (`--embed-only` for 186 MiB Jasper-only; standalone non-AgentStacks usage instructions included on the ModelScope model card).

## 🧹 v3.4 Empirical Telemetry Closure, Gotcha Scope Caps & Lossless ACE Reconciliation

- **Full Read-to-Helpful Funnel Closure**: Tracks implicit reads across primary cards, emitted `1-Hop` dependency digests, and `read --subtree` scoped core cards, while formatting `search` results with direct LENS `wiki_query.py read` commands and Observe-Mode `record-gap` hints.
- **Lossless ACE Telemetry Reconciliation (`reconcile-telemetry`)**: Deduplicates `<stem>` vs. `<stem>.rs/.py` script keys, migrates legacy `aliases` onto active card IDs, routes misplaced `gotcha-*`/`awm-*` hits, and archives overflowed traces to `wiki/.archive/ace_traces_history.jsonl` (0 silent trace loss).
- **Project Gotcha Isolation & `<= 12 KB` Sub-Ledger Caps**: Routes `--project <slug>` / simulation-specific gotchas to `wiki/_project_and_sim_gotchas.md` and caps all `_domain_gotchas.md` and `_env_and_cli_gotchas.md` sub-ledgers at `<= 12 KB` while keeping all entries searchable in `wiki/.gotchas.json`.
- **Fast Ledger Commits, `[tier-inversion]` Linting & Stable macOS SDK Selection**: Pure telemetry/gotcha `/stacks` commits run structural lint in `< 1s` (full Python + Cargo tests run automatically whenever cards or scripts change), and `rust_subprocess_env()` automatically skips broken preview macOS CLT SDKs.

## 🌙 v3.3 `O(Δ)` Zero-Waste Sleep-Time Dreaming, Read Funnel, Multi-Agent Lock & Auto-Rolling Git Cap

- **`O(Δ)` Dormancy Watermark & Micro-Batch Sleep-Time Dreaming ([`wiki_dream.py`](.agents/skills/study/scripts/wiki_dream.py))**: Inspired by Anthropic's *"The components of agent memory"*, `study_runner.py dream-plan` skips 99.99% of clean `canonical` / `dream-seal`ed cards at **0 LLM tokens & 0 disk body reads** (emitting a `0-Token Short-Circuit` when clean), triaging only `P0–P4` anomalies (`harmful`/stale claims, unverified `empirical-refine` notes, expired `stale_after`, high-read/zero-helpful Token Vampires, Borges low-density bloat, and intra-subtree duplicates) into `<= 20 KB` subtree-localized micro-batches with `#page=X-Y` laser locators.
- **Zero-Workspace-Churn Read-to-Helpful Funnel (`.git/agentstacks-read-stats.json`)**: `wiki_query.py read` tracks bounded card read counts (`<= 10,000` entries, `< 320 KB`) strictly inside `.git/`, preserving **100% Token-0 KV Prefix-Cache hits** and clean `git status` while exposing high-read / zero-helpful cards.
- **Cross-Process Exclusive File Lock (`.git/agentstacks.lock`)**: Serializes concurrent multi-terminal / multi-agent writes across `finalize`, `record-trace`, `record-gotcha`, `commit`, and `dream-seal` via OS `flock` / `msvcrt`.
- **Automatic Rolling Git History Cap & Bundle Backup Rotation**: Local-only branches auto-compact down to `--keep 15` once commit count exceeds `AGENTSTACKS_MAX_GIT_COMMITS` (default `25`), and `compact-git --keep-backups 1` automatically prunes superseded `.bundle` backups to protect local SSD space.

## 🌟 v3.2 OKF v0.3 Alignment, Attested Receipts & Zero-CDN Graph Visualizer

- **Producer vs. Verifier Separation & Dynamic Trust Tiers (`OKF v0.3 §5.2–5.3 & §7`)**: Separates `generated.by` from `verified[].by` (`process:wiki-finalizer/0.3` vs. `human:<id>` via `study_runner.py verify-card`). Automatically downgrades `human-reviewed` back to `machine-confirmed` whenever an agent edits a card after human sign-off (`generated.at > human_verified.at`) while preserving historical sign-offs.
- **Lifecycle Redirects & Freshness Guards (`OKF v0.3 §5.4–5.5`)**: Supports `status: draft | stable | deprecated`, `superseded_by` (automatically redirects search hits from retired cards to their active replacement), and `stale_after` RFC 3339 review timestamps for version-sensitive `tools_craft/` cards.
- **Per-Claim Footnote Attribution (`OKF v0.3 §5.1`)**: Preserves structured `sources: [{id, resource, title, author, last_modified}]` entries and lints inline `[^source-id]` footnote joins in card prose.
- **Attested Verifier Receipts (`OKF v0.3 §10`)**: `study_runner.py verify-suite --artifact <file> --attest` emits cryptographic SHA-256 receipts over both the artifact and every executed Rust/Python verifier, mechanically checked via `study_runner.py attest-check <file>`.
- **Zero-Backend, Zero-CDN Interactive Star-Map ([`wiki_visualizer.py`](.agents/skills/study/scripts/wiki_visualizer.py))**: `study_runner.py visualize` generates a 100% offline HTML5 `<canvas>` constellation viewer with Tier/Domain/Trust/Stale/Orphan filters, cross-domain bridge highlights, and clickable `Cited by` backlinks.

## 🚀 v3.0 Scale-Proof Budgets & 4-Channel Cross-Domain Search Engine

- **Hard UTF-8 Byte Caps at L0 / L2 / LENS (Zero Context Explosion at 1,000+ Cards)**:
  - **$O(1)$ L0 Master Router (`<= 3.5 KB`)**: Compresses the `WIKI-MANAGED` router in `GEMINI.md / AGENTS.md / CLAUDE.md / .cursor/rules/agentstacks.mdc` into a compact 3-row Tier table (`-71.4%` bytes) while keeping the full expanded matrix in `wiki/index.md`, guarded by a `3,584 B` hard linter gate.
  - **Auto-Clustered & 5-Tier Compacted L2 Subtrees (`<= 12 KB`)**: Automatically clusters domains with `>=10` cards into orthogonal L2 subtrees (zero manual `.subtree-specs.json` needed) and progressively compacts large subtrees under `12,288 B`.
  - **Airtight `BudgetTracker` (`6 KB / 20 KB / 40 KB`)**: Enforces strict UTF-8 byte caps across single-card, multi-card, and `--subtree` reads while pre-reserving budget for `⚡ SCOPED RETRY-SAVERS`.
- **Unified 4-Channel Recall-First + Stage-2 Faceted Search ([`wiki_search_engine.py`](.agents/skills/study/scripts/wiki_search_engine.py))**:
  - Unifies `wiki_query.py search` and `study_runner.py search` onto a single 4-channel engine (`BM25F` + bilingual `ConceptGraph` + degree-damped bidirectional `1-Hop` graph walk + `1.6x` cross-domain `SAG2` `2-Hop` hyperedges).
  - Eliminates large-domain starvation via **Stratified Domain Round-Robin** (`<=48` postings/term) in `CorpusTopicMap`, suppresses "When NOT to use" false positives via **`Negative Scope Gate (0.18x)`**, protects newly studied `ACE=0` cards from Matthew-effect burial, and guarantees cross-domain recall via **`[🎯 Primary Hits]` + `[🌉 Cross-Domain Synergy]`** slots.
- **Incremental Parse Cache (`< 80 ms` Warm Scan)**: Caches parsed frontmatter and `DocumentTree` nodes in `.git/agentstacks-parse-cache.json` keyed by `(mtime_ns, size)` and stores grounded claims under collision-free `wiki/.claims/<rel_path>.json` paths.

## 🛠️ v2.1 Engine Hardening

- **The Rust verifier gate actually runs now.** `Cargo.toml` carried a different marker than `wiki_finalize.py` looked for, so no `wiki/**/scripts/**/*.rs` was ever registered as a `[[bin]]` and `cargo test` passed vacuously. Fixed (legacy manifests self-migrate); the linter rejects unregistered scripts, and `verify-suite` rebuilds before grading so a stale binary can't report a false PASS.
- **`prune-raw` no longer deletes your files.** v2.0 deleted any non-book file >1 MB under `raw/` (`.psd`, `.png`, `.blend`, …, none of them tracked by git). It now only removes audio/video and `raw/_chunks/`, supports `--dry-run`, keeps media of sources still being studied, and hashes large videos in streaming mode.
- **`compact-git` really frees space and stays undoable.** `git replace --graft` was a local overlay that `gc` ignores (zero bytes freed) while `reflog expire --all` destroyed the undo path. It now rebuilds the branch for real, writes a `git bundle` backup first, and refuses to rewrite pushed history unless `--force`.
- **Evidence verifies across machines.** `commit` stages `raw/**/*.receipt.json` and `.vtt/.srt`; claim fingerprints are identical before and after media pruning (v2.0 flagged every `#t=` claim stale after a prune); `raw://` evidence with neither file nor receipt is marked `unverified` instead of silently `clean`.
- **The self-test no longer blocks commits.** It lived inside `wiki/` and only held for an empty library, so the first real card made every `commit` fail lint. It now lives in `.agents/skills/study/tests/` and runs in a temp sandbox (20 regression tests).
- **Linter additions:** folded/unquoted-`#` descriptions, Chinese post-mortem narrative, alias/id collisions; near-duplicate cards, one-sided routing descriptions, single-episode pointers and `depends_on` cycles are reported as non-blocking `Advice`.
- **Query fixes:** CJK particle/filler noise removed, ACE `harmful` feedback lowers rank, `read <id> "#section"` no longer opens an unrelated card, `record-trace` normalizes paths to ids, gotcha `root_cause` is searchable, `--move` keeps its alias, `study_runner.py --help` no longer crashes.

---

## 📜 Acknowledgments & Reference Matrix

| Project / Paper | Author / Org | Core Mechanism Adopted in `AgentStacks` |
| :--- | :--- | :--- |
| **Karpathy's LLM Wiki** | Andrej Karpathy | Self-maintaining, compounding plain-text Markdown knowledge base paradigm |
| **Sirchmunk** (`arXiv:2608.16185`) | ModelScope Team | `PageIndex` DocumentTree, `KnowledgeCluster` 1-Hop Contract Digests, `KnowledgeEvolver` L2 Subtrees, DF-pruned `CorpusTopicMap` & `LENS` budgeting |
| **HarnessPro** (`arXiv:2610.26770`, [`pzs19/HarnessPro`](https://github.com/pzs19/HarnessPro)) | Tsinghua Prof. Jie Tang Team & Zhipu AI | Performance-Cost Pareto Frontier optimization, 3 operating modes (`Lite / Medium / Heavy`), `trace-diagnose` & label-free verification |
| **Superagent** ([`deepseek-ai/dsh-superagent-prototype`](https://github.com/deepseek-ai/dsh-superagent-prototype)) | DeepSeek Harness Team | `000-Philosophy.md` Observe-by-Default, `dispatch.md` Zero-Paraphrase Source-Pointer Law, `verify.md` Pre-Outbox Gate |
| **Skill Training** (`arXiv:2607.27557`) | Skill-Training Authors | `Corrupt -> Closed-Book Forward -> Ground-Truth Loss -> Reduce & Backward` reconstruction loop & capacity regularization |
| **Prime Agent & Verifiers** ([`PrimeIntellect-ai/prime-agent`](https://github.com/PrimeIntellect-ai/prime-agent)) | Prime Intellect | Immutable base (`INSTRUCTIONS.md`) vs. evolving supplemental state, trajectory refinement & Cargo Rust Verifier Suite |
| **PenguinHarness** ([`Prism-Shadow/penguin-harness`](https://github.com/Prism-Shadow/penguin-harness)) | Prism-Shadow | `ACE` efficacy telemetry, `AWM` parameterized workflows, `OPRO` (`arXiv:2309.03409`) utility-per-KB scoring & single-hypothesis edits |
| **Ponytail** ([`DietrichGebert/ponytail`](https://github.com/DietrichGebert/ponytail)) | Dietrich Gebert | 5-level `Wiki Reuse Decision Ladder`, zero-dependency Python `stdlib-first` engine, mandatory `[Wiki Trace]` self-reporting footer & multi-harness packaging |
| **SAG-Wiki (`SAG2`)** ([`Zleap-AI/SAG-Wiki`](https://github.com/Zleap-AI/SAG-Wiki)) | Zleap-AI | Contentless FTS5 optimization, sentence-co-occurrence Hop-2 bridge expansion, local Cholesky DPP diversity reranking & anti-attribution System-1 scoring |
| **Milvus & Knowhere** ([`zilliztech/knowhere`](https://github.com/zilliztech/knowhere)) | Zilliz (Apache 2.0) | `FWHT-RaBitQ` 1-bit randomized orthogonal quantization, DiskANN-style `mmap` Stage-B INT8 reranking, `Growing/Sealed` segments & `BitsetView` tombstones |
| **Graphify & PageIndex** | Graphify / VectifyAI | Tri-state edge trust audit (`EXTRACTED / INFERRED / AMBIGUOUS` + impact BFS) & vectorless hierarchical `raw/` textbook TOC trees |
| **OpenWiki (`OKF v0.2`)** | LangChain | Deterministic `wiki_finalize.py` compiler & SHA-256 Grounded Claims evidence anchoring |

## 📄 License
MIT License. See [LICENSE](LICENSE).
