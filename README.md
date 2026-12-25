# 📚 AgentStacks（书栈）：自进化个人 Agent 图书馆框架

<p align="center">
  <strong>简体中文</strong> | <a href="README_EN.md">English</a>
</p>

> **给你的 Coding 与多模态创作 Agent 建一座「零上下文爆炸、五级分形书架、帕累托按需借阅、KV 前缀缓存保活、自带可执行脚本」的私人藏书楼（Personal Agent Library）。**
>
> **为什么叫 `AgentStacks`（书栈）？**
> 在图书馆学中，**Stacks** 指层层分级、按索书号井然排列的**「藏书架层」**；在软件工程中，**Stack** 指**「技术栈与调用栈」**。**书栈（`AgentStacks`）** 将你喂给 Agent 的每一本一手原典教材（PDF/EPUB）与课程，转化为层层索引的分形书架（`L0–L4`）与可执行 Rust 校验工具栈——让 Agent 真正拥有一座越读书越博学、却永不撑爆上下文窗口的私人图书馆。
>
> 深度融合 **Karpathy LLM Wiki**、**ModelScope Sirchmunk (`arXiv:2608.16185`)**、**清华唐杰团队 HarnessPro (`arXiv:2610.26770`)**、**DeepSeek `dsh-superagent-prototype`**、**闭卷加噪重建训练 (`Skill Training, arXiv:2607.27557`)**、**Prime Agent (`PrimeIntellect-ai/prime-agent` & `verifiers`)**、**PenguinHarness (`ACE + AWM + OPRO + Gotcha Harvester`)**、**Ponytail (`DietrichGebert/ponytail` 优先复用决策阶梯)**、**SAG2 (`Zleap-AI/SAG-Wiki` 两跳动态超边桥接扩召回)** 与 **LangChain OpenWiki (`OKF v0.2`)**。

---

## 🏛️ 「书栈 (`AgentStacks`)」的个人图书馆空间映射

| 图书馆空间隐喻 | 对应 AgentStacks 架构层级 | 上下文开销 | 核心职责 |
| :--- | :--- | :--- | :--- |
| **📖 原典恒温藏书室**<br>*(Primary Source Vault)* | `raw/<tier>/<domain>/`<br>+ `<book>.receipt.json` | `0 KB`<br>*(按需翻阅)* | 永久珍藏一手 PDF/EPUB 原书（Git 仅追踪 `1 KB` 的 `.receipt.json` 数字藏书票 SHA-256 印章，零仓库膨胀）。 |
| **🗺️ L0 总馆目录厅**<br>*(Main Catalog Hall)* | [`GEMINI.md`](GEMINI.md) & [`wiki/index.md`](wiki/index.md) | `≤ 3.5 KB`<br>*(O(1) 恒定)* | 常驻馆长总目（3 行分馆折叠表 + 静态结构锁定，100% 保护 Token-0 KV 前缀缓存），即使扩展至 50 个学科模块也不膨胀。 |
| **🚪 L1 分馆阅览室**<br>*(Reading Rooms)* | `wiki/<tier>/<domain>/quickstart.md` | `≤ 4.5–14 KB` | 三大独立分馆：**底层科学馆 (`foundations`)**、**工具手艺馆 (`tools_craft`)**、**复合管线馆 (`workflows`)**。 |
| **🗄️ L2 专题书架层**<br>*(Subject Stacks)* | `_subtrees/<slug>.md`<br>& `_domain_gotchas.md` | `≤ 12 KB`<br>*(5 级自适应压缩)* | 基于 `Sirchmunk` 弱语义边自动聚类的专题书架索书表（单域 `≥10` 卡自动建树、超预算自动 5 级折叠）+ 本馆高频排错备忘录。 |
| **📜 L3 活体法典与三档借阅**<br>*(Action Folios & Lending Modes)* | `00_core / 01_craft / 02_style`<br>`--mode {lite,medium,heavy}` | `≤ 6 / 20 / 40 KB`<br>*(UTF-8 硬门禁)* | 经闭卷默写提炼的定量规则册，由 `BudgetTracker` 严格执行 `HarnessPro` 帕累托三档字节上限（摘要卡 `lite` / 平衡拐点 `medium` / 全架联读 `heavy`）。 |
| **🔖 L4 单册书签与仪器室**<br>*(Section Bookmarks & Lab)* | `03_deep_concepts/#section`<br>+ `wiki/**/scripts/*.rs` | `~2–5 KB` | `PageIndex` 章节级 `#section` 激光翻页 + 统一 Cargo Rust 工作区的可执行生成器、分析器与校验器。 |

---

## 🎛️ 极简四大书栈命令（Minimalist 4-Command Interface）

为了杜绝复杂的 CLI 命令心智负担，并保护日常对话的 **KV 前缀缓存（Prompt Cache）**，`AgentStacks` 对用户只暴露**四个直观的个人图书馆技能命令**：

| 命令 | 图书馆角色 | 触发策略与前缀缓存保护 | 核心工作流 |
| :--- | :--- | :--- | :--- |
| **`/study`**<br>*(📖 读书入馆)* | **采编与闭卷内化** | **手动锁 (`disable-model-invocation: true`)**<br>仅在用户显式输入 `/study` 时激活，日常任务零上下文占用 | 全书目录扫描 $\rightarrow$ 提取大师原稿 $\rightarrow$ `Corrupt` 加噪题干 $\rightarrow$ `Closed-Book Forward` 闭卷默写 $\rightarrow$ `Loss` 算残差 $\rightarrow$ 提炼定量规则卡与 Rust 校验器 |
| **`/stacks`**<br>*(🔍 查书用栈)* | **开卷借阅与实战沉淀** | **显式调用 `/stacks` + 常驻轻量护栏**<br>合并原检索与 `wiki-refine`，所有写盘统一推迟至回合末尾（Turn-End） | `L0 -> L1 -> L2 Subtree` 跨层双路由 $\rightarrow$ `HarnessPro` 帕累托三档借阅（`lite/medium/heavy`） $\rightarrow$ `verify-suite` 校验 $\rightarrow$ 回合末尾自动归档踩坑与 ACE 计数 |
| **`/organize`**<br>*(🧹 全馆重整)* | **馆藏去重与重构** | **手动锁 (`disable-model-invocation: true`)**<br>仅在用户显式输入 `/organize` 时激活，替代原 `wiki-lint` | `trace-diagnose` 膨胀卡片审计 $\rightarrow$ `inspect-sources` 回溯 `raw/` 一手原书 $\rightarrow$ `D-Merge` 合并碎片卡 $\rightarrow$ L2 子树重聚类与断言对账 |
| **`/sync`**<br>*(🔄 跨机同步)* | **多端藏书流转** | **手动锁 (`disable-model-invocation: true`)**<br>仅在用户显式输入 `/sync` 时激活 | `sync_wiki.py` 安全拉取/推送多机私有库，自动自愈派生索引（`.search-index.json`、`index.md` 等）Rebase 冲突 |

---

## 🔌 全平台 Agent 原生兼容矩阵（Universal Multi-Agent Harness Support）

`AgentStacks` 的核心检索引擎与学习编译器基于标准 **Python 3 + Rust (`Cargo`)** 构建，**100% 跨模型、跨 IDE 通用**。仓库内置了四大主流 Agent 工具的原生规则入口与斜杠命令适配器，并且 [`wiki_finalize.py`](.agents/skills/study/scripts/wiki_finalize.py) 会自动保持四端 `L0` 路由表字节级同步（同样享受 `write_text_if_changed` 前缀缓存保活保护）：

| Agent 终端 / IDE | L0 常驻总馆目录（自动同步） | 四大命令（`/study` · `/stacks` · `/organize` · `/sync`）原生适配路径 | 使用方式 |
| :--- | :--- | :--- | :--- |
| **Anthropic Claude Code** (`claude`) | [`CLAUDE.md`](CLAUDE.md)<br>*(macOS/Linux 自动软链至 `AGENTS.md`)* | [`.claude/skills/`](.agents/skills/) *（软链至 `../.agents/skills`）*<br>或 [`.claude/commands/{study,stacks,organize,sync}.md`](.claude/commands/) *(`--copy` 模式)* | 在 Claude Code 中直接输入 `/study`、`/stacks`、`/organize`、`/sync` |
| **OpenAI Codex CLI** (`codex`) | [`AGENTS.md`](AGENTS.md) | [`.agents/skills/{study,stacks,organize,sync}/SKILL.md`](.agents/skills/)<br>+ `agents/openai.yaml` *(手动触发锁)* | 原生识别 `AGENTS.md` 与 `.agents/skills/`（及 `.codex/skills` 软链），直接输入 `$study` / `/study`、`/stacks`、`/organize`、`/sync` |
| **Cursor IDE** (`Cursor Agent`) | [`.cursor/rules/agentstacks.mdc`](.cursor/rules/agentstacks.mdc)<br>+ [`AGENTS.md`](AGENTS.md) | [`.cursor/rules/{study,stacks,organize,sync}.mdc`](.cursor/rules/)<br>*(按需挂载 `alwaysApply: false`)* | 在 Cursor Chat 中输入 `@study` / `/study`、`@stacks` / `/stacks`、`@organize` / `/organize`、`@sync` / `/sync` |
| **Google Gemini CLI / Antigravity** | [`GEMINI.md`](GEMINI.md)<br>*(macOS/Linux 自动软链至 `AGENTS.md`)* | [`.agents/skills/{study,stacks,organize,sync}/SKILL.md`](.agents/skills/) | 直接输入 `/study`、`/stacks`、`/organize`、`/sync` |

> **一键同步多端 Harness 适配器（Symlink / `--copy` / `--check`）**：
> - macOS / Linux（推荐 POSIX 软链零漂移模式）：`python3 .agents/skills/study/scripts/study_runner.py link-harnesses`
> - Windows 或免软链归档（常规文件副本模式）：`python3 .agents/skills/study/scripts/study_runner.py link-harnesses --copy`
> - 一致性与全局覆盖阴影审计：`python3 .agents/skills/study/scripts/study_runner.py link-harnesses --check`（自动巡检 `~/.codex/skills` 与 `~/.claude/skills` 是否存在旧版重名阴影）

---

## ✨ 为什么需要「书栈 (`AgentStacks`)」？

传统的 Agent 记忆库、RAG 向量检索或扁平 Markdown 知识库，在持续学习专业教材与视频课程时会迅速撞上四大瓶颈：

1. **上下文爆炸与 KV 前缀缓存雪崩（Context Explosion & Prefix-Cache Invalidation）**：随着规则卡片与跨领域依赖增加，一次性加载全量卡片动辄膨胀至 `100 KB–400 KB+`；更致命的是，如果在 `GEMINI.md`（System Prompt 最前端）写入动态变化的卡片/脚本计数，或在任务中途频繁重算文件时间戳，会导致长会话的 **KV 前缀缓存命中率瞬间归零**。
2. **浅层抄书陷阱（`+Distill` Trap）**：直接让大模型阅读教材并总结笔记，只会产出上百张写满“注意光影对比”、“保持声部平滑”的空洞口号卡——因为**大师教材的正面范例中本就不包含外行错误**，模型在实战时依然会犯原生手癖。
3. **软件操作与底层学科耦合（Tool-vs-Foundation Coupling）**：将具体软件按键/API（如 Blender、Krita、REAPER、引擎操作）与普适底层理论（如解剖透视、色彩光学、声学乐理、数值平衡）混写在一起，导致换一个工具就要重写整套知识。
4. **心算幻觉与子 Agent 传话筒劣化（Mental Arithmetic & Subagent Degradation）**：让大模型靠概率生成去“心算”客观声学/透视/数值公式，或把主干需求经有损缩写传话交给失忆的子 Agent 代写，导致产出质量严重退化。

本仓库提供一套 **100% 纯净、零预置知识、从 0 起步的「个人 Agent 图书馆躯壳」**。你可以将任何领域的 PDF/EPUB 权威教材、论文或视频教程喂给 Agent（`/study`），从零生长出结构化、可校验、永不撑爆上下文的持久专家大脑。

---

## 🏗️ 核心架构（5 级分形书架 × 三层正交矩阵 × 前缀缓存保活引擎）

```mermaid
flowchart TD
    L0["L0 总馆目录厅: GEMINI.md (Token-0 静态锁定) & wiki/index.md (~3 KB)"] --> L1["L1 分馆阅览室: 各模块 quickstart.md (<=14 KB)"]
    L1 --> L2["L2 专题书架层: _subtrees/<slug>.md (Sirchmunk META 子树) & _domain_gotchas.md"]
    L2 --> L3["L3 活体法典册: 行动规则卡 (00/01/02) + HarnessPro 三档借阅 (Lite/Medium/Heavy)"]
    L3 --> L4["L4 单册书签: 03_deep_concepts/ 大师案例 + PageIndex DocumentTree (#section 激光切片)"]
    L3 --> RS["⚙️ 精密仪器室: Cargo Rust 统一工作区 (Prime Agent Generators / Analyzers / Verifiers)"]
    RS --> RSI["🧬 自进化馆长: PenguinHarness (ACE/AWM/OPRO 单假设原子演进) × Turn-End 延迟写入"]
```

### 1. 三层正交知识矩阵（3-Tier Orthogonal Matrix）
- **Tier 1 — 底层通用科学/美学公理层（`wiki/foundations/<domain>/`）**
  存放跨工具普适的学科公理（如 `visual_aesthetics` 视觉美学与解剖、`cinematography_staging` 镜头调度、`motion_animation` 运动规律、`music_theory_acoustics` 乐理与声学、`narrative_dramaturgy` 叙事剧作、`ludology_systems` 游戏机制与数值平衡）。**严禁出现任何特定软件的菜单或快捷键**。
- **Tier 2 — 媒介与工具手艺层（`wiki/tools_craft/<tool>/`）**
  存放具体软件与工程 API 的实操配方（如 `aseprite_pixel`、`krita_2d_paint`、`blender_3d_layout`、`ae_compositing`、`daw_music_prod`），通过 `requires_foundations` 与卡片级 `depends_on` 强制联动 Tier 1 底层学科（**严禁只看工具层不看底层学科单脚跳**）。
- **Tier 3 — 端到端复合工作流层（`wiki/workflows/<pipeline>/`）**
  串联多个工具与多个底层学科的工业级跨软件流水线（如 `2d_game_production`、`manga_to_anime_pipeline`）。

### 2. Sirchmunk (`arXiv:2608.16185`) × 唐杰团队 `HarnessPro` (`arXiv:2610.26770`) 帕累托预算引擎
结合 ModelScope **Sirchmunk** 的分级树索引与清华唐杰团队 **HarnessPro** 的性能–成本帕累托前沿优化（Pareto Optimization，**拒绝通过多候选并发消耗大量 Token 换取微弱提升**）：
- **PageIndex 章节大纲树（`wiki/.tree-index.json`）**：[`wiki_finalize.py`](.agents/skills/study/scripts/wiki_finalize.py) 自动将每张卡片的 `H2/H3` 标题解析为分级节点（含 `nodeId`、`#slug`、`summary <= 240 chars`、`lineRange`、`charRange`、`quantRuleCount`）。读取超长 `03_deep_concepts` 案例卡时默认展示 `DocumentTree` 导航图，支持 `wiki_query.py read <id>#<section>` 激光切片精读。
- **`KnowledgeCluster` 契约摘要与 `HarnessPro` 帕累托三档 UTF-8 硬字节门禁（`--mode {lite,medium,heavy}`）**：
  - **`Lite` 模式（`--mode lite`, `<= 6 KB`）**：面向常规轻量任务，仅输出目标卡片的 `KnowledgeCluster` 契约摘要（`Patterns + Constraints + Scripts`）+ 最多 3 张 1-Hop 前置契约 + Top 2 避坑配方，节省 **~80%** 上下文开销。
  - **`Medium` / `auto` 模式（`--mode medium`, `<= 20 KB`）**：帕累托平衡拐点（默认），输出目标卡完整正文 + 1-Hop 前置契约摘要（`~350 B/卡`）+ 2-Hop 单行指针 + Top 3 避坑配方，由 `BudgetTracker` 自动为防踩坑配方预留字节并逐级降级超长正文。
  - **`Heavy` / `full` 模式（`--mode heavy`, `<= 40 KB`）**：面向复杂跨系统合成任务，输出目标卡完整正文 + 1-Hop 前置卡展开 + Top 5 避坑配方 + 绑定 Rust 校验器套件。
- **统一四通道高查全混合检索与分面重排引擎（`wiki_search_engine.py` — Recall-First + Stage-2 Faceted Precision）**：
  - **四通道并发召回（`4-Channel Hybrid Recall`）**：**① `BM25F` 分字段加权检索**（剥离 `description` 中“何时不用”排除子句，防止否定词污染召回；`CorpusTopicMap` 采用按学科分层轮询采样 `Stratified Domain Round-Robin`，消除大学科饥饿吞噬小学科问题）+ **② 中英双语/口语概念桥（`ConceptGraph`）** + **③ 度阻尼双向 1-Hop 依赖与共现图游走（`dependsOn / dependedBy / ACE co_occur`）** + **④ `SAG2` 跨领域两跳动态超边桥接（`1.6x Cross-Domain Boost`）**。
  - **二阶段精准度门控与跨学科分面席位（`Stage-2 Precision Reranker`）**：内置**负向排除门控（`Negative Scope Gate 0.18x`）**精准压制“何时不用”误召回卡片；**防马太效应相关性门控 ACE 乘子**确保新入库 0 计数冷卡不被历史高频老卡淹没；输出自动划分为 **`[🎯 Primary Hits]`** 与 **`[🌉 Cross-Domain Synergy]`** 跨学科协同席位，支持 `--explain` 查看四通道得分明细。

### 3. KV 前缀缓存保活引擎（Prefix-Cache Pinning & Idempotent Finalizer）
针对 Agent 调用技能（Skills）时容易触发的 **System Prompt / 文件时间戳突变导致前缀缓存命中率暴跌** 问题，内置四重硬件级防护：
- **Token-0 `GEMINI.md` 静态结构锁定**：`GEMINI.md` 中的路由表剥离一切高频变动的卡片/脚本/ACE 数字，仅保留静态模块与子树路径；日常增删改卡片或记录遥测时 `GEMINI.md` 字节 100% 不变。
- **全库幂等零冗余写盘（`write_text_if_changed` & `write_json_if_changed`）**：修复了传统 Finalizer 每次运行都刷新全部卡片 `verified.at` 与 `.claims` 时间戳的缺陷；当卡片正文未变时，重跑 `wiki_finalize.py` 的磁盘写入文件数为 **`0`**。
- **`_domain_index.md` 静态化**：将高频变动的 `ACE:+H/-M` 计数收敛至 `SCOREBOARD.md` 与 `.search-index.json`，避免每次 `record-trace` 污染领域索引。
- **回合末尾延迟写入铁律（Turn-End Deferred Batching）**：所有技能（`/study`、`/stacks`、`/organize`）严禁在多步工具调用中途穿插执行写库/记账，统一延迟至回合收尾阶段一次性提交。

### 4. DeepSeek `dsh-superagent-prototype` 主从路由、零转述指针直传与注意力守恒
融合 DeepSeek Harness 团队 **`dsh-superagent-prototype`** 的核心工程哲学（见 [`GEMINI.md`](GEMINI.md) 第 8 节）：
- **`000-Philosophy.md` 注意力守恒与默认观察模式（Observe-by-Default）**：*“Act only when asked, or when a written rule allows it. Speak only when a person must act or can use a result.”* 未经请求的旁支发现默认静默记入 [`wiki/.gaps.json`](wiki/.gaps.json)，绝不擅自打断用户主线。
- **`dispatch.md` 零转述源指针直传（Zero-Paraphrase Source-Pointer Law）**：唤醒子 Agent（Worker）时严禁仅靠主 Agent 二次缩写传话，必须直传用户原始需求原文 + 一手源文件路径指针（`raw/...`、`ANCHOR.md`）+ 强制子 Agent 第一步自行调用 `wiki_query.py read` 加载底层卡片。
- **`verify.md` 出箱前确定性硬门禁（Pre-Outbox Gate）**：任何产物合入或交付前，必须通过 `study_runner.py verify-suite` 与 `wiki_linter.py --strict`。

### 5. 闭卷加噪重建训练（`Skill Training, arXiv:2607.27557`）× 全书 100% 穷尽防返工门禁 × `Prime Agent` × `PenguinHarness`
- **全书/全片 100% 穷尽覆盖与跨领域分流硬门禁（`wiki/.source-coverage.json`）**：
  - 彻底杜绝“第一次学习只抽读当前项目关心的两章，换项目时被迫二次返工重读同一本教材/视频”的顽疾！
  - 打开任何教材或教学视频时，第一步必须运行 `study_runner.py register-source` 将**全书目录或全片时间轴 100% 登记入账**（若某章节属于其他学科领域，通过 `target_domain` 跨领域分流沉淀，绝不允许跳过）；每完成一章必须调用 `complete-source-unit` 绑定真实存在的卡片 ID。在所有 `reusable: true` 章节 100% 销账前，`prune-raw` 与结业 `commit --verb study` 将被硬件级拦截！
- **闭卷加噪重建（`/study`）**：提取一手教材大师原稿（`human_reference`）$\rightarrow$ 剥离手艺生成题干（`Corrupt`）$\rightarrow$ 仅凭现有卡片闭卷重建（`Closed-Book Forward`）$\rightarrow$ 并排对比算残差（`Ground-Truth Loss`）$\rightarrow$ 跨案例归并共性（`Reduce`）并执行四类原子更新（`A-Reinforce / B-Correct / C-Create / D-Merge`）。
- **Prime Agent 不可变基座与可执行校验器（`PrimeIntellect-ai/prime-agent` & `verifiers`）**：`INSTRUCTIONS.md` 为只读不可变基座，客观计算与审美红线全部硬化为 `wiki/**/scripts/` 下的 Rust 生成器与校验器，支持 `study_runner.py rollback` 一键回滚。
- **PenguinHarness 单假设递归自进化（`Prism-Shadow/penguin-harness`）**：内置 **Gotcha Harvester**（[`wiki/GOTCHAS_AND_RETRY_SAVERS.md`](wiki/GOTCHAS_AND_RETRY_SAVERS.md)）、**AWM 工作流记忆**（[`wiki/AWM_WORKFLOWS.md`](wiki/AWM_WORKFLOWS.md)）、**ACE 有效率追踪**与 **OPRO 单位体积效用评分**（`study_runner.py trace-diagnose`）。

---

## 🚀 快速开始（从 0 构建你的个人 Agent 书栈）

### 环境要求
- **Python 3.9+**（核心 Wiki 引擎仅依赖 Python 标准库，零外部 pip 依赖即可运行）
- **Rust & Cargo**（`rustup`，用于编译和运行 `wiki/**/scripts/` 下的确定性生成与校验脚本）
- *(可选)* `ffmpeg` / `yt-dlp` / `pdfinfo`（用于多模态音视频切片与 PDF 教材预处理）

### 1. 克隆并校验纯净框架
```bash
git clone https://github.com/ShabbyWhineYear/AgentStacks.git
cd AgentStacks

# 运行确定性终结器：同步全库树形索引、Manifest 与 L0/L1/L2 路由表（幂等零冗余写盘）
python3 .agents/skills/study/scripts/wiki_finalize.py

# 运行严格健康门禁：检查 OKF Frontmatter、跨层依赖、Python 与 Cargo 单元测试
python3 .agents/skills/study/scripts/wiki_linter.py --strict
```

### 2. 查看分级树结构与扩展新学科模块
```bash
# 查看全局 L0 -> L1 -> L2 树形目录
python3 .agents/skills/study/scripts/wiki_query.py tree

# 一键脚手架新增自定义基础学科 (foundations)、工具 (tools_craft) 或管线 (workflows)
python3 .agents/skills/study/scripts/scaffold_domains.py \
  --add foundations shader_math "实时着色器数学与光学 (Shader Math & Optics)" \
  --desc "BRDF 光照模型、SDF 距离场数学与实时程序化噪声公理。"
```

### 3. 日常只需记住四大命令：`/study` · `/stacks` · `/organize` · `/sync`
将你需要学习的 PDF/EPUB 教材或视频放入 `raw/<tier>/<domain>/`，在支持 `GEMINI.md` / `AGENTS.md` 与 `.agents/skills/` 的 Agent 环境中直接使用四大命令：

```text
# 1. 📖 读书入馆：全量吸收一本新教材或视频课程
/study 学习 raw/foundations/visual_aesthetics/<你的教材.pdf>

# 2. 🔍 查书用栈：显式调取书栈规则卡与 Rust 校验器完成创作/开发任务（回合末自动沉淀经验）
/stacks 帮我按照书栈中的视觉美学与构图规范设计一套赛博朋克 UI 配色与光影方案

# 3. 🧹 全馆重整：当卡片变多或出现重复时，回溯 raw/ 一手原书合并去重并重整子树
/organize 重新整理 visual_aesthetics 模块的书栈卡片

# 4. 🔄 跨机同步：在多台电脑之间拉取/推送私有书栈并自动修复派生索引冲突
/sync
```

### 4. *(可选)* 一键安装内置裸金属 Rust 1.58-bit `stacks-t3x` 离线检索引擎
模型权重托管在 **魔搭 ModelScope**：[`https://modelscope.cn/models/ljynhhzw/stacks-t3x`](https://modelscope.cn/models/ljynhhzw/stacks-t3x)（国内免代理高速下载，同时提供**不依赖 AgentStacks 的独立部署与调用指南**）。

克隆仓库后如需在 AgentStacks 中开启**纯离线语义向量召回（Jasper-600M, 186 MiB）+ System-1 精排与零幻觉拒答（d3-mini, 1.13 GiB）**，直接运行一条命令即可自动从 ModelScope 拉取校验权重、原生编译并建库（零 `pip` 依赖）：

```bash
# 从魔搭 ModelScope 自动安装双模型 (ljynhhzw/stacks-t3x) + 原生 SIMD 编译 + 同步本地向量库
# (Windows 11/10 请使用 `python` 替代 `python3`；需已安装 Rust + Visual Studio Build Tools)
python3 .agents/skills/study/scripts/wiki_fts.py t3x install

# 仅安装 186 MiB 向量召回模型（跳过 1.13 GiB d3-mini）
python3 .agents/skills/study/scripts/wiki_fts.py t3x install --embed-only

# 如需指定自定义镜像或 GitHub Releases 源：
# python3 .agents/skills/study/scripts/wiki_fts.py t3x install --mirror github --tag v4.2.0

# 测试本机 1 万 / 10 万 / 100 万 × 2048 维 FWHT-RaBitQ 召回速度与内存
./stacks-t3x/target/release/t3x bench-scale
```

> 💡 **不想使用 AgentStacks、只想单独用这两个 1.58-bit CPU 模型？** 直接查看 [ModelScope 模型卡片 (`ljynhhzw/stacks-t3x`)](https://modelscope.cn/models/ljynhhzw/stacks-t3x) 或 [`stacks-t3x/README.md`](stacks-t3x/README.md)，支持 `git sparse-checkout` 仅拉取纯 Rust 引擎并通过 Unix Socket 零依赖独立接入任何项目。

<details>
<summary>🔧 <strong>底层开发者 CLI 速查（由 Agent 在后台自动调用，用户无需手动记忆）</strong></summary>

```bash
# 1. 将长 PDF 教材或长视频切分为可消化的学习单元 (Study Units)
python3 .agents/skills/study/scripts/media_chunker.py <教材或视频路径> \
  --tier foundations --domain visual_aesthetics

# 2. 统一四通道高查全混合检索（BM25F + 中英概念桥 + 1-Hop 依赖游走 + SAG2 两跳超边 + 负向门控，加 --explain 查看通道得分）
python3 .agents/skills/study/scripts/wiki_query.py search "<关键词>" --explain

# 3. HarnessPro × Sirchmunk 帕累托三档 UTF-8 硬预算读取（lite <=6KB | medium <=20KB | heavy <=40KB）
python3 .agents/skills/study/scripts/wiki_query.py read <card_id>[#section] --mode medium

# 4. 读取指定 L2 子学科树路由表
python3 .agents/skills/study/scripts/wiki_query.py read --subtree <domain>/<subtree_slug>

# 5. 运行 HarnessPro × OPRO 轨迹诊断与帕累托前沿审计
python3 .agents/skills/study/scripts/study_runner.py trace-diagnose --domain all

# 6. 记录一次排错防踩坑配方 (Gotcha，于回合末尾执行)
python3 .agents/skills/study/scripts/study_runner.py record-gotcha \
  --id "<slug>" --scope "<domain_or_tool>" \
  --symptom "<报错表象>" --root-cause "<底层根因>" --recipe "<一步到位标准解法>"

# 7. 原子提交（自动运行 Finalizer + Linter + Scoreboard 快照 + Git Commit；raw/ 下的 .receipt.json 与字幕一并提交）
python3 .agents/skills/study/scripts/study_runner.py commit --verb study --domain <domain> --summary "完成第 1 章闭卷重建与校验"

# 8. 清理已学完的音视频（只删音视频与 raw/_chunks/，先预览）
python3 .agents/skills/study/scripts/study_runner.py prune-raw --dry-run

# 9. Git 历史瘦身（先写 bundle 备份；已推送的历史默认拒绝改写）
python3 .agents/skills/study/scripts/study_runner.py compact-git --keep 15 --dry-run

# 10. 跨学科召回与负向陷阱基准评测 & 引擎回归测试（41 项沙盒测试，不会触碰你的 wiki/）
python3 .agents/skills/study/scripts/study_runner.py retrieval-bench
python3 -m unittest discover -s .agents/skills/study/tests -v

# 11. 多端 Agent Harness 软链/副本同步与一致度审计（macOS/Linux 软链模式 / Windows --copy / --check）
python3 .agents/skills/study/scripts/study_runner.py link-harnesses [--copy] [--check]

# 12. OKF v0.3 人类亲审签章、可核验计算收据 (Attested Receipts) 与零依赖交互式星图 (viz.html)
python3 .agents/skills/study/scripts/study_runner.py verify-card <card_id> --by human:owner
python3 .agents/skills/study/scripts/study_runner.py verify-suite --domain <domain> --artifact <file> --attest
python3 .agents/skills/study/scripts/study_runner.py attest-check <file>
python3 .agents/skills/study/scripts/study_runner.py visualize --out scratch/agentstacks_viz.html

# 13. 千万卡级 O(Δ) 零浪费离线做梦分诊、ACE 账本对账清洗与盲区静默登记
python3 .agents/skills/study/scripts/study_runner.py dream-plan --domain all --max-batches 1 --budget-kb 20
python3 .agents/skills/study/scripts/study_runner.py dream-seal <card_id...>
python3 .agents/skills/study/scripts/study_runner.py reconcile-telemetry
python3 .agents/skills/study/scripts/study_runner.py record-gap --domain <tier/domain> --topic "<缺失主题>" --reason "<原因>"
```
</details>

---

## ⚡ v4.2 升级：内置裸金属 Rust 1.58-bit `stacks-t3x` × Milvus/Knowhere 百万卡引擎 × SAG2 v4.1 × `/sync`

面向 **从数百卡到 100 万卡有机增长** 的个人与团队知识库，全面升级底层存储、向量召回、精排与跨机同步基础设施（**零第三方 Python 依赖，Rust `t3x-core` 零外部 Crate**）：

- **内置裸金属 1.58-bit Rust 推理引擎（[`stacks-t3x/`](stacks-t3x/README.md) + [`wiki_t3x.py`](.agents/skills/study/scripts/wiki_t3x.py)）**：
  - 集成自研纯 Rust 1.58-bit Ternix 引擎与内置 Rust HuggingFace Tokenizer，通过本地 Unix Socket（macOS/Linux）或回环 TCP + `TCP_NODELAY`（Windows）常驻运行 **Jasper-600M v2（186 MiB，官方 Query Instruction Prompt 非对称蒸馏对齐，430 组双语 `0.33×/1.0× R@1=0.9558` 反超 BF16 教师，`model_sha256` 自动感知权重换代重建向量库）** 与 **d3-mini（1.13 GiB System-1 精排与零幻觉拒答塔）**。
  - **全平台原生硬件拓扑适配**：Linux `sched_setaffinity`、Apple Silicon `sysctl` P-core QoS + 16-token 4-row 展开 NEON Triplet LUT（M5 实测 **`2.13×–2.53×`** 提速，`R@1=90.0% / R@3=96.7% / MRR=0.938`，`p50=37–42ms`）、以及 **Windows x64** Win32 `GetLogicalProcessorInformationEx` 物理核/大小核识别 + `SetThreadAffinityMask` 绑核 + UTF-8 终端防乱码适配。
  - 保留热插拔 HTTP 覆盖通道：设置 `AGENTSTACKS_EMBED_URL`（支持 MRL `--dims` 维度裁剪）与 `AGENTSTACKS_JEV_URL`（兼容 `/v1/systemone`、OpenAI `/v1/decisions` 与 `/v1/decide`）即可无缝切换至远程 GPU 推理服务。
- **移植 Milvus / Knowhere（Apache 2.0）百万卡有机增长向量引擎（[`ann.rs`](stacks-t3x/crates/t3x-core/src/ann.rs)）**：
  - **FWHT-RaBitQ + DiskANN `mmap` 两阶段精排 + `Growing/Sealed` + `BitsetView` 墓碑**：专为“从少量卡逐日累加至百万卡”打造，彻底避免 HNSW/Vamana 图结构在增删改时的重建停顿与内存爆炸：

  | 卡片规模 (`N × 2048-d`, Apple M5) | RaBitQ 常驻内存 | Stage-A RaBitQ (Top-128) | Stage-B INT8 (128) | 向量召回总耗时 | Recall@128 | 单卡增量写入 |
  | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | **10,000** | `2.5 MiB` (`260 B/vec`) | `0.49 ms` | `0.011 ms` | **`0.50 ms`** | `10/10` | `27.3 µs` |
  | **100,000** | `24.8 MiB` (`260 B/vec`) | `0.86 ms` | `0.011 ms` | **`0.87 ms`** | `10/10` | `21.7 µs` |
  | **1,000,000** | **`248.0 MiB`** (`33×` 压缩) | **`6.86 ms`** | `0.013 ms` | **`6.87 ms`** | **`10/10`** | **`11.2 µs`** |

- **SQLite FTS5 v6 增量 Upsert、索引化 SQL BFS 与 SAG2 v4.1（[`wiki_fts.py`](.agents/skills/study/scripts/wiki_fts.py)）**：
  - 采用无内容表 `content='', contentless_delete=1`（SQLite ≥ 3.43 自动启用，旧版优雅降级）实现按 `row_sig` 差量增删改（无改动重建 `1051ms -> 9.2ms`，**114× 提速**）；超过 `5,000` 卡自动脱 `.search-index.json` 切换至 SQLite FTS5 + RaBitQ。
  - 重写 `wiki_query.py path` 与 `subgraph` 为基于 `idx_edges_src`/`idx_edges_dst` 的分层索引 SQL BFS，消除百万边全表扫描；新增 Graphify 三态边健康报告（`wiki/GRAPH_REPORT.md`）、Anthropic 冲突账本（[`wiki_conflicts.py`](.agents/skills/study/scripts/wiki_conflicts.py)）、原书 PageIndex 目录索引（[`raw_tree_index.py`](.agents/skills/study/scripts/raw_tree_index.py)）以及 SAG2 句子共现 Hop-2 扩召回 + 本地 Cholesky DPP 多样性重排。
- **跨机同步技能 `/sync`（[`sync_wiki.py`](.agents/skills/study/scripts/sync_wiki.py) + [`.agents/skills/sync/SKILL.md`](.agents/skills/sync/SKILL.md)）**：
  - 在多台设备之间一键拉取/推送书栈知识库，遇到纯派生索引冲突自动 `wiki_finalize.py` 秒愈，核心卡片并发编辑则强制语义保真合并。

## 🧹 v3.4 升级：实战遥测闭环硬化、Gotcha 作用域隔离限高与 ACE 账本无损对账

基于多项目高强度真实使用日志复盘，补齐遥测漏斗与作用域治理的最后闭环：

- **全路径阅读漏斗闭合（`1-Hop` + `--subtree` + LENS 命令直达）**：`wiki_query.py read` 同步统计同屏展开的 `1-Hop` 前置契约卡与 `read --subtree` 核心卡，`search` 直接输出标准 `python3 ... wiki_query.py read` 命令并在低覆盖度时给出 `record-gap` 盲区静默登记提示。
- **ACE 账本自动清洗与零轨迹丢失（`study_runner.py reconcile-telemetry`）**：自动剥离脚本后缀消除 `<stem>` vs `<stem>.rs/.py` 双键分裂，将旧 `aliases` 计分无损归并至现役卡片 ID，把超出最近 40 条的历史轨迹增量归档至 `wiki/.archive/ace_traces_history.jsonl`。
- **Gotcha 项目隔离与 `<= 12 KB` 硬字节封顶**：支持 `record-gotcha --project <slug>` 将单一项目/仿真沙盒专属参数分流至 `wiki/_project_and_sim_gotchas.md`，并为所有 `_domain_gotchas.md` 与 `_env_and_cli_gotchas.md` 实施 Top 18 高优折叠（`<= 12 KB`），全文保留于 `.gotchas.json` 按需检索。
- **`/stacks` 收尾快速落库通道与跨层逆向依赖拦截**：纯账本提交自动走 `< 1s` 结构校验通道（改卡或改脚本则自动跑全量测试），Linter 新增 `[tier-inversion]` 跨层反向依赖检测，配合 macOS 多版本 CLT SDK 自动避开损坏预览 stub。

## 🌙 v3.3 升级：千万卡级 `O(Δ)` 零浪费离线做梦巩固、读取漏斗、并发写锁与 Git 自动滚动限高

融合 Anthropic ***《The components of agent memory》*** 离线做梦巩固（`Dreaming` / Sleep-Time Compute）实证研究，并针对**亿级图书/千万卡片规模的零 Token 浪费、KV 前缀缓存保活与本地磁盘上限**做了四重工程硬化：

- **`O(Δ)` 休眠水位线与零浪费微批次做梦引擎（[`wiki_dream.py`](.agents/skills/study/scripts/wiki_dream.py) / `study_runner.py dream-plan` & `dream-seal`）**：
  - **99.99% 休眠免读短路（`dreamedHash` Dormancy Watermark）**：已通过 `/study` 闭卷校验的 `canonical` 卡、人类亲审卡及已加盖 `dream-seal` 水位线且无新增异常的卡片永久处于 `SLEEPING-CLEAN` 休眠态（连磁盘正文都不打开，直接复用 `.git/` 增量解析缓存）；库内全干净时 `dream-plan` 直接触发 **`0-Token Short-Circuit`**，开销随本轮脏增量 $\Delta$ 变化而非总库规模 $N$。
  - **纯确定性 `P0–P4` 熵增分诊 + `<= 20 KB` 同子树微批次切片**：零 LLM 成本筛出 `P0`（`harmful > 0` 或证据失配）、`P1`（单次会话仓促记下的未审 `empirical-refine` 笔记，防“月见山式记反”）、`P2`（`stale_after` 过期工具卡）、`P3`（高频空转卡与博尔赫斯低规则密度膨胀卡，自动豁免高精度数据原表）与 `P4`（同子树 `O(1)` 局部近重复卡及悬空链接），并按同一 L2 子树打包为 `<= 20 KB` 微批次 + `#page=X-Y` 激光页码指针。
- **`.git/` 内部有界读取转化漏斗（`Read -> Helpful` Funnel，100% 保护 KV 前缀缓存）**：
  - `wiki_query.py read` 在 `.git/agentstacks-read-stats.json`（定长上限 10,000 条，`<= 320 KB`，**零工作区文件改动、零污染 `git status`、绝不破坏 Token-0 KV 前缀缓存**）静默统计卡片读取次数，精准分离“高频占坑却 `0 helpful` 的 Token 吸血鬼卡”与“0 读取的路由死角卡”。
- **跨进程互斥文件锁与单写者分片铁律（`.git/agentstacks.lock`）**：
  - 基于标准库 `fcntl.flock` / `msvcrt` 为 `finalize`、`record-trace`、`record-gotcha`、`commit`、`dream-seal` 加装进程级互斥锁，配合 `1 Subagent = 1 Scratch Shard` 规范，彻底杜绝多终端/多 Agent 并发写覆盖丢失（Anthropic 图 14）。
- **本地 Git 历史自动滚动限高与备份包自动轮转（Disk Cap Hardening）**：
  - 本地无远端分支在 `commit` 超过上限（默认 `AGENTSTACKS_MAX_GIT_COMMITS=25`）时自动触发滚动压缩至最近 `15` 次提交，且 `compact-git --keep-backups 1` 自动清理旧 `.bundle` 备份，防止多份 GB 级备份撑爆本地磁盘；所有做梦与漏斗状态均基于当前水位线运行，绝不依赖被折叠的历史 Git Commit。

## 🌟 v3.2 升级：对齐 Google OKF v0.3 信任分级、可核验计算收据与零依赖交互星图（OKF v0.3 Alignment & Graph Star-Map）

- **生成者与校验者分离 & 三级动态信任度（`OKF v0.3 §5.2–5.3 & §7 Trust Tiers`）**：
  - 严格区分 `generated.by`（生成 Agent）与 `verified[].by`（`process:wiki-finalizer/0.3` 机器校验 vs `human:<id>` 人类亲审），通过 `study_runner.py verify-card <id> --by human:<id>` 一键加盖人类审美签章。
  - 动态计算三档信任度（`human-reviewed` / `machine-confirmed` / `unverified`）：一旦 Agent 在人类签章后再次改写卡片正文使 `generated.at > human_verified.at`，自动降级回 `machine-confirmed`（保留历史签章备查），绝不让未经重审的新改动冒充人类钦定规则。
- **时效过期预警与软退役自动重定向（`OKF v0.3 §5.4–5.5 Lifecycle & Freshness`）**：
  - 支持可选 `stale_after`（RFC 3339 时间戳，专用于易随版本更迭的外部软件/平台 API 卡片）：到期不阻断，但在 `search`、`read` 与 `trace-diagnose` 中自动弹出 `⏰ Stale Review Due` 复核预警；格式非法的 `stale_after` 由 Linter 硬拦截且绝不误判为新鲜。
  - 支持 `status: draft | stable | deprecated` 与 `superseded_by`：检索命中已退役旧卡时自动隐藏旧卡并将权重无损导向替代新卡（`↪️[Supersedes: ...]`）。
- **行内细粒度页码脚注联动（`OKF v0.3 §5.1 Per-Claim Footnotes`）**：
  - `wiki_finalize.py` 完整保留结构化 `sources: [{id, resource, title, author, last_modified}]` 字典，支持正文使用标准 GFM 脚注 `[^source-id]` 精确锚定某条公式/帧数对应的原书章节页码，并由 `wiki_linter.py` 拦截悬空脚注。
- **可核验计算与防篡改校验收据（`OKF v0.3 §10 Attested Receipts`）**：
  - `study_runner.py verify-suite --artifact <file> --attest` 自动对输入产物与全部执行的 Rust/Python 校验器源码及二进制计算 SHA-256 指纹并签发 `<file>.attest.json`；交付前运行 `study_runner.py attest-check <file>` 即可零 LLM 机械证明产物自过检后未被篡改。
- **零后端、零 CDN 离线单文件交互式书栈星图（[`wiki_visualizer.py`](.agents/skills/study/scripts/wiki_visualizer.py) / `study_runner.py visualize`）**：
  - 纯原生 HTML5 2D `<canvas>` 力导向分馆星图（彻底摆脱外部 CDN 依赖，断网可用，轻松承载 500–2,000+ 节点），支持按 `Tier / Domain / Trust Tier / Stale / Orphan` 过滤、跨学科金边高亮、点击查看契约摘要与正反向引用链（`Cited by`）一键跳转。

## 🚀 v3.0 海量规模防爆与跨学科高查全检索引擎升级（Zero Context Explosion & 4-Channel Hybrid Search）

- **L0 / L2 / LENS 三层硬字节封顶（彻底根除千卡级上下文爆炸）**：
  - **L0 恒定 $O(1)$ 折叠总目录（`<= 3.5 KB`）**：将 `GEMINI.md / AGENTS.md / CLAUDE.md / .cursor/rules/agentstacks.mdc` 中的 `WIKI-MANAGED` 路由表压缩为 3 行分馆紧凑折叠表（体积直降 `-71.4%`），完整展开大表下沉至 `wiki/index.md`，由 `wiki_linter.py --strict` 执行 `3,584 B` 硬件级门禁。
  - **L2 子树自适应聚类与 5 级折叠（`_subtrees/*.md <= 12 KB`）**：单学科达 `10` 张卡片即自动构建 L2 正交子树（无需手工配置 `.subtree-specs.json`）；当单棵大子树卡片激增时自动触发 5 级渐进式摘要折叠，严格锁死 `12,288 B` 上限。
  - **LENS UTF-8 气密字节追踪器（`BudgetTracker`: `6 KB / 20 KB / 40 KB`）**：修复了多卡读取与 `read --subtree` 绕过字节上限的问题，预先为本域 `⚡ SCOPED RETRY-SAVERS` 预留预算，确保任何单次读取严格受控。
- **统一四通道高查全 + 二阶段精准重排引擎（[`wiki_search_engine.py`](.agents/skills/study/scripts/wiki_search_engine.py)）**：
  - 统一 `wiki_query.py search` 与 `study_runner.py search` 双入口，融合 **`BM25F` 正向字段索引** + **中英/口语双语概念桥（`ConceptGraph`）** + **度阻尼双向 1-Hop 图游走** + **`SAG2` 跨学科两跳超边（`1.6x`）**。
  - 消除大学科长尾吞噬：`CorpusTopicMap` 升级为**按学科分层轮询（`Stratified Domain Round-Robin`，每词上限 48 项）**，即使单一大领域拥有数百张卡，仅有 2 张卡的新兴小学科也必保召回席位。
  - 查全优先下的精准度门控：剥离 `description` 中“何时不用/不适用”否定子句构建 **`Negative Scope Gate (0.18x)`**，配合相关性门控防马太 ACE 加权与 **`[🎯 Primary Hits]` + `[🌉 Cross-Domain Synergy]`** 分面输出，在千卡高压沙盒与跨学科基准测试（`retrieval-bench`）中实现 `100%` 召回与负向陷阱拦截。
- **增量解析缓存与紧凑索引（`< 80 ms` 热启动）**：新增 `.git/agentstacks-parse-cache.json`（基于 `(mtime_ns, size)` 增量复用 Frontmatter 与章节树）与 `wiki/.claims/<rel_path>.json` 路径防撞，600+ 卡片全库扫描延迟控制在 `80 ms` 以内。

## 🛠️ v2.1 引擎加固（Engine Hardening）

- **Rust 校验器门禁真正生效**：`Cargo.toml` 的托管标记与 `wiki_finalize.py` 不一致，导致 `wiki/**/scripts/**/*.rs` 从未注册为 `[[bin]]`，`cargo test` 实际上什么都没测。现已修复（旧版 `Cargo.toml` 会自动迁移），Linter 还会拦截任何未注册的脚本；`verify-suite` 每次先增量编译再运行，避免用过期二进制给出假 PASS。
- **`prune-raw` 不再误删文件**：旧版会删除 `raw/` 下任何 >1 MB 的非书籍文件（`.psd`/`.png`/`.blend` 等，且不受 git 保护），现在只删除音视频与 `raw/_chunks/`；支持 `--dry-run`；仍在学习的教材按来源单独保留；大视频改为流式哈希。
- **`compact-git` 真正释放空间且可撤销**：旧版的 `git replace --graft` 只是本地视图，`gc` 一字节也释放不了，同时清空 reflog，断掉了回滚路径。现在会真正重建分支历史，先写 `git bundle` 备份，并拒绝改写已推送到远端的历史（除非 `--force`）。
- **跨设备证据可校验**：`commit` 会提交 `raw/**/*.receipt.json` 与 `.vtt/.srt`；音视频剪除前后 Grounded Claim 的指纹保持一致（旧版剪除后所有带 `#t=` 片段的断言都会误报 stale）；找不到原文也找不到收据的 `raw://` 引用标为 `unverified`，不再静默视为 clean。
- **自测不再阻断提交**：旧自测放在 `wiki/foundations/visual_aesthetics/scripts/tests/`，只对空库成立，一旦入库第一张卡片，所有 `commit` 都会被 Linter 拦截。现已迁移到 `.agents/skills/study/tests/`，在临时沙盒中运行（20 项回归测试）。
- **Linter 新增**：`description` 多行块/未加引号的 ` #` 截断检测、中文"模型写了…/人类版本…"叙事拦截、别名与 ID 冲突检测；近重复卡、单边路由描述、单例指针、`depends_on` 环等以 `Advice` 形式提示（不阻断 `--strict`）。
- **检索与读取修复**：去除"的/我/帮我"等虚词噪声，ACE `harmful` 反馈会降低排名；`read <id> "#章节"`（章节锚点被 shell 拆成单独参数时）不再误读另一张卡；`record-trace` 统一把路径归一化为卡片 ID；gotcha 的 `root_cause` 可被检索；`--move` 不再抹掉刚写入的 alias；`study_runner.py --help` 不再崩溃。

---

## 📜 理论致谢与参考项目矩阵

| 参考项目 / 论文 | 机构 / 作者 | 在本框架中的核心落地机制 |
| :--- | :--- | :--- |
| **Karpathy's LLM Wiki** | Andrej Karpathy | 由 LLM 持续维护、复利演进的纯文本 Markdown 知识库范式 |
| **Sirchmunk** (`arXiv:2608.16185`) | ModelScope 团队 | `PageIndex` 文档章节树、`KnowledgeCluster` 1-Hop 契约摘要、`KnowledgeEvolver` L2 子树、DF 剪枝 `CorpusTopicMap` 与 `LENS` 预算控制 |
| **HarnessPro** (`arXiv:2610.26770`, [`pzs19/HarnessPro`](https://github.com/pzs19/HarnessPro)) | 清华大学唐杰团队 & 智谱 AI | 性能–成本帕累托前沿优化、三档运行模式（`Lite / Medium / Heavy`）、`trace-diagnose` 轨迹诊断与无标签合成测试 |
| **Superagent** ([`deepseek-ai/dsh-superagent-prototype`](https://github.com/deepseek-ai/dsh-superagent-prototype)) | DeepSeek Harness 团队 | `000-Philosophy.md` 注意力守恒与默认观察模式、`dispatch.md` 零转述源指针直传、`verify.md` 出箱前确定性硬门禁 |
| **Skill Training** (`arXiv:2607.27557`) | Skill-Training Authors | `Corrupt -> Closed-Book Forward -> Ground-Truth Loss -> Reduce & Backward` 闭卷加噪重建与容量正则化 |
| **Prime Agent & Verifiers** ([`PrimeIntellect-ai/prime-agent`](https://github.com/PrimeIntellect-ai/prime-agent)) | Prime Intellect | 不可变基座（`INSTRUCTIONS.md`）与补充状态分离、`/refine` 轨迹沉淀、Cargo Rust 可执行校验器套件 |
| **PenguinHarness** ([`Prism-Shadow/penguin-harness`](https://github.com/Prism-Shadow/penguin-harness)) | Prism-Shadow | `ACE` 有效率账本、`AWM` 参数化工作流记忆、`OPRO` (`arXiv:2309.03409`) 单位体积效用评分与单假设原子修订 |
| **Ponytail** ([`DietrichGebert/ponytail`](https://github.com/DietrichGebert/ponytail)) | Dietrich Gebert | 5 级书栈最小新造优先复用决策阶梯（`The Wiki Reuse Ladder`）、Python 标准库零依赖优先（`Stdlib-First`）、强制尾部追溯审计签名（`[Wiki Trace]`）与多端 Agent 规则分发 |
| **SAG-Wiki (`SAG2`)** ([`Zleap-AI/SAG-Wiki`](https://github.com/Zleap-AI/SAG-Wiki)) | Zleap-AI | 无内容 FTS5 优化、句子共现两跳桥接扩召回、本地 Cholesky DPP 多样性重排与反归因 System-1 精排契约 |
| **Milvus & Knowhere** ([`zilliztech/knowhere`](https://github.com/zilliztech/knowhere)) | Zilliz (Apache 2.0) | `FWHT-RaBitQ` 1-bit 随机正交量化、DiskANN `mmap` 两阶段 SSD 精排、`Growing/Sealed` 分段与 `BitsetView` 墓碑位图 |
| **Graphify & PageIndex** | Graphify / VectifyAI | 三态信任边图谱审计（`EXTRACTED / INFERRED / AMBIGUOUS` + 影响半径 BFS）与 `raw/` 原书无向量分层章节目录索引 |
| **OpenWiki (`OKF v0.2`)** | LangChain | 确定性 `wiki_finalize.py` 编译器、SHA-256 Grounded Claims 证据锚定与过期断言对账 |

## 📄 开源协议
本项目基于 [MIT License](LICENSE) 开源。
