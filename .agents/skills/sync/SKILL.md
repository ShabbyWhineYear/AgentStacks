---
name: sync
disable-model-invocation: true
description: >-
  MANUAL INVOCATION ONLY. Cross-machine Git synchronization (pull, push, two-way sync, status)
  for the AgentStacks (书栈) personal LLM-Wiki repository with automatic derived-index conflict healing.
  Activate ONLY when the user explicitly types "/sync" or explicitly asks to pull/push/sync the
  AgentStacks knowledge base across computers.
---

# `/sync` — 跨机同步书栈 (`AgentStacks` Cross-Machine Pull / Push / Auto-Heal Sync)

本技能用于将 **`AgentStacks`（书栈 · 个人 Agent 图书馆）** 的全部知识卡片、Rust 校验器、防踩坑账本与工作流记忆，在多台电脑与私有 Git 远端（`origin/main`）之间一键双向同步。

> [!CAUTION]
> **1. 手动触发锁（Manual-Only Lock）**：本技能带有 `disable-model-invocation: true`，仅在用户显式输入 `/sync`（如 `/sync`、`/sync pull`、`/sync push`、`/sync status`）或明确要求拉取/推送/同步书栈时触发，日常对话中绝不自动加载，零额外上下文开销。
> **2. 绝不覆盖另一台电脑的新知识（Zero-Overwrite Law）**：严禁使用 `git push --force` 或无脑 `git checkout --theirs/--ours` 覆盖非派生的一手 Markdown 卡片或核心 JSON 账本！遇到实质性双端并发编辑冲突时，必须执行语义合并（保留双方新增卡片、防踩坑记录与遥测数据）后重跑 `wiki_finalize.py`。

---

## 执行流程（按用户指令路由）

### 模式判定
- **用户说 `/sync pull` / “拉取最新知识”**：仅执行 **Phase 1（状态检查）→ Phase 2（安全拉取与索引自愈）**。
- **用户说 `/sync status` / “查看同步状态”**：仅执行 **Phase 1** 并汇报。
- **用户说 `/sync`（默认）或 `/sync push` / “同步书栈”**：执行完整 **Phase 1 → Phase 2 → Phase 3（推送与远端核验）**。

---

### Phase 1：检查双端状态（Status Check）
运行同步状态探测（只读）：
```bash
python3 .agents/skills/study/scripts/sync_wiki.py status
```
观察：
- 当前分支相对 `origin/main` 的 `ahead / behind` 提交数；
- 本地未提交的改动文件清单（若全为 `wiki/`、`.agents/`、`AGENTS.md` 等合法知识改动且用户执行的是 `/sync` 或 `/sync push`，进入 Phase 2 时使用 `--auto-commit` 或先行提交）。

---

### Phase 2：安全拉取与派生索引自愈（Pull & Derived-Index Auto-Heal）
- **仅拉取（`/sync pull`）**：
  ```bash
  python3 .agents/skills/study/scripts/sync_wiki.py pull
  ```
- **双向同步（默认 `/sync` 或 `/sync push`）**：
  - 若本地工作区干净，直接运行：
    ```bash
    python3 .agents/skills/study/scripts/sync_wiki.py sync
    ```
  - 若本地存在未提交的合法知识库改动，运行：
    ```bash
    python3 .agents/skills/study/scripts/sync_wiki.py sync --auto-commit -m "sync(agentstacks): cross-machine knowledge sync"
    ```

#### 遇到冲突时的分级处理协议
1. **派生索引冲突（自动秒愈）**：`sync_wiki.py` 会自动识别纯派生文件（`wiki/.search-index.json`、`wiki/.tree-index.json`、`wiki/index.md`、`wiki/SCOREBOARD.md`、`wiki/.scoreboard.json`、`wiki/GOTCHAS_AND_RETRY_SAVERS.md`、`wiki/AWM_WORKFLOWS.md`、`AGENTS.md`、`Cargo.toml`、`_domain_gotchas.md`、`_subtrees/*.md`），自动接管并重跑 `wiki_finalize.py` 5 秒重建后继续 rebase，无需人工介入。
2. **核心源文件双端并发冲突（语义保真合并）**：若 `sync_wiki.py` 返回退出码 `2` 并列出非派生冲突文件（例如两台电脑同时改了同一张 `.md` 卡片或 `wiki/.gotchas.json` / `wiki/.ace-telemetry.json`）：
   - 必须读取冲突标记（`<<<<<<<` / `=======` / `>>>>>>>`），**按语义保留双方新增内容**（如 JSON 数组/字典取并集，卡片规则取完整并集），绝不丢弃任意一端的经验；
   - 合并完毕后运行 `python3 .agents/skills/study/scripts/wiki_finalize.py` 重建全部索引与派生文件；
   - 执行 `git add -A && GIT_EDITOR=true git rebase --continue`，然后继续推送。
3. **鉴权或网络阻塞**：若返回 `Permission denied (publickey)` 或无法连接 GitHub，立即如实报告错误原因与当前电脑缺少的 SSH/PAT 配置步骤并停止，绝不绕过鉴权。

---

### Phase 3：远端对齐核验与极简回报
同步完成后运行一次 `python3 .agents/skills/study/scripts/sync_wiki.py status` 确认 `ahead 0, behind 0` 且 `Local changes: 0 file(s)`，向用户简明汇报：
1. 本次拉取/推送了多少条 commit（列出关键摘要）；
2. 最新远端 commit ID 与当前知识库规模（是否有新增卡片/脚本/踩坑）；
3. 若本机刚拉取了新的 Rust 脚本，提示可按需在下次用到时由 Cargo 自动增量编译。
