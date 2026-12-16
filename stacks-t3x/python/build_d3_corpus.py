"""Build production multi-task System-1 decision corpus for `vllm-sr/d3-mini` using the exact
official `d3-code-readout-v1` prompt contract (`d3_format.py` + `decision_config.json` + Qwen3.5 tokenizer).

Tasks harvested strictly from local datasets (zero external download, strictly leak-free train/eval split):
  1. `cflue_mcq`      : Chinese financial 4-option single-choice MCQs (CFLUE-train -> train, CFLUE-test -> eval)
  2. `gov_intent`     : Chinese government service 5-way intent routing (OralGovQA.jsonl)
  3. `tool_routing`   : English multi-tool function selection (ToolACE + Hermes function calling)
  4. `relevance_noul` : Bilingual binary query-passage relevance verification (`noul`, COIG-CQIA + Huatuo + AgentStacks)
  5. `agentstacks_l0` : AgentStacks 15-module L0 knowledge routing (read-only ../wiki)
  6. `domain_routing` : 5-way coarse bilingual domain routing (Medical/Finance/Gov/Tools/Encyclopedia)

Outputs in `./work/d3_prod_data/`:
  - `train_prompts.jsonl` (~18,000-20,000 diverse prompts)
  - `eval_prompts.jsonl`  (500 strictly unseen multi-task evaluation prompts with ground-truth labels)
"""

from __future__ import annotations

import ast
import glob
import hashlib
import json
import random
import re
import sys
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

D3_HF_DIR = Path("./work/d3-mini-hf")
OUT_DIR = Path("./work/d3_prod_data")

sys.path.insert(0, str(D3_HF_DIR))
import d3_format  # noqa: E402

GOV_INTENTS = {
    "办理流程": "咨询某项政务业务如何办理、线上线下步骤或操作流程",
    "政策依据": "询问某项政务事项背后的法规、政策文件、补贴标准或规定依据",
    "所需材料": "询问办理业务需要准备哪些证件、证明或提交材料",
    "申请条件": "询问谁可以申请、需要满足哪些资格条件或准入门槛",
    "办理时限": "询问审批需要多长时间、办理周期或多久能拿证",
}

AGENTSTACKS_L0 = {
    "cinematography_staging": "电影摄影、分镜构图、镜头调度、机位景别与灯光布光",
    "food_science_nutrition": "食品科学、营养学、膳食成分、代谢与烹饪化学",
    "ludology_systems": "游戏机制设计、数值平衡、循环系统、玩法反馈与关卡架构",
    "motion_animation": "运动规律、关键帧动画、缓动曲线、打击感与角色动作设计",
    "music_theory_acoustics": "乐理和声、调式音阶、声学物理、配器与节拍律动",
    "narrative_dramaturgy": "剧作结构、叙事节奏、人物弧光、冲突设计与编剧方法",
    "visual_aesthetics": "视觉美学、色彩构成、明度层次、平面排版与造型规律",
    "ae_compositing": "After Effects 后期合成、节点特效、抠像跟踪与动态图形",
    "aseprite_pixel": "Aseprite 像素画绘制、抖动抗锯齿、调色板与精灵表动画",
    "blender_3d_layout": "Blender 三维建模、材质节点、骨骼绑定、场景布局与渲染",
    "daw_music_prod": "DAW 音频宿主、编曲混音、压缩均衡母带处理与合成器音色",
    "krita_2d_paint": "Krita 二维数字绘画、笔刷引擎、图层混合与厚涂上色技法",
    "wechat_minigame_dev": "微信小游戏开发、Canvas/WebGL 适配、分包加载与审核发布",
    "2d_game_production": "2D 游戏全流程生产管线、美术资产规范、引擎集成与性能优化",
    "manga_to_anime_pipeline": "漫画转动态漫/动画化生产管线、拆分补全与镜头运动合成",
}

DOMAIN_CRITERIA = {
    "medical": "医疗健康、临床症状、疾病诊断、用药与康复建议",
    "finance": "金融财经、会计审计、证券基金、银行理财与税务法规",
    "government": "政务办事、社保户籍、行政审批、证件办理与公共服务",
    "tools_coding": "API 工具调用、函数执行、软件工程或数据查询任务",
    "encyclopedia": "通用百科知识、科普问答、历史文化与日常生活常识",
}


def clean(s: str, max_chars: int = 900) -> str:
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    if len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0] if " " in s[max_chars - 40 : max_chars] else s[:max_chars]
    return s


def text_hash(s: str) -> str:
    return hashlib.md5(s.strip().encode("utf-8")).hexdigest()[:16]


def make_record(
    tok,
    codes: list[str],
    task: str,
    state: str,
    question: dict[str, Any],
    label_idx: int,
    max_tokens: int = 700,
) -> dict[str, Any] | None:
    keys, _ = d3_format.options(question)
    n_opts = len(keys)
    if not (2 <= n_opts <= len(codes)) or not (0 <= label_idx < n_opts):
        return None
    prompt = d3_format.render(tok, state, question, codes)
    ids = tok.encode(prompt, add_special_tokens=False)
    if len(ids) > max_tokens or len(ids) < 24:
        return None
    return {
        "task": task,
        "type": question["type"],
        "prompt": prompt,
        "valid_codes": list(range(n_opts)),
        "label": int(label_idx),
        "n_tokens": len(ids),
    }


def harvest_cflue(tok, codes: list[str], rng: random.Random) -> tuple[list[dict], list[dict]]:
    def load_split(path: str, limit: int) -> list[dict]:
        raw = json.load(open(path, encoding="utf-8"))
        rng.shuffle(raw)
        out = []
        for r in raw:
            if r.get("task") != "单项选择题":
                continue
            ans = str(r.get("answer", "")).strip().upper()
            if len(ans) != 1 or ans not in "ABCDEF":
                continue
            q_text = clean(r.get("question", ""), 520)
            if len(q_text) < 16:
                continue
            ch_raw = r.get("choices", "")
            try:
                ch = ast.literal_eval(ch_raw) if isinstance(ch_raw, str) else ch_raw
            except Exception:
                continue
            if not isinstance(ch, dict) or ans not in ch or not (3 <= len(ch) <= 6):
                continue
            keys_sorted = sorted(ch.keys())
            criteria = {k: clean(ch[k], 160) for k in keys_sorted}
            label_idx = keys_sorted.index(ans)
            subject = clean(r.get("科目") or r.get("名称") or "金融专业", 60)
            q_obj = {
                "type": "choice",
                "instructions": f"这是一道【{subject}】单项选择题，请选出唯一正确的答案。",
                "criteria": criteria,
            }
            rec = make_record(tok, codes, "cflue_mcq", q_text, q_obj, label_idx)
            if rec is not None:
                out.append(rec)
                if len(out) >= limit:
                    break
        return out

    train_recs = load_split("./work/chinese_corpus/金融/CFLUE-train.json", 5000)
    eval_recs = load_split("./work/chinese_corpus/金融/CFLUE-test.json", 120)
    return train_recs, eval_recs


def harvest_gov_intent(tok, codes: list[str], rng: random.Random) -> tuple[list[dict], list[dict]]:
    by_intent: dict[str, list[dict]] = {k: [] for k in GOV_INTENTS}
    with open("./work/chinese_corpus/政务/OralGovQA.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            intent = r.get("intent", "")
            q = clean(r.get("question", ""), 300)
            if intent in by_intent and len(q) >= 8:
                by_intent[intent].append({"q": q, "intent": intent})

    intent_keys = list(GOV_INTENTS.keys())
    train_pool, eval_pool = [], []
    # Balanced eval (up to 16 per intent, total 80) and capped train per intent
    for k in intent_keys:
        items = by_intent[k]
        rng.shuffle(items)
        n_ev = min(16, max(10, len(items) // 5))
        eval_pool.extend(items[:n_ev])
        train_pool.extend(items[n_ev : n_ev + 950])

    # Top up eval to 80 if needed
    rng.shuffle(eval_pool)
    rng.shuffle(train_pool)

    def build_list(items: list[dict], limit: int) -> list[dict]:
        out = []
        for it in items:
            # Randomly permute criteria order on training to prevent position bias!
            keys_order = intent_keys[:]
            rng.shuffle(keys_order)
            criteria = {k: GOV_INTENTS[k] for k in keys_order}
            label_idx = keys_order.index(it["intent"])
            q_obj = {
                "type": "choice",
                "instructions": "请判断该市民政务咨询的核心意图属于哪一类。",
                "criteria": criteria,
            }
            rec = make_record(tok, codes, "gov_intent", it["q"], q_obj, label_idx)
            if rec is not None:
                out.append(rec)
                if len(out) >= limit:
                    break
        return out

    return build_list(train_pool, 3500), build_list(eval_pool, 80)


def harvest_tool_routing(tok, codes: list[str], rng: random.Random) -> tuple[list[dict], list[dict]]:
    raw_items: list[tuple[str, dict[str, str], str]] = []

    # 1. ToolACE
    ta_files = glob.glob("/data/cache/huggingface/datasets--Team-ACE--ToolACE/snapshots/*/data.json")
    if ta_files:
        ta = json.load(open(ta_files[0], encoding="utf-8"))
        for row in ta:
            sys_txt = row.get("system", "")
            convs = row.get("conversations", [])
            if len(convs) < 2:
                continue
            user_q = clean(convs[0].get("value", ""), 360)
            asst_v = str(convs[1].get("value", "")).strip()
            if not asst_v.startswith("[") or "(" not in asst_v:
                continue
            # Extract first invoked tool name: `[Tool Name(arg=...)]`
            m_call = re.match(r"^\[\s*([A-Za-z0-9_\-\. /]+?)\s*\(", asst_v)
            if not m_call:
                continue
            target_tool = m_call.group(1).strip()
            idx_json = sys_txt.find("[{")
            if idx_json < 0:
                continue
            try:
                tools, _ = json.JSONDecoder().raw_decode(sys_txt, idx_json)
            except Exception:
                continue
            if not isinstance(tools, list) or not (2 <= len(tools) <= 16):
                continue
            if len(tools) > 10:
                # Keep ground-truth tool + up to 9 distractors so prompt stays crisp
                tgt_objs = [t for t in tools if isinstance(t, dict) and str(t.get("name", "")).strip() == target_tool]
                oth_objs = [t for t in tools if isinstance(t, dict) and str(t.get("name", "")).strip() != target_tool]
                if not tgt_objs:
                    continue
                rng.shuffle(oth_objs)
                tools = tgt_objs[:1] + oth_objs[:9]
            tool_map = {}
            for t in tools:
                if isinstance(t, dict) and t.get("name"):
                    tool_map[str(t["name"]).strip()] = clean(t.get("description", ""), 140)
            if target_tool in tool_map and len(tool_map) >= 2:
                raw_items.append((user_q, tool_map, target_tool))

    # 2. Hermes function calling
    hm_files = glob.glob("/data/cache/huggingface/datasets--NousResearch--hermes-function-calling-v1/snapshots/*/*.json")
    for hf in hm_files:
        try:
            hm = json.load(open(hf, encoding="utf-8"))
        except Exception:
            continue
        for row in hm:
            convs = row.get("conversations", [])
            if len(convs) < 3:
                continue
            sys_txt = str(convs[0].get("value", ""))
            user_q = clean(convs[1].get("value", ""), 360)
            asst_v = str(convs[2].get("value", ""))
            m_tools = re.search(r"<tools>\s*(\[.*?\])\s*</tools>", sys_txt, flags=re.S)
            m_call = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", asst_v, flags=re.S)
            if not m_tools or not m_call:
                continue
            try:
                tools = json.loads(m_tools.group(1))
                call = json.loads(m_call.group(1))
            except Exception:
                continue
            target_tool = str(call.get("name", "")).strip()
            tool_map = {}
            for t in tools:
                fn = t.get("function", t) if isinstance(t, dict) else {}
                if isinstance(fn, dict) and fn.get("name"):
                    tool_map[str(fn["name"]).strip()] = clean(fn.get("description", ""), 140)
            if target_tool in tool_map and 2 <= len(tool_map) <= 10:
                raw_items.append((user_q, tool_map, target_tool))

    # Deduplicate by user query hash
    seen = set()
    deduped = []
    rng.shuffle(raw_items)
    for uq, tmap, tgt in raw_items:
        h = text_hash(uq)
        if h in seen:
            continue
        seen.add(h)
        deduped.append((uq, tmap, tgt))

    def to_recs(items, limit):
        out = []
        for uq, tmap, tgt in items:
            names = list(tmap.keys())
            rng.shuffle(names)
            criteria = {n: tmap[n] for n in names}
            q_obj = {
                "type": "choice",
                "instructions": "Select the exact tool/function that should be invoked first to fulfill the user request.",
                "criteria": criteria,
            }
            rec = make_record(tok, codes, "tool_routing", f"User Request: {uq}", q_obj, names.index(tgt))
            if rec is not None:
                out.append(rec)
                if len(out) >= limit:
                    break
        return out

    eval_items = deduped[:250]
    train_items = deduped[250:]
    return to_recs(train_items, 4200), to_recs(eval_items, 100)


def harvest_relevance_noul(tok, codes: list[str], rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Build strictly disjoint binary relevance (`noul`) train/eval sets from jasper_prod_data pairs."""
    jasper_dir = Path("./work/jasper_prod_data")
    train_pairs = [json.loads(line) for line in open(jasper_dir / "train_pairs.jsonl", encoding="utf-8")]
    eval_pairs = [json.loads(line) for line in open(jasper_dir / "eval_pairs.jsonl", encoding="utf-8")]

    def build_noul(pairs: list[dict], limit: int) -> list[dict]:
        # Group by source for hard same-domain negatives!
        by_src: dict[str, list[dict]] = {}
        for p in pairs:
            by_src.setdefault(p.get("source", "misc"), []).append(p)
        rng.shuffle(pairs)
        out = []
        for i, p in enumerate(pairs):
            q = clean(p["query"], 240)
            pos = clean(p["positive"], 420)
            is_pos = (i % 2 == 0)
            if is_pos:
                doc = pos
                label = 1
            else:
                pool = by_src.get(p.get("source", "misc"), pairs)
                neg_row = pool[rng.randrange(len(pool))]
                if neg_row["positive"] == p["positive"] and len(pool) > 1:
                    neg_row = pool[(rng.randrange(len(pool) - 1) + 1) % len(pool)]
                doc = clean(neg_row["positive"], 420)
                label = 0
            state = f"Query:\n{q}\n\nCandidate Passage:\n{doc}"
            q_obj = {
                "type": "noul",
                "instructions": "Does the candidate passage directly answer or provide relevant supporting information for the query?",
                "criteria": {
                    "false": "Not relevant / does not address the query",
                    "true": "Relevant / directly answers or supports the query",
                },
            }
            rec = make_record(tok, codes, "relevance_noul", state, q_obj, label)
            if rec is not None:
                out.append(rec)
                if len(out) >= limit:
                    break
        return out

    return build_noul(train_pairs, 4200), build_noul(eval_pairs, 100)


def harvest_agentstacks_l0(tok, codes: list[str], rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Read-only harvest of AgentStacks cards for 15-way L0 module routing."""
    wiki_root = Path("../wiki")
    items: list[tuple[str, str]] = []
    module_names = list(AGENTSTACKS_L0.keys())

    for tier in ("foundations", "tools_craft", "workflows"):
        tier_dir = wiki_root / tier
        if not tier_dir.exists():
            continue
        for mod_dir in sorted(tier_dir.iterdir()):
            mod = mod_dir.name
            if not mod_dir.is_dir() or mod not in AGENTSTACKS_L0:
                continue
            for md in sorted(mod_dir.rglob("*.md")):
                if md.name.startswith("_") or md.name.lower() == "readme.md":
                    continue
                try:
                    txt = md.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                # Strip YAML frontmatter
                if txt.startswith("---"):
                    end = txt.find("---", 3)
                    if end > 0:
                        txt = txt[end + 3 :]
                # Split into clean paragraph/section snippets to get diverse real examples
                sections = re.split(r"\n##+ ", txt)
                for sec in sections:
                    snip = clean(re.sub(r"[#*`>\[\]]", " ", sec), 340)
                    # Mask explicit module slug to prevent trivial string leak
                    snip = snip.replace(mod, "[MODULE]")
                    if len(snip) >= 60:
                        items.append((snip, mod))

    rng.shuffle(items)
    # Stratified split across modules so every module appears in eval
    by_mod: dict[str, list[str]] = {m: [] for m in module_names}
    for snip, m in items:
        by_mod[m].append(snip)

    eval_pairs, train_pairs = [], []
    for m, snips in by_mod.items():
        if not snips:
            continue
        n_ev = min(4, max(1, len(snips) // 6))
        for s in snips[:n_ev]:
            eval_pairs.append((s, m))
        for s in snips[n_ev : n_ev + 80]:
            train_pairs.append((s, m))

    rng.shuffle(eval_pairs)
    rng.shuffle(train_pairs)

    def build_l0(pairs: list[tuple[str, str]], limit: int) -> list[dict]:
        out = []
        for snip, mod in pairs:
            order = module_names[:]
            rng.shuffle(order)
            criteria = {k: AGENTSTACKS_L0[k] for k in order}
            q_obj = {
                "type": "choice",
                "instructions": "请将该专业知识片段路由到 AgentStacks 书栈中最匹配的学科或工具分馆。",
                "criteria": criteria,
            }
            rec = make_record(tok, codes, "agentstacks_l0", snip, q_obj, order.index(mod))
            if rec is not None:
                out.append(rec)
                if len(out) >= limit:
                    break
        return out

    return build_l0(train_pairs, 800), build_l0(eval_pairs, 50)


def harvest_domain_routing(tok, codes: list[str], rng: random.Random) -> tuple[list[dict], list[dict]]:
    """5-way coarse domain routing built from strictly separated slices of local corpora."""
    pools: dict[str, list[str]] = {k: [] for k in DOMAIN_CRITERIA}

    # Medical (Huatuo)
    med_p = Path("./work/chinese_corpus/医疗/huatuo-train_datasets.jsonl")
    if med_p.exists():
        with open(med_p, encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx > 8000:
                    break
                r = json.loads(line)
                q = r.get("questions") or r.get("question") or ""
                if isinstance(q, list) and q:
                    q = q[0][0] if isinstance(q[0], list) else q[0]
                q = clean(q, 240)
                if len(q) >= 10:
                    pools["medical"].append(q)

    # Finance (CFLUE)
    for row in json.load(open("./work/chinese_corpus/金融/CFLUE-val.json", encoding="utf-8")):
        q = clean(row.get("question", ""), 240)
        if len(q) >= 16:
            pools["finance"].append(q)

    # Government (OralGovQA original_question)
    with open("./work/chinese_corpus/政务/OralGovQA.jsonl", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx % 3 != 0:
                continue
            r = json.loads(line)
            q = clean(r.get("original_question") or r.get("question", ""), 200)
            if len(q) >= 8:
                pools["government"].append(q)

    # Tools / Coding (ToolACE user queries)
    ta_files = glob.glob("/data/cache/huggingface/datasets--Team-ACE--ToolACE/snapshots/*/data.json")
    if ta_files:
        for idx, row in enumerate(json.load(open(ta_files[0], encoding="utf-8"))):
            if idx % 3 != 0:
                continue
            convs = row.get("conversations", [])
            if convs:
                q = clean(convs[0].get("value", ""), 240)
                if len(q) >= 16:
                    pools["tools_coding"].append(q)

    # Encyclopedia (COIG-CQIA wiki)
    for fn in glob.glob("/data/cache/huggingface/datasets--m-a-p--COIG-CQIA/snapshots/*/wiki/*.jsonl"):
        with open(fn, encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx > 3000:
                    break
                r = json.loads(line)
                q = clean(r.get("instruction", ""), 240)
                if len(q) >= 10:
                    pools["encyclopedia"].append(q)

    dom_keys = list(DOMAIN_CRITERIA.keys())
    train_items, eval_items = [], []
    for k in dom_keys:
        xs = list(dict.fromkeys(pools[k]))
        rng.shuffle(xs)
        eval_items.extend([(x, k) for x in xs[:12]])
        train_items.extend([(x, k) for x in xs[12:462]])

    rng.shuffle(train_items)
    rng.shuffle(eval_items)

    def build(items, limit):
        out = []
        for txt, dom in items:
            order = dom_keys[:]
            rng.shuffle(order)
            criteria = {k: DOMAIN_CRITERIA[k] for k in order}
            q_obj = {
                "type": "choice",
                "instructions": "Classify the user query into the most appropriate domain.",
                "criteria": criteria,
            }
            rec = make_record(tok, codes, "domain_routing", txt, q_obj, order.index(dom))
            if rec is not None:
                out.append(rec)
                if len(out) >= limit:
                    break
        return out

    return build(train_items, 2000), build(eval_items, 50)


def main() -> None:
    rng = random.Random(2026)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(D3_HF_DIR), local_files_only=True)
    dcfg = json.loads((D3_HF_DIR / "decision_config.json").read_text(encoding="utf-8"))
    codes: list[str] = dcfg["codes"]

    tasks = [
        ("cflue_mcq", harvest_cflue),
        ("gov_intent", harvest_gov_intent),
        ("tool_routing", harvest_tool_routing),
        ("relevance_noul", harvest_relevance_noul),
        ("agentstacks_l0", harvest_agentstacks_l0),
        ("domain_routing", harvest_domain_routing),
    ]

    all_train, all_eval = [], []
    stats = {}
    for name, fn in tasks:
        tr, ev = fn(tok, codes, rng)
        all_train.extend(tr)
        all_eval.extend(ev)
        stats[name] = {"train": len(tr), "eval": len(ev)}
        print(f"  [{name:16s}] train={len(tr):5d}, eval={len(ev):3d}", flush=True)

    # Guarantee zero prompt overlap between train and eval
    eval_hashes = {text_hash(r["prompt"]) for r in all_eval}
    all_train = [r for r in all_train if text_hash(r["prompt"]) not in eval_hashes]
    rng.shuffle(all_train)

    with open(OUT_DIR / "train_prompts.jsonl", "w", encoding="utf-8") as f:
        for r in all_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "eval_prompts.jsonl", "w", encoding="utf-8") as f:
        for r in all_eval:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT_DIR / "stats.json").write_text(
        json.dumps({"total_train": len(all_train), "total_eval": len(all_eval), "tasks": stats}, indent=2)
    )
    print(f"Saved d3 production corpus in {OUT_DIR}: train={len(all_train)}, eval={len(all_eval)}", flush=True)


if __name__ == "__main__":
    main()
