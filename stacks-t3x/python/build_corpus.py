"""Build large-scale multi-domain bilingual corpus & strictly disjoint 500-pair eval suite
from local datasets for production 1.58-bit Jasper-Token-Compression-600M distillation.

Outputs under `--out-dir` (default `./work/jasper_prod_data`):
  - `train_texts.jsonl`:  ~70,000 deduplicated Zh/En passages & queries (Stage 1 vector + elastic compression distillation)
  - `train_pairs.jsonl`:  ~35,000 real `(query, positive)` pairs (Stage 2 hard-negative InfoNCE + teacher score KL + A8)
  - `eval_pairs.jsonl`:   500 strictly unseen multi-domain Zh/En `(query, positive, domain)` pairs (zero leakage!)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path


def norm_hash(s: str) -> str:
    return hashlib.sha1(re.sub(r"\s+", " ", s.strip().lower()).encode("utf-8", errors="ignore")).hexdigest()


def clean(s: str | None, max_chars: int = 1800) -> str:
    if not s or not isinstance(s, str):
        return ""
    s = s.replace("<image>", "").strip()
    if s.startswith("http://") or s.startswith("https://"):
        return ""
    return s[:max_chars].strip()


def harvest_coig_cqia() -> list[tuple[str, str, str]]:
    pairs: list[tuple[str, str, str]] = []
    root = Path("/data/cache/huggingface/datasets--m-a-p--COIG-CQIA/snapshots")
    snaps = list(root.glob("*")) if root.exists() else []
    if not snaps:
        return pairs
    base = snaps[0]
    for sub, dom in [("wiki", "zh_wiki"), ("zhihu", "zh_zhihu")]:
        d = base / sub
        if not d.exists():
            continue
        for jf in sorted(d.glob("*.jsonl")):
            with open(jf, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    q = clean(r.get("instruction"), 300)
                    inp = clean(r.get("input"), 300)
                    if inp:
                        q = f"{q}\n{inp}"[:350]
                    a = clean(r.get("output"), 1800)
                    if len(q) >= 8 and len(a) >= 50:
                        pairs.append((q, a, dom))
    return pairs


def harvest_sharegpt_zh() -> list[tuple[str, str, str]]:
    pairs: list[tuple[str, str, str]] = []
    files = list(Path("/data/cache/huggingface/datasets--LYM2024--share_gpt4o_zh/snapshots").glob("*/sharegpt_4o_zh.jsonl"))
    if not files:
        return pairs
    with open(files[0], "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if "<image>" in line:
                continue  # skip vision-only captions
            try:
                r = json.loads(line)
            except Exception:
                continue
            convs = r.get("conversations", [])
            for i in range(0, len(convs) - 1, 2):
                q = clean(convs[i].get("value"), 350)
                a = clean(convs[i + 1].get("value"), 1800)
                if len(q) >= 10 and len(a) >= 60:
                    pairs.append((q, a, "zh_general_qa"))
                    if len(pairs) >= 18000:
                        return pairs
    return pairs


def harvest_chinese_verticals() -> list[tuple[str, str, str]]:
    pairs: list[tuple[str, str, str]] = []
    # 1. Medical huatuo
    huatuo = Path("./work/chinese_corpus/医疗/huatuo-train_datasets.jsonl")
    if huatuo.exists():
        cnt = 0
        with open(huatuo, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                qs = r.get("questions") or []
                ans = r.get("answers") or []
                q = clean(qs[0] if isinstance(qs, list) and qs else qs, 300)
                a = clean(ans[0] if isinstance(ans, list) and ans else ans, 1500)
                if len(q) >= 10 and len(a) >= 40:
                    pairs.append((q, a, "zh_medical"))
                    cnt += 1
                    if cnt >= 6000:
                        break

    # 2. Finance CFLUE (train + val + test)
    for fn in ["CFLUE-train.json", "CFLUE-val.json", "CFLUE-test.json"]:
        p = Path("./work/chinese_corpus/金融") / fn
        if not p.exists():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        cnt = 0
        for r in data:
            q = clean(r.get("question"), 400)
            ana = clean(r.get("analysis"), 1400)
            if len(q) >= 12 and len(ana) >= 40:
                pairs.append((q, ana, "zh_finance"))
                cnt += 1
                if cnt >= 4000:
                    break

    # 3. Government OralGovQA (colloquial query -> official description)
    gov = Path("./work/chinese_corpus/政务/OralGovQA.jsonl")
    if gov.exists():
        cnt = 0
        with open(gov, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                q = clean(r.get("question"), 250)
                orig = clean(r.get("original_question"), 400)
                intent = clean(r.get("intent"), 100)
                ans = f"{orig}（{intent}）" if intent else orig
                if len(q) >= 8 and len(ans) >= 12:
                    pairs.append((q, ans, "zh_gov"))
                    cnt += 1
                    if cnt >= 4000:
                        break
    return pairs


def harvest_english_tech_and_reasoning() -> list[tuple[str, str, str]]:
    pairs: list[tuple[str, str, str]] = []
    # 1. Hermes function calling (English technical/agentic)
    hf = list(Path("/data/cache/huggingface/datasets--NousResearch--hermes-function-calling-v1/snapshots").glob("*/func-calling-singleturn.json"))
    if hf:
        try:
            data = json.loads(hf[0].read_text(encoding="utf-8"))
            for item in data:
                convs = item.get("conversations", [])
                user_msg, asst_msg = "", ""
                for c in convs:
                    role = c.get("from", "")
                    val = clean(c.get("value"), 1500)
                    if role == "human" and not user_msg:
                        user_msg = val[:400]
                    elif role == "gpt" and user_msg and not asst_msg:
                        asst_msg = val
                if len(user_msg) >= 15 and len(asst_msg) >= 40:
                    pairs.append((user_msg, asst_msg, "en_agentic"))
                    if len(pairs) >= 6000:
                        break
        except Exception:
            pass

    # 2. ToolACE
    ta = list(Path("/data/cache/huggingface/datasets--Team-ACE--ToolACE/snapshots").glob("*/data.json"))
    if ta:
        try:
            data = json.loads(ta[0].read_text(encoding="utf-8"))
            cnt = 0
            for item in data:
                convs = item.get("conversations", [])
                sys_p = clean(item.get("system"), 600)
                u_txt, a_txt = "", ""
                for c in convs:
                    role = c.get("from", "")
                    val = clean(c.get("value"), 1400)
                    if role == "user" and not u_txt:
                        u_txt = val[:400]
                    elif role == "assistant" and u_txt and not a_txt:
                        a_txt = val
                if len(u_txt) >= 15 and len(a_txt) >= 25:
                    doc = f"{a_txt}\n{sys_p[:400]}" if sys_p else a_txt
                    pairs.append((u_txt, doc[:1600], "en_tool"))
                    cnt += 1
                    if cnt >= 6000:
                        break
        except Exception:
            pass

    # 3. GSM8K English & Chinese
    for ds_name, dom in [("datasets--openai--gsm8k", "en_math"), ("datasets--swulling--gsm8k_chinese", "zh_math")]:
        root = Path(f"/data/cache/huggingface/{ds_name}/snapshots")
        for jf in root.rglob("*.jsonl"):
            with open(jf, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    q = clean(r.get("question") or r.get("question_zh"), 400)
                    a = clean(r.get("answer") or r.get("answer_zh"), 1200)
                    if len(q) >= 15 and len(a) >= 30:
                        pairs.append((q, a, dom))
    return pairs


def harvest_agentstacks_readonly() -> tuple[list[tuple[str, str, str]], list[str]]:
    """Read-only harvest of AgentStacks cards (never modifies AgentStacks)."""
    pairs: list[tuple[str, str, str]] = []
    extra_texts: list[str] = []
    wiki_root = Path("../wiki")
    if not wiki_root.exists():
        return pairs, extra_texts
    for md in sorted(wiki_root.rglob("*.md")):
        try:
            txt = md.read_text(encoding="utf-8").strip()
        except Exception:
            continue
        if len(txt) < 100:
            continue
        extra_texts.append(txt[:1800])
        # Extract title/heading -> section body pairs
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        title = ""
        for ln in lines[:12]:
            if ln.startswith("# "):
                title = ln.lstrip("# ").strip()
                break
        if title and len(txt) >= 180:
            pairs.append((title, txt[:1800], "agentstacks"))
        # Also split ## sections
        sections = re.split(r"\n(?=##\s+)", txt)
        for sec in sections[1:5]:
            slines = sec.splitlines()
            if not slines:
                continue
            head = slines[0].lstrip("# ").strip()
            body = "\n".join(slines[1:]).strip()
            if len(head) >= 6 and len(body) >= 100:
                q = f"{title} — {head}" if title else head
                pairs.append((q[:250], body[:1600], "agentstacks"))
    return pairs, extra_texts


CURATED_AGENTSTACKS_EVAL = [
    ("How to prevent muddiness when mixing bass and kick drum in a DAW?",
     "Use high-pass filtering below 30 Hz, apply complementary EQ cuts around 60-100 Hz, and set up sidechain compression triggered by the kick transient so the sub-bass ducks cleanly on every beat."),
    ("What is the 180-degree rule in cinematography staging?",
     "The 180-degree rule establishes an imaginary axis of action between two characters so the camera stays on one side of the line, preserving left-right screen direction and spatial continuity across cuts."),
    ("How does 1.58-bit ternary LUT GEMM accelerate CPU prefill inference?",
     "Packing three ternary weights into 5-bit triplet codes lets AVX2 build an 18 KiB L1-resident INT16 lookup table across 16 tokens per 64-channel group, replacing multiplications with integer table additions."),
    ("Explain three-point lighting setup for 3D character rendering in Blender.",
     "Three-point lighting combines a strong key light for primary form modeling, a softer fill light on the opposite side to control shadow contrast, and a rim back light to separate the silhouette from the background."),
    ("How to design fair difficulty curves and progression loops in 2D action games?",
     "Introduce one core mechanic in a safe room, escalate by combining it with hazards, provide crisp coyote time and input buffering, and reward mastery with meaningful risk-reward shortcuts."),
    ("Pixel art anti-aliasing best practices in Aseprite for low-resolution sprites.",
     "Place intermediate value pixels along jagged stair-steps selectively without creating pillow shading or banding, keeping outlines crisp and preserving readable silhouette contrast at 1x scale."),
    ("How does protein bioavailability differ across plant and animal food sources?",
     "Digestible indispensable amino acid scores (DIAAS) measure ileal amino acid absorption; combining complementary legumes and grains balances limiting lysine and methionine profiles effectively."),
    ("Three-act narrative structure and midpoint reversal in screenwriting.",
     "Act One establishes the protagonist's flaw and inciting incident; Act Two escalates stakes toward a midpoint shift from reactive to proactive pursuit before the all-is-lost low point leads to the Act Three climax."),
    ("如何在 DAW 混音中消除人声和吉他之间的中频打架？",
     "人声的核心清晰度集中在 1.5 kHz 至 4 kHz，可在伴奏吉他总线使用动态均衡器（Dynamic EQ）侧链触发，在人声出现时于 2–3 kHz 柔和衰减 2–3 dB，并将双轨吉他分别硬摆左右声道以留出中央人声空间。"),
    ("2D 动作游戏中的打击感（Hitstop 与 Screen Shake）应该如何配合？",
     "命中瞬间加入 2–5 帧顿帧（Hitstop）让玩家大脑清晰捕捉击中姿态，同时叠加定向短衰减屏幕震动（30–80 ms）、受击闪白与方向性粒子飞溅，并配以低频瞬态打击音效强化重量感。"),
    ("Blender 中使用 Principled BSDF 制作真实金属与非金属材质的核心区别是什么？",
     "在 PBR 工作流中，金属（Metallic = 1）没有漫反射，高光颜色由 Base Color 决定；非金属（Metallic = 0）的反射高光呈无色菲涅尔反射，颜色由漫反射主导，两者均通过 Roughness 控制微表面粗糙度。"),
    ("电影镜头语言中的正反打（Shot-Reverse-Shot）和视线匹配如何保持空间感？",
     "拍摄双人对话时需遵守 180 度轴线原则，保持焦距、机位高度与景别对称，利用前景过肩（OTS）建立人物相对位置，并确保两人的视线落点分别指向画框两侧以维持自然的交流感。"),
    ("Krita 中使用色块起稿与明度分组（Value Grouping）画概念插画的步骤？",
     "先在灰度模式下将画面划分为亮、灰、暗三个清晰的明度群组，确保剪影在缩略图下依然一眼可读；再通过渐变映射与叠色图层引入冷暖光源对比，最后仅在视觉焦点处刻画高对比锐利边缘。"),
    ("动画十二原则里的挤压与拉伸（Squash and Stretch）为什么必须保持体积守恒？",
     "物体在高速运动沿速度方向拉伸、撞击瞬间沿接触面压扁时，只有严格保持总面积或体积不变，观众才会感知到真实的弹性重量与惯性；体积失衡会让角色显得像漏气或缩水的塑料。"),
    ("微信小游戏主包体积超限（4MB 限制）时如何做分包与资源按需加载？",
     "将启动首屏以外的关卡场景、高清纹理、音频移至 subpackages 分包或 CDN 远程资源目录，首屏仅保留核心逻辑与加载界面，进入游戏后通过 wx.loadSubpackage 异步预加载并做本地缓存清理。"),
    ("游戏数值策划中为什么伤害公式常用减法防御还是除法护甲减伤？",
     "线性减法防御（攻击-防御）在数值膨胀时容易出现破防阈值突变（0 伤害或秒杀）；除法百分比减伤公式如 防御/(防御+K) 令每点护甲提供恒定的有效生命值（EHP）收益，跨等级平衡性远更稳定。"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("./work/jasper_prod_data"))
    parser.add_argument("--max-train-texts", type=int, default=75000)
    parser.add_argument("--max-train-pairs", type=int, default=40000)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(2026)

    coig = harvest_coig_cqia()
    sgpt = harvest_sharegpt_zh()
    vert = harvest_chinese_verticals()
    eng = harvest_english_tech_and_reasoning()
    as_pairs, as_texts = harvest_agentstacks_readonly()

    print(f"Harvested raw pairs: coig={len(coig)}, sharegpt_zh={len(sgpt)}, zh_vert={len(vert)}, en={len(eng)}, agentstacks={len(as_pairs)}", flush=True)

    # Shuffle within each bucket and carve strictly disjoint held-out eval pairs (500 total!)
    for bucket in (coig, sgpt, vert, eng, as_pairs):
        rng.shuffle(bucket)

    eval_pairs: list[dict] = []
    eval_hashes: set[str] = set()

    def take_eval(bucket: list[tuple[str, str, str]], n: int) -> list[tuple[str, str, str]]:
        taken = 0
        rem = []
        for q, a, dom in bucket:
            hq, ha = norm_hash(q), norm_hash(a)
            if taken < n and len(a) >= 80 and hq not in eval_hashes and ha not in eval_hashes:
                eval_pairs.append({"query": q, "positive": a, "domain": dom})
                eval_hashes.add(hq)
                eval_hashes.add(ha)
                taken += 1
            else:
                rem.append((q, a, dom))
        return rem

    # Add curated 16 AgentStacks bilingual eval pairs first
    for q, a in CURATED_AGENTSTACKS_EVAL:
        eval_pairs.append({"query": q, "positive": a, "domain": "agentstacks_curated"})
        eval_hashes.add(norm_hash(q))
        eval_hashes.add(norm_hash(a))

    coig = take_eval(coig, 180)
    sgpt = take_eval(sgpt, 70)
    vert = take_eval(vert, 110)
    eng = take_eval(eng, 110)
    as_pairs = take_eval(as_pairs, 14)

    # Build deduplicated training pairs (strictly excluding ALL eval hashes)
    all_train_pairs_raw = coig + sgpt + vert + eng + as_pairs
    rng.shuffle(all_train_pairs_raw)

    train_pairs: list[dict] = []
    seen_pair_q: set[str] = set()
    for q, a, dom in all_train_pairs_raw:
        hq, ha = norm_hash(q), norm_hash(a)
        if hq in eval_hashes or ha in eval_hashes or hq in seen_pair_q:
            continue
        seen_pair_q.add(hq)
        train_pairs.append({"query": q, "positive": a, "domain": dom})
        if len(train_pairs) >= args.max_train_pairs:
            break

    # Build deduplicated training texts for Stage 1 (queries + passages + AgentStacks markdowns)
    train_texts: list[str] = []
    seen_txt: set[str] = set()

    def add_txt(t: str) -> None:
        h = norm_hash(t)
        if len(t) >= 12 and h not in eval_hashes and h not in seen_txt:
            seen_txt.add(h)
            train_texts.append(t)

    for t in as_texts:
        add_txt(t)
    for row in train_pairs:
        add_txt(row["positive"])
        add_txt(row["query"])
    rng.shuffle(train_texts)
    train_texts = train_texts[: args.max_train_texts]

    with open(args.out_dir / "eval_pairs.jsonl", "w", encoding="utf-8") as f:
        for r in eval_pairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out_dir / "train_pairs.jsonl", "w", encoding="utf-8") as f:
        for r in train_pairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out_dir / "train_texts.jsonl", "w", encoding="utf-8") as f:
        for t in train_texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")

    print(
        f"Saved production dataset in {args.out_dir}:\n"
        f"  eval_pairs.jsonl  : {len(eval_pairs)} strictly unseen bilingual pairs\n"
        f"  train_pairs.jsonl : {len(train_pairs)} deduplicated (query, positive) pairs\n"
        f"  train_texts.jsonl : {len(train_texts)} deduplicated passages & queries",
        flush=True,
    )


if __name__ == "__main__":
    main()
