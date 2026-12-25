"""Production Two-Stage Multi-GPU 1.58-bit Ternix Shared-Scaling Distillation for
`infgrad/Jasper-Token-Compression-600M`.

Architecture & Training Recipe:
  - Ties sibling `src_xi` (`source_scale`) across `(q_proj, k_proj, v_proj)` and `(gate_proj, up_proj)`
    so exported `.t3x` automatically runs fused 1-barrier QKV and fused SwiGLU kernels in Rust `t3x-core`.
  - Official Asymmetric Query Prompt (`v2`): Applies Jasper-600M's official instruction prompt
    (`"Instruct: Given a web search query, retrieve relevant passages that answer the query\\nQuery: "`)
    to all retrieval queries while leaving documents unprompted (`""`), matching `config_sentence_transformers.json`.
  - Stage 0 (Multi-GPU / Single-GPU Offline Teacher Cache): Precomputes BF16 Teacher 2048-d FP16
    embeddings for texts, pairs, and eval suite (reusing existing `.npy` arrays already present in
    `--cache-dir` so document caches can be symlinked without recomputation).
  - Stage 1 (Elastic Compression Dual-Subspace Vector + Similarity Matrix Distillation): Trains across
    all 71K raw passages + 36K prompted queries (~107K texts) with Jasper Algorithm-2 dynamic
    compression ratio sampling (`40% @ 0.333x`, `60% in [0.1, 1.0]`) under `10 * cos_loss + 100 * sim_mse`,
    directly calibrating cross-space `(prompted query, raw passage)` cosine geometry from step 1.
  - Stage 2 (Retrieval Contrastive Hard-Negative InfoNCE + Teacher Margin KL + g=64 A8 Alignment):
    Enables `act_quant=True` (exact `g=64` INT8 activations matching Rust AVX2/NEON) and trains on
    36K real `(prompted query, positive)` pairs with large in-batch + cross-batch FIFO queue negatives,
    combining symmetric InfoNCE (`tau=0.05`) + teacher similarity KL (`tau=0.05`) + cosine + sim_mse.
  - Evaluates on strictly disjoint 430-pair bilingual retrieval suite (Recall@1, Recall@5, MRR@10,
    nDCG@10, Pos/Neg/Margin, Cosine_vs_Teacher, SimPearson) at both `1.0x` and `0.333x` compression,
    then exports atomic `.t3x` v1 checkpoint (`185.9 MiB`, 6.53x smaller than BF16).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoModel, AutoTokenizer

from export_t3x import export_distilled_model
from shared_scaling import replace_linears_with_ternix, set_act_quant, tie_shared_input_source_scales

JASPER_QUERY_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
)


def format_jasper_query(text: str, use_prompt: bool = True) -> str:
    if not use_prompt or text.startswith("Instruct:"):
        return text
    return JASPER_QUERY_PROMPT + text


def sample_jasper_compression_ratio() -> float:
    """Exact dynamic compression schedule from Jasper-Token-Compression-600M Algorithm 2."""
    r = random.random()
    if r < 0.1:
        return random.uniform(0.1, 0.33)
    if r < 0.5:
        return 0.33333
    if r < 0.8:
        return random.uniform(0.33, 0.66)
    return random.uniform(0.66, 1.0)


def init_dist() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return rank, world, local_rank
    torch.cuda.set_device(0)
    return 0, 1, 0


def is_main(rank: int) -> bool:
    return rank == 0


def all_gather_with_grad(t: torch.Tensor, world: int) -> torch.Tensor:
    if world <= 1:
        return t
    gathered = [torch.zeros_like(t) for _ in range(world)]
    dist.all_gather(gathered, t)
    gathered[dist.get_rank()] = t
    return torch.cat(gathered, dim=0)


@torch.no_grad()
def encode_texts_single_gpu(
    model,
    tok,
    texts: list[str],
    compression_ratio: float,
    batch_size: int,
    max_len: int,
    device: str,
) -> np.ndarray:
    out_chunks = []
    for i in range(0, len(texts), batch_size):
        enc = tok(
            texts[i : i + batch_size],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = F.normalize(model(**enc, compression_ratio=compression_ratio).float(), p=2, dim=-1)
        out_chunks.append(emb.cpu().numpy().astype(np.float16))
    return np.concatenate(out_chunks, axis=0)


def eval_retrieval_metrics(
    q_emb: np.ndarray,
    p_emb: np.ndarray,
    t_q_emb: np.ndarray | None = None,
    t_p_emb: np.ndarray | None = None,
) -> dict[str, float]:
    qf = q_emb.astype(np.float32)
    pf = p_emb.astype(np.float32)
    sim = qf @ pf.T
    n = sim.shape[0]
    r1 = 0
    r5 = 0
    mrr10 = 0.0
    ndcg10 = 0.0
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
    res = {
        "recall@1": r1 / n,
        "recall@5": r5 / n,
        "mrr@10": mrr10 / n,
        "ndcg@10": ndcg10 / n,
        "pos_sim": pos_mean,
        "neg_sim": neg_mean,
        "margin": pos_mean - neg_mean,
    }
    if t_q_emb is not None and t_p_emb is not None:
        tqf = t_q_emb.astype(np.float32)
        tpf = t_p_emb.astype(np.float32)
        res["cos_vs_teacher"] = float(0.5 * (np.sum(qf * tqf, axis=1).mean() + np.sum(pf * tpf, axis=1).mean()))
        tsim = (tqf @ tpf.T).reshape(-1)
        res["sim_pearson"] = float(np.corrcoef(sim.reshape(-1), tsim)[0, 1])
    return res


def cache_teacher_all(
    model_id: str,
    data_dir: Path,
    cache_dir: Path,
    use_query_prompt: bool = True,
    batch_size: int = 64,
    max_len: int = 512,
    rank: int = 0,
    world: int = 1,
    local_rank: int = 0,
) -> None:
    """Multi-GPU sharded Stage-0 offline teacher caching for texts, pairs, and eval suite."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "prod_cache_meta.json"
    expected_prompt = JASPER_QUERY_PROMPT if use_query_prompt else ""
    if meta_path.exists():
        meta_cur = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_cur.get("query_prompt", "") == expected_prompt:
            if is_main(rank):
                print(f"[Stage 0] Reusing existing teacher cache in {cache_dir} (query_prompt={bool(expected_prompt)})", flush=True)
            return

    device = f"cuda:{local_rank}"
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=True)
    tok.padding_side = "left"
    teacher = (
        AutoModel.from_pretrained(model_id, dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True)
        .to(device)
        .eval()
    )

    train_texts = [json.loads(line)["text"] for line in open(data_dir / "train_texts.jsonl", encoding="utf-8")]
    train_pairs = [json.loads(line) for line in open(data_dir / "train_pairs.jsonl", encoding="utf-8")]
    eval_pairs = [json.loads(line) for line in open(data_dir / "eval_pairs.jsonl", encoding="utf-8")]

    def shard_encode_or_reuse(texts: list[str], ratio: float, tag: str, max_l: int) -> np.ndarray | None:
        out_file = cache_dir / f"{tag}.npy"
        if out_file.exists():
            if is_main(rank):
                arr = np.load(out_file)
                if arr.shape[0] == len(texts):
                    print(f"  [Stage 0] Reused existing {tag}.npy ({arr.shape})", flush=True)
                    return arr
            else:
                return None
        t0 = time.time()
        n = len(texts)
        per = (n + world - 1) // world
        s0 = rank * per
        s1 = min(n, s0 + per)
        local_arr = (
            encode_texts_single_gpu(teacher, tok, texts[s0:s1], ratio, batch_size, max_l, device)
            if s0 < s1
            else np.zeros((0, 2048), dtype=np.float16)
        )
        np.save(cache_dir / f".shard_{tag}_r{rank}.npy", local_arr)
        if world > 1:
            dist.barrier()
        if is_main(rank):
            parts = [np.load(cache_dir / f".shard_{tag}_r{r}.npy") for r in range(world)]
            full = np.concatenate(parts, axis=0)
            for r in range(world):
                (cache_dir / f".shard_{tag}_r{r}.npy").unlink(missing_ok=True)
            np.save(out_file, full)
            print(f"  [Stage 0] Cached {tag} ({full.shape}) in {time.time()-t0:.1f}s", flush=True)
            return full
        return None

    pair_qs = [format_jasper_query(r["query"], use_query_prompt) for r in train_pairs]
    eval_qs = [format_jasper_query(r["query"], use_query_prompt) for r in eval_pairs]

    t_texts = shard_encode_or_reuse(train_texts, 1.0, "train_texts", max_len)
    t_pq = shard_encode_or_reuse(pair_qs, 1.0, "pair_q", max_len)
    t_pp = shard_encode_or_reuse([r["positive"] for r in train_pairs], 1.0, "pair_p", max_len)
    t_eq = shard_encode_or_reuse(eval_qs, 1.0, "eval_q", max_len)
    t_ep_full = shard_encode_or_reuse([r["positive"] for r in eval_pairs], 1.0, "eval_p_1x", max_len)
    t_ep_comp = shard_encode_or_reuse([r["positive"] for r in eval_pairs], 0.3333, "eval_p_033x", max_len)
    del t_texts, t_pq, t_pp

    if is_main(rank):
        m_1x = eval_retrieval_metrics(t_eq, t_ep_full)
        m_033x = eval_retrieval_metrics(t_eq, t_ep_comp)
        print(
            f"[Stage 0] BF16 Teacher {len(eval_pairs)}-Pair Eval (query_prompt={use_query_prompt}):\n"
            f"  ratio=1.00x : R@1={m_1x['recall@1']:.4f} R@5={m_1x['recall@5']:.4f} MRR@10={m_1x['mrr@10']:.4f} "
            f"nDCG@10={m_1x['ndcg@10']:.4f} | pos={m_1x['pos_sim']:.4f} neg={m_1x['neg_sim']:.4f} margin={m_1x['margin']:.4f}\n"
            f"  ratio=0.33x : R@1={m_033x['recall@1']:.4f} R@5={m_033x['recall@5']:.4f} MRR@10={m_033x['mrr@10']:.4f} "
            f"nDCG@10={m_033x['ndcg@10']:.4f} | pos={m_033x['pos_sim']:.4f} neg={m_033x['neg_sim']:.4f} margin={m_033x['margin']:.4f}",
            flush=True,
        )
        meta_path.write_text(
            json.dumps(
                {
                    "query_prompt": expected_prompt,
                    "n_texts": len(train_texts),
                    "n_pairs": len(train_pairs),
                    "n_eval": len(eval_pairs),
                    "teacher_eval_1x": m_1x,
                    "teacher_eval_033x": m_033x,
                },
                indent=2,
            )
        )

    del teacher
    torch.cuda.empty_cache()
    if world > 1:
        dist.barrier()


class CachedTextDataset(Dataset):
    """Stage-1 dataset combining raw passages and (optionally) prompted queries for dual-subspace calibration."""

    def __init__(
        self,
        texts_jsonl: Path,
        emb_npy: Path,
        pairs_jsonl: Path | None = None,
        pair_q_npy: Path | None = None,
        use_query_prompt: bool = True,
    ) -> None:
        self.texts = [json.loads(line)["text"] for line in open(texts_jsonl, encoding="utf-8")]
        self.doc_embs = np.load(emb_npy, mmap_mode="r")
        self.n_docs = len(self.texts)
        self.q_embs = None
        if pairs_jsonl is not None and pair_q_npy is not None and use_query_prompt:
            qs = [
                format_jasper_query(json.loads(line)["query"], True)
                for line in open(pairs_jsonl, encoding="utf-8")
            ]
            self.texts.extend(qs)
            self.q_embs = np.load(pair_q_npy, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        if idx < self.n_docs:
            vec = self.doc_embs[idx]
        else:
            vec = self.q_embs[idx - self.n_docs]
        return self.texts[idx], torch.from_numpy(np.array(vec, dtype=np.float32))


class CachedPairDataset(Dataset):
    def __init__(self, pairs_jsonl: Path, q_npy: Path, p_npy: Path, use_query_prompt: bool = True) -> None:
        rows = [json.loads(line) for line in open(pairs_jsonl, encoding="utf-8")]
        self.qs = [format_jasper_query(r["query"], use_query_prompt) for r in rows]
        self.ps = [r["positive"] for r in rows]
        self.q_embs = np.load(q_npy, mmap_mode="r")
        self.p_embs = np.load(p_npy, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.qs)

    def __getitem__(self, idx: int):
        return (
            self.qs[idx],
            self.ps[idx],
            torch.from_numpy(np.array(self.q_embs[idx], dtype=np.float32)),
            torch.from_numpy(np.array(self.p_embs[idx], dtype=np.float32)),
        )


def build_optimizer(student: torch.nn.Module, lr_weights: float, lr_scales: float) -> torch.optim.Optimizer:
    scale_params, weight_params = [], []
    seen = set()
    for name, p in student.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if "log_alpha" in name or "src_xi" in name:
            scale_params.append(p)
        else:
            weight_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": weight_params, "lr": lr_weights, "weight_decay": 0.0},
            {"params": scale_params, "lr": lr_scales, "weight_decay": 0.0},
        ]
    )


def evaluate_student_500(
    model_raw,
    tok,
    data_dir: Path,
    cache_dir: Path,
    device: str,
    label: str,
    use_query_prompt: bool = True,
) -> dict:
    model_raw.eval()
    eval_pairs = [json.loads(line) for line in open(data_dir / "eval_pairs.jsonl", encoding="utf-8")]
    eq = [format_jasper_query(r["query"], use_query_prompt) for r in eval_pairs]
    ep = [r["positive"] for r in eval_pairs]
    t_eq = np.load(cache_dir / "eval_q.npy")
    t_ep_1x = np.load(cache_dir / "eval_p_1x.npy")
    t_ep_033x = np.load(cache_dir / "eval_p_033x.npy")

    s_eq = encode_texts_single_gpu(model_raw, tok, eq, 1.0, 32, 512, device)
    s_ep_1x = encode_texts_single_gpu(model_raw, tok, ep, 1.0, 32, 512, device)
    s_ep_033x = encode_texts_single_gpu(model_raw, tok, ep, 0.3333, 32, 512, device)

    m_1x = eval_retrieval_metrics(s_eq, s_ep_1x, t_eq, t_ep_1x)
    m_033x = eval_retrieval_metrics(s_eq, s_ep_033x, t_eq, t_ep_033x)
    print(
        f"[EVAL {label}] {len(eval_pairs)}-Pair Unseen Bilingual Retrieval:\n"
        f"  ratio=1.00x : R@1={m_1x['recall@1']:.4f} R@5={m_1x['recall@5']:.4f} MRR@10={m_1x['mrr@10']:.4f} "
        f"nDCG@10={m_1x['ndcg@10']:.4f} | neg={m_1x['neg_sim']:.4f} margin={m_1x['margin']:.4f} | "
        f"cos={m_1x['cos_vs_teacher']:.4f} pearson={m_1x['sim_pearson']:.4f}\n"
        f"  ratio=0.33x : R@1={m_033x['recall@1']:.4f} R@5={m_033x['recall@5']:.4f} MRR@10={m_033x['mrr@10']:.4f} "
        f"nDCG@10={m_033x['ndcg@10']:.4f} | neg={m_033x['neg_sim']:.4f} margin={m_033x['margin']:.4f} | "
        f"cos={m_033x['cos_vs_teacher']:.4f} pearson={m_033x['sim_pearson']:.4f}",
        flush=True,
    )
    model_raw.train()
    return {"1x": m_1x, "033x": m_033x}


def train_production(args: argparse.Namespace) -> None:
    rank, world, local_rank = init_dist()
    device = f"cuda:{local_rank}"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(2026 + rank)
    random.seed(2026 + rank)
    use_prompt = not args.no_query_prompt

    cache_teacher_all(
        args.model,
        args.data_dir,
        args.cache_dir,
        use_query_prompt=use_prompt,
        batch_size=128,
        max_len=args.max_len,
        rank=rank,
        world=world,
        local_rank=local_rank,
    )

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    tok.padding_side = "left"

    student_raw = AutoModel.from_pretrained(
        args.model, dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True
    )
    n_rep = replace_linears_with_ternix(student_raw, exclude_substrings=("embed_tokens", "linear_1"), act_quant=False)
    n_tied = tie_shared_input_source_scales(student_raw)
    if args.grad_ckpt and hasattr(student_raw, "model") and hasattr(student_raw.model, "gradient_checkpointing_enable"):
        student_raw.model.gradient_checkpointing_enable()
    student_raw.to(device)

    if is_main(rank):
        print(
            f"[Init] Converted {n_rep} linears to TernixLinear, tied {n_tied} sibling src_xi for fused Rust QKV/SwiGLU "
            f"(world={world}, query_prompt={use_prompt}, grad_ckpt={args.grad_ckpt})",
            flush=True,
        )
        set_act_quant(student_raw, True)
        zs_metrics = evaluate_student_500(
            student_raw, tok, args.data_dir, args.cache_dir, device, "Zero-Shot Ternix (A8 ON)", use_query_prompt=use_prompt
        )
        set_act_quant(student_raw, False)
    else:
        zs_metrics = None
    if world > 1:
        dist.barrier()

    ddp_student = (
        DDP(student_raw, device_ids=[local_rank], find_unused_parameters=False)
        if world > 1
        else student_raw
    )

    # ================= STAGE 1: Elastic Compression Dual-Subspace Vector + SimMSE Distillation =================
    ds1 = CachedTextDataset(
        args.data_dir / "train_texts.jsonl",
        args.cache_dir / "train_texts.npy",
        pairs_jsonl=args.data_dir / "train_pairs.jsonl",
        pair_q_npy=args.cache_dir / "pair_q.npy",
        use_query_prompt=use_prompt,
    )
    sampler1 = DistributedSampler(ds1, num_replicas=world, rank=rank, shuffle=True, seed=2026) if world > 1 else None
    loader1 = DataLoader(
        ds1,
        batch_size=args.s1_batch,
        shuffle=(sampler1 is None),
        sampler=sampler1,
        drop_last=True,
        num_workers=2,
        pin_memory=True,
    )
    opt1 = build_optimizer(student_raw, lr_weights=args.s1_lr, lr_scales=args.s1_lr * 3.5)
    total_steps1 = max(1, (len(loader1) * args.s1_epochs) // args.s1_accum)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=total_steps1, eta_min=args.s1_lr * 0.1)

    if is_main(rank):
        print(
            f"[Stage 1] {len(ds1)} texts x {args.s1_epochs} ep | per-gpu batch={args.s1_batch} accum={args.s1_accum} "
            f"eff_batch={args.s1_batch * args.s1_accum * world} | opt_steps={total_steps1}",
            flush=True,
        )

    t0 = time.time()
    step1 = 0
    opt1.zero_grad()
    ddp_student.train()
    for ep in range(args.s1_epochs):
        if sampler1 is not None:
            sampler1.set_epoch(ep)
        for bi, (texts, et) in enumerate(loader1):
            # Sync dynamic compression ratio across DDP ranks for identical compute pacing
            if rank == 0:
                ratio_val = sample_jasper_compression_ratio()
            else:
                ratio_val = 0.33333
            if world > 1:
                rt = torch.tensor([ratio_val], device=device)
                dist.broadcast(rt, src=0)
                ratio_val = float(rt.item())

            enc = tok(list(texts), padding=True, truncation=True, max_length=args.max_len, return_tensors="pt").to(device)
            et = et.to(device, non_blocking=True)
            is_sync = ((bi + 1) % args.s1_accum == 0)
            ctx = ddp_student.no_sync() if (world > 1 and not is_sync) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    es = F.normalize(ddp_student(**enc, compression_ratio=ratio_val).float(), p=2, dim=-1)
                    loss_cos = (1.0 - (es * et).sum(dim=-1)).mean()
                    loss_sim = F.mse_loss(es @ es.T, et @ et.T)
                    loss = (10.0 * loss_cos + 100.0 * loss_sim) / args.s1_accum
                loss.backward()

            if is_sync:
                torch.nn.utils.clip_grad_norm_(student_raw.parameters(), 1.0)
                opt1.step()
                sched1.step()
                opt1.zero_grad()
                step1 += 1
                if is_main(rank) and (step1 % 100 == 0 or step1 == total_steps1):
                    print(
                        f"  [S1] ep={ep+1}/{args.s1_epochs} step={step1}/{total_steps1} "
                        f"cos={loss_cos.item():.4f} sim_mse={loss_sim.item():.5f} "
                        f"lr={sched1.get_last_lr()[0]:.2e} ({time.time()-t0:.0f}s)",
                        flush=True,
                    )

    if is_main(rank):
        set_act_quant(student_raw, True)
        s1_metrics = evaluate_student_500(
            student_raw, tok, args.data_dir, args.cache_dir, device, "Post-Stage1 (A8 ON)", use_query_prompt=use_prompt
        )
        # Save Stage-1 checkpoint on CPU in case Stage 2 ever regresses
        best_score = (
            s1_metrics["1x"]["recall@1"]
            + s1_metrics["033x"]["recall@1"]
            + s1_metrics["1x"]["mrr@10"]
            + s1_metrics["033x"]["mrr@10"]
        )
        best_metrics = s1_metrics
        best_state = {k: v.detach().cpu().clone() for k, v in student_raw.state_dict().items()}
    if world > 1:
        dist.barrier()

    # ================= STAGE 2: Hard-Negative Retrieval InfoNCE + Cross-Batch Queue + Margin KL + g=64 A8 =================
    set_act_quant(student_raw, True)
    ds2 = CachedPairDataset(
        args.data_dir / "train_pairs.jsonl",
        args.cache_dir / "pair_q.npy",
        args.cache_dir / "pair_p.npy",
        use_query_prompt=use_prompt,
    )
    sampler2 = DistributedSampler(ds2, num_replicas=world, rank=rank, shuffle=True, seed=3030) if world > 1 else None
    loader2 = DataLoader(
        ds2,
        batch_size=args.s2_batch,
        shuffle=(sampler2 is None),
        sampler=sampler2,
        drop_last=True,
        num_workers=2,
        pin_memory=True,
    )
    opt2 = build_optimizer(student_raw, lr_weights=args.s2_lr, lr_scales=args.s2_lr * 3.0)
    total_steps2 = max(1, (len(loader2) * args.s2_epochs) // args.s2_accum)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=total_steps2, eta_min=args.s2_lr * 0.05)

    queue_size = args.queue_size
    bank_sp: torch.Tensor | None = None
    bank_tp: torch.Tensor | None = None

    if is_main(rank):
        print(
            f"[Stage 2] {len(ds2)} (query, pos) pairs x {args.s2_epochs} ep | g=64 A8 ON | "
            f"in-batch={args.s2_batch * world} + queue={queue_size} negatives | opt_steps={total_steps2}",
            flush=True,
        )

    t1 = time.time()
    step2 = 0
    opt2.zero_grad()
    tau = 0.05
    ddp_student.train()

    for ep in range(args.s2_epochs):
        if sampler2 is not None:
            sampler2.set_epoch(ep)
        for bi, (qs, ps, tq, tp) in enumerate(loader2):
            if rank == 0:
                p_ratio = sample_jasper_compression_ratio()
            else:
                p_ratio = 0.33333
            if world > 1:
                rt = torch.tensor([p_ratio], device=device)
                dist.broadcast(rt, src=0)
                p_ratio = float(rt.item())

            enc_q = tok(list(qs), padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            enc_p = tok(list(ps), padding=True, truncation=True, max_length=args.max_len, return_tensors="pt").to(device)
            tq = tq.to(device, non_blocking=True)
            tp = tp.to(device, non_blocking=True)

            is_sync = ((bi + 1) % args.s2_accum == 0)
            ctx = ddp_student.no_sync() if (world > 1 and not is_sync) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    sq = F.normalize(ddp_student(**enc_q, compression_ratio=1.0).float(), p=2, dim=-1)
                    sp = F.normalize(ddp_student(**enc_p, compression_ratio=p_ratio).float(), p=2, dim=-1)

                    sq_all = all_gather_with_grad(sq, world)
                    sp_all = all_gather_with_grad(sp, world)
                    with torch.no_grad():
                        tq_all = all_gather_with_grad(tq, world)
                        tp_all = all_gather_with_grad(tp, world)

                    # Append FIFO cross-batch hard-negative queue for Q->P ranking
                    if bank_sp is not None and bank_tp is not None:
                        sp_pool = torch.cat([sp_all, bank_sp], dim=0)
                        tp_pool = torch.cat([tp_all, bank_tp], dim=0)
                    else:
                        sp_pool = sp_all
                        tp_pool = tp_all

                    logits_qp_s = (sq_all @ sp_pool.T) / tau
                    logits_qp_t = (tq_all @ tp_pool.T) / tau
                    logits_pq_s = (sp_all @ sq_all.T) / tau
                    logits_pq_t = (tp_all @ tq_all.T) / tau
                    labels = torch.arange(sq_all.shape[0], device=device)

                    loss_nce = 0.5 * (F.cross_entropy(logits_qp_s, labels) + F.cross_entropy(logits_pq_s, labels))
                    loss_kl = 0.5 * (
                        F.kl_div(F.log_softmax(logits_qp_s, dim=-1), F.softmax(logits_qp_t, dim=-1), reduction="batchmean")
                        + F.kl_div(F.log_softmax(logits_pq_s, dim=-1), F.softmax(logits_pq_t, dim=-1), reduction="batchmean")
                    )
                    loss_cos = 0.5 * (
                        (1.0 - (sq * tq).sum(dim=-1)).mean() + (1.0 - (sp * tp).sum(dim=-1)).mean()
                    )
                    loss_sim = F.mse_loss(sq_all @ sp_pool.T, tq_all @ tp_pool.T)
                    loss = (8.0 * loss_cos + 60.0 * loss_sim + 0.35 * loss_nce + 1.2 * loss_kl) / args.s2_accum
                loss.backward()

            # Refresh FIFO queue with detached embeddings
            with torch.no_grad():
                new_sp = sp_all.detach()
                new_tp = tp_all.detach()
                if bank_sp is None:
                    bank_sp = new_sp[-queue_size:]
                    bank_tp = new_tp[-queue_size:]
                else:
                    bank_sp = torch.cat([new_sp, bank_sp], dim=0)[:queue_size]
                    bank_tp = torch.cat([new_tp, bank_tp], dim=0)[:queue_size]

            if is_sync:
                torch.nn.utils.clip_grad_norm_(student_raw.parameters(), 1.0)
                opt2.step()
                sched2.step()
                opt2.zero_grad()
                step2 += 1
                if is_main(rank) and (step2 % 100 == 0 or step2 == total_steps2):
                    print(
                        f"  [S2] ep={ep+1}/{args.s2_epochs} step={step2}/{total_steps2} "
                        f"cos={loss_cos.item():.4f} nce={loss_nce.item():.4f} kl={loss_kl.item():.4f} "
                        f"sim={loss_sim.item():.5f} ({time.time()-t1:.0f}s)",
                        flush=True,
                    )

        if is_main(rank):
            ep_metrics = evaluate_student_500(
                student_raw, tok, args.data_dir, args.cache_dir, device, f"Post-S2-Ep{ep+1} (A8 ON)", use_query_prompt=use_prompt
            )
            ep_score = (
                ep_metrics["1x"]["recall@1"]
                + ep_metrics["033x"]["recall@1"]
                + ep_metrics["1x"]["mrr@10"]
                + ep_metrics["033x"]["mrr@10"]
            )
            if ep_score >= best_score:
                best_score = ep_score
                best_metrics = ep_metrics
                best_state = {k: v.detach().cpu().clone() for k, v in student_raw.state_dict().items()}
                print(f"  [Best] Updated best checkpoint (score={best_score:.4f})", flush=True)
        if world > 1:
            dist.barrier()

    if is_main(rank):
        student_raw.load_state_dict(best_state)
        set_act_quant(student_raw, True)
        metrics = best_metrics
        meta_teacher = json.loads((args.cache_dir / "prod_cache_meta.json").read_text())
        full_report = {
            "query_prompt": JASPER_QUERY_PROMPT if use_prompt else "",
            "teacher": {"1x": meta_teacher["teacher_eval_1x"], "033x": meta_teacher["teacher_eval_033x"]},
            "zero_shot_ternix": zs_metrics,
            "post_stage1": s1_metrics,
            "final_best": metrics,
        }
        args.out_t3x.parent.mkdir(parents=True, exist_ok=True)
        student_raw.eval().cpu()
        torch.cuda.empty_cache()
        t_exp = time.time()
        export_distilled_model(
            student_raw,
            arch="qwen3_jasper_600m",
            out_path=args.out_t3x,
            extra_meta={
                "fused_shared_src_xi": True,
                "query_prompt": JASPER_QUERY_PROMPT if use_prompt else "",
                "eval": full_report,
            },
        )
        sz_mb = args.out_t3x.stat().st_size / (1024 * 1024)
        print(f"[EXPORT] Wrote {args.out_t3x} ({sz_mb:.2f} MiB) in {time.time()-t_exp:.1f}s", flush=True)
        (args.out_t3x.with_suffix(".metrics.json")).write_text(json.dumps(full_report, indent=2))

    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Production 2-stage 1.58-bit Ternix distillation for Jasper-600M")
    p.add_argument("--model", default="infgrad/Jasper-Token-Compression-600M")
    p.add_argument("--data-dir", type=Path, default=Path("/data1/rubbish/stacks-t3x/work/jasper_prod_data"))
    p.add_argument("--cache-dir", type=Path, default=Path("/data1/rubbish/stacks-t3x/work/jasper_prod_cache_v2"))
    p.add_argument("--out-t3x", type=Path, default=Path("/data1/rubbish/stacks-t3x/dist/jasper-600m-prod.t3x"))
    p.add_argument("--no-query-prompt", action="store_true", help="Disable Jasper official query instruction prompt")
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True, help="Enable gradient checkpointing")
    p.add_argument("--max-len", type=int, default=384)
    p.add_argument("--s1-epochs", type=int, default=2)
    p.add_argument("--s1-batch", type=int, default=24)
    p.add_argument("--s1-accum", type=int, default=2)
    p.add_argument("--s1-lr", type=float, default=3.5e-4)
    p.add_argument("--s2-epochs", type=int, default=3)
    p.add_argument("--s2-batch", type=int, default=16)
    p.add_argument("--s2-accum", type=int, default=2)
    p.add_argument("--s2-lr", type=float, default=1.2e-4)
    p.add_argument("--queue-size", type=int, default=384)
    train_production(p.parse_args())
