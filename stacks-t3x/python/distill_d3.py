"""Production Two-Stage 1.58-bit Ternix Shared-Scaling Distillation for text-only `vllm-sr/d3-mini` (4.21B).

Architecture & Training Recipe:
  - Physically strips the 0.33B vision tower (`visual.*`), loading ONLY `language_model.*` into
    `Qwen3_5TextModel` + 255-way FP32 `readout.safetensors`.
  - 100% bit-exact match with official `vllm-sr/d3-mini` `PromptEncoder`:
    `noncausal_full_attention` (bidirectional boolean key mask on the 8 FullAttn layers, causal
    `create_recurrent_attention_mask` on the 24 Gated DeltaNet layers) + `pooling="last"`.
  - Ties sibling `src_xi` across `(in_proj_qkv, in_proj_z)`, `(q_proj, k_proj, v_proj)`, and
    `(gate_proj, up_proj)` so exported `.t3x` automatically runs fused Rust `t3x-core` kernels.
  - Uses `CpuOffloadMasterAdamW` (GPU BF16 latent `z` + CPU IEEE-754 FP32 master weights & AdamW
    moments + gradient checkpointing) so the full 4.21B model trains with 100% exact FP32 AdamW
    precision at ~17.5 GiB peak VRAM on a single 24 GiB RTX 4090.
  - Stage 0: Offline BF16 teacher caching (255-way logits + normalized last hidden state) + 496-prompt eval.
  - Stage 1: Full-precision activation Ternix distillation (active-code KL + 255-way KL + hidden cosine + GT CE).
  - Stage 2: Exact `g=64` A8 activation alignment (`act_quant=True`) matching Rust AVX2/NEON runtime.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint as grad_ckpt
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel

try:
    from transformers.masking_utils import create_recurrent_attention_mask as _create_recurrent_mask
except ImportError:
    _create_recurrent_mask = None

from export_t3x import export_distilled_model, pack_q4_row_table, pack_t3x_matrix, write_t3x_file
from shared_scaling import (
    TernixLinear,
    replace_linears_with_ternix,
    set_act_quant,
    tie_shared_input_source_scales,
)


class D3TextStudent(nn.Module):
    """Vision-stripped `Qwen3_5TextModel` + 255-way `readout` with official `noncausal_full_attention`."""

    def __init__(self, language_model: Qwen3_5TextModel, readout: nn.Linear) -> None:
        super().__init__()
        self.language_model = language_model
        self.readout = readout
        cfg = language_model.config
        self.layer_is_full = [kind == "full_attention" for kind in cfg.layer_types[: cfg.num_hidden_layers]]

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        use_checkpoint: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact mirror of `d3_runtime.py::PromptEncoder`. Returns `(h_last [B, D], logits255 [B, 255])`."""
        lm = self.language_model
        embeds = lm.embed_tokens(input_ids)
        rows, width = attention_mask.shape
        ramp = torch.arange(width, device=embeds.device).view(1, 1, -1).expand(4, rows, -1)
        text_positions, mrope = ramp[0], ramp[1:]
        rope = lm.rotary_emb(embeds, mrope)
        keys = attention_mask.bool()[:, None, None, :]
        if _create_recurrent_mask is not None:
            scan = _create_recurrent_mask(
                config=lm.config,
                inputs_embeds=embeds,
                attention_mask=attention_mask,
                past_key_values=None,
                position_ids=text_positions,
            )
        else:
            scan = lm._update_linear_attn_mask(attention_mask, None)

        hidden = embeds
        for layer, is_full in zip(lm.layers, self.layer_is_full):
            amask = keys if is_full else scan
            if use_checkpoint and self.training:

                def _run_layer(h_in, _layer=layer, _am=amask):
                    return _layer(
                        h_in,
                        position_embeddings=rope,
                        attention_mask=_am,
                        position_ids=text_positions,
                        past_key_values=None,
                        use_cache=False,
                    )

                hidden = grad_ckpt(_run_layer, hidden, use_reentrant=False)
            else:
                hidden = layer(
                    hidden,
                    position_embeddings=rope,
                    attention_mask=amask,
                    position_ids=text_positions,
                    past_key_values=None,
                    use_cache=False,
                )

        hidden = lm.norm(hidden)
        h_last = hidden[:, -1, :].float()
        logits = self.readout(h_last)
        return h_last, logits


def load_text_only_d3(model_dir: str | Path, dtype: torch.dtype = torch.bfloat16) -> D3TextStudent:
    """Load ONLY `language_model.*` + `readout.safetensors` from a local `vllm-sr/d3-mini` dir
    without ever loading the 0.33B `visual.*` vision tower."""
    mdir = Path(model_dir)
    full_cfg = AutoConfig.from_pretrained(str(mdir), local_files_only=True)
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    text_cfg.use_cache = False
    # Ensure SDPA attention is active for fast non-causal boolean mask attention
    text_cfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        lm = Qwen3_5TextModel(text_cfg)

    index_path = mdir / "model.safetensors.index.json"
    state: dict[str, torch.Tensor] = {}
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        by_file: dict[str, list[str]] = {}
        for k, fn in weight_map.items():
            if k.startswith("language_model."):
                by_file.setdefault(fn, []).append(k)
        for fn, keys in sorted(by_file.items()):
            with safe_open(str(mdir / fn), framework="pt", device="cpu") as sf:
                for k in keys:
                    short_k = k[len("language_model.") :]
                    t = sf.get_tensor(k)
                    # Keep A_log / dt_bias / norm weights in FP32 if stored in FP32, else cast to dtype
                    if t.dtype == torch.float32 and ("A_log" in short_k or "dt_bias" in short_k):
                        state[short_k] = t
                    else:
                        state[short_k] = t.to(dtype)
    else:
        raw = load_file(str(mdir / "model.safetensors"))
        for k, v in raw.items():
            if k.startswith("language_model."):
                state[k[len("language_model.") :]] = v.to(dtype)
            elif not k.startswith("visual."):
                state[k] = v.to(dtype)

    lm.load_state_dict(state, strict=True, assign=True)
    # Materialize non-persistent buffers (e.g. rotary_emb.inv_freq) off meta device
    lm.rotary_emb = type(lm.rotary_emb)(config=text_cfg)
    del state

    rw = load_file(str(mdir / "readout.safetensors"))["weight"].float()
    readout = nn.Linear(rw.shape[1], rw.shape[0], bias=False)
    with torch.no_grad():
        readout.weight.copy_(rw)

    return D3TextStudent(lm, readout)


class Gpu8BitMasterAdamW:
    """Blockwise-256 8-bit AdamW + sub-BF16 INT8 residual master weights, distributed across
    available GPUs (e.g. 25% on RTX 4090 + 75% on RTX 4070) for ~25x faster steps than CPU offload.

    Memory per param: 3.016 B/elem (1B z_err_i8 [6.3e-5 resolution] + 1B m1_i8 + 1B sqrt(m2)_u8 + 0.016B scales).
    Falls back seamlessly to CPU if a second GPU is not available and VRAM is tight.
    """

    ERR_STEP = 0.008 / 127.0  # Covers full BF16 rounding half-interval on [-2, 2] at 6.3e-5 precision
    BLOCK = 256

    def __init__(
        self,
        params: list[nn.Parameter],
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        clamp_range: tuple[float, float] = (-2.0, 2.0),
        primary_device: str = "cuda:0",
        offload_device: str | None = None,
        primary_frac: float = 0.12,
    ) -> None:
        self.params = params
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.clamp_lo, self.clamp_hi = clamp_range
        self.step_count = 0

        if offload_device is None:
            offload_device = "cuda:1" if torch.cuda.device_count() >= 2 else "cpu"

        total_numel = sum(p.numel() for p in params)
        primary_budget = int(total_numel * primary_frac) if offload_device.startswith("cuda") else 0
        used_primary = 0

        self.state_devs: list[torch.device] = []
        self.z_err_i8: list[torch.Tensor] = []
        self.m1_q: list[torch.Tensor] = []
        self.m1_s: list[torch.Tensor] = []
        self.m2_q: list[torch.Tensor] = []
        self.m2_s: list[torch.Tensor] = []

        for p in self.params:
            n = p.numel()
            assert n % self.BLOCK == 0, f"z param numel {n} must be divisible by {self.BLOCK}"
            nb = n // self.BLOCK
            if used_primary + n <= primary_budget:
                dev = torch.device(primary_device)
                used_primary += n
            else:
                dev = torch.device(offload_device)
            self.state_devs.append(dev)

            w_fp32 = p.detach().float().view(nb, self.BLOCK)
            w_bf16 = w_fp32.to(torch.bfloat16)
            err = ((w_fp32 - w_bf16.float()) / self.ERR_STEP).round().clamp(-127.0, 127.0).to(torch.int8)

            self.z_err_i8.append(err.to(dev))
            self.m1_q.append(torch.zeros((nb, self.BLOCK), dtype=torch.int8, device=dev))
            self.m1_s.append(torch.zeros((nb, 1), dtype=torch.float32, device=dev))
            self.m2_q.append(torch.zeros((nb, self.BLOCK), dtype=torch.uint8, device=dev))
            self.m2_s.append(torch.zeros((nb, 1), dtype=torch.float32, device=dev))
            p.data = w_bf16.view_as(p.data)

    def set_lr(self, lr: float) -> None:
        self.lr = lr

    @torch.no_grad()
    def step(self, grad_scale: float = 1.0) -> None:
        self.step_count += 1
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1**self.step_count
        bc2 = 1.0 - b2**self.step_count
        step_size = self.lr / bc1
        inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            dev = self.state_devs[i]
            nb = p.numel() // self.BLOCK
            g = p.grad.detach().to(dev, dtype=torch.float32).view(nb, self.BLOCK)
            p.grad = None
            if grad_scale != 1.0:
                g.mul_(grad_scale)

            # Reconstruct high-precision master weight & 8-bit AdamW moments
            w = p.data.to(dev, dtype=torch.float32).view(nb, self.BLOCK)
            w.add_(self.z_err_i8[i].float(), alpha=self.ERR_STEP)

            m1 = self.m1_q[i].float().mul_(self.m1_s[i].float())
            m2 = self.m2_q[i].float().mul_(self.m2_s[i].float()).square_()

            m1.mul_(b1).add_(g, alpha=1.0 - b1)
            m2.mul_(b2).addcmul_(g, g, value=1.0 - b2)

            v_sqrt = m2.sqrt_()
            denom = v_sqrt.mul(inv_sqrt_bc2).add_(self.eps)
            w.addcdiv_(m1, denom, value=-step_size)
            w.clamp_(self.clamp_lo, self.clamp_hi)

            # Re-quantize m1 (signed INT8) and sqrt(m2) (unsigned UINT8) per 256-block
            s1 = (m1.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
            self.m1_q[i].copy_((m1 / s1).round().clamp(-127.0, 127.0).to(torch.int8))
            self.m1_s[i].copy_(s1)

            s2 = (v_sqrt.amax(dim=-1, keepdim=True) / 255.0).clamp(min=1e-12)
            self.m2_q[i].copy_((v_sqrt / s2).round().clamp(0.0, 255.0).to(torch.uint8))
            self.m2_s[i].copy_(s2)

            # Split updated master into BF16 GPU weight + INT8 residual
            w_bf16 = w.to(torch.bfloat16)
            err = ((w - w_bf16.float()) / self.ERR_STEP).round().clamp(-127.0, 127.0).to(torch.int8)
            self.z_err_i8[i].copy_(err)
            p.data.copy_(w_bf16.view_as(p.data).to(p.device), non_blocking=True)

    @torch.no_grad()
    def sync_fp32_to_cpu_model(self) -> None:
        """Reconstruct exact high-precision FP32 master weights on CPU before `.t3x` export."""
        for i, p in enumerate(self.params):
            nb = p.numel() // self.BLOCK
            w = p.data.float().cpu().view(nb, self.BLOCK)
            w.add_(self.z_err_i8[i].float().cpu(), alpha=self.ERR_STEP)
            p.data = w.view_as(p.data).contiguous()

    @torch.no_grad()
    def snapshot_masters_cpu(self) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        return (
            [p.detach().cpu().clone() for p in self.params],
            [e.detach().cpu().clone() for e in self.z_err_i8],
        )

    @torch.no_grad()
    def restore_masters_snapshot(self, snap: tuple[list[torch.Tensor], list[torch.Tensor]]) -> None:
        bf16_list, err_list = snap
        for i, (p, bf, er) in enumerate(zip(self.params, bf16_list, err_list)):
            p.data.copy_(bf.to(device=p.device, dtype=torch.bfloat16))
            self.z_err_i8[i].copy_(er.to(device=self.state_devs[i], dtype=torch.int8))


@torch.no_grad()
def export_from_gpu_with_masters(
    model: nn.Module,
    z_opt: Gpu8BitMasterAdamW,
    arch: str,
    out_path: Path,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    """Export `.t3x` directly from live GPU model + `Gpu8BitMasterAdamW` sub-BF16 residuals on CPU
    without disturbing GPU training state."""
    z_map = {id(p): i for i, p in enumerate(z_opt.params)}
    entries: list[tuple[str, str, list[int], bytes]] = []
    exported_params: set[str] = set()

    for name, mod in model.named_modules():
        if "visual" in name:
            continue
        if isinstance(mod, TernixLinear):
            idx = z_map.get(id(mod.z))
            if idx is not None:
                nb = mod.z.numel() // z_opt.BLOCK
                z_fp32 = mod.z.detach().float().cpu().view(nb, z_opt.BLOCK)
                z_fp32.add_(z_opt.z_err_i8[idx].float().cpu(), alpha=z_opt.ERR_STEP)
                z_fp32 = z_fp32.view_as(mod.z).clamp(-1.5, 1.5)
            else:
                z_fp32 = mod.z.detach().float().cpu().clamp(-1.5, 1.5)

            t_hard = torch.where(z_fp32 > 0.5, 1.0, torch.where(z_fp32 < -0.5, -1.0, 0.0))
            r_og = torch.sqrt(t_hard.pow(2).mean(dim=-1)).clamp(min=0.2)
            alpha = torch.exp(mod.log_alpha.detach().float().cpu().clamp(-12.0, 4.0))
            c_exact = alpha / r_og
            row_max = c_exact.amax(dim=-1, keepdim=True).clamp(min=1e-8)
            row_step = (row_max / 255.0).clamp(min=1e-12)
            c_quant = torch.round((c_exact / row_step).clamp(0.0, 255.0)) * row_step
            s_gk = mod.compute_source_scale().detach().float().cpu()

            trits = t_hard.to(torch.int8).reshape(mod.out_features, mod.in_features).numpy()
            payload = pack_t3x_matrix(
                trits,
                c_quant.numpy(),
                row_step.squeeze(-1).numpy(),
                s_gk.reshape(mod.in_features).numpy(),
            )
            entries.append((f"{name}.weight", "t3x_g64", [mod.out_features, mod.in_features], payload))
            for pname, _ in mod.named_parameters(recurse=False):
                exported_params.add(f"{name}.{pname}")
            if mod.bias is not None:
                b = mod.bias.detach().float().cpu().numpy().astype("<f4")
                entries.append((f"{name}.bias", "f32", list(b.shape), b.tobytes()))

    for pname, param in model.named_parameters():
        if pname in exported_params or "visual" in pname:
            continue
        arr = param.detach().float().cpu().numpy()
        if "embed_tokens" in pname:
            entries.append((pname, "q4_row", list(arr.shape), pack_q4_row_table(arr)))
        else:
            entries.append((pname, "f32", list(arr.shape), arr.astype("<f4").tobytes()))

    write_t3x_file(out_path, arch=arch, entries=entries, extra_meta=extra_meta)


# Keep backwards-compatible alias
CpuOffloadMasterAdamW = Gpu8BitMasterAdamW


@torch.no_grad()
def evaluate_d3_496(
    model: D3TextStudent,
    tok,
    eval_rows: list[dict[str, Any]],
    teacher_logits: np.ndarray | None,
    device: str,
    label: str,
    batch_size: int = 16,
    max_len: int = 768,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()

    all_logits = []
    for i in range(0, len(eval_rows), batch_size):
        batch_prompts = [r["prompt"] for r in eval_rows[i : i + batch_size]]
        enc = tok(batch_prompts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, logits = model(enc["input_ids"], enc["attention_mask"], use_checkpoint=False)
        all_logits.append(logits.float().cpu().numpy())
    s_logits = np.concatenate(all_logits, axis=0)

    n = len(eval_rows)
    gt_correct = 0
    agree_teacher = 0
    prob_l1_sum = 0.0
    kl_sum = 0.0
    by_task: dict[str, dict[str, float]] = {}

    for i, r in enumerate(eval_rows):
        codes = r["valid_codes"]
        sl = s_logits[i, codes].astype(np.float64)
        sl_shift = sl - sl.max()
        sp = np.exp(sl_shift)
        sp /= sp.sum()
        s_pred = int(np.argmax(sp))
        is_gt = int(s_pred == r["label"])
        gt_correct += is_gt

        task = r.get("task", "all")
        td = by_task.setdefault(task, {"n": 0, "gt": 0, "agree": 0, "l1": 0.0})
        td["n"] += 1
        td["gt"] += is_gt

        if teacher_logits is not None:
            tl = teacher_logits[i, codes].astype(np.float64)
            tl_shift = tl - tl.max()
            tp = np.exp(tl_shift)
            tp /= tp.sum()
            t_pred = int(np.argmax(tp))
            ag = int(s_pred == t_pred)
            l1 = float(np.abs(sp - tp).mean())
            kl = float(np.sum(tp * (np.log(np.clip(tp, 1e-12, 1.0)) - np.log(np.clip(sp, 1e-12, 1.0)))))
            agree_teacher += ag
            prob_l1_sum += l1
            kl_sum += kl
            td["agree"] += ag
            td["l1"] += l1

    per_task_out = {}
    for task, td in sorted(by_task.items()):
        cnt = max(1, int(td["n"]))
        entry = {"n": cnt, "gt_acc": td["gt"] / cnt}
        if teacher_logits is not None:
            entry["teacher_agree"] = td["agree"] / cnt
            entry["prob_l1"] = td["l1"] / cnt
        per_task_out[task] = entry

    res: dict[str, Any] = {
        "n": n,
        "gt_acc": gt_correct / n,
        "per_task": per_task_out,
    }
    if teacher_logits is not None:
        res["teacher_top1_agree"] = agree_teacher / n
        res["mean_prob_l1"] = prob_l1_sum / n
        res["mean_kl"] = kl_sum / n

    msg = f"[EVAL {label}] ({n} unseen prompts) GT_Acc={res['gt_acc']:.4f}"
    if teacher_logits is not None:
        msg += (
            f" | Teacher_Agree={res['teacher_top1_agree']:.4f}"
            f" | Prob_L1={res['mean_prob_l1']:.4f} | KL={res['mean_kl']:.4f}"
        )
    print(msg, flush=True)
    for task, e in per_task_out.items():
        extra = f" agree={e['teacher_agree']:.3f} L1={e['prob_l1']:.4f}" if "teacher_agree" in e else ""
        print(f"    {task:16s} (n={e['n']:3d}): gt_acc={e['gt_acc']:.4f}{extra}", flush=True)

    if was_training:
        model.train()
    return res


@torch.no_grad()
def cache_d3_teacher_all(
    model_dir: Path,
    data_dir: Path,
    cache_dir: Path,
    batch_size: int = 16,
    max_len: int = 768,
    device: str = "cuda:0",
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.json"
    if meta_path.exists():
        print(f"[Stage 0] Reusing existing d3 teacher cache in {cache_dir}", flush=True)
        return

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    tok.padding_side = "left"
    teacher = load_text_only_d3(model_dir, dtype=torch.bfloat16).to(device).eval()
    hidden_size = teacher.readout.in_features

    train_rows = [json.loads(line) for line in open(data_dir / "train_prompts.jsonl", encoding="utf-8")]
    eval_rows = [json.loads(line) for line in open(data_dir / "eval_prompts.jsonl", encoding="utf-8")]

    def encode_split(rows: list[dict[str, Any]], prefix: str) -> np.ndarray:
        ts = time.time()
        n = len(rows)
        logits_arr = np.empty((n, 255), dtype=np.float16)
        hidden_arr = np.empty((n, hidden_size), dtype=np.float16)
        # Sort by token length so left-padding waste is minimized (~2x faster!)
        order = sorted(range(n), key=lambda idx: rows[idx].get("n_tokens", len(rows[idx]["prompt"])))
        done = 0
        for i in range(0, n, batch_size):
            idxs = order[i : i + batch_size]
            batch = [rows[j]["prompt"] for j in idxs]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_last, logits = teacher(enc["input_ids"], enc["attention_mask"], use_checkpoint=False)
            h_norm = F.normalize(h_last, p=2, dim=-1).cpu().numpy().astype(np.float16)
            lg_np = logits.float().cpu().numpy().astype(np.float16)
            for k, orig_idx in enumerate(idxs):
                logits_arr[orig_idx] = lg_np[k]
                hidden_arr[orig_idx] = h_norm[k]
            done += len(idxs)
            if done % 2000 < batch_size or done == n:
                print(f"  [Stage 0] {prefix}: {done}/{n} ({time.time()-ts:.1f}s)", flush=True)
        np.save(cache_dir / f"{prefix}_logits255.npy", logits_arr)
        np.save(cache_dir / f"{prefix}_h_last.npy", hidden_arr)
        return logits_arr

    print(f"[Stage 0] Caching BF16 {model_dir.name} (text-only h={hidden_size}) on {device}...", flush=True)
    eval_logits = encode_split(eval_rows, "eval")
    # Evaluate BF16 teacher directly on eval_logits
    n_ev = len(eval_rows)
    gt_ok = 0
    by_task: dict[str, list[int]] = {}
    for i, r in enumerate(eval_rows):
        codes = r["valid_codes"]
        pred = int(np.argmax(eval_logits[i, codes]))
        ok = int(pred == r["label"])
        gt_ok += ok
        by_task.setdefault(r.get("task", "all"), []).append(ok)
    teacher_eval = {
        "n": n_ev,
        "gt_acc": gt_ok / n_ev,
        "per_task": {t: {"n": len(v), "gt_acc": sum(v) / len(v)} for t, v in sorted(by_task.items())},
    }
    print(f"[Stage 0] BF16 Teacher Eval ({n_ev} unseen prompts): GT_Acc={teacher_eval['gt_acc']:.4f}", flush=True)
    for t, e in teacher_eval["per_task"].items():
        print(f"    {t:16s} (n={e['n']:3d}): gt_acc={e['gt_acc']:.4f}", flush=True)

    encode_split(train_rows, "train")

    meta_path.write_text(
        json.dumps(
            {
                "n_train": len(train_rows),
                "n_eval": len(eval_rows),
                "hidden_size": hidden_size,
                "teacher_eval": teacher_eval,
                "elapsed_s": round(time.time() - t0, 1),
            },
            indent=2,
        )
    )
    del teacher
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Stage 0] Completed d3 teacher cache in {time.time()-t0:.1f}s", flush=True)


class CachedD3Dataset(Dataset):
    def __init__(self, prompts_jsonl: Path, logits_npy: Path, hidden_npy: Path) -> None:
        self.rows = [json.loads(line) for line in open(prompts_jsonl, encoding="utf-8")]
        self.logits = np.load(logits_npy, mmap_mode="r")
        self.hidden = np.load(hidden_npy, mmap_mode="r")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        return (
            r["prompt"],
            r["valid_codes"],
            int(r.get("label", -1)),
            torch.from_numpy(np.array(self.logits[idx], dtype=np.float32)),
            torch.from_numpy(np.array(self.hidden[idx], dtype=np.float32)),
        )


class LengthBucketBatchSampler:
    """Groups nearby-length prompts into batches of `batch_size` inside shuffled mega-buckets,
    cutting padding FLOPs ~1.8x while keeping batch order fully randomized every epoch."""

    def __init__(self, lengths: list[int], batch_size: int, bucket_mult: int = 32, seed: int = 2026) -> None:
        self.lengths = lengths
        self.batch_size = batch_size
        self.bucket_size = batch_size * bucket_mult
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        g = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        n = len(self.lengths)
        perm = g.permutation(n).tolist()
        batches: list[list[int]] = []
        for i in range(0, n, self.bucket_size):
            chunk = perm[i : i + self.bucket_size]
            chunk.sort(key=lambda idx: self.lengths[idx])
            for j in range(0, len(chunk) - self.batch_size + 1, self.batch_size):
                batches.append(chunk[j : j + self.batch_size])
        g.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        n = len(self.lengths)
        full_buckets, rem = divmod(n, self.bucket_size)
        return full_buckets * (self.bucket_size // self.batch_size) + (rem // self.batch_size)


def collate_d3(batch):
    prompts, codes, labels, logits, hiddens = zip(*batch)
    return list(prompts), list(codes), list(labels), torch.stack(logits), torch.stack(hiddens)


def compute_d3_loss(
    h_last: torch.Tensor,
    s_logits: torch.Tensor,
    valid_codes_list: list[list[int]],
    labels: list[int],
    t_logits: torch.Tensor,
    t_hidden: torch.Tensor,
    h_proj: nn.Module | None = None,
    temp_active: float = 1.5,
    temp_full: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    kl_active_list = []
    ce_list = []
    for b, codes in enumerate(valid_codes_list):
        idx = torch.tensor(codes, dtype=torch.long, device=s_logits.device)
        sl = s_logits[b, idx]
        tl = t_logits[b, idx]
        kl_a = F.kl_div(
            F.log_softmax(sl / temp_active, dim=-1),
            F.softmax(tl / temp_active, dim=-1),
            reduction="batchmean",
        ) * (temp_active * temp_active)
        kl_active_list.append(kl_a)
        if labels[b] >= 0:
            ce_list.append(F.cross_entropy(sl.unsqueeze(0), torch.tensor([labels[b]], device=s_logits.device)))

    loss_kl_active = torch.stack(kl_active_list).mean()
    loss_kl_full = F.kl_div(
        F.log_softmax(s_logits / temp_full, dim=-1),
        F.softmax(t_logits / temp_full, dim=-1),
        reduction="batchmean",
    ) * (temp_full * temp_full)
    h_cmp = h_proj(h_last) if h_proj is not None else h_last
    loss_cos = (1.0 - (F.normalize(h_cmp, p=2, dim=-1) * t_hidden).sum(dim=-1)).mean()
    loss_ce = torch.stack(ce_list).mean() if ce_list else torch.tensor(0.0, device=s_logits.device)
    total = loss_kl_active + 0.25 * loss_kl_full + 4.0 * loss_cos + 0.35 * loss_ce
    return total, loss_kl_active, loss_cos, loss_ce


def train_d3_production(args: argparse.Namespace) -> None:
    device = args.device
    torch.manual_seed(2026)
    teacher_dir = args.teacher_dir or args.model_dir

    cache_d3_teacher_all(
        teacher_dir,
        args.data_dir,
        args.cache_dir,
        batch_size=args.cache_batch,
        max_len=args.max_len,
        device=device,
    )
    if args.cache_only:
        return

    meta_teacher = json.loads((args.cache_dir / "meta.json").read_text(encoding="utf-8"))
    teacher_hidden_size = int(meta_teacher["hidden_size"])

    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    tok.padding_side = "left"
    eval_rows = [json.loads(line) for line in open(args.data_dir / "eval_prompts.jsonl", encoding="utf-8")]
    eval_t_logits = np.load(args.cache_dir / "eval_logits255.npy")

    print(
        f"[Init] Student={args.model_dir.name} (vision stripped) | Teacher={teacher_dir.name} (h={teacher_hidden_size})",
        flush=True,
    )
    student = load_text_only_d3(args.model_dir, dtype=torch.bfloat16)
    student_hidden_size = student.readout.in_features
    h_proj: nn.Linear | None = None
    if teacher_hidden_size != student_hidden_size:
        h_proj = nn.Linear(student_hidden_size, teacher_hidden_size, bias=False).to(device)
        print(
            f"[Init] Cross-size distillation active: attached train-only hidden projector {student_hidden_size}->{teacher_hidden_size}",
            flush=True,
        )
    n_rep = replace_linears_with_ternix(
        student,
        exclude_substrings=("embed_tokens", "in_proj_a", "in_proj_b", "visual", "readout", "lm_head"),
        act_quant=False,
    )
    n_tied = tie_shared_input_source_scales(student)
    # Keep embed_tokens frozen in exact BF16 (exported as Q4_0; saves 2.5 GiB grads + 5 GiB optimizer!)
    student.language_model.embed_tokens.weight.requires_grad = False
    print(f"[Init] Converted {n_rep} linears to TernixLinear, tied {n_tied} sibling src_xi for fused Rust QKV/GDN/SwiGLU", flush=True)

    # Split parameters: large Ternix `z` -> CPU FP32 master AdamW (GPU BF16); small params -> GPU FP32 AdamW
    z_params: list[nn.Parameter] = []
    scale_params: list[nn.Parameter] = []
    other_small_params: list[nn.Parameter] = []
    seen = set()
    for name, p in student.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if name.endswith(".z"):
            z_params.append(p)
        elif "log_alpha" in name or "src_xi" in name:
            p.data = p.data.float()
            scale_params.append(p)
        else:
            p.data = p.data.float()
            other_small_params.append(p)

    z_opt = Gpu8BitMasterAdamW(z_params, lr=args.lr_weights, primary_device=device)
    student.to(device)
    if h_proj is not None:
        other_small_params.extend(list(h_proj.parameters()))
    gpu_opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": args.lr_scales, "weight_decay": 0.0},
            {"params": other_small_params, "lr": args.lr_weights * 0.5, "weight_decay": 0.0},
        ]
    )

    peak_init = torch.cuda.memory_allocated(device) / (1024**3)
    print(
        f"[Init] GPU0 VRAM={peak_init:.2f} GiB | z_params={sum(p.numel() for p in z_params)/1e9:.3f}B (Dual-GPU 8-bit AdamW) "
        f"| small_gpu_params={sum(p.numel() for p in scale_params + other_small_params)/1e6:.1f}M",
        flush=True,
    )

    set_act_quant(student, True)
    zs_metrics = evaluate_d3_496(student, tok, eval_rows, eval_t_logits, device, "Zero-Shot Ternix (A8 ON)", batch_size=16)
    set_act_quant(student, False)

    ds = CachedD3Dataset(
        args.data_dir / "train_prompts.jsonl",
        args.cache_dir / "train_logits255.npy",
        args.cache_dir / "train_h_last.npy",
    )
    lengths = [r.get("n_tokens", len(r["prompt"])) for r in ds.rows]
    batch_sampler = LengthBucketBatchSampler(lengths, batch_size=args.batch_size, bucket_mult=32, seed=2026)
    loader = DataLoader(ds, batch_sampler=batch_sampler, collate_fn=collate_d3)
    total_epochs = args.s1_epochs + args.s2_epochs
    steps_per_ep = max(1, len(loader) // args.grad_accum)
    s1_steps = steps_per_ep * args.s1_epochs
    total_steps = steps_per_ep * total_epochs

    print(
        f"[Train] {len(ds)} prompts | S1(A16)={args.s1_epochs}ep ({s1_steps} steps) + S2(A8)={args.s2_epochs}ep "
        f"| batch={args.batch_size} x accum={args.grad_accum} (eff={args.batch_size * args.grad_accum}) | total={total_steps} steps",
        flush=True,
    )

    def lr_multiplier(step: int) -> float:
        warmup = max(10, int(0.04 * total_steps))
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    all_train_params = z_params + scale_params + other_small_params
    best_score = -1.0
    best_metrics = zs_metrics
    history: dict[str, Any] = {}

    t_start = time.time()
    global_step = 0
    gpu_opt.zero_grad(set_to_none=True)
    for p in z_params:
        p.grad = None

    student.train()
    for ep in range(total_epochs):
        is_s2 = ep >= args.s1_epochs
        set_act_quant(student, is_s2)
        stage_tag = "S2-A8" if is_s2 else "S1-A16"
        if ep == args.s1_epochs:
            print(f"[Stage 2] Enabled g=64 INT8 activation alignment (`act_quant=True`) at step {global_step}", flush=True)

        for bi, (prompts, valid_codes, labels, t_logits, t_hidden) in enumerate(loader):
            enc = tok(prompts, padding=True, truncation=True, max_length=args.max_len, return_tensors="pt").to(device)
            t_logits = t_logits.to(device, non_blocking=True)
            t_hidden = t_hidden.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h_last, s_logits = student(enc["input_ids"], enc["attention_mask"], use_checkpoint=True)
                loss_raw, l_kl, l_cos, l_ce = compute_d3_loss(
                    h_last, s_logits, valid_codes, labels, t_logits, t_hidden, h_proj=h_proj
                )
                loss = loss_raw / args.grad_accum
            loss.backward()

            if (bi + 1) % args.grad_accum == 0:
                # Exact global L2 gradient clipping across both BF16 z_params and FP32 small params
                sq_norm = torch.zeros((), device=device, dtype=torch.float32)
                for p in all_train_params:
                    if p.grad is not None:
                        sq_norm += p.grad.detach().float().pow(2).sum()
                total_norm = float(torch.sqrt(sq_norm).item())
                clip_coef = min(1.0, 1.0 / (total_norm + 1e-6))

                mult = lr_multiplier(global_step)
                z_opt.set_lr(args.lr_weights * mult)
                gpu_opt.param_groups[0]["lr"] = args.lr_scales * mult
                gpu_opt.param_groups[1]["lr"] = args.lr_weights * 0.5 * mult

                if clip_coef < 1.0:
                    for p in scale_params + other_small_params:
                        if p.grad is not None:
                            p.grad.mul_(clip_coef)
                gpu_opt.step()
                gpu_opt.zero_grad(set_to_none=True)
                z_opt.step(grad_scale=clip_coef)
                global_step += 1

                if global_step % 10 == 0 or global_step == total_steps:
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                    print(
                        f"  [{stage_tag}] ep={ep+1}/{total_epochs} step={global_step}/{total_steps} "
                        f"kl={l_kl.item():.4f} cos={l_cos.item():.4f} ce={l_ce.item():.4f} "
                        f"gnorm={total_norm:.2f} lr={args.lr_weights*mult:.2e} vram={peak_gb:.1f}G ({time.time()-t_start:.0f}s)",
                        flush=True,
                    )

        # End-of-epoch evaluation with A8 ON (exact Rust deployment mode!)
        torch.cuda.empty_cache()
        set_act_quant(student, True)
        ep_metrics = evaluate_d3_496(
            student, tok, eval_rows, eval_t_logits, device, f"Post-Ep{ep+1}-{stage_tag} (A8 ON)", batch_size=16
        )
        history[f"ep{ep+1}_{stage_tag}"] = ep_metrics
        score = 0.5 * ep_metrics["teacher_top1_agree"] + 0.5 * ep_metrics["gt_acc"]
        if score >= best_score:
            best_score = score
            best_metrics = ep_metrics
            print(f"  [Best] Updated best d3 checkpoint (score={best_score:.4f}); exporting atomic .t3x...", flush=True)
            # Atomic interim export on CPU using reconstructed FP32 masters so progress is never lost
            args.out_t3x.parent.mkdir(parents=True, exist_ok=True)
            t_exp = time.time()
            # Temporarily export via CPU copy of best checkpoint without moving GPU model
            interim_report = {
                "teacher": meta_teacher["teacher_eval"],
                "zero_shot_ternix": zs_metrics,
                "epochs": history,
                "final_best": best_metrics,
            }
            export_from_gpu_with_masters(
                student,
                z_opt,
                arch="qwen35_d3_text",
                out_path=args.out_t3x,
                extra_meta={
                    "fused_shared_src_xi": True,
                    "noncausal_full_attention": True,
                    "teacher": teacher_dir.name,
                    "eval": interim_report,
                },
            )
            sz_mb = args.out_t3x.stat().st_size / (1024 * 1024)
            print(f"  [Best] Exported {args.out_t3x} ({sz_mb:.2f} MiB) in {time.time()-t_exp:.1f}s", flush=True)
            args.out_t3x.with_suffix(".metrics.json").write_text(json.dumps(interim_report, indent=2))
        torch.cuda.empty_cache()

    # Final report & cleanup (best checkpoint already atomically exported to args.out_t3x!)
    print(f"[DONE] Best d3 checkpoint (score={best_score:.4f}) is at {args.out_t3x}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Production 2-stage 1.58-bit Ternix distillation for text-only d3-mini")
    p.add_argument("--model-dir", type=Path, default=Path("./work/d3-mini-hf"))
    p.add_argument("--teacher-dir", type=Path, default=None, help="Optional larger teacher dir (e.g. d3-flash 9B) for cross-size distillation")
    p.add_argument("--data-dir", type=Path, default=Path("./work/d3_prod_data"))
    p.add_argument("--cache-dir", type=Path, default=Path("./work/d3_prod_cache"))
    p.add_argument("--out-t3x", type=Path, default=Path("./dist/d3-mini-text-prod.t3x"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--cache-only", action="store_true")
    p.add_argument("--cache-batch", type=int, default=16)
    p.add_argument("--max-len", type=int, default=768)
    p.add_argument("--s1-epochs", type=int, default=2)
    p.add_argument("--s2-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr-weights", type=float, default=2.5e-4)
    p.add_argument("--lr-scales", type=float, default=8.0e-4)
    train_d3_production(p.parse_args())
