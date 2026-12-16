"""Ternix Shared-Scaling 1.58-bit Linear Layer (arXiv:2611.36480 §III-A2).

Mathematically bit-aligned with `crates/t3x-core/src/format.rs` and `kernels.rs`:
  r_og = max(sqrt(mean(T_og^2)), 0.2)
  c_og = alpha_tilde_og / r_og
  W_hat_ogk = c_og * T_ogk * s_tilde_gk

Zero architecture surgery (no SubLN required), compatible with both Qwen3 (Jasper-600M)
and Qwen3.5 hybrid Gated DeltaNet (d3-mini / QEV-2B).
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

GROUP_SIZE = 64


def _helmert_basis(k: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Fixed orthonormal Helmert contrast matrix H of shape [k, k - 1] with zero column sums."""
    h = torch.zeros(k, k - 1, dtype=dtype)
    for j in range(k - 1):
        val = 1.0 / math.sqrt((j + 1) * (j + 2))
        h[: j + 1, j] = val
        h[j + 1, j] = -(j + 1) * val
    return h


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def _quantize_scale_u8(v: torch.Tensor, shared_max: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode positive scales v into [0, 255] * step where step = shared_max / 255.0 (STE)."""
    step = (shared_max / 255.0).clamp(min=1e-12)
    q_real = (v / step).clamp(0.0, 255.0)
    q = _ste_round(q_real)
    return q * step, step


class _Group64ActQuantSTE(torch.autograd.Function):
    """Memory-optimal exact mirror of Rust `quantize_group64_transposed` (per-token, per-group-64
    absmax INT8) with pure Straight-Through Estimator backward (saves ZERO FP32 intermediates!)."""

    @staticmethod
    def forward(ctx, x_scaled: torch.Tensor, num_groups: int, group_size: int) -> torch.Tensor:
        orig_dtype = x_scaled.dtype
        orig_shape = x_scaled.shape
        xg = x_scaled.float().view(-1, num_groups, group_size)
        gamma = (xg.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-12)
        q = torch.round((xg / gamma).clamp(-127.0, 127.0))
        return (q * gamma).view(orig_shape).to(orig_dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return grad_output, None, None


class TernixLinear(nn.Module):
    """Drop-in replacement for nn.Linear with joint learnable ternary connections,
    per-group magnitudes alpha_og, and output-shared input source scales s_gk (K = 64)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = GROUP_SIZE,
        act_quant: bool = False,
    ) -> None:
        super().__init__()
        if in_features % group_size != 0:
            raise ValueError(f"in_features ({in_features}) must be divisible by group_size ({group_size})")
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.num_groups = in_features // group_size
        self.act_quant = act_quant

        # Continuous latent connection weights z in [-1.5, 1.5]
        self.z = nn.Parameter(torch.empty(out_features, self.num_groups, group_size))
        # Log group magnitudes a_og -> alpha_og = exp(a_og)
        self.log_alpha = nn.Parameter(torch.zeros(out_features, self.num_groups))
        # Learnable Helmert coordinates xi_g for zero-mean log source scales (shared across all O rows)
        self.src_xi = nn.Parameter(torch.zeros(self.num_groups, group_size - 1))
        self.register_buffer("helmert", _helmert_basis(group_size), persistent=False)

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_linear(cls, lin: nn.Linear, group_size: int = GROUP_SIZE, act_quant: bool = False) -> "TernixLinear":
        """Initialize TernixLinear from a pretrained FP16/BF16 nn.Linear per Ternix §III-A3."""
        mod = cls(
            in_features=lin.in_features,
            out_features=lin.out_features,
            bias=lin.bias is not None,
            group_size=group_size,
            act_quant=act_quant,
        ).to(device=lin.weight.device, dtype=torch.float32)

        with torch.no_grad():
            w = lin.weight.detach().float().view(lin.out_features, mod.num_groups, group_size)
            rms = torch.sqrt(w.pow(2).mean(dim=-1, keepdim=True)).clamp(min=1e-8)
            z_init = (w / (1.4 * rms)).clamp(-1.5, 1.5)
            t_init = torch.where(z_init > 0.5, 1.0, torch.where(z_init < -0.5, -1.0, 0.0))
            r_og = torch.sqrt(t_init.pow(2).mean(dim=-1)).clamp(min=0.2)
            nnz = t_init.abs().sum(dim=-1).clamp(min=1.0)
            c_ls = ((w * t_init).sum(dim=-1) / nnz).clamp(min=1e-6)
            alpha_init = (c_ls * r_og).clamp(min=1e-6)

            mod.z.copy_(z_init)
            mod.log_alpha.copy_(torch.log(alpha_init))
            mod.src_xi.zero_()
            if lin.bias is not None and mod.bias is not None:
                mod.bias.copy_(lin.bias.detach().float())
        return mod

    def compute_source_scale(self) -> torch.Tensor:
        """Unit-RMS input source scales s_gk of shape [G, K] (Eq. 2 of Ternix)."""
        # h_g = xi_g @ H^T -> shape [G, K]
        h = F.linear(self.src_xi, self.helmert)
        exp_h = torch.exp(h.clamp(-6.0, 6.0))
        denom = torch.sqrt(torch.mean(exp_h.pow(2), dim=-1, keepdim=True)).clamp(min=1e-8)
        return exp_h / denom

    def compute_ternary_and_c(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (T_ste [O, G, K], c_quant [O, G], row_scale [O], s_gk [G, K])."""
        z_clipped = self.z.clamp(-1.5, 1.5)
        with torch.no_grad():
            pos = z_clipped > 0.5
            neg = z_clipped < -0.5
            t_hard = pos.to(z_clipped.dtype) - neg.to(z_clipped.dtype)
            r_og = torch.sqrt((pos | neg).sum(dim=-1, dtype=torch.float32) * (1.0 / self.group_size)).clamp(min=0.2)
        t_ste = z_clipped + (t_hard - z_clipped).detach()

        alpha = torch.exp(self.log_alpha.clamp(-12.0, 4.0))
        c_exact = alpha / r_og

        # Per-output-row shared max matches Rust T3xMatrix row_scale[o] * c_q[o, g]
        row_max = c_exact.detach().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        c_quant, row_step = _quantize_scale_u8(c_exact, row_max)
        s_gk = self.compute_source_scale()
        return t_ste, c_quant, row_step.squeeze(-1), s_gk

    def _quantize_act_group64(self, x_scaled: torch.Tensor) -> torch.Tensor:
        """Exact mirror of Rust `quantize_group64_transposed`: per-token, per-group-64 absmax INT8."""
        return _Group64ActQuantSTE.apply(x_scaled, self.num_groups, self.group_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        t_ste, c_quant, _, s_gk = self.compute_ternary_and_c()
        s_flat = s_gk.reshape(self.in_features)

        if self.act_quant:
            # Multiply in orig_dtype (BF16 under autocast) or FP32 when x is FP32; STE saves zero FP32 temps
            x_in = self._quantize_act_group64(x * s_flat.to(orig_dtype))
        else:
            x_in = x * s_flat.to(orig_dtype)

        # Keep large [O, G, K] scaling in `orig_dtype` (BF16 under autocast) to avoid 4x FP32 HBM traffic
        w_eff = (c_quant.to(orig_dtype).unsqueeze(-1) * t_ste.to(orig_dtype)).reshape(
            self.out_features, self.in_features
        )
        return F.linear(x_in, w_eff, self.bias.to(orig_dtype) if self.bias is not None else None)

    @torch.no_grad()
    def export_components(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Export exact (trits_i8 [O, I], c_exact [O, G], row_scale [O], source_scale [I])."""
        t_ste, c_quant, row_scale, s_gk = self.compute_ternary_and_c()
        trits = t_ste.round().clamp(-1, 1).to(torch.int8).reshape(self.out_features, self.in_features).cpu()
        return trits, c_quant.float().cpu(), row_scale.float().cpu(), s_gk.reshape(self.in_features).float().cpu()


def replace_linears_with_ternix(
    module: nn.Module,
    exclude_substrings: Iterable[str] = (
        "embed_tokens",
        "linear_1",
        "readout",
        "in_proj_a",
        "in_proj_b",
        "visual",
        "lm_head",
    ),
    group_size: int = GROUP_SIZE,
    act_quant: bool = False,
    prefix: str = "",
) -> int:
    """Recursively replace eligible nn.Linear layers with TernixLinear in place."""
    replaced = 0
    excl = tuple(exclude_substrings)
    for name, child in list(module.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        if any(tok in full for tok in excl):
            continue
        if isinstance(child, nn.Linear) and child.in_features % group_size == 0 and child.in_features >= group_size:
            setattr(module, name, TernixLinear.from_linear(child, group_size=group_size, act_quant=act_quant))
            replaced += 1
        else:
            replaced += replace_linears_with_ternix(
                child, exclude_substrings=excl, group_size=group_size, act_quant=act_quant, prefix=full
            )
    return replaced


def set_act_quant(module: nn.Module, enabled: bool) -> None:
    """Toggle g=64 source-scaled INT8 activation fake-quantization across all TernixLinear layers."""
    for m in module.modules():
        if isinstance(m, TernixLinear):
            m.act_quant = enabled


def tie_shared_input_source_scales(module: nn.Module) -> int:
    """Share one learnable Helmert `src_xi` across sibling projections that read the exact same input
    (`q_proj`/`k_proj`/`v_proj`, `gate_proj`/`up_proj`, and Qwen3.5 `in_proj_qkv`/`in_proj_z`).
    Enables zero-overhead QKV, GDN-QKVZ, and fused Gate+Up SwiGLU execution in Rust `t3x-core`."""
    tied = 0
    sibling_groups = (
        ("q_proj", "k_proj", "v_proj"),
        ("gate_proj", "up_proj"),
        ("in_proj_qkv", "in_proj_z"),
    )
    for m in module.modules():
        for grp in sibling_groups:
            mods = [getattr(m, attr, None) for attr in grp]
            if all(isinstance(x, TernixLinear) for x in mods):
                anchor = mods[0]
                if all(x.in_features == anchor.in_features for x in mods[1:]):
                    for other in mods[1:]:
                        other.src_xi = anchor.src_xi
                    tied += len(mods) - 1
    return tied
