"""End-to-end Python <-> Rust cross-language parity & daemon IPC verification suite.

Tests:
  1. Syntax check of all Python distillation/export modules.
  2. NumPy reference <-> Rust AVX2/NEON `gemm_t3x` + `Q4RowTable::lookup` + CRC32 across shapes/lengths.
  3. (When PyTorch is available) Real `TernixLinear` forward + backward gradient flow +
     `export_distilled_model` (including vision-tower stripping) <-> Rust `gemm_t3x` bit-exact parity.
  4. Live Unix-socket JSON-RPC daemon (`t3x serve --synthetic-tiny`) integration test covering
     `health`, `embed_ids`, `bank_push`, `embed_and_search`, `prefill_prefix`, `decide_ids`, `drop_prefix`.
"""

from __future__ import annotations

import json
import os
import py_compile
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
PY_DIR = REPO_ROOT / "python"
sys.path.insert(0, str(PY_DIR))

from export_t3x import GROUP_SIZE, pack_q4_row_table, pack_t3x_matrix, write_t3x_file


def find_t3x_binary() -> Path:
    exe = "t3x.exe" if os.name == "nt" else "t3x"
    for p in [REPO_ROOT / "target/release" / exe, REPO_ROOT / "target/debug" / exe]:
        if p.exists():
            return p
    raise FileNotFoundError(f"{exe} binary not found; run `cargo build --release` first")


def numpy_ternix_forward(
    x: np.ndarray,
    trits: np.ndarray,
    c_exact: np.ndarray,
    row_scale: np.ndarray,
    source_scale: np.ndarray,
) -> np.ndarray:
    """Exact mirror of Rust `gemm_t3x_ref` + `T3xMatrix::from_bytes`."""
    nt, cols = x.shape
    rows = trits.shape[0]
    num_groups = cols // GROUP_SIZE
    out = np.zeros((nt, rows), dtype=np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        cq = np.where(row_scale[:, None] > 0.0, np.clip(np.rint(c_exact / row_scale[:, None]), 0, 255), 0).astype(
            np.float32
        )
    c_eff = cq * row_scale[:, None]  # [rows, num_groups]

    for g in range(num_groups):
        c0, c1 = g * GROUP_SIZE, (g + 1) * GROUP_SIZE
        xs = x[:, c0:c1] * source_scale[None, c0:c1]  # [nt, 64]
        max_abs = np.max(np.abs(xs), axis=1, keepdims=True)
        gamma = np.where(max_abs > 0.0, max_abs / 127.0, 0.0).astype(np.float32)
        inv = np.where(gamma > 0.0, 1.0 / gamma, 0.0).astype(np.float32)
        xq = np.clip(np.rint(xs * inv), -127, 127).astype(np.int32)  # [nt, 64]
        tg = trits[:, c0:c1].astype(np.int32)  # [rows, 64]
        acc = (xq @ tg.T).astype(np.float32)  # [nt, rows]
        out += acc * (c_eff[None, :, g] * gamma)
    return out


def numpy_q4_dequant_rows(table_f32: np.ndarray, ids: list[int]) -> np.ndarray:
    max_abs = np.max(np.abs(table_f32), axis=1).astype(np.float32)
    scales = np.where(max_abs > 0.0, max_abs / 7.0, 0.0).astype(np.float32)
    inv = np.where(scales > 0.0, 1.0 / scales, 0.0).astype(np.float32)[:, None]
    q = np.clip(np.rint(table_f32 * inv), -8, 7).astype(np.float32)
    deq = q * scales[:, None]
    return deq[ids].astype(np.float32)


def test_python_syntax() -> None:
    scripts = [
        "shared_scaling.py",
        "export_t3x.py",
        "build_corpus.py",
        "build_d3_corpus.py",
        "distill_jasper.py",
        "distill_d3.py",
        "bench_rust_prod.py",
        "client.py",
        "smoke_prod.py",
        "test_parity.py",
    ]
    for fname in scripts:
        py_compile.compile(str(PY_DIR / fname), doraise=True)
    print(f"[PASS] Python syntax check (all {len(scripts)} scripts)")


def test_numpy_rust_parity(t3x_bin: Path) -> None:
    rng = np.random.default_rng(2026)
    with tempfile.TemporaryDirectory(prefix="t3x_parity_") as td:
        tmp = Path(td)
        for rows, cols in [(64, 64), (128, 192), (320, 256)]:
            trits = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(rows, cols))
            c_ex = rng.uniform(0.01, 0.18, size=(rows, cols // GROUP_SIZE)).astype(np.float32)
            rs = (c_ex.max(axis=1) / 255.0).astype(np.float32)
            ss = rng.uniform(0.6, 1.4, size=(cols,)).astype(np.float32)
            payload = pack_t3x_matrix(trits, c_ex, rs, ss)

            emb = rng.normal(0.0, 0.08, size=(64, cols)).astype(np.float32)
            q4_payload = pack_q4_row_table(emb)
            ids = [0, 7, 31, 63]
            q4_exp = numpy_q4_dequant_rows(emb, ids)

            t3x_path = tmp / f"m_{rows}x{cols}.t3x"
            write_t3x_file(
                t3x_path,
                arch="parity_test",
                entries=[
                    ("lin.weight", "t3x_g64", [rows, cols], payload),
                    ("emb.weight", "q4_row", [64, cols], q4_payload),
                ],
            )
            q4_exp_path = tmp / f"q4_{rows}x{cols}.bin"
            q4_exp.astype("<f4").tofile(q4_exp_path)

            for nt in [1, 17, 32]:
                x = rng.normal(0.0, 0.7, size=(nt, cols)).astype(np.float32)
                y_exp = numpy_ternix_forward(x, trits, c_ex, rs, ss)
                x_path = tmp / f"x_{rows}_{cols}_{nt}.bin"
                y_path = tmp / f"y_{rows}_{cols}_{nt}.bin"
                x.astype("<f4").tofile(x_path)
                y_exp.astype("<f4").tofile(y_path)

                cmd = [
                    str(t3x_bin),
                    "verify-export",
                    str(t3x_path),
                    "--tensor",
                    "lin.weight",
                    "--x-f32",
                    str(x_path),
                    "--nt",
                    str(nt),
                    "--expected-f32",
                    str(y_path),
                    "--tol",
                    "1e-4",
                    "--q4-tensor",
                    "emb.weight",
                    "--ids",
                    ",".join(map(str, ids)),
                    "--expected-q4-f32",
                    str(q4_exp_path),
                ]
                res = subprocess.run(cmd, capture_output=True, text=True, check=True)
                print(" ", res.stdout.strip().replace("\n", " | "))
    print("[PASS] NumPy <-> Rust AVX2 T3X + Q4 parity across all shapes & lengths")


def test_pytorch_ternix_parity(t3x_bin: Path) -> None:
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("[SKIP] PyTorch not installed in current interpreter; skipping TernixLinear torch parity")
        return

    from export_t3x import export_distilled_model
    from shared_scaling import TernixLinear, replace_linears_with_ternix

    torch.manual_seed(1234)

    class MiniHybrid(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 192)
            self.proj = nn.Linear(192, 320, bias=False)
            self.in_proj_a = nn.Linear(192, 16, bias=False)  # must stay FP32
            self.visual = nn.Linear(192, 192, bias=False)  # must be stripped on export

    m = MiniHybrid()
    replaced = replace_linears_with_ternix(m, act_quant=True)
    assert replaced == 1, f"expected only self.proj replaced, got {replaced}"
    assert isinstance(m.proj, TernixLinear)
    assert isinstance(m.in_proj_a, nn.Linear)

    # 1. Verify backward gradients flow cleanly to z, log_alpha, and src_xi
    x_train = torch.randn(19, 192)
    y_train = m.proj(x_train)
    loss = (y_train ** 2).mean()
    loss.backward()
    for pname, p in [("z", m.proj.z), ("log_alpha", m.proj.log_alpha), ("src_xi", m.proj.src_xi)]:
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert p.grad.abs().sum().item() > 0.0, f"zero gradient on {pname}"

    # Perturb src_xi slightly so non-trivial Helmert source scales are tested end-to-end
    with torch.no_grad():
        m.proj.src_xi.normal_(0.0, 0.25)

    # 2. Export via full `export_distilled_model` and verify vision stripping + Rust parity
    with tempfile.TemporaryDirectory(prefix="t3x_torch_parity_") as td:
        tmp = Path(td)
        t3x_path = tmp / "mini_torch.t3x"
        export_distilled_model(m, arch="mini_torch", out_path=t3x_path)

        # Ensure visual.* was physically stripped and in_proj_a stayed f32
        insp = subprocess.run([str(t3x_bin), "inspect", str(t3x_path)], capture_output=True, text=True, check=True)
        assert "visual" not in insp.stdout, f"visual tower leaked into export:\n{insp.stdout}"
        assert "in_proj_a.weight" in insp.stdout and "dtype=f32" in insp.stdout
        assert "proj.weight" in insp.stdout and "dtype=t3x_g64" in insp.stdout
        assert "embed_tokens.weight" in insp.stdout and "dtype=q4_row" in insp.stdout

        with torch.no_grad():
            x_eval = torch.randn(33, 192)
            y_eval = m.proj(x_eval).cpu().numpy().astype("<f4")
        x_path = tmp / "x_torch.bin"
        y_path = tmp / "y_torch.bin"
        x_eval.cpu().numpy().astype("<f4").tofile(x_path)
        y_eval.tofile(y_path)

        res = subprocess.run(
            [
                str(t3x_bin),
                "verify-export",
                str(t3x_path),
                "--tensor",
                "proj.weight",
                "--x-f32",
                str(x_path),
                "--nt",
                "33",
                "--expected-f32",
                str(y_path),
                "--tol",
                "1e-4",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        print(" ", res.stdout.strip())
    print("[PASS] PyTorch TernixLinear(act_quant=True) gradients + export + Rust AVX2 parity")


def test_transformers_full_model_parity(t3x_bin: Path) -> None:
    """When `transformers` >= 5 is available, verify full multi-layer Qwen3 (Jasper) AND
    Qwen3.5 (hybrid 3x GDN + 1x FullAttn + 255-way readout) PyTorch <-> Rust `t3x serve` bit parity."""
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3Model
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m35
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    except Exception:
        print("[SKIP] transformers Qwen3/Qwen3.5 not installed; skipping full-architecture parity")
        return

    from export_t3x import export_distilled_model
    from shared_scaling import replace_linears_with_ternix, tie_shared_input_source_scales

    torch.manual_seed(77)

    # 1. Full Qwen3-Jasper (2L + jasper_mlp + AdaptiveAvgPool1d + MeanPool + linear_1)
    jcfg = Qwen3Config(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
    )

    class TinyJasper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = Qwen3Model(jcfg)
            self.jasper_mlp = Qwen3MLP(jcfg)
            self.linear_1 = nn.Linear(128, 256, bias=True)

        def forward(self, ids: torch.Tensor, ratio: float = 0.5) -> torch.Tensor:
            h = self.jasper_mlp(self.model.embed_tokens(ids))
            L = h.shape[1]
            if L > 8 and ratio < 1.0:
                target = int(8 + (L - 8) * ratio)
                h = F.adaptive_avg_pool1d(h.transpose(1, 2), target).transpose(1, 2)
            mask = torch.ones((1, h.shape[1]), dtype=torch.long)
            out = self.model(inputs_embeds=h, attention_mask=mask).last_hidden_state
            vec = out.mean(dim=1)
            return F.normalize(self.linear_1(vec), p=2, dim=-1)

    jm = TinyJasper().float().eval()
    replace_linears_with_ternix(jm, exclude_substrings=("embed_tokens", "linear_1"), act_quant=True)
    assert tie_shared_input_source_scales(jm) > 0, "expected tied src_xi on Jasper QKV/SwiGLU"
    with torch.no_grad():
        ew = jm.model.embed_tokens.weight
        ma = ew.abs().amax(dim=-1, keepdim=True)
        sc = torch.where(ma > 0, ma / 7.0, torch.zeros_like(ma))
        inv = torch.where(sc > 0, 1.0 / sc, torch.zeros_like(sc))
        ew.copy_(torch.clamp(torch.round(ew * inv), -8, 7) * sc)
        j_ids = [5, 19, 33, 47, 61, 75, 89, 103, 117, 131, 145, 159, 173, 187, 201, 215]  # 16 -> 12 compressed
        j_pt = jm(torch.tensor([j_ids]), ratio=0.5)[0].numpy()

    # 2. Full Qwen3.5 Hybrid (3x GDN + 1x FullAttn + 255-way readout)
    dcfg = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=4,
        full_attention_interval=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        rms_norm_eps=1e-6,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [2, 2, 4],
        },
    )

    class TinyD3(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = m35.Qwen3_5TextModel(dcfg)
            self.readout = nn.Linear(128, 255, bias=False)

    dm = TinyD3().float().eval()
    for layer in dm.language_model.layers:
        if layer.layer_type == "linear_attention":
            layer.linear_attn.chunk_gated_delta_rule = m35.torch_chunk_gated_delta_rule
            layer.linear_attn.causal_conv1d_fn = None
            layer.linear_attn.norm = m35.Qwen3_5RMSNormGated(16, eps=1e-6)
            nn.init.normal_(layer.linear_attn.norm.weight, 1.0, 0.1)
        else:
            nn.init.normal_(layer.self_attn.q_norm.weight, 0.0, 0.1)
            nn.init.normal_(layer.self_attn.k_norm.weight, 0.0, 0.1)
        nn.init.normal_(layer.input_layernorm.weight, 0.0, 0.1)
        nn.init.normal_(layer.post_attention_layernorm.weight, 0.0, 0.1)
    nn.init.normal_(dm.language_model.norm.weight, 0.0, 0.1)
    replace_linears_with_ternix(
        dm, exclude_substrings=("embed_tokens", "in_proj_a", "in_proj_b", "readout"), act_quant=True
    )
    assert tie_shared_input_source_scales(dm) > 0, "expected tied src_xi on Qwen3.5 GDN/QKV/SwiGLU"
    with torch.no_grad():
        ew = dm.language_model.embed_tokens.weight
        ma = ew.abs().amax(dim=-1, keepdim=True)
        sc = torch.where(ma > 0, ma / 7.0, torch.zeros_like(ma))
        inv = torch.where(sc > 0, 1.0 / sc, torch.zeros_like(sc))
        ew.copy_(torch.clamp(torch.round(ew * inv), -8, 7) * sc)
        d_ids = [3, 17, 42, 99, 12, 55, 81, 200, 7, 19, 64, 128]
        d_codes = [0, 1, 2, 3, 4, 5]
        h_last = dm.language_model(input_ids=torch.tensor([d_ids]), use_cache=False).last_hidden_state[0, -1, :]
        d_pt = F.softmax(dm.readout(h_last)[d_codes], dim=-1).numpy()

    with tempfile.TemporaryDirectory(prefix="t3x_hf_parity_") as td:
        jp = Path(td) / "tiny_jasper.t3x"
        dp = Path(td) / "tiny_d3.t3x"
        sock = os.path.join(td, "hf.sock")
        export_distilled_model(jm, arch="qwen3_jasper_tiny", out_path=jp)
        export_distilled_model(dm, arch="qwen35_d3_tiny", out_path=dp)
        proc = subprocess.Popen(
            [
                str(t3x_bin),
                "serve",
                "--socket",
                sock,
                "--jasper",
                str(jp),
                "--jasper-variant",
                "tiny",
                "--d3",
                str(dp),
                "--d3-variant",
                "tiny",
                "--threads",
                "2",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            for _ in range(100):
                if os.path.exists(sock):
                    break
                time.sleep(0.05)
            rj = rpc_call(sock, {"op": "embed_ids", "token_ids": j_ids, "compression_ratio": 0.5})
            assert rj["ok"], rj
            j_rs = np.array(rj["embedding"], dtype=np.float32)
            j_err = float(np.max(np.abs(j_pt - j_rs)))
            print(f"  Qwen3-Jasper (compressed 16->12) PyTorch<->Rust max_abs_diff={j_err:.3e}")
            assert j_err < 1e-4, f"Jasper parity mismatch: {j_err}"

            rd = rpc_call(sock, {"op": "decide_ids", "token_ids": d_ids, "valid_codes": d_codes})
            assert rd["ok"], rd
            d_rs = np.array(rd["probs"], dtype=np.float32)
            d_err = float(np.max(np.abs(d_pt - d_rs)))
            print(f"  Qwen3.5-D3 (3x GDN + 1x FullAttn) PyTorch<->Rust max_abs_diff={d_err:.3e}")
            assert d_err < 1e-4, f"Qwen3.5 D3 parity mismatch: {d_err}"
        finally:
            proc.terminate()
            proc.wait(timeout=5)
    print("[PASS] Full HuggingFace Qwen3-Jasper + Qwen3.5-D3 PyTorch <-> Rust AVX2 parity")


def rpc_call(sock_path: str, payload: dict) -> dict:
    from client import _open_rpc_socket

    with _open_rpc_socket(sock_path, 10.0) as s:
        s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(65536)
            if not chunk:
                break
            buf += chunk
    return json.loads(buf.decode("utf-8"))


def test_daemon_ipc(t3x_bin: Path) -> None:
    from client import T3xClient, render_d3_messages

    msgs = render_d3_messages("state", "Pick one", ["opt_a", "opt_b"])
    assert len(msgs) == 2 and "A: opt_a" in msgs[1]["content"] and "B: opt_b" in msgs[1]["content"]

    with tempfile.TemporaryDirectory(prefix="t3x_sock_") as td:
        sock_path = os.path.join(td, "t3x.sock")
        proc = subprocess.Popen(
            [str(t3x_bin), "serve", "--socket", sock_path, "--synthetic-tiny", "--threads", "2"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            for _ in range(50):
                if os.path.exists(sock_path):
                    break
                time.sleep(0.05)
            assert os.path.exists(sock_path), "daemon failed to create unix socket"

            cli = T3xClient(sock_path)
            h = cli.health()
            assert h["ok"] and h["jasper_loaded"] and h["d3_loaded"] and h["bank_count"] == 0

            e1_vec = cli.embed_ids([1, 5, 9, 13, 17, 21], compression_ratio=0.5)
            assert len(e1_vec) == 256
            norm = float(np.linalg.norm(np.array(e1_vec, dtype=np.float32)))
            assert abs(norm - 1.0) < 1e-4, f"non-unit norm {norm}"

            # Push 2 cards to bank and confirm embed_and_search retrieves exact self match at top-1
            e2_vec = cli.embed_ids([42, 43, 44, 45, 46, 47], compression_ratio=None)
            assert cli.bank_push("card_other", e2_vec) == 1
            assert cli.bank_push("card_target", e1_vec) == 2
            hits = cli.embed_and_search([1, 5, 9, 13, 17, 21], top_k=2, compression_ratio=0.5)
            assert hits[0]["id"] == "card_target" and hits[0]["score"] > 0.98

            # Verify GDN + KV prefix snapshot equivalence over IPC
            full_ids = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]
            codes = [0, 1, 2, 3]
            d_full = cli.decide_ids(full_ids, codes)

            pf = cli.prefill_prefix("l0_router", full_ids[:8])
            assert pf["ok"] and pf["prefix_len"] == 8 and pf["snapshot_bytes"] > 0

            d_inc = cli.decide_ids(full_ids[8:], codes, prefix_id="l0_router")
            diff = max(abs(a - b) for a, b in zip(d_full, d_inc))
            assert diff < 1e-5, f"IPC prefix snapshot mismatch: {diff}"

            cli.drop_prefix("l0_router")
            h2 = cli.health()
            assert h2["prefixes"] == [] and h2["bank_count"] == 2
        finally:
            proc.terminate()
            proc.wait(timeout=5)
    print("[PASS] Unix-socket JSON-RPC daemon + T3xClient end-to-end IPC test (embed, bank_search, GDN prefix snapshot)")


def main() -> None:
    t3x_bin = find_t3x_binary()
    test_python_syntax()
    test_numpy_rust_parity(t3x_bin)
    test_pytorch_ternix_parity(t3x_bin)
    test_transformers_full_model_parity(t3x_bin)
    test_daemon_ipc(t3x_bin)
    print("ALL CROSS-LANGUAGE & DAEMON PARITY TESTS PASSED.")


if __name__ == "__main__":
    main()
