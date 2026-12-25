#!/usr/bin/env python3
"""Zero-Dependency Embedded `stacks-t3x` Native Adapter for AgentStacks.

Connects AgentStacks (`wiki_fts.py` / `wiki_search_engine.py` / `wiki_query.py`) directly to the
bundled bare-metal Rust 1.58-bit Ternix daemon (`stacks-t3x/target/release/t3x`):
  - Embedding Tower : `stacks-t3x/dist/jasper-600m-prod.t3x` (186 MiB, ~30ms E2E search on Apple M5)
  - Decision Tower  : `stacks-t3x/dist/d3-mini-text-prod.t3x` (1.13 GiB, prefix-cached SAG2 rerank)
  - Vector Bank     : `wiki/.t3x-bank.t3vb` + `.t3x-bank.t3vb.ids.json` + `.t3x-bank.meta.json`

Uses 100% Python stdlib (`socket`, `json`, `subprocess`, `hashlib`) — zero external Python packages
required because tokenization (`jasper-600m-tokenizer` & `d3-mini-tokenizer`) runs inside `t3x serve`.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

if os.name == "nt":
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass

T3X_BANK_FILENAME = ".t3x-bank.t3vb"
T3X_BANK_META_FILENAME = ".t3x-bank.meta.json"

AGENTSTACKS_L0_MODULES: list[dict[str, str]] = [
    {"name": "cinematography_staging", "description": "电影摄影、分镜构图、镜头调度、机位景别与灯光布光"},
    {"name": "food_science_nutrition", "description": "食品科学、营养学、膳食成分、代谢与烹饪化学"},
    {"name": "ludology_systems", "description": "游戏机制设计、数值平衡、循环系统、玩法反馈与关卡架构"},
    {"name": "motion_animation", "description": "运动规律、关键帧动画、缓动曲线、打击感与角色动作设计"},
    {"name": "music_theory_acoustics", "description": "乐理和声、调式音阶、声学物理、配器与节拍律动"},
    {"name": "narrative_dramaturgy", "description": "剧作结构、叙事节奏、人物弧光、冲突设计与编剧方法"},
    {"name": "visual_aesthetics", "description": "视觉美学、色彩构成、明度层次、平面排版与造型规律"},
    {"name": "ae_compositing", "description": "After Effects 后期合成、节点特效、抠像跟踪与动态图形"},
    {"name": "aseprite_pixel", "description": "Aseprite 像素画绘制、抖动抗锯齿、调色板与精灵表动画"},
    {"name": "blender_3d_layout", "description": "Blender 三维建模、材质节点、骨骼绑定、场景布局与渲染"},
    {"name": "daw_music_prod", "description": "DAW 音频宿主、编曲混音、压缩均衡母带处理与合成器音色"},
    {"name": "krita_2d_paint", "description": "Krita 二维数字绘画、笔刷引擎、图层混合与厚涂上色技法"},
    {"name": "wechat_minigame_dev", "description": "微信小游戏开发、Canvas/WebGL 适配、分包加载与审核发布"},
    {"name": "2d_game_production", "description": "2D 游戏全流程生产管线、美术资产规范、引擎集成与性能优化"},
    {"name": "manga_to_anime_pipeline", "description": "漫画转动态漫/动画化生产管线、拆分补全与镜头运动合成"},
]


def is_t3x_disabled() -> bool:
    return (os.environ.get("AGENTSTACKS_T3X_DISABLE") or "").strip().lower() in ("1", "true", "yes")


def get_t3x_paths(repo_root: Path) -> dict[str, Path]:
    root = repo_root.resolve()
    t3x_dir = root / "stacks-t3x"
    tag = hashlib.sha256(str(root).encode("utf-8")).hexdigest()[:8]
    tmp_dir = Path(tempfile.gettempdir())
    sock_env = (os.environ.get("AGENTSTACKS_T3X_SOCKET") or "").strip()
    sock_path = Path(sock_env) if sock_env else (tmp_dir / f"agentstacks-t3x-{tag}.sock")
    pid_path = tmp_dir / f"agentstacks-t3x-{tag}.pid"
    bin_name = "t3x.exe" if os.name == "nt" else "t3x"
    return {
        "t3xDir": t3x_dir,
        "binary": t3x_dir / "target" / "release" / bin_name,
        "jasperModel": t3x_dir / "dist" / "jasper-600m-prod.t3x",
        "jasperTok": t3x_dir / "dist" / "jasper-600m-tokenizer" / "tokenizer.json",
        "d3Model": t3x_dir / "dist" / "d3-mini-text-prod.t3x",
        "d3Tok": t3x_dir / "dist" / "d3-mini-tokenizer" / "tokenizer.json",
        "bank": root / "wiki" / T3X_BANK_FILENAME,
        "bankIds": root / "wiki" / f"{T3X_BANK_FILENAME}.ids.json",
        "bankRq": root / "wiki" / f"{T3X_BANK_FILENAME}.t3rq",
        "bankMeta": root / "wiki" / T3X_BANK_META_FILENAME,
        "socket": sock_path,
        "pid": pid_path,
        "log": root / ".cache" / "t3x-daemon.log",
    }


def detect_t3x_capabilities(repo_root: Path) -> dict[str, Any]:
    p = get_t3x_paths(repo_root)
    has_bin = p["binary"].is_file()
    has_jasper = has_bin and p["jasperModel"].is_file() and p["jasperTok"].is_file()
    has_d3 = has_bin and p["d3Model"].is_file() and p["d3Tok"].is_file()
    has_bank = p["bank"].is_file() and p["bankIds"].is_file()
    has_rq = p["bankRq"].is_file()
    return {
        "disabled": is_t3x_disabled(),
        "binaryReady": has_bin,
        "jasperReady": has_jasper,
        "d3Ready": has_d3,
        "bankReady": has_bank,
        "bankRqReady": has_rq,
        "paths": p,
    }


def _parse_tcp_addr(spec: str) -> tuple[str, int] | None:
    s = spec.strip()
    if s.startswith("tcp://"):
        s = s[6:]
    if ":" not in s:
        return None
    host, port_s = s.rsplit(":", 1)
    if not host or not port_s.isdigit():
        return None
    # Guard against Windows drive letters like "C:\..."
    if len(host) == 1 and host.isalpha():
        return None
    return host, int(port_s)


def _open_rpc_socket(sock_path: Path | str, timeout: float) -> socket.socket:
    spec = str(sock_path).strip()
    tcp = _parse_tcp_addr(spec) if spec.startswith("tcp://") else None
    if tcp is None and (os.name == "nt" or not hasattr(socket, "AF_UNIX")):
        tcp = _parse_tcp_addr(spec)
        if tcp is None:
            ep = Path(spec)
            if not ep.is_file():
                raise FileNotFoundError(f"t3x endpoint file not found: {ep}")
            addr_text = ep.read_text(encoding="utf-8").strip()
            tcp = _parse_tcp_addr(addr_text)
            if tcp is None:
                raise RuntimeError(f"Invalid t3x TCP endpoint in {ep}: {addr_text!r}")
    if tcp is not None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        try:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        s.connect(tcp)
        return s
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(spec)
    return s


def _rpc_call(sock_path: Path | str, payload: dict[str, Any], timeout: float = 60.0) -> dict[str, Any]:
    with _open_rpc_socket(sock_path, timeout) as s:
        s.sendall((json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        chunks: list[bytes] = []
        while True:
            chunk = s.recv(1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
            if chunk.endswith(b"\n"):
                break
    raw = b"".join(chunks)
    if not raw:
        raise RuntimeError("t3x daemon closed connection without response")
    resp = json.loads(raw.decode("utf-8"))
    if not resp.get("ok", False):
        raise RuntimeError(f"t3x RPC error: {resp.get('error', resp)}")
    return resp


def t3x_health(repo_root: Path) -> dict[str, Any] | None:
    p = get_t3x_paths(repo_root)
    sock_str = str(p["socket"])
    if not sock_str.startswith("tcp://") and not p["socket"].exists():
        return None
    try:
        return _rpc_call(p["socket"], {"op": "health"}, timeout=2.0)
    except Exception:
        return None


def stop_t3x_daemon(repo_root: Path) -> bool:
    p = get_t3x_paths(repo_root)
    stopped = False
    # 1. Try graceful cross-platform RPC shutdown first (works identically on Windows & Unix).
    if str(p["socket"]).startswith("tcp://") or p["socket"].exists():
        try:
            _rpc_call(p["socket"], {"op": "shutdown"}, timeout=2.0)
            stopped = True
            for _ in range(25):
                if t3x_health(repo_root) is None:
                    break
                time.sleep(0.04)
        except Exception:
            pass
    # 2. Fallback to OS process termination if PID file still points to a live daemon.
    if p["pid"].is_file():
        try:
            pid = int(p["pid"].read_text(encoding="utf-8").strip())
            if os.name == "nt":
                if not stopped:
                    res = subprocess.run(
                        ["taskkill", "/PID", str(pid), "/F"],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    if res.returncode == 0:
                        stopped = True
            else:
                os.kill(pid, signal.SIGTERM)
                for _ in range(30):
                    try:
                        os.kill(pid, 0)
                        time.sleep(0.05)
                    except OSError:
                        break
                stopped = True
        except Exception:
            pass
        p["pid"].unlink(missing_ok=True)
    if not str(p["socket"]).startswith("tcp://") and p["socket"].exists():
        try:
            p["socket"].unlink()
        except OSError:
            pass
    return stopped


def ensure_t3x_daemon(
    repo_root: Path,
    need_jasper: bool = False,
    need_d3: bool = False,
    autostart: bool = True,
    startup_timeout: float = 90.0,
) -> tuple[Path, dict[str, Any]] | None:
    """Connect to running `t3x serve` daemon, or lazily start a persistent detached local daemon."""
    if is_t3x_disabled():
        return None
    caps = detect_t3x_capabilities(repo_root)
    if not caps["binaryReady"]:
        return None
    if need_jasper and not caps["jasperReady"]:
        return None
    if need_d3 and not caps["d3Ready"]:
        return None

    p = caps["paths"]
    h = t3x_health(repo_root)
    if h is not None:
        ok_j = (not need_jasper) or (bool(h.get("jasper_loaded")) and bool(h.get("jasper_tokenizer_loaded")))
        ok_d = (not need_d3) or (bool(h.get("d3_loaded")) and bool(h.get("d3_tokenizer_loaded")))
        if ok_j and ok_d:
            # Hot-reload bank if disk bank exists and daemon has 0 entries
            if need_jasper and caps["bankReady"] and int(h.get("bank_count", 0)) == 0:
                try:
                    _rpc_call(p["socket"], {"op": "bank_load", "path": str(p["bank"])}, timeout=5.0)
                    h = t3x_health(repo_root) or h
                except Exception:
                    pass
            return p["socket"], h
        if not autostart:
            return None
        # Restart daemon with required models loaded
        stop_t3x_daemon(repo_root)

    if not autostart:
        return None
    if (os.environ.get("AGENTSTACKS_T3X_AUTOSTART") or "1").strip().lower() in ("0", "false", "no"):
        return None

    # Launch persistent detached daemon loading all available models once (~4.3s cold start, ~1.3 GiB RSS)
    cmd = [str(p["binary"]), "serve", "--socket", str(p["socket"])]
    if caps["jasperReady"]:
        cmd += ["--jasper", str(p["jasperModel"]), "--jasper-tokenizer", str(p["jasperTok"])]
    if caps["d3Ready"]:
        cmd += ["--d3", str(p["d3Model"]), "--d3-tokenizer", str(p["d3Tok"]), "--d3-variant", "d3mini"]
    if caps["bankReady"]:
        cmd += ["--bank", str(p["bank"])]
    thr = (os.environ.get("AGENTSTACKS_T3X_THREADS") or "").strip()
    if thr.isdigit() and int(thr) > 0:
        cmd += ["--threads", thr]

    if not str(p["socket"]).startswith("tcp://") and p["socket"].exists():
        try:
            p["socket"].unlink()
        except OSError:
            pass

    p["log"].parent.mkdir(parents=True, exist_ok=True)
    log_fh = open(p["log"], "ab")
    try:
        popen_kwargs: dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": log_fh,
            "stderr": log_fh,
            "close_fds": True,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = (
                getattr(subprocess, "DETACHED_PROCESS", 0x00000008)
                | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            )
        else:
            popen_kwargs["start_new_session"] = True
        proc = subprocess.Popen(cmd, **popen_kwargs)
    finally:
        log_fh.close()
    p["pid"].write_text(str(proc.pid), encoding="utf-8")

    deadline = time.monotonic() + startup_timeout
    while time.monotonic() < deadline:
        h = t3x_health(repo_root)
        if h is not None:
            return p["socket"], h
        if proc.poll() is not None:
            return None
        time.sleep(0.08)
    return None


def t3x_sync_bank(repo_root: Path, force: bool = False) -> int:
    """Incrementally index all wiki cards into `wiki/.t3x-bank.t3vb` using local `jasper-600m-prod.t3x`."""
    from wiki_fts import ensure_sqlite_fts

    caps = detect_t3x_capabilities(repo_root)
    if not caps["jasperReady"]:
        print("❌ Bundled stacks-t3x Jasper model/binary not ready. Build `stacks-t3x` first.")
        return 1

    conn_info = ensure_t3x_daemon(repo_root, need_jasper=True, need_d3=False, autostart=True)
    if not conn_info:
        print("❌ Failed to start local stacks-t3x daemon.")
        return 1
    sock, _ = conn_info
    p = caps["paths"]

    db_path = ensure_sqlite_fts(repo_root)
    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        "SELECT id, title, tier, domain, description, patterns_json, body_hash FROM cards ORDER BY id"
    ).fetchall()
    conn.close()

    cur_model_sha = _sha256_file(p["jasperModel"])[:16]
    old_hashes: dict[str, str] = {}
    if not force and p["bank"].is_file() and p["bankIds"].is_file() and p["bankMeta"].is_file():
        try:
            meta = json.loads(p["bankMeta"].read_text(encoding="utf-8"))
            if meta.get("model") == "jasper-600m-prod.t3x" and meta.get("model_sha256") == cur_model_sha:
                old_hashes = dict(meta.get("hashes", {}))
                _rpc_call(sock, {"op": "bank_load", "path": str(p["bank"])}, timeout=10.0)
        except Exception:
            old_hashes = {}

    cur_ids = {r[0] for r in rows}
    deleted = sorted(set(old_hashes.keys()) - cur_ids)
    if force or not old_hashes:
        _rpc_call(sock, {"op": "bank_clear"}, timeout=5.0)
        old_hashes = {}
        deleted = []

    to_embed = []
    new_hashes: dict[str, str] = {}
    for cid, title, tier, dom, desc, pats_j, bhash in rows:
        new_hashes[cid] = bhash
        if cid in old_hashes and old_hashes[cid] == bhash:
            continue
        pats = " | ".join(json.loads(pats_j or "[]")[:4])
        txt = f"{title}\n[{tier}/{dom}]\n{desc}\n{pats}"
        to_embed.append((cid, txt[:1400]))

    need_seal = force or bool(deleted) or bool(to_embed) or (not p["bankRq"].is_file())
    print(
        f"Local t3x bank sync (jasper-600m-prod.t3x, 2048-d INT8 + FWHT-RaBitQ): "
        f"{len(to_embed)} new/changed, {len(deleted)} deleted, {len(rows) - len(to_embed)} cached.",
        flush=True,
    )
    t0 = time.perf_counter()
    # O(1) Knowhere BitsetView tombstones for deleted cards — zero full-bank rebuild!
    for del_id in deleted:
        _rpc_call(sock, {"op": "bank_delete", "id": del_id}, timeout=5.0)

    for idx, (cid, txt) in enumerate(to_embed, 1):
        _rpc_call(
            sock,
            {"op": "bank_upsert_text", "id": cid, "text": txt, "compression_ratio": 0.3333, "max_tokens": 512},
            timeout=30.0,
        )
        if idx % 50 == 0 or idx == len(to_embed):
            dt = time.perf_counter() - t0
            print(f"  ... {idx}/{len(to_embed)} encoded ({dt:.1f}s, {dt * 1000 / idx:.1f}ms/card)", flush=True)

    if need_seal:
        _rpc_call(sock, {"op": "bank_save", "path": str(p["bank"])}, timeout=30.0)
        p["bankMeta"].write_text(
            json.dumps(
                {
                    "model": "jasper-600m-prod.t3x",
                    "model_sha256": cur_model_sha,
                    "dim": 2048,
                    "count": len(rows),
                    "rabitq": p["bankRq"].is_file(),
                    "hashes": new_hashes,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    kb = p["bank"].stat().st_size / 1024.0 if p["bank"].is_file() else 0.0
    rq_kb = p["bankRq"].stat().st_size / 1024.0 if p["bankRq"].is_file() else 0.0
    status_note = "sealed" if need_seal else "up-to-date (0 writes)"
    print(
        f"✅ Bank {status_note}: {p['bank']} ({len(rows)} cards × 2048-d INT8={kb:.1f} KB, "
        f"FWHT-RaBitQ={rq_kb:.1f} KB, {time.perf_counter() - t0:.2f}s)"
    )
    return 0


def t3x_embed_search(repo_root: Path, query: str, top_k: int = 25) -> dict[str, Any]:
    """Sub-35ms local Apple Silicon Jasper-600M dense recall returning z-score normalized hits."""
    caps = detect_t3x_capabilities(repo_root)
    if not (caps["jasperReady"] and caps["bankReady"]):
        return {"available": False, "reason": "stacks-t3x jasper bank not ready (run `wiki_fts.py sync-embeddings`)"}
    conn_info = ensure_t3x_daemon(repo_root, need_jasper=True, need_d3=False, autostart=True)
    if not conn_info:
        return {"available": False, "reason": "stacks-t3x daemon unavailable"}
    sock, _ = conn_info
    try:
        resp = _rpc_call(
            sock,
            {"op": "embed_and_search_text", "text": query, "top_k": int(top_k), "compression_ratio": 1.0},
            timeout=15.0,
        )
        med = float(resp.get("median_score", 0.0))
        std = float(resp.get("std_score", 0.0))
        denom = max(std, 0.04)
        hits = [
            {
                "id": str(h["id"]),
                "sim": round(float(h["score"]), 4),
                "z": round((float(h["score"]) - med) / denom, 2),
            }
            for h in resp.get("hits", [])
        ]
        return {
            "available": True,
            "backend": "t3x",
            "model": "t3x/jasper-600m-prod",
            "dim": 2048,
            "medianSim": round(med, 4),
            "stdSim": round(std, 4),
            "hits": hits,
            "latencyMs": round(float(resp.get("latency_ms", 0.0)), 1),
        }
    except Exception as exc:
        return {"available": False, "reason": f"t3x embed search failed: {exc}"}


def t3x_rerank_choice(
    repo_root: Path,
    query: str,
    candidates: list[dict[str, Any]],
    include_none: bool = True,
    max_option_chars: int = 110,
) -> dict[str, Any]:
    """Single-pass listwise `choice` reranker over Top-N candidates with optional NONE abstention slot."""
    if not candidates:
        return {"available": True, "scores": {}, "maxProb": 0.0, "abstentionWarning": True, "latencyMs": 0.0}
    caps = detect_t3x_capabilities(repo_root)
    if not caps["d3Ready"]:
        return {"available": False, "reason": "stacks-t3x d3-mini model not present"}
    conn_info = ensure_t3x_daemon(repo_root, need_jasper=False, need_d3=True, autostart=True)
    if not conn_info:
        return {"available": False, "reason": "stacks-t3x d3 daemon unavailable"}
    sock, _ = conn_info

    capped = candidates[:10]
    cands_wire = [
        {
            "id": str(c["id"]),
            "title": str(c.get("title", "")),
            "domain": f"{c.get('tier', '')}/{c.get('domain', '')}".strip("/"),
            "description": str(c.get("description", "")),
            "excerpt": str((c.get("bestSection") or {}).get("excerpt", ""))[:160],
        }
        for c in capped
    ]
    try:
        resp = _rpc_call(
            sock,
            {
                "op": "decide_choice_rerank",
                "query": query,
                "candidates": cands_wire,
                "include_none": include_none,
                "max_option_chars": max_option_chars,
            },
            timeout=60.0,
        )
        raw_scores = dict(resp.get("scores") or {})
        none_prob = float(raw_scores.pop("__NONE__", 0.0))
        scores_out = {str(k): round(float(v), 4) for k, v in raw_scores.items()}
        max_p = max(scores_out.values(), default=0.0)
        return {
            "available": True,
            "backend": "t3x",
            "mode": "choice_listwise",
            "endpoint": str(sock),
            "model": "t3x/d3-mini-text-prod",
            "scores": scores_out,
            "noneProb": round(none_prob, 4),
            "maxProb": max_p,
            "abstentionWarning": (none_prob >= 0.70) or (max_p < 0.15),
            "latencyMs": round(float(resp.get("latency_ms", 0.0)), 1),
        }
    except Exception as exc:
        return {"available": False, "reason": f"t3x d3 choice rerank failed: {exc}"}


def t3x_rerank_noul(
    repo_root: Path,
    query: str,
    candidates: list[dict[str, Any]],
    prior_evidence: list[dict[str, Any]] | None = None,
    prompt_style: str = "noul_compact",
) -> dict[str, Any]:
    """Local Apple Silicon `d3-mini-text-prod.t3x` reranker (distilled `noul_compact` by default; `choice` optional)."""
    mode_env = (os.environ.get("AGENTSTACKS_T3X_D3_MODE") or "noul").strip().lower()
    if mode_env == "choice" and not prior_evidence:
        return t3x_rerank_choice(repo_root, query, candidates)
    if not candidates:
        return {"available": True, "scores": {}, "maxProb": 0.0, "abstentionWarning": True, "latencyMs": 0.0}
    topk_env = (os.environ.get("AGENTSTACKS_T3X_RERANK_TOPK") or "8").strip()
    max_k = int(topk_env) if topk_env.isdigit() and int(topk_env) > 0 else 8
    candidates = candidates[:max_k]
    caps = detect_t3x_capabilities(repo_root)
    if not caps["d3Ready"]:
        return {"available": False, "reason": "stacks-t3x d3-mini model not present"}
    conn_info = ensure_t3x_daemon(repo_root, need_jasper=False, need_d3=True, autostart=True)
    if not conn_info:
        return {"available": False, "reason": "stacks-t3x d3 daemon unavailable"}
    sock, _ = conn_info

    cands_wire = []
    for c in candidates:
        sec = c.get("bestSection") or {}
        cands_wire.append({
            "id": str(c["id"]),
            "title": str(c.get("title", "")),
            "domain": f"{c.get('tier', '')}/{c.get('domain', '')}".strip("/"),
            "description": str(c.get("description", "")),
            "excerpt": str(sec.get("excerpt", ""))[:320],
        })
    ev_wire = []
    for ev in (prior_evidence or []):
        ev_wire.append({
            "title": str(ev.get("title", "")),
            "domain": f"{ev.get('tier', '')}/{ev.get('domain', '')}".strip("/"),
            "excerpt": str(ev.get("excerpt") or ev.get("description", ""))[:200],
            "previous_score": ev.get("previousScore"),
        })

    style_env = (os.environ.get("AGENTSTACKS_T3X_D3_STYLE") or "").strip()
    use_style = style_env or prompt_style
    try:
        resp = _rpc_call(
            sock,
            {
                "op": "decide_noul_batch",
                "query": query,
                "candidates": cands_wire,
                "prior_evidence": ev_wire,
                "prompt_style": use_style,
            },
            timeout=120.0,
        )
        scores_out = {str(k): round(float(v), 4) for k, v in (resp.get("scores") or {}).items()}
        max_p = max(scores_out.values(), default=0.0)
        return {
            "available": True,
            "backend": "t3x",
            "endpoint": str(sock),
            "model": "t3x/d3-mini-text-prod",
            "scores": scores_out,
            "maxProb": max_p,
            "abstentionWarning": max_p < 0.15,
            "prefixMs": round(float(resp.get("prefix_ms", 0.0)), 1),
            "latencyMs": round(float(resp.get("latency_ms", 0.0)), 1),
        }
    except Exception as exc:
        return {"available": False, "reason": f"t3x d3 rerank failed: {exc}"}


def t3x_route_l0(repo_root: Path, query: str) -> dict[str, Any]:
    """15-way AgentStacks L0 module routing using local `d3-mini-text-prod.t3x`."""
    conn_info = ensure_t3x_daemon(repo_root, need_jasper=False, need_d3=True, autostart=True)
    if not conn_info:
        return {"available": False, "reason": "stacks-t3x d3 daemon unavailable"}
    sock, _ = conn_info
    try:
        resp = _rpc_call(
            sock,
            {"op": "route_l0", "query": query, "options": AGENTSTACKS_L0_MODULES},
            timeout=30.0,
        )
        scores = sorted((resp.get("scores") or {}).items(), key=lambda x: x[1], reverse=True)
        return {
            "available": True,
            "ranking": [{"module": k, "prob": round(float(v), 4)} for k, v in scores],
            "latencyMs": round(float(resp.get("latency_ms", 0.0)), 1),
        }
    except Exception as exc:
        return {"available": False, "reason": f"t3x route_l0 failed: {exc}"}


# ---------------------------------------------------------------------------
# Open-Source Release Packaging & One-Command `t3x install` (GitHub / ModelScope)
# ---------------------------------------------------------------------------

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            blk = fh.read(1 << 20)
            if not blk:
                break
            h.update(blk)
    return h.hexdigest()


def _parse_sha256sums(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) >= 2 and len(parts[0]) == 64:
            fname = Path(parts[-1].lstrip("*")).name
            out[fname] = parts[0].lower()
    return out


def _download_with_progress(url: str, dst: Path, expected_sha256: str | None = None) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "AgentStacks-t3x-installer/1.0"})
    t0 = time.perf_counter()
    h = hashlib.sha256()
    total_bytes = 0
    next_report = 20 * 1024 * 1024
    with urllib.request.urlopen(req, timeout=120.0) as resp, open(part, "wb") as out_fh:
        clen = resp.headers.get("Content-Length")
        total_hint = int(clen) if (clen and clen.isdigit()) else 0
        while True:
            chunk = resp.read(1 << 18)
            if not chunk:
                break
            out_fh.write(chunk)
            h.update(chunk)
            total_bytes += len(chunk)
            if total_bytes >= next_report:
                mb = total_bytes / (1024.0 * 1024.0)
                dt = max(1e-3, time.perf_counter() - t0)
                pct = f" ({total_bytes * 100.0 / total_hint:.0f}%)" if total_hint else ""
                print(f"    ... {dst.name}: {mb:.1f} MiB{pct} ({mb / dt:.1f} MiB/s)", flush=True)
                next_report += 20 * 1024 * 1024
    digest = h.hexdigest()
    if expected_sha256 and digest != expected_sha256.lower():
        part.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 mismatch for {dst.name}: got {digest}, expected {expected_sha256}")
    os.replace(part, dst)
    print(f"  ✅ Downloaded {dst.name} ({total_bytes / (1024.0 * 1024.0):.1f} MiB, sha256={digest[:12]}…)", flush=True)


def _safe_extract_tar_gz(archive: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            target = (dest_resolved / member.name).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                raise RuntimeError(f"Refusing unsafe tar path: {member.name}")
        tf.extractall(dest_resolved)


DEFAULT_MODELSCOPE_REPO = "ljynhhzw/stacks-t3x"
DEFAULT_GITHUB_REPO = "ShabbyWhineYear/AgentStacks"


def _resolve_default_repo(repo: str, mirror: str) -> str:
    if repo and repo.strip():
        return repo.strip()
    if mirror == "modelscope":
        return (os.environ.get("AGENTSTACKS_MODELSCOPE_REPO") or DEFAULT_MODELSCOPE_REPO).strip()
    return (os.environ.get("AGENTSTACKS_RELEASE_REPO") or DEFAULT_GITHUB_REPO).strip()


def _release_asset_url(repo: str, tag: str, mirror: str, base_url: str, filename: str) -> str:
    if base_url:
        return base_url.rstrip("/") + "/" + filename
    resolved_repo = _resolve_default_repo(repo, mirror)
    if mirror == "modelscope":
        branch = "master" if (not tag or tag == "latest") else tag
        return f"https://modelscope.cn/models/{resolved_repo}/resolve/{branch}/{filename}"
    if tag == "latest":
        return f"https://github.com/{resolved_repo}/releases/latest/download/{filename}"
    return f"https://github.com/{resolved_repo}/releases/download/{tag}/{filename}"


def t3x_install_assets(
    repo_root: Path,
    *,
    repo: str = "",
    tag: str = "latest",
    mirror: str = "modelscope",
    base_url: str = "",
    embed_only: bool = False,
    skip_build: bool = False,
    skip_sync: bool = False,
    dry_run: bool = False,
) -> int:
    """Download verified `stacks-t3x` `.t3x` weights & tokenizers from ModelScope (default) / GitHub Releases, build Rust binary, and sync bank."""
    p = get_t3x_paths(repo_root)
    t3x_dir = p["t3xDir"]
    dist_dir = t3x_dir / "dist"
    if not (t3x_dir / "Cargo.toml").is_file():
        print(f"❌ Rust workspace not found at {t3x_dir / 'Cargo.toml'}")
        return 1

    resolved_repo = _resolve_default_repo(repo, mirror)
    assets = ["t3x-tokenizers.tar.gz", "jasper-600m-prod.t3x"]
    if not embed_only:
        assets.append("d3-mini-text-prod.t3x")

    sums_url = _release_asset_url(resolved_repo, tag, mirror, base_url, "SHA256SUMS.txt")
    print(f"📦 stacks-t3x Installer (mirror={mirror}, repo={resolved_repo}, tag={tag}, embed_only={embed_only})")
    print(f"  Checksums URL : {sums_url}")
    for asset in assets:
        dst = dist_dir / asset
        present = dst.is_file() or (asset == "t3x-tokenizers.tar.gz" and p["jasperTok"].is_file() and p["d3Tok"].is_file())
        print(f"  Asset         : {asset:26s} -> {'local-present' if present else 'download'} ({_release_asset_url(resolved_repo, tag, mirror, base_url, asset)})")
    build_desc = "skip" if skip_build else 'RUSTFLAGS="-C target-cpu=native" cargo build --release'
    print(f"  Rust Build    : {build_desc}")
    print(f"  Bank Sync     : {'skip' if skip_sync else 'wiki_t3x.t3x_sync_bank() -> wiki/.t3x-bank.t3vb + .t3rq'}")
    if dry_run:
        print("ℹ️ Dry-run complete (no files downloaded or modified).")
        return 0

    dist_dir.mkdir(parents=True, exist_ok=True)
    expected_sums: dict[str, str] = {}
    local_sums = dist_dir / "SHA256SUMS.txt"
    try:
        req = urllib.request.Request(sums_url, headers={"User-Agent": "AgentStacks-t3x-installer/1.0"})
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            sums_txt = resp.read().decode("utf-8")
            expected_sums = _parse_sha256sums(sums_txt)
            local_sums.write_text(sums_txt, encoding="utf-8")
            print(f"  ✅ Loaded SHA256SUMS.txt ({len(expected_sums)} checksums)")
    except Exception as exc:
        if local_sums.is_file():
            expected_sums = _parse_sha256sums(local_sums.read_text(encoding="utf-8"))
            print(f"  ⚠️ Could not fetch remote SHA256SUMS.txt ({exc}); using local {local_sums}")
        else:
            print(f"  ⚠️ Remote SHA256SUMS.txt unavailable ({exc}); proceeding without remote checksum manifest.")

    updated_assets = False
    for asset in assets:
        if asset == "t3x-tokenizers.tar.gz" and p["jasperTok"].is_file() and (embed_only or p["d3Tok"].is_file()):
            print(f"  ⏭️  Tokenizers already extracted in {dist_dir}")
            continue
        dst = dist_dir / asset
        exp = expected_sums.get(asset)
        if dst.is_file():
            if not exp or _sha256_file(dst) == exp:
                print(f"  ⏭️  {asset} already present & verified ({dst.stat().st_size / (1024.0 * 1024.0):.1f} MiB)")
            else:
                print(f"  ♻️  {asset} checksum mismatch; re-downloading...")
                _download_with_progress(_release_asset_url(resolved_repo, tag, mirror, base_url, asset), dst, exp)
                updated_assets = True
        else:
            _download_with_progress(_release_asset_url(resolved_repo, tag, mirror, base_url, asset), dst, exp)
            updated_assets = True
        if asset == "t3x-tokenizers.tar.gz":
            _safe_extract_tar_gz(dst, dist_dir)
            print(f"  ✅ Extracted tokenizers into {dist_dir}")

    if not skip_build:
        from wiki_core import resolve_cargo, rust_subprocess_env

        cargo_cmd = resolve_cargo()
        if not cargo_cmd:
            print("❌ `cargo` not found in PATH or CARGO_HOME. Install Rust via https://rustup.rs and re-run.")
            return 1

        env = rust_subprocess_env()
        env["RUSTFLAGS"] = (env.get("RUSTFLAGS", "") + " -C target-cpu=native").strip()
        print(f"🔨 Building native stacks-t3x (`RUSTFLAGS={env['RUSTFLAGS']} {cargo_cmd} build --release`)...", flush=True)
        subprocess.run([cargo_cmd, "build", "--release"], cwd=str(t3x_dir), env=env, check=True)
        print(f"  ✅ Built {p['binary']}")
        updated_assets = True

    if updated_assets:
        stop_t3x_daemon(repo_root)

    if not skip_sync:
        return t3x_sync_bank(repo_root)
    return 0


def t3x_package_release(
    repo_root: Path,
    *,
    out_dir: Path | None = None,
    repo: str = "ShabbyWhineYear/AgentStacks",
    tag: str = "v1.0.0-t3x",
) -> int:
    """Package tokenizers + generate `SHA256SUMS.txt` for zero-bloat GitHub Release / ModelScope upload."""
    p = get_t3x_paths(repo_root)
    dist_dir = p["t3xDir"] / "dist"
    target_dir = out_dir.resolve() if out_dir is not None else dist_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    tok_dirs = [dist_dir / "jasper-600m-tokenizer", dist_dir / "d3-mini-tokenizer"]
    missing = [str(x) for x in [p["jasperModel"], p["d3Model"], *tok_dirs] if not x.exists()]
    if missing:
        print("❌ Missing local dist artifacts required to package release:")
        for m in missing:
            print(f"  - {m}")
        return 1

    tok_tar = target_dir / "t3x-tokenizers.tar.gz"
    with tarfile.open(tok_tar, "w:gz") as tf:
        for td in tok_dirs:
            tf.add(td, arcname=td.name)

    assets_to_hash = [p["jasperModel"], p["d3Model"], tok_tar]
    lines = []
    for af in assets_to_hash:
        digest = _sha256_file(af)
        mb = af.stat().st_size / (1024.0 * 1024.0)
        lines.append(f"{digest}  {af.name}")
        print(f"  ✅ {af.name:28s} {mb:7.1f} MiB  sha256={digest}")

    sums_path = target_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    use_tag = "v1.0.0-t3x" if tag == "latest" else tag
    print(f"\n📄 Wrote release checksums: {sums_path}")
    print("\n🚀 Upload to GitHub Releases (2 GiB/file free unlimited CDN) with:")
    print(
        f"  gh release create {use_tag} --repo {repo} \\\n"
        f"    \"{p['jasperModel']}\" \\\n"
        f"    \"{p['d3Model']}\" \\\n"
        f"    \"{tok_tar}\" \\\n"
        f"    \"{sums_path}\" \\\n"
        f"    --title \"AgentStacks stacks-t3x 1.58-bit Weights ({use_tag})\""
    )
    print("\n📥 End-users install in 1 command after `git clone`:")
    print(f"  python3 .agents/skills/study/scripts/wiki_fts.py t3x install --repo {repo} --tag {use_tag}")
    return 0
