#!/usr/bin/env python3
"""Core utilities for the 3-Tier Orthogonal LLM Wiki (OKF v0.3 + Grounded Claims).

Provides zero-dependency YAML frontmatter parsing, surgical line-preserving
frontmatter updates (ported from LangChain OpenWiki's repairOkfFrontmatter),
OKF v0.3 Trust Tiers (`human:` vs `process:`), lifecycle & `stale_after` checks,
SHA-256 evidence fingerprinting, and card/script discovery.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def configure_utf8_stdio() -> None:
    """Ensure Windows consoles/pipes (cp936/cp1252) never crash on UTF-8/CJK/emoji stdout."""
    if os.name == "nt":
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(encoding="utf-8", errors="replace")
                except Exception:
                    pass


configure_utf8_stdio()

TIERS = ("foundations", "tools_craft", "workflows")
CARD_TYPES = ("core-rule", "craft-card", "style-card")
DOC_TYPES = ("concept-doc", "reference-case", "orientation-guide")
ALL_PAGE_TYPES = CARD_TYPES + DOC_TYPES
EPISTEMIC_STATUSES = ("canonical", "provisional", "empirical-refine")
LIFECYCLE_STATUSES = ("draft", "stable", "deprecated")
TRUST_TIERS = ("unverified", "machine-confirmed", "human-reviewed")
OKF_VERSION = "0.3"

RESERVED_FILENAMES = {
    "INSTRUCTIONS.md",
    "quickstart.md",
    "_domain_index.md",
    "_domain_gotchas.md",
    "_env_and_cli_gotchas.md",
    "index.md",
    "log.md",
    "CURRICULUM_GAPS.md",
}

# Sirchmunk (arXiv:2608.16185) DocumentTree adaptive depth & summary bounds
TREE_ADAPTIVE_DEPTH_THRESHOLDS: tuple[tuple[int, int], ...] = (
    (40_000, 4),
    (15_000, 3),
    (3_000, 2),
)
TOC_NODE_SUMMARY_MAX_CHARS = 240
MAX_PATTERNS_PER_CARD = 5
MAX_CONSTRAINTS_PER_CARD = 4
MAX_L0_MANAGED_BYTES = int(os.environ.get("WIKI_MAX_L0_MANAGED_BYTES", "3584"))
MAX_SUBTREE_BYTES = int(os.environ.get("WIKI_MAX_SUBTREE_BYTES", "12288"))

DEPS_BANNER_START = "<!-- WIKI-DEPS:START -->"
DEPS_BANNER_END = "<!-- WIKI-DEPS:END -->"
MANAGED_START = "<!-- WIKI-MANAGED:START -->"
MANAGED_END = "<!-- WIKI-MANAGED:END -->"


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root containing SCHEMA.md and wiki/."""
    cur = (start or Path.cwd()).resolve()
    script_dir = Path(__file__).resolve().parent
    for candidate in [cur, *cur.parents, script_dir, *script_dir.parents]:
        if (candidate / "SCHEMA.md").exists() and (candidate / "wiki").is_dir():
            return candidate
    return cur


def now_iso() -> str:
    """Return current UTC ISO-8601 / RFC 3339 timestamp with explicit offset (OKF v0.3)."""
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


_RFC3339_DATE_ONLY_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_RFC3339_DATETIME_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[Tt ](\d{2}):(\d{2}):(\d{2})(?:\.\d+)?(Z|z|[+-]\d{2}:\d{2})$"
)


def parse_rfc3339_utc(ts_val: Any) -> datetime | None:
    """Parse an OKF v0.3 §5 RFC 3339 timestamp (`date-time` with offset or `full-date` = 00:00:00Z).

    Per OKF v0.3 §5, a date-time without an explicit timezone offset (`Z` or `±HH:MM`) is invalid.
    """
    if ts_val is None or isinstance(ts_val, bool):
        return None
    s = str(ts_val).strip().strip('"').strip("'")
    if not s:
        return None
    m_date = _RFC3339_DATE_ONLY_RE.fullmatch(s)
    if m_date:
        try:
            return datetime(int(m_date.group(1)), int(m_date.group(2)), int(m_date.group(3)), tzinfo=timezone.utc)
        except ValueError:
            return None
    if not _RFC3339_DATETIME_RE.fullmatch(s):
        return None
    norm = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
    norm = norm.replace("t", "T", 1).replace(" ", "T", 1)
    try:
        dt = datetime.fromisoformat(norm)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def normalize_verified_events(raw_verified: Any) -> list[dict[str, str]]:
    """Normalize OKF v0.3 §5.2 `verified` field (accepts single `{by, at}` dict or list of dicts)."""
    items = [raw_verified] if isinstance(raw_verified, dict) else (raw_verified if isinstance(raw_verified, list) else [])
    events: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        by_v = str(item.get("by", "")).strip()
        at_v = str(item.get("at", "")).strip()
        if by_v and at_v:
            events.append({"by": by_v, "at": at_v})
    return events


def compute_trust_tier(frontmatter: dict[str, Any]) -> str:
    """Compute OKF v0.3 §5.3 trust tier (`human-reviewed`, `machine-confirmed`, or `unverified`).

    Only verification events with `at >= generated.at` (when `generated.at` is present) are current.
    When an agent rewrites a card after a human review, `generated.at > human.at`, automatically
    downgrading the card from `human-reviewed` until a human reviews the updated text again.
    """
    gen = frontmatter.get("generated")
    gen_dt: datetime | None = None
    if isinstance(gen, dict) and gen.get("at"):
        gen_dt = parse_rfc3339_utc(gen.get("at"))

    current_events: list[dict[str, str]] = []
    for ev in normalize_verified_events(frontmatter.get("verified")):
        ev_dt = parse_rfc3339_utc(ev["at"])
        if ev_dt is None:
            continue
        if gen_dt is None or ev_dt >= gen_dt:
            current_events.append(ev)

    if not current_events:
        return "unverified"
    if any(ev["by"].startswith("human:") for ev in current_events):
        return "human-reviewed"
    return "machine-confirmed"


def compute_lifecycle_and_staleness(
    frontmatter: dict[str, Any],
    now_utc: datetime | None = None,
) -> tuple[str, str, bool, str]:
    """Compute OKF v0.3 §5.4–5.5 `(lifecycle_status, superseded_by, is_stale, stale_reason)`."""
    raw_status = frontmatter.get("status")
    status = str(raw_status).strip() if raw_status is not None and str(raw_status).strip() else "stable"
    if status in EPISTEMIC_STATUSES:
        # Backward compatibility: legacy cards that wrote `status: canonical` alongside `epistemic_status`
        status = "stable"
    raw_sup = frontmatter.get("superseded_by")
    superseded_by = str(raw_sup).strip() if raw_sup is not None and str(raw_sup).strip() else ""

    raw_stale = frontmatter.get("stale_after")
    if raw_stale is None or str(raw_stale).strip() in ("", "null", "None"):
        return status, superseded_by, False, ""

    stale_str = str(raw_stale).strip()
    stale_dt = parse_rfc3339_utc(stale_str)
    if stale_dt is None:
        # OKF v0.3 §5.5: A `stale_after` value that cannot be parsed MUST NOT be treated as fresh.
        return status, superseded_by, True, f"malformed stale_after={stale_str!r}"

    ref_now = now_utc or datetime.now(timezone.utc)
    if ref_now >= stale_dt:
        return status, superseded_by, True, stale_str
    return status, superseded_by, False, ""


def resolve_okf_path_candidates(raw_ref: str, current_rel_path: str = "") -> list[str]:
    """Return candidate normalized targets (card ID or `wiki/`-relative paths) per OKF v0.3 §6.2 & §12.1."""
    ref = raw_ref.split("#", 1)[0].strip()
    if not ref:
        return []
    cands: list[str] = []
    if ref.startswith("/"):
        clean_root = ref.lstrip("/").removeprefix("wiki/")
        cands.append(clean_root)
        if clean_root.endswith(".md"):
            cands.append(clean_root[:-3])
        else:
            cands.append(clean_root + ".md")
    else:
        if current_rel_path and ("/" in ref or ref.endswith(".md") or ref.startswith(".")):
            cur_parent = Path(current_rel_path).parent
            rel_norm = os.path.normpath((cur_parent / ref).as_posix()).lstrip("./")
            cands.append(rel_norm)
            if rel_norm.endswith(".md"):
                cands.append(rel_norm[:-3])
            else:
                cands.append(rel_norm + ".md")
        clean = ref.removeprefix("wiki/").lstrip("./")
        cands.append(clean)
        if clean.endswith(".md"):
            cands.append(clean[:-3])
        else:
            cands.append(clean + ".md")
    return list(dict.fromkeys(c for c in cands if c))


def sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Stream a file through SHA-256 (multi-GB lecture videos must never be loaded into RAM at once)."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(chunk_size), b""):
            h.update(block)
    return "sha256:" + h.hexdigest()


def resolve_cargo() -> str | None:
    """Return the cargo executable every tool must share, or None when Rust is not installed.

    rustup's `~/.cargo/bin/cargo` wins over a distro `/usr/bin/cargo`: old distro toolchains cannot even
    parse a v4 `Cargo.lock`, which made `verify-suite` fail while the linter (using rustup cargo) passed.
    """
    import shutil

    exe = "cargo.exe" if os.name == "nt" else "cargo"
    cargo_home_env = (os.environ.get("CARGO_HOME") or "").strip()
    if cargo_home_env:
        env_cargo = Path(cargo_home_env) / "bin" / exe
        if env_cargo.exists():
            return str(env_cargo)
    home_cargo = Path.home() / ".cargo" / "bin" / exe
    if home_cargo.exists():
        return str(home_cargo)
    return shutil.which("cargo")


def _sdk_has_unsupported_preview_tbd(sdk_dir: Path) -> bool:
    """Return True if a macOS CLT preview SDK contains unsupported `arm64e.x1` tbd stubs that break `/usr/bin/ld`."""
    probe_tbds = (
        sdk_dir / "usr" / "lib" / "libSystem.tbd",
        sdk_dir / "System" / "Library" / "Frameworks" / "Metal.framework" / "Metal.tbd",
    )
    for tbd in probe_tbds:
        if tbd.is_file():
            try:
                head = tbd.read_text(encoding="utf-8", errors="ignore")[:4096]
                if "arm64e.x1" in head:
                    return True
            except OSError:
                pass
    return False


def rust_subprocess_env() -> dict[str, str]:
    """Environment for cargo subprocesses (pins a linker-compatible SDKROOT on macOS Command Line Tools installs)."""
    env = os.environ.copy()
    sdks_root = Path("/Library/Developer/CommandLineTools/SDKs")
    if sdks_root.is_dir():
        default_sdk = sdks_root / "MacOSX.sdk"
        chosen: Path | None = None
        if default_sdk.exists():
            resolved = default_sdk.resolve()
            if resolved.is_dir() and not _sdk_has_unsupported_preview_tbd(resolved):
                chosen = resolved
        if chosen is None:
            candidates = sorted(
                (p.resolve() for p in sdks_root.glob("MacOSX*.sdk") if p.is_dir() and p.name != "MacOSX.sdk"),
                key=lambda p: p.name,
                reverse=True,
            )
            for cand in candidates:
                if not _sdk_has_unsupported_preview_tbd(cand):
                    chosen = cand
                    break
            if chosen is None and default_sdk.exists():
                chosen = default_sdk.resolve()
        if chosen is not None:
            env["SDKROOT"] = str(chosen)
    return env


def canonicalize_script_key(raw_script: str) -> str:
    """Normalize script paths/filenames (`wiki/.../foo.rs`, `foo.rs`, `foo.py`, `foo`) to canonical stem `foo`."""
    name = Path(str(raw_script).strip()).name
    for ext in (".rs", ".py", ".jsx", ".sh", ".mjs", ".js", ".ts"):
        if name.endswith(ext) and len(name) > len(ext):
            return name[: -len(ext)]
    return name


def wiki_rust_scripts(wiki_root: Path) -> list[Path]:
    """All Rust scripts that must be registered as Cargo `[[bin]]` targets (single source of truth)."""
    return sorted(
        s for s in wiki_root.rglob("*.rs")
        if "scripts" in s.parts and not s.name.startswith("test_") and "target" not in s.parts
    )


def frontmatter_scalar_problems(raw_frontmatter_lines: list[str], key: str) -> list[str]:
    """Detect YAML shapes that silently corrupt a single-line routing field such as `description`.

    - Block scalars (`description: >-` / `|`) parse to the literal indicator here, and to a multi-line
      string in real YAML parsers; either way the routing key is no longer a single line.
    - An unquoted ` #` starts a YAML comment, so `... 按 #section 点读` is truncated by every YAML parser
      (including this one and Obsidian). The fix is to quote the value.
    """
    problems: list[str] = []
    for line in raw_frontmatter_lines:
        if not line.startswith(f"{key}:"):
            continue
        value = line.split(":", 1)[1].strip()
        if value[:1] in ("|", ">"):
            problems.append(f"'{key}' uses a YAML block scalar ('{value[:2]}'); it must be a single-line value")
        elif value and value[0] not in ("'", '"') and " #" in value:
            problems.append(
                f"'{key}' contains an unquoted ' #', which YAML treats as a comment and truncates; wrap the value in quotes"
            )
    return problems


def write_text_if_changed(path: Path, content: str) -> bool:
    """Write text to `path` ONLY if its byte content actually changed (preserves mtime & Prefix/File Cache)."""
    if path.exists():
        try:
            existing = path.read_text(encoding="utf-8")
            if existing == content:
                return False
        except Exception:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return True


def write_json_if_changed(
    path: Path,
    data: dict[str, Any],
    volatile_keys: tuple[str, ...] = ("updatedAt", "lastFinalizedAt"),
    compact: bool = False,
) -> bool:
    """Write JSON to `path` ONLY if non-volatile fields changed (prevents timestamp-only churn)."""
    if path.exists():
        try:
            existing_raw = path.read_text(encoding="utf-8")
            is_compact_now = not existing_raw.startswith("{\n ")
            existing_data = json.loads(existing_raw)
            if isinstance(existing_data, dict) and (is_compact_now == compact):
                clean_old = {k: v for k, v in existing_data.items() if k not in volatile_keys}
                clean_new = {k: v for k, v in data.items() if k not in volatile_keys}
                if clean_old == clean_new:
                    return False
        except Exception:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = (
        json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        if compact
        else json.dumps(data, ensure_ascii=False, indent=2)
    )
    path.write_text(serialized + "\n", encoding="utf-8")
    return True



def strip_deps_banner(body: str) -> str:
    """Remove the auto-injected dependency banner when measuring or hashing body content."""
    pattern = re.compile(
        r"^" + re.escape(DEPS_BANNER_START) + r".*?" + re.escape(DEPS_BANNER_END) + r"\n*",
        re.DOTALL,
    )
    return pattern.sub("", body.lstrip("\n"))


def parse_simple_yaml_value(val_str: str) -> Any:
    """Parse a single-line YAML scalar, inline list, or inline dict."""
    s = val_str.strip()
    if not s:
        return ""
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [parse_simple_yaml_value(item) for item in _split_top_level(inner, ",")]
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        result: dict[str, Any] = {}
        for part in _split_top_level(inner, ","):
            if ":" in part:
                k, v = part.split(":", 1)
                result[k.strip()] = parse_simple_yaml_value(v)
        return result
    if s in ("true", "True"):
        return True
    if s in ("false", "False"):
        return False
    if re.fullmatch(r"-?\d+", s):
        return int(s)
    return s


def _split_top_level(text: str, sep: str) -> list[str]:
    """Split string by sep ignoring occurrences inside quotes, brackets, or braces."""
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    in_quote: str | None = None
    for ch in text:
        if in_quote:
            cur.append(ch)
            if ch == in_quote:
                in_quote = None
        else:
            if ch in ('"', "'"):
                in_quote = ch
                cur.append(ch)
            elif ch in ("[", "{"):
                depth += 1
                cur.append(ch)
            elif ch in ("]", "}"):
                depth = max(0, depth - 1)
                cur.append(ch)
            elif ch == sep and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


@dataclass
class ParsedMarkdown:
    frontmatter: dict[str, Any]
    raw_frontmatter_lines: list[str]
    body: str
    has_frontmatter: bool


def parse_markdown(content: str) -> ParsedMarkdown:
    """Parse YAML frontmatter and markdown body without external dependencies."""
    lines = content.splitlines()
    if not lines or lines[0].strip() != "---":
        return ParsedMarkdown(frontmatter={}, raw_frontmatter_lines=[], body=content, has_frontmatter=False)

    end_idx = -1
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break

    if end_idx == -1:
        return ParsedMarkdown(frontmatter={}, raw_frontmatter_lines=[], body=content, has_frontmatter=False)

    fm_lines = lines[1:end_idx]
    body = "\n".join(lines[end_idx + 1 :])
    if content.endswith("\n") and not body.endswith("\n"):
        body += "\n"

    fm: dict[str, Any] = {}
    current_key: str | None = None
    current_list: list[Any] | None = None

    i = 0
    while i < len(fm_lines):
        line = fm_lines[i]
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        # Top-level key
        if not line.startswith(" ") and not line.startswith("\t") and ":" in line:
            key, val_part = line.split(":", 1)
            key = key.strip()
            val_part = val_part.strip()
            # Strip inline comments unless inside quotes
            if val_part and not val_part.startswith(('"', "'", "{", "[")) and " #" in val_part:
                val_part = val_part.split(" #", 1)[0].strip()
            if val_part == "":
                current_key = key
                current_list = []
                fm[key] = current_list
            else:
                current_key = None
                current_list = None
                fm[key] = parse_simple_yaml_value(val_part)
            i += 1
            continue

        # Indented list item under current_key
        if current_key is not None and current_list is not None and stripped.startswith("- "):
            item_body = stripped[2:].strip()
            # Check if it's a multi-line dict item in a list (e.g. `- role: generator\n    path: ...`)
            if ":" in item_body and not item_body.startswith(("{", '"', "'")) and not item_body.startswith(("raw://", "script://", "wiki://", "http://", "https://")):
                k1, v1 = item_body.split(":", 1)
                obj: dict[str, Any] = {k1.strip(): parse_simple_yaml_value(v1)}
                i += 1
                while i < len(fm_lines):
                    sub = fm_lines[i]
                    sub_s = sub.strip()
                    if sub.startswith("    ") and not sub_s.startswith("- ") and ":" in sub_s:
                        sk, sv = sub_s.split(":", 1)
                        obj[sk.strip()] = parse_simple_yaml_value(sv)
                        i += 1
                    else:
                        break
                current_list.append(obj)
                continue
            else:
                current_list.append(parse_simple_yaml_value(item_body))
                i += 1
                continue

        i += 1

    return ParsedMarkdown(
        frontmatter=fm,
        raw_frontmatter_lines=fm_lines,
        body=body,
        has_frontmatter=True,
    )


def format_yaml_field(key: str, value: Any) -> list[str]:
    """Serialize a single frontmatter field into clean YAML lines."""
    if isinstance(value, list):
        if not value:
            return [f"{key}: []"]
        lines = [f"{key}:"]
        for item in value:
            if isinstance(item, dict):
                # Inline dict if small (like verified stamp), or multi-line if script entry
                if set(item.keys()) <= {"by", "at"}:
                    by_v = item.get("by", "")
                    at_v = item.get("at", "")
                    lines.append(f'  - {{ by: "{by_v}", at: "{at_v}" }}')
                else:
                    first = True
                    for k, v in item.items():
                        prefix = "  - " if first else "    "
                        lines.append(f"{prefix}{k}: {_format_scalar(v)}")
                        first = False
            else:
                lines.append(f"  - {_format_scalar(item)}")
        return lines
    if isinstance(value, dict):
        parts = [f'{k}: "{v}"' for k, v in value.items()]
        return [f"{key}: {{ {', '.join(parts)} }}"]
    return [f"{key}: {_format_scalar(value)}"]


def _format_scalar(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    s = str(val)
    if not s:
        return '""'
    if any(ch in s for ch in (":", "#", "[", "]", "{", "}")) and not s.startswith(("raw://", "script://", "wiki://")):
        escaped = s.replace('"', '\\"')
        return f'"{escaped}"'
    return s


def surgical_update_frontmatter(content: str, updates: dict[str, Any]) -> str:
    """Update or insert specific YAML frontmatter keys while preserving other lines and body byte-for-byte."""
    parsed = parse_markdown(content)
    if not parsed.has_frontmatter:
        fm_lines: list[str] = []
        for k, v in updates.items():
            fm_lines.extend(format_yaml_field(k, v))
        return "---\n" + "\n".join(fm_lines) + "\n---\n\n" + content

    # Identify blocks per top-level key in raw_frontmatter_lines
    lines = parsed.raw_frontmatter_lines
    blocks: list[tuple[str | None, list[str]]] = []
    cur_key: str | None = None
    cur_block: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not line.startswith((" ", "\t")) and ":" in line and not stripped.startswith("#"):
            if cur_block:
                blocks.append((cur_key, cur_block))
            cur_key = line.split(":", 1)[0].strip()
            cur_block = [line]
        else:
            cur_block.append(line)
    if cur_block:
        blocks.append((cur_key, cur_block))

    remaining = dict(updates)
    new_fm_lines: list[str] = []
    for k, blk in blocks:
        if k is not None and k in remaining:
            new_Val = remaining.pop(k)
            if new_Val is not None:
                new_fm_lines.extend(format_yaml_field(k, new_Val))
        else:
            new_fm_lines.extend(blk)

    for k, v in remaining.items():
        if v is not None:
            new_fm_lines.extend(format_yaml_field(k, v))

    body_part = parsed.body
    if body_part and not body_part.startswith("\n"):
        body_part = "\n" + body_part
    return "---\n" + "\n".join(new_fm_lines) + "\n---" + body_part


def replace_managed_block(content: str, block_body: str, start_marker: str = MANAGED_START, end_marker: str = MANAGED_END) -> str:
    """Replace content inside <!-- WIKI-MANAGED:START --> ... <!-- WIKI-MANAGED:END -->."""
    replacement = f"{start_marker}\n{block_body.rstrip()}\n{end_marker}"
    pattern = re.compile(re.escape(start_marker) + r".*?" + re.escape(end_marker), re.DOTALL)
    if pattern.search(content):
        return pattern.sub(lambda _: replacement, content)
    return content.rstrip() + "\n\n" + replacement + "\n"


def resolve_evidence_fingerprint(repo_root: Path, resource_uri: str) -> tuple[bool, str]:
    """Resolve a Grounded Claim evidence URI (`raw://`, `script://`, `wiki://`) and compute its SHA-256 fingerprint.

    Returns (exists_and_valid, fingerprint).
    """
    if "://" not in resource_uri:
        return False, ""
    scheme, rest = resource_uri.split("://", 1)
    path_part, _, fragment = rest.partition("#")
    path_part = path_part.lstrip("/")

    if scheme == "raw":
        target = repo_root / "raw" / path_part if not path_part.startswith("raw/") else repo_root / path_part
    elif scheme == "script":
        target = repo_root / path_part if path_part.startswith("wiki/") else repo_root / "wiki" / path_part
    elif scheme == "wiki":
        target = repo_root / path_part if path_part.startswith("wiki/") else repo_root / "wiki" / path_part
    else:
        return False, ""

    if not target.exists() or not target.is_file():
        if scheme == "raw":
            # 1. Exact receipt match always takes priority (e.g., `foo.mp4` -> `foo.mp4.receipt.json`)
            exact_receipt = target.with_name(target.name + ".receipt.json")
            if exact_receipt.is_file():
                try:
                    receipt = json.loads(exact_receipt.read_text(encoding="utf-8"))
                    base_hash = str(receipt.get("sha256", ""))
                    if base_hash:
                        return True, (sha256_text(f"{base_hash}#{fragment}") if fragment else base_hash)
                except Exception:
                    pass
            # 2. Fallback: stem-prefix receipt or same-extension sibling (e.g., YouTube ID `H2ZerTdtudk.en.vtt` -> `H2ZerTdtudk_*.en.vtt`)
            cand_receipts: list[Path] = []
            base_stem = re.sub(
                r"\.(en\.vtt|zh\.vtt|vtt|srt|mp4|mkv|mov|webm|wav|mp3|flac|pdf|epub)$",
                "",
                target.name,
                flags=re.IGNORECASE,
            )
            if base_stem and target.parent.is_dir():
                cand_receipts.append(target.parent / f"{base_stem}.receipt.json")
                cand_receipts.append(target.parent / f"{base_stem}.mp4.receipt.json")
                for sib in sorted(target.parent.iterdir()):
                    if not sib.is_file():
                        continue
                    sib_stem = re.sub(
                        r"\.(en\.vtt|zh\.vtt|vtt|srt|mp4|mkv|mov|webm|wav|mp3|flac|pdf|epub)?(\.receipt\.json)?$",
                        "",
                        sib.name,
                        flags=re.IGNORECASE,
                    )
                    if sib.name.endswith(".receipt.json") and (
                        sib.name.startswith(base_stem + ".")
                        or sib.name.startswith(base_stem + "_")
                        or (len(sib_stem) >= 8 and base_stem.startswith(sib_stem))
                    ):
                        cand_receipts.append(sib)
                    elif (
                        not sib.name.endswith(".receipt.json")
                        and sib.suffix.lower() == target.suffix.lower()
                        and (
                            sib.name.startswith(base_stem + "_")
                            or sib.name.startswith(base_stem + ".")
                            or (len(sib_stem) >= 8 and base_stem.startswith(sib_stem))
                        )
                    ):
                        target = sib
                        break
            if not target.exists() or not target.is_file():
                for receipt_path in cand_receipts:
                    if receipt_path.is_file():
                        try:
                            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                            base_hash = str(receipt.get("sha256", ""))
                            if base_hash:
                                if fragment:
                                    return True, sha256_text(f"{base_hash}#{fragment}")
                                return True, base_hash
                        except Exception:
                            pass
        if not target.exists() or not target.is_file():
            return False, ""

    # If line range fragment `#L10-L25` is provided on a text/script file
    line_match = re.fullmatch(r"L(\d+)(?:-L?(\d+))?", fragment)
    if line_match and scheme in ("script", "wiki"):
        start_line = int(line_match.group(1))
        end_line = int(line_match.group(2) or start_line)
        try:
            file_lines = target.read_text(encoding="utf-8").splitlines()
            if start_line < 1 or end_line > len(file_lines) or start_line > end_line:
                return False, ""
            snippet = "\n".join(file_lines[start_line - 1 : end_line])
            return True, sha256_text(snippet)
        except Exception:
            return False, ""

    # For wiki:// markdown references without line ranges, hash clean body (excluding frontmatter timestamps & banners)
    if scheme == "wiki" and target.suffix == ".md":
        parsed_md = parse_markdown(target.read_text(encoding="utf-8"))
        clean_md = strip_deps_banner(parsed_md.body).strip()
        if fragment:
            clean_md += f"#{fragment}"
        return True, sha256_text(clean_md)

    # For binary/multimodal files or whole-file references, hash file bytes + fragment metadata.
    # Raw files are fingerprinted exactly like their `.receipt.json` (whole-file sha256, then `#fragment`),
    # so a claim keeps the same fingerprint before and after `prune-raw` replaces the media with a receipt.
    base_hash = sha256_file(target)
    if scheme == "raw":
        return True, sha256_text(f"{base_hash}#{fragment}") if fragment else base_hash
    if not fragment:
        return True, base_hash
    h = hashlib.sha256()
    with target.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    h.update(f"#{fragment}".encode("utf-8"))
    return True, "sha256:" + h.hexdigest()


def legacy_raw_fragment_fingerprint(repo_root: Path, resource_uri: str) -> str:
    """Fingerprint formula used before v2.1 for an on-disk raw file with a `#fragment` (bytes + '#frag').

    Only used to silently migrate existing claims to the unified receipt-compatible formula.
    """
    if not resource_uri.startswith("raw://") or "#" not in resource_uri:
        return ""
    path_part, _, fragment = resource_uri[len("raw://"):].partition("#")
    path_part = path_part.lstrip("/")
    target = repo_root / path_part if path_part.startswith("raw/") else repo_root / "raw" / path_part
    if not target.is_file():
        return ""
    h = hashlib.sha256()
    with target.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    h.update(f"#{fragment}".encode("utf-8"))
    return "sha256:" + h.hexdigest()


def slugify_heading(title: str) -> str:
    """Deterministic GitHub-style section anchor slugifier."""
    s = title.lower().strip()
    s = re.sub(r"[^\w\u4e00-\u9fff\s-]", "", s)
    s = re.sub(r"[\s_]+", "-", s).strip("-")
    return s or "section"


# Chinese particles / request filler.
# Pure grammatical particles never form 2-char domain root terms ("色的", "的阴", "了吗").
# Polysemous characters like "着", "过", "了" are only filtered as 1-char tokens or when paired with another
# filler/particle char, preserving domain terms like "着色" (shader), "过渡" (transition), "过门" (drum fill),
# "过曝" (overexposure), "过载" (overdrive), "过滤" (filter), and "明了" (clarity).
_CJK_PURE_PARTICLES = set("的吗呢吧啊么")
_CJK_FILLER = set("了着过我你他她它们帮请把给让这那个一些下和与及或在是有要想就也都很")
_CJK_STOP_BIGRAMS = {
    "怎么", "如何", "什么", "一下", "一个", "这个", "那个", "可以", "需要",
    "进行", "时候", "帮忙", "能否", "是否", "看着", "有着", "随着", "通过",
    "经过", "超过", "完了", "好了", "为了", "除了",
}


def is_noise_cjk_token(tok: str) -> bool:
    """True for CJK query tokens that carry no retrieval signal."""
    if not tok or not re.fullmatch(r"[\u4e00-\u9fff]+", tok):
        return False
    if len(tok) == 1:
        return tok in _CJK_PURE_PARTICLES or tok in _CJK_FILLER
    if len(tok) == 2:
        return (
            tok in _CJK_STOP_BIGRAMS
            or any(c in _CJK_PURE_PARTICLES for c in tok)
            or all(c in _CJK_FILLER for c in tok)
        )
    return False


@dataclass
class TreeNode:
    """PageIndex / Sirchmunk (arXiv:2608.16185) document tree node."""

    node_id: str
    slug: str
    title: str
    summary: str
    char_range: tuple[int, int]
    line_range: tuple[int, int]
    level: int = 2
    quant_rule_count: int = 0
    table_count: int = 0
    has_mermaid: bool = False
    prefix_summary: str = ""
    cross_refs: list[str] = field(default_factory=list)
    oversized: bool = False
    children: list["TreeNode"] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "nodeId": self.node_id,
            "slug": self.slug,
            "title": self.title,
            "summary": self.summary,
            "charRange": list(self.char_range),
            "lineRange": list(self.line_range),
            "level": self.level,
            "quantRuleCount": self.quant_rule_count,
            "tableCount": self.table_count,
            "hasMermaid": self.has_mermaid,
            "children": [c.to_dict() for c in self.children],
        }
        if self.prefix_summary:
            out["prefixSummary"] = self.prefix_summary
        if self.cross_refs:
            out["crossRefs"] = self.cross_refs
        if self.oversized:
            out["oversized"] = True
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TreeNode":
        cr = data.get("charRange", [0, 0])
        lr = data.get("lineRange", [1, 1])
        return cls(
            node_id=str(data.get("nodeId", "N01")),
            slug=str(data.get("slug", "overview")),
            title=str(data.get("title", "Overview")),
            summary=str(data.get("summary", "")),
            char_range=(int(cr[0]), int(cr[1])) if len(cr) >= 2 else (0, 0),
            line_range=(int(lr[0]), int(lr[1])) if len(lr) >= 2 else (1, 1),
            level=int(data.get("level", 2)),
            quant_rule_count=int(data.get("quantRuleCount", 0)),
            table_count=int(data.get("tableCount", 0)),
            has_mermaid=bool(data.get("hasMermaid", False)),
            prefix_summary=str(data.get("prefixSummary", "")),
            cross_refs=[str(x) for x in data.get("crossRefs", []) if isinstance(x, str)],
            oversized=bool(data.get("oversized", False)),
            children=[cls.from_dict(c) for c in data.get("children", []) if isinstance(c, dict)],
        )


@dataclass
class DocumentTree:
    """PageIndex / Sirchmunk hierarchical tree index for a single Wiki card."""

    page_id: str
    rel_path: str
    body_hash: str
    total_chars: int
    total_lines: int
    max_depth: int
    nodes: list[TreeNode] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pageId": self.page_id,
            "relPath": self.rel_path,
            "bodyHash": self.body_hash,
            "totalChars": self.total_chars,
            "totalLines": self.total_lines,
            "maxDepth": self.max_depth,
            "nodes": [n.to_dict() for n in self.nodes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentTree":
        return cls(
            page_id=str(data.get("pageId", "")),
            rel_path=str(data.get("relPath", "")),
            body_hash=str(data.get("bodyHash", "")),
            total_chars=int(data.get("totalChars", 0)),
            total_lines=int(data.get("totalLines", 0)),
            max_depth=int(data.get("maxDepth", 2)),
            nodes=[TreeNode.from_dict(n) for n in data.get("nodes", []) if isinstance(n, dict)],
        )

    def all_flat_nodes(self) -> list[TreeNode]:
        out: list[TreeNode] = []
        for n in self.nodes:
            out.append(n)
            for c in n.children:
                out.append(c)
                out.extend(c.children)
        return out


_QUANT_RULE_RE = re.compile(
    r"(\d+(\.\d+)?\s*(%|dB|dBFS|Hz|kHz|ms|s|BPM|st|cent|拍|小节|度|音分|行|字|px|pt|g|mg|kcal)|"
    r"[<>≤≥]=?\s*-?\d+|\[\s*-?\d+[^]]*\]|严禁|不得超过|至少|必须)",
    re.IGNORECASE,
)


def _summarize_section_lines(sec_lines: list[str], max_chars: int = TOC_NODE_SUMMARY_MAX_CHARS) -> str:
    """Extract a high-signal <=240 char summary from section lines (bold rule headers + first claims)."""
    bolds: list[str] = []
    plain_snippets: list[str] = []
    in_code = False
    for ln in sec_lines[1:]:
        s = ln.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not s or s.startswith(("| ---", "| :---", "<!--", "---")):
            continue
        for m in re.finditer(r"\*\*([^\*\n]{3,75})\*\*", s):
            b = m.group(1).strip().rstrip("：:")
            if b and b not in bolds and not b.startswith("跨层强绑定"):
                bolds.append(b)
        if not bolds and len(plain_snippets) < 2 and not s.startswith(("#", "|")):
            clean_s = re.sub(r"[`*_>#\[\]]+", "", s).strip()
            if len(clean_s) >= 8:
                plain_snippets.append(clean_s)

    if bolds:
        summary = " · ".join(bolds[:5])
    elif plain_snippets:
        summary = " ".join(plain_snippets)
    else:
        summary = "(包含图表/代码/参数矩阵)"
    if len(summary) > max_chars:
        summary = summary[: max_chars - 1].rstrip() + "…"
    return summary


_CROSS_REF_RE = re.compile(
    r"(?:\[\[([^\]]+)\]\]|`([a-z]{2,4}-[a-z0-9-]+(?:#[a-z0-9-]+)?)`|\((?:wiki/)?([a-z0-9_/-]+\.md(?:#[a-z0-9-]+)?)\))",
    re.IGNORECASE,
)


def _extract_section_cross_refs(sec_text: str, self_page_id: str) -> list[str]:
    """Extract PageIndex-style cross-section / cross-card pointers cited inside a section."""
    refs: list[str] = []
    for m in _CROSS_REF_RE.finditer(sec_text):
        val = (m.group(1) or m.group(2) or m.group(3) or "").strip()
        if not val or val == self_page_id:
            continue
        if val not in refs:
            refs.append(val)
        if len(refs) >= 8:
            break
    return refs


def _annotate_tree_hierarchy(nodes: list[TreeNode]) -> None:
    """Populate PageIndex `prefix_summary` for parent nodes with children & `oversized` flag on >8KB leaves."""
    for n in nodes:
        if n.children:
            _annotate_tree_hierarchy(n.children)
            child_titles = [f"{c.title} (`#{c.slug}`)" for c in n.children[:6]]
            more = f" (+{len(n.children) - 6} more)" if len(n.children) > 6 else ""
            n.prefix_summary = f"Contains {len(n.children)} subsection(s): " + ", ".join(child_titles) + more
            n.oversized = False
        else:
            span = max(0, n.char_range[1] - n.char_range[0])
            n.oversized = span > 8000


def build_document_tree(
    page_id: str,
    rel_path: str,
    clean_body: str,
    body_hash: str,
) -> DocumentTree:
    """Build a Sirchmunk / PageIndex hierarchical DocumentTree from a Markdown card's clean_body."""
    text = clean_body.strip()
    lines = text.splitlines()
    total_chars = len(text)
    total_lines = len(lines)

    max_depth = 2
    for min_c, depth in TREE_ADAPTIVE_DEPTH_THRESHOLDS:
        if total_chars >= min_c:
            max_depth = depth
            break

    # Locate all H2 / H3 (and H4 if max_depth >= 4) headings outside fenced code blocks
    raw_headings: list[tuple[int, int, int, str]] = []  # (line_idx_0, char_offset, level, title)
    in_code = False
    char_cursor = 0
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("```"):
            in_code = not in_code
        elif not in_code:
            m = re.match(r"^(#{2,4})\s+(.+)$", s)
            if m:
                lvl = len(m.group(1))
                if lvl <= max(3, max_depth):
                    raw_headings.append((idx, char_cursor, lvl, m.group(2).strip()))
        char_cursor += len(ln) + 1

    if not raw_headings:
        # Single-node fallback for short cards without H2
        q_cnt = sum(1 for ln in lines if _QUANT_RULE_RE.search(ln))
        t_cnt = sum(1 for ln in lines if ln.strip().startswith("| ---"))
        node = TreeNode(
            node_id="N01",
            slug="overview",
            title="Overview",
            summary=_summarize_section_lines(["# Overview", *lines]),
            char_range=(0, total_chars),
            line_range=(1, max(1, total_lines)),
            level=2,
            quant_rule_count=q_cnt,
            table_count=t_cnt,
            has_mermaid="```mermaid" in text,
            cross_refs=_extract_section_cross_refs(text, page_id),
            oversized=total_chars > 8000,
        )
        return DocumentTree(
            page_id=page_id,
            rel_path=rel_path,
            body_hash=body_hash,
            total_chars=total_chars,
            total_lines=total_lines,
            max_depth=max_depth,
            nodes=[node],
        )

    # First build flat spans for each heading up to the next heading of <= level
    flat_nodes: list[TreeNode] = []
    for i, (l_idx, c_off, lvl, h_title) in enumerate(raw_headings):
        end_l_idx = total_lines
        end_c_off = total_chars
        for j in range(i + 1, len(raw_headings)):
            next_l_idx, next_c_off, next_lvl, _ = raw_headings[j]
            if next_lvl <= lvl:
                end_l_idx = next_l_idx
                end_c_off = max(c_off, next_c_off - 1)
                break
        sec_lines = lines[l_idx:end_l_idx]
        sec_text = "\n".join(sec_lines)
        q_cnt = sum(1 for ln in sec_lines if _QUANT_RULE_RE.search(ln))
        t_cnt = sum(1 for ln in sec_lines if ln.strip().startswith(("| ---", "| :---")))
        flat_nodes.append(
            TreeNode(
                node_id=f"N{i + 1:02d}",
                slug=slugify_heading(h_title),
                title=h_title,
                summary=_summarize_section_lines(sec_lines),
                char_range=(c_off, end_c_off),
                line_range=(l_idx + 1, max(l_idx + 1, end_l_idx)),
                level=lvl,
                quant_rule_count=q_cnt,
                table_count=t_cnt,
                has_mermaid="```mermaid" in sec_text,
                cross_refs=_extract_section_cross_refs(sec_text, page_id),
            )
        )

    # Nest H3 under H2 (and H4 under H3)
    top_nodes: list[TreeNode] = []
    h2_cur: TreeNode | None = None
    h3_cur: TreeNode | None = None
    for node in flat_nodes:
        if node.level == 2:
            top_nodes.append(node)
            h2_cur = node
            h3_cur = None
        elif node.level == 3:
            if h2_cur is not None:
                h2_cur.children.append(node)
            else:
                top_nodes.append(node)
            h3_cur = node
        else:
            if h3_cur is not None:
                h3_cur.children.append(node)
            elif h2_cur is not None:
                h2_cur.children.append(node)
            else:
                top_nodes.append(node)

    _annotate_tree_hierarchy(top_nodes)

    return DocumentTree(
        page_id=page_id,
        rel_path=rel_path,
        body_hash=body_hash,
        total_chars=total_chars,
        total_lines=total_lines,
        max_depth=max_depth,
        nodes=top_nodes,
    )


def extract_card_patterns_and_constraints(
    fm: dict[str, Any],
    description: str,
    clean_body: str,
    page_type: str,
    tier: str,
    subdir: str,
) -> tuple[list[str], list[dict[str, str]], int]:
    """Extract Sirchmunk-style (patterns, constraints, abstraction_level) contract from a card."""
    # 1. AbstractionLevel (1=TECHNIQUE .. 5=PHILOSOPHY)
    if subdir == "00_core_aesthetics" or page_type == "core-rule":
        abs_level = 5
    elif page_type in ("concept-doc", "reference-case"):
        abs_level = 4
    elif tier == "workflows":
        abs_level = 3
    elif subdir == "01_craft_playbooks" and tier == "foundations":
        abs_level = 2
    else:
        abs_level = 1

    # 2. Patterns (3-5 quantitative core rules / mechanisms)
    patterns: list[str] = []
    fm_patterns = fm.get("patterns")
    if isinstance(fm_patterns, list):
        for p in fm_patterns:
            if isinstance(p, str) and p.strip():
                patterns.append(p.strip()[:180])

    if len(patterns) < MAX_PATTERNS_PER_CARD:
        in_code = False
        candidate_lines: list[tuple[int, str]] = []
        for ln in clean_body.splitlines():
            s = ln.strip()
            if s.startswith("```"):
                in_code = not in_code
                continue
            if in_code or not s or s.startswith(("#", "| ---", "| :---", "> [!", "<!--")):
                continue
            if re.match(r"^(\d+\.|[-*])\s+", s):
                clean_ln = re.sub(r"^(\d+\.|[-*])\s+", "", s).strip()
                clean_ln = re.sub(r"\*\*([^\*]+)\*\*", r"\1", clean_ln)
                if len(clean_ln) < 15:
                    continue
                score = 0
                if _QUANT_RULE_RE.search(clean_ln):
                    score += 3
                if "**" in s:
                    score += 2
                if "严禁" in clean_ln or "必须" in clean_ln or "铁律" in clean_ln:
                    score += 2
                if len(clean_ln) > 165:
                    clean_ln = clean_ln[:162].rstrip() + "…"
                candidate_lines.append((score, clean_ln))

        candidate_lines.sort(key=lambda x: x[0], reverse=True)
        for _, cln in candidate_lines:
            if len(patterns) >= MAX_PATTERNS_PER_CARD:
                break
            if cln not in patterns:
                patterns.append(cln)

    # 3. Constraints (Barrier Edges & Negative Redlines)
    constraints: list[dict[str, str]] = []
    fm_constraints = fm.get("constraints")
    if isinstance(fm_constraints, list):
        for c in fm_constraints:
            if isinstance(c, dict) and c.get("description"):
                constraints.append({
                    "condition": str(c.get("condition", "domain_active")),
                    "severity": str(c.get("severity", "high")),
                    "description": str(c.get("description", ""))[:160],
                })

    # Extract negative boundary from description ("不适用于..." / "Not for...")
    if description:
        m_not = re.search(r"(不适用于[^。；\n]+|禁止用于[^。；\n]+|Not for [^.;\n]+)", description, re.IGNORECASE)
        if m_not and len(constraints) < MAX_CONSTRAINTS_PER_CARD:
            constraints.append({
                "condition": "scope_exclusion",
                "severity": "high",
                "description": m_not.group(1).strip()[:160],
            })

    # Extract explicit redline constraints from body ("严禁..." / "NEVER...")
    for ln in clean_body.splitlines():
        if len(constraints) >= MAX_CONSTRAINTS_PER_CARD:
            break
        s = ln.strip()
        if ("严禁" in s or "绝对禁止" in s or "NEVER " in s) and not s.startswith(("#", "<!--")):
            clean_c = re.sub(r"^(\d+\.|[-*>])\s*", "", s)
            clean_c = re.sub(r"\*\*([^\*]+)\*\*", r"\1", clean_c).strip()
            if 12 <= len(clean_c) <= 180 and not any(c["description"] == clean_c for c in constraints):
                constraints.append({
                    "condition": "hard_redline",
                    "severity": "high",
                    "description": clean_c[:160],
                })

    return patterns[:MAX_PATTERNS_PER_CARD], constraints[:MAX_CONSTRAINTS_PER_CARD], abs_level


_NEG_CLAUSE_LEAD_RE = re.compile(
    r"^\s*(?:"
    r"不适用于|不用于|禁止用于|不要用于|切勿用于|严禁用于|仅不适用于|跳过|无需|"
    r"日常[^，,。；;\n]{0,16}不(?:需要|适用)|"
    r"not\s+for\b|do\s+not\s+use\b|don't\s+use\b|skip\s+when\b|never\s+use\s+for\b"
    r")",
    re.IGNORECASE,
)
_INLINE_NEG_SPLIT_RE = re.compile(
    r"(?:[；;。\n]+|\.\s+|[，,]\s*(?=(?:不适用于|不用于|禁止用于|不要用于|切勿用于|严禁用于|跳过|"
    r"not\s+for\b|do\s+not\s+use\b|don't\s+use\b|skip\s+when\b)))",
    re.IGNORECASE,
)


def split_positive_and_negative_description(description: str) -> tuple[str, str]:
    """Split an OKF description into (positive_when_to_use, negative_when_to_skip).

    Prevents exclusion clauses (e.g. '不适用于平面图标') from polluting positive lexical
    matching while enabling explicit negative-scope penalty gates during precision reranking.
    """
    if not description or not description.strip():
        return "", ""
    pos_parts: list[str] = []
    neg_parts: list[str] = []
    for raw_clause in _INLINE_NEG_SPLIT_RE.split(description.strip()):
        clause = raw_clause.strip().strip("；;。.，,")
        if not clause:
            continue
        if _NEG_CLAUSE_LEAD_RE.search(clause):
            neg_parts.append(clause)
        else:
            pos_parts.append(clause)
    return "；".join(pos_parts), "；".join(neg_parts)


class WikiPageInfo:
    """In-memory representation of a Wiki card/doc with optional lazy body loading."""

    def __init__(
        self,
        abs_path: Path,
        rel_path: str,
        tier: str,
        domain: str,
        subdir: str,
        page_id: str,
        page_type: str,
        title: str,
        description: str,
        epistemic_status: str,
        tags: list[str] | None = None,
        aliases: list[str] | None = None,
        depends_on: list[str] | None = None,
        scripts: list[dict[str, str]] | None = None,
        frontmatter: dict[str, Any] | None = None,
        clean_body: str | None = None,
        body_hash: str = "",
        patterns: list[str] | None = None,
        constraints: list[dict[str, str]] | None = None,
        abstraction_level: int = 2,
        doc_tree: DocumentTree | None = None,
        positive_description: str = "",
        negative_scope: str = "",
    ) -> None:
        self.abs_path = abs_path
        self.rel_path = rel_path
        self.tier = tier
        self.domain = domain
        self.subdir = subdir
        self.page_id = page_id
        self.page_type = page_type
        self.title = title
        self.description = description
        self.epistemic_status = epistemic_status
        self.tags = list(tags) if tags else []
        self.aliases = list(aliases) if aliases else []
        self.depends_on = list(depends_on) if depends_on else []
        self.scripts = list(scripts) if scripts else []
        self.frontmatter = dict(frontmatter) if frontmatter else {}
        self._clean_body: str | None = clean_body
        self.body_hash = body_hash
        self.patterns = list(patterns) if patterns else []
        self.constraints = list(constraints) if constraints else []
        self.abstraction_level = abstraction_level
        self.doc_tree = doc_tree
        if positive_description or negative_scope or not description:
            self.positive_description = positive_description
            self.negative_scope = negative_scope
        else:
            self.positive_description, self.negative_scope = split_positive_and_negative_description(description)

    @property
    def clean_body(self) -> str:
        if self._clean_body is None:
            raw_text = self.abs_path.read_text(encoding="utf-8")
            parsed = parse_markdown(raw_text)
            self._clean_body = strip_deps_banner(parsed.body)
        return self._clean_body

    @clean_body.setter
    def clean_body(self, value: str) -> None:
        self._clean_body = value

    @property
    def trust_tier(self) -> str:
        return compute_trust_tier(self.frontmatter)

    @property
    def lifecycle_status(self) -> str:
        status, _, _, _ = compute_lifecycle_and_staleness(self.frontmatter)
        return status

    @property
    def superseded_by(self) -> str:
        _, sup, _, _ = compute_lifecycle_and_staleness(self.frontmatter)
        return sup

    @property
    def stale_after(self) -> str:
        val = self.frontmatter.get("stale_after")
        return str(val).strip() if val is not None else ""

    @property
    def is_stale(self) -> bool:
        _, _, stale, _ = compute_lifecycle_and_staleness(self.frontmatter)
        return stale

    @property
    def stale_reason(self) -> str:
        _, _, _, reason = compute_lifecycle_and_staleness(self.frontmatter)
        return reason


_PARSE_CACHE_SCHEMA_VERSION = 1
MAX_READ_STATS_ENTRIES = 10_000
_ACTIVE_REPO_LOCKS: dict[str, int] = {}


def _resolve_git_internal_dir(repo_root: Path) -> Path | None:
    """Resolve the physical `.git` storage directory (supports standard repos and git worktrees)."""
    dot_git = repo_root / ".git"
    if dot_git.is_dir():
        return dot_git
    if dot_git.is_file():
        try:
            raw = dot_git.read_text(encoding="utf-8").strip()
            if raw.startswith("gitdir:"):
                cand = (repo_root / raw.split(":", 1)[1].strip()).resolve()
                if cand.is_dir():
                    return cand
        except OSError:
            pass
    return None


def _resolve_parse_cache_path(repo_root: Path) -> Path:
    git_dir = _resolve_git_internal_dir(repo_root)
    if git_dir is not None:
        return git_dir / "agentstacks-parse-cache.json"
    import tempfile

    repo_digest = hashlib.sha256(str(repo_root.resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"agentstacks-parse-cache-{repo_digest}.json"


def _resolve_lock_file_path(repo_root: Path) -> Path:
    git_dir = _resolve_git_internal_dir(repo_root)
    if git_dir is not None:
        return git_dir / "agentstacks.lock"
    import tempfile

    repo_digest = hashlib.sha256(str(repo_root.resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"agentstacks-{repo_digest}.lock"


def _resolve_read_stats_path(repo_root: Path) -> Path:
    git_dir = _resolve_git_internal_dir(repo_root)
    if git_dir is not None:
        return git_dir / "agentstacks-read-stats.json"
    import tempfile

    repo_digest = hashlib.sha256(str(repo_root.resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"agentstacks-read-stats-{repo_digest}.json"


from contextlib import contextmanager


@contextmanager
def agentstacks_lock(repo_root: Path | str):
    """Cross-process exclusive file lock (re-entrant within-process and across synchronous child subprocesses).

    Prevents multi-agent / multi-terminal concurrent overwrite loss on shared telemetry & indexes
    (inspired by Anthropic 'The components of agent memory' Fig. 14 single-writer discipline)
    while storing the lockfile strictly inside `.git/` so workspace files & KV prefix caches stay untouched.
    """
    root_p = Path(repo_root).resolve()
    key = str(root_p)
    lock_path = _resolve_lock_file_path(root_p).resolve()
    lock_key = str(lock_path)
    env_held = {p for p in os.environ.get("AGENTSTACKS_HELD_LOCKS", "").split(os.pathsep) if p}

    depth = _ACTIVE_REPO_LOCKS.get(key, 0)
    if depth > 0 or lock_key in env_held:
        _ACTIVE_REPO_LOCKS[key] = depth + 1
        try:
            yield
        finally:
            if depth == 0:
                _ACTIVE_REPO_LOCKS.pop(key, None)
            else:
                _ACTIVE_REPO_LOCKS[key] = depth
        return

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+b")
    prev_env = os.environ.get("AGENTSTACKS_HELD_LOCKS")
    try:
        if os.name == "nt":
            import msvcrt
            import time

            deadline = time.monotonic() + 60.0
            while True:
                try:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.02)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        _ACTIVE_REPO_LOCKS[key] = 1
        os.environ["AGENTSTACKS_HELD_LOCKS"] = os.pathsep.join(sorted(env_held | {lock_key}))
        try:
            yield
        finally:
            _ACTIVE_REPO_LOCKS.pop(key, None)
            if prev_env is None:
                os.environ.pop("AGENTSTACKS_HELD_LOCKS", None)
            else:
                os.environ["AGENTSTACKS_HELD_LOCKS"] = prev_env
    finally:
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        fh.close()


def load_implicit_read_stats(repo_root: Path | str) -> dict[str, tuple[int, int]]:
    """Return `{card_id: (total_reads, last_read_epoch_sec)}` from bounded `.git/agentstacks-read-stats.json`."""
    stats_path = _resolve_read_stats_path(Path(repo_root))
    if not stats_path.is_file():
        return {}
    try:
        raw = json.loads(stats_path.read_text(encoding="utf-8"))
        counts = raw.get("counts", {})
        if not isinstance(counts, dict):
            return {}
        out: dict[str, tuple[int, int]] = {}
        for cid, val in counts.items():
            if isinstance(val, list) and len(val) >= 2:
                out[str(cid)] = (int(val[0]), int(val[1]))
            elif isinstance(val, int):
                out[str(cid)] = (int(val), 0)
        return out
    except Exception:
        return {}


def record_implicit_card_reads(repo_root: Path | str, card_ids: list[str]) -> None:
    """Increment bounded read counters inside `.git/agentstacks-read-stats.json` (0 workspace mutation, <= ~320 KB).

    Uses a dedicated `.git/agentstacks-read-stats.lock` with bounded non-blocking retries so `wiki_query.py read`
    never blocks on long-running `commit`/`finalize` operations and never deadlocks child linter tests.
    """
    skip_root = os.environ.get("AGENTSTACKS_SKIP_IMPLICIT_READS_ROOT", "").strip()
    if skip_root and str(Path(repo_root).resolve()) == skip_root:
        return
    clean_ids = [str(c).strip() for c in card_ids if str(c).strip()]
    if not clean_ids:
        return
    import time

    root_p = Path(repo_root)
    now_ep = int(time.time())
    stats_path = _resolve_read_stats_path(root_p)
    stats_lock = stats_path.with_suffix(".lock")
    try:
        stats_lock.parent.mkdir(parents=True, exist_ok=True)
        with stats_lock.open("a+", encoding="utf-8") as lfh:
            locked = False
            if os.name == "nt":
                locked = True
            else:
                import fcntl

                for _ in range(25):
                    try:
                        fcntl.flock(lfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                        break
                    except BlockingIOError:
                        time.sleep(0.004)
            if not locked:
                return
            try:
                cur = load_implicit_read_stats(root_p)
                for cid in dict.fromkeys(clean_ids):
                    prev_cnt, _ = cur.get(cid, (0, 0))
                    cur[cid] = (prev_cnt + 1, now_ep)
                if len(cur) > MAX_READ_STATS_ENTRIES:
                    # Bounded planetary-scale cap: retain most recently & frequently read active entries
                    kept = sorted(cur.items(), key=lambda kv: (kv[1][1], kv[1][0]), reverse=True)[:MAX_READ_STATS_ENTRIES]
                    cur = dict(kept)
                payload = {
                    "schemaVersion": 1,
                    "counts": {cid: [cnt, ep] for cid, (cnt, ep) in cur.items()},
                }
                tmp_p = stats_path.with_name(f"{stats_path.name}.tmp.{os.getpid()}")
                tmp_p.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
                tmp_p.replace(stats_path)
            finally:
                if os.name != "nt":
                    try:
                        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
                    except OSError:
                        pass
    except OSError:
        pass


def _normalize_scripts_field(raw_scripts: Any) -> list[dict[str, str]]:
    norm_scripts: list[dict[str, str]] = []
    if isinstance(raw_scripts, list):
        for item in raw_scripts:
            if isinstance(item, dict) and "path" in item:
                norm_scripts.append({"role": str(item.get("role", "helper")), "path": str(item["path"])})
            elif isinstance(item, dict):
                for k, v in item.items():
                    norm_scripts.append({"role": str(k), "path": str(v)})
            elif isinstance(item, str):
                norm_scripts.append({"role": "script", "path": item})
    return norm_scripts


def discover_wiki_pages(repo_root: Path | str, use_cache: bool = True) -> list[WikiPageInfo]:
    """Scan all knowledge pages under wiki/{foundations,tools_craft,workflows}/.

    Uses an incremental `(mtime_ns, size)` parse cache stored inside `.git/` so repeated
    CLI queries on 5,000+ card libraries skip redundant Markdown/YAML/SHA-256 parsing while
    immediately detecting any newly written or edited `.md` file on disk.
    """
    repo_root = Path(repo_root)
    wiki_root = repo_root / "wiki"
    cache_path = _resolve_parse_cache_path(repo_root)
    cached_entries: dict[str, dict[str, Any]] = {}
    cache_dirty = False

    if use_cache and cache_path.is_file():
        try:
            raw_cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if raw_cache.get("schemaVersion") == _PARSE_CACHE_SCHEMA_VERSION and isinstance(raw_cache.get("entries"), dict):
                cached_entries = raw_cache["entries"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            cached_entries = {}

    next_cache_entries: dict[str, dict[str, Any]] = {}
    pages: list[WikiPageInfo] = []

    for tier in TIERS:
        tier_dir = wiki_root / tier
        if not tier_dir.is_dir():
            continue
        for md_file in sorted(tier_dir.rglob("*.md")):
            if md_file.name in RESERVED_FILENAMES or "_subtrees" in md_file.parts:
                continue
            rel = md_file.relative_to(wiki_root).as_posix()
            parts = rel.split("/")
            domain = parts[1] if len(parts) > 1 else ""
            subdir = parts[2] if len(parts) > 3 else ""

            st = md_file.stat()
            mtime_ns = st.st_mtime_ns
            fsize = st.st_size

            hit = cached_entries.get(rel) if use_cache else None
            if (
                hit is not None
                and hit.get("mtimeNs") == mtime_ns
                and hit.get("size") == fsize
                and isinstance(hit.get("docTree"), dict)
            ):
                next_cache_entries[rel] = hit
                pages.append(
                    WikiPageInfo(
                        abs_path=md_file,
                        rel_path=rel,
                        tier=tier,
                        domain=domain,
                        subdir=subdir,
                        page_id=str(hit.get("pageId", md_file.stem)),
                        page_type=str(hit.get("pageType", "")),
                        title=str(hit.get("title", md_file.stem)),
                        description=str(hit.get("description", "")),
                        epistemic_status=str(hit.get("epistemicStatus", "canonical")),
                        tags=list(hit.get("tags", [])),
                        aliases=list(hit.get("aliases", [])),
                        depends_on=list(hit.get("dependsOn", [])),
                        scripts=list(hit.get("scripts", [])),
                        frontmatter=dict(hit.get("frontmatter", {})),
                        clean_body=None,  # Lazy-loaded only if .clean_body is accessed
                        body_hash=str(hit.get("bodyHash", "")),
                        patterns=list(hit.get("patterns", [])),
                        constraints=list(hit.get("constraints", [])),
                        abstraction_level=int(hit.get("abstractionLevel", 2)),
                        doc_tree=DocumentTree.from_dict(hit["docTree"]),
                        positive_description=str(hit.get("positiveDescription", "")),
                        negative_scope=str(hit.get("negativeScope", "")),
                    )
                )
                continue

            cache_dirty = True
            raw_text = md_file.read_text(encoding="utf-8")
            parsed = parse_markdown(raw_text)
            fm = parsed.frontmatter
            clean_body = strip_deps_banner(parsed.body)
            b_hash = sha256_text(clean_body.strip())
            norm_scripts = _normalize_scripts_field(fm.get("scripts", []))

            page_id = str(fm.get("id", md_file.stem))
            page_type = str(fm.get("type", ""))
            title = str(fm.get("title", md_file.stem))
            desc = str(fm.get("description", ""))
            ep_status = str(fm.get("epistemic_status", "canonical"))
            tags = [str(t) for t in fm.get("tags", [])] if isinstance(fm.get("tags"), list) else []
            aliases = [str(a) for a in fm.get("aliases", [])] if isinstance(fm.get("aliases"), list) else []
            depends_on = [str(d) for d in fm.get("depends_on", [])] if isinstance(fm.get("depends_on"), list) else []
            pos_desc, neg_scope = split_positive_and_negative_description(desc)

            patterns, constraints, abs_lvl = extract_card_patterns_and_constraints(
                fm, desc, clean_body, page_type, tier, subdir
            )
            doc_tree = build_document_tree(page_id, rel, clean_body, b_hash)

            entry_dict = {
                "mtimeNs": mtime_ns,
                "size": fsize,
                "pageId": page_id,
                "pageType": page_type,
                "title": title,
                "description": desc,
                "positiveDescription": pos_desc,
                "negativeScope": neg_scope,
                "epistemicStatus": ep_status,
                "tags": tags,
                "aliases": aliases,
                "dependsOn": depends_on,
                "scripts": norm_scripts,
                "frontmatter": fm,
                "bodyHash": b_hash,
                "patterns": patterns,
                "constraints": constraints,
                "abstractionLevel": abs_lvl,
                "docTree": doc_tree.to_dict(),
            }
            next_cache_entries[rel] = entry_dict

            pages.append(
                WikiPageInfo(
                    abs_path=md_file,
                    rel_path=rel,
                    tier=tier,
                    domain=domain,
                    subdir=subdir,
                    page_id=page_id,
                    page_type=page_type,
                    title=title,
                    description=desc,
                    epistemic_status=ep_status,
                    tags=tags,
                    aliases=aliases,
                    depends_on=depends_on,
                    scripts=norm_scripts,
                    frontmatter=fm,
                    clean_body=clean_body,
                    body_hash=b_hash,
                    patterns=patterns,
                    constraints=constraints,
                    abstraction_level=abs_lvl,
                    doc_tree=doc_tree,
                    positive_description=pos_desc,
                    negative_scope=neg_scope,
                )
            )

    if use_cache and (cache_dirty or set(next_cache_entries.keys()) != set(cached_entries.keys())):
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_payload = {
                "schemaVersion": _PARSE_CACHE_SCHEMA_VERSION,
                "entries": next_cache_entries,
            }
            tmp_path = cache_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(cache_payload, ensure_ascii=False), encoding="utf-8")
            tmp_path.replace(cache_path)
        except OSError:
            pass

    return pages
