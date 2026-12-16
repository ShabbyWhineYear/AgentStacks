#!/usr/bin/env python3
"""Anthropic Knowledge Wiki First-Class Conflict Ledger (`wiki/.conflicts.json` + `wiki/CONFLICTS.md`).

When two authoritative textbooks, standards, or masters hold conflicting rules/claims on the same topic,
AgentStacks MUST NEVER silently erase one side or average them into bland prose. Instead, record both
positions with primary-source citations and explicit scope boundaries (`when to apply A vs B`).

Auto-surfaced in `wiki_query.py read` whenever an active card participates in an open/scoped conflict.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from wiki_core import agentstacks_lock, now_iso, write_json_if_changed, write_text_if_changed

CONFLICTS_JSON = ".conflicts.json"
CONFLICTS_MD = "CONFLICTS.md"


def load_conflicts(repo_root: Path) -> dict[str, Any]:
    path = repo_root / "wiki" / CONFLICTS_JSON
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("entries"), list):
                return data
        except Exception:
            pass
    return {"schemaVersion": 1, "updatedAt": now_iso(), "entries": []}


def render_conflicts_markdown(repo_root: Path) -> int:
    """Deterministically render `wiki/CONFLICTS.md` from `wiki/.conflicts.json` (prefix-cache safe)."""
    wiki_root = repo_root / "wiki"
    data = load_conflicts(repo_root)
    entries: list[dict[str, Any]] = data.get("entries", [])

    open_cnt = sum(1 for e in entries if e.get("status") == "open")
    scoped_cnt = sum(1 for e in entries if e.get("status") == "scoped")
    resolved_cnt = sum(1 for e in entries if e.get("status") == "resolved")

    lines = [
        "# ⚖️ AgentStacks Cross-Source Conflict Ledger (`CONFLICTS.md`)",
        "",
        "> **Anthropic Knowledge Wiki Principle**: When two primary sources or masters contradict each other,",
        "> preserve BOTH claims with exact provenance and define explicit scope boundaries instead of silently overwriting either side.",
        f"> Summary: **{len(entries)}** total conflict(s) (`open={open_cnt}`, `scoped={scoped_cnt}`, `resolved={resolved_cnt}`).",
        "",
    ]

    if not entries:
        lines.extend([
            "No recorded cross-source conflicts yet.",
            "",
            "Record a new contradiction via:",
            "```bash",
            "python3 .agents/skills/study/scripts/wiki_conflicts.py record \\",
            "  --id <conflict-slug> --topic \"<topic>\" --domains \"<d1,d2>\" \\",
            "  --pos-a \"<cardA>|<sourceA>|<claimA>|<scopeA>\" \\",
            "  --pos-b \"<cardB>|<sourceB>|<claimB>|<scopeB>\" \\",
            "  --boundary \"<when to apply A vs B>\" --status scoped",
            "```",
            "",
        ])
    else:
        lines.extend([
            "| ID | Status | Domains | Topic | Participating Cards | Synthesis Boundary |",
            "| :--- | :---: | :--- | :--- | :--- | :--- |",
        ])
        for e in entries:
            cid = e.get("id", "")
            st = e.get("status", "open")
            doms = ", ".join(e.get("domains", []))
            topic = str(e.get("topic", "")).replace("|", "/")
            cards = ", ".join(f"`{p.get('cardId', '')}`" for p in e.get("positions", []) if p.get("cardId"))
            bnd = str(e.get("synthesisBoundary", "")).replace("|", "/")[:120]
            lines.append(f"| `{cid}` | `{st}` | {doms} | {topic} | {cards} | {bnd} |")
        lines.append("")
        for e in entries:
            lines.append(f"## `{e.get('id', '')}` — {e.get('topic', '')} (`{e.get('status', 'open')}`)")
            lines.append(f"- **Domains**: {', '.join(e.get('domains', []))}")
            lines.append(f"- **Synthesis Boundary**: {e.get('synthesisBoundary', 'TBD')}")
            for idx, pos in enumerate(e.get("positions", []), 1):
                lines.append(
                    f"- **Position {idx}** (`{pos.get('cardId', '')}` | Source: {pos.get('source', '')}): "
                    f"{pos.get('claim', '')} *(Scope: {pos.get('scopeCondition', 'general')})*"
                )
            lines.append("")

    write_text_if_changed(wiki_root / CONFLICTS_MD, "\n".join(lines).rstrip() + "\n")
    return len(entries)


def select_scoped_conflicts(
    repo_root: Path,
    card_ids: set[str],
    domains: set[str] | None = None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Return active (`open`/`scoped`) conflicts involving any of `card_ids` (or matching domains)."""
    entries = load_conflicts(repo_root).get("entries", [])
    if not entries:
        return []
    matched: list[tuple[int, dict[str, Any]]] = []
    for e in entries:
        if e.get("status") == "resolved":
            continue
        pos_cards = {str(p.get("cardId", "")).strip() for p in e.get("positions", [])}
        score = 0
        if pos_cards & card_ids:
            score += 10
        elif domains and (set(e.get("domains", [])) & domains):
            score += 2
        if score > 0:
            matched.append((score, e))
    matched.sort(key=lambda x: x[0], reverse=True)
    return [e for _, e in matched[:limit]]


def record_conflict(
    repo_root: Path,
    conflict_id: str,
    topic: str,
    domains: list[str],
    positions: list[dict[str, str]],
    synthesis_boundary: str,
    status: str = "scoped",
) -> int:
    with agentstacks_lock(repo_root):
        data = load_conflicts(repo_root)
        entries: list[dict[str, Any]] = data.setdefault("entries", [])
        entry = {
            "id": conflict_id,
            "topic": topic,
            "domains": [d.strip() for d in domains if d.strip()],
            "status": status,
            "positions": positions,
            "synthesisBoundary": synthesis_boundary,
            "updatedAt": now_iso(),
        }
        replaced = False
        for i, old in enumerate(entries):
            if old.get("id") == conflict_id:
                entries[i] = entry
                replaced = True
                break
        if not replaced:
            entries.append(entry)
        data["updatedAt"] = now_iso()
        write_json_if_changed(repo_root / "wiki" / CONFLICTS_JSON, data, volatile_keys=("updatedAt",))
        render_conflicts_markdown(repo_root)
        print(f"⚖️ {'Updated' if replaced else 'Recorded'} conflict `{conflict_id}` ({status}) in wiki/.conflicts.json & wiki/CONFLICTS.md")
        return 0


def _parse_pos(spec: str) -> dict[str, str]:
    parts = [p.strip() for p in spec.split("|")]
    while len(parts) < 4:
        parts.append("")
    return {
        "cardId": parts[0],
        "source": parts[1],
        "claim": parts[2],
        "scopeCondition": parts[3] or "general",
    }


def main() -> int:
    import argparse
    from wiki_core import find_repo_root

    ap = argparse.ArgumentParser(description="Manage AgentStacks Cross-Source Conflict Ledger")
    ap.add_argument("--root", type=Path, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="Display all recorded conflicts")
    p_rec = sub.add_parser("record", help="Record or update a cross-source conflict")
    p_rec.add_argument("--id", required=True)
    p_rec.add_argument("--topic", required=True)
    p_rec.add_argument("--domains", required=True, help="Comma-separated domain names")
    p_rec.add_argument("--pos-a", required=True, help="cardId|source|claim|scopeCondition")
    p_rec.add_argument("--pos-b", required=True, help="cardId|source|claim|scopeCondition")
    p_rec.add_argument("--boundary", required=True, help="When to apply Position A vs Position B")
    p_rec.add_argument("--status", choices=["open", "scoped", "resolved"], default="scoped")

    args = ap.parse_args()
    repo_root = find_repo_root(args.root)
    if args.cmd == "list":
        render_conflicts_markdown(repo_root)
        print((repo_root / "wiki" / CONFLICTS_MD).read_text(encoding="utf-8"))
        return 0
    if args.cmd == "record":
        return record_conflict(
            repo_root,
            conflict_id=args.id,
            topic=args.topic,
            domains=args.domains.split(","),
            positions=[_parse_pos(args.pos_a), _parse_pos(args.pos_b)],
            synthesis_boundary=args.boundary,
            status=args.status,
        )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
